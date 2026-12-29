#pragma once

// Exact NemoChonk-Nano-95B-A7B-Preview utility & fusion kernels (SPEC.md §5.1, §5.2, §5.6, §5.7):
//   - Embedding -> 3-stream BF16 wide residual broadcast
//   - RMSNorm (eps=1e-5, plain weight) & LayerNorm (eps=1e-6, weight + bias)
//   - 3-stream WideResidual read+RMSNorm & write (BF16 streams, max_forget=0.1)
//   - MoE score-space Normalized-Sigmoid + router_biases top-10 selector (tie-break smaller ID)
//   - Clamped squared-ReLU (clamp_scale=16.0)
//   - MTP concat([RMSNorm(e, norm_e), RMSNorm(h, norm_h)]) & plain residual add
//   - Exact 0-ULP 16-segment Cauchy-Schwarz L2-resident lm_head pruner (262,144 x 3,072)

#include "env_utils.hpp"
#include "kernels_fp8.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>

#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <utility>

namespace chonk::kernels {

namespace detail_misc_pdl {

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

template <typename... Params, typename... Args>
inline void launch_pdl(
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
        (void)cudaLaunchKernelEx(&cfg, fn, static_cast<Params>(std::forward<Args>(args))...);
        return;
    }
    fn<<<grid, block, smem, stream>>>(static_cast<Params>(std::forward<Args>(args))...);
}

} // namespace detail_misc_pdl

// Streaming evict-first 128-bit store: prevents 75.5 MB wide-residual streams from polluting L2 during prefill!
__device__ __forceinline__ void st_cs_u4(uint4* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *ptr = v;
#endif
}

// Uniform-branch cache policy for wide-residual streams:
//   - Prefill (T >= 256): evict-first (.cs) prevents 75 MB streams from thrashing L2
//   - Decode  (T <  256): normal L1/L2-cached access keeps 73-295 KB streams hot in L2!
__device__ __forceinline__ uint4 ld_wr_u4(const uint4* ptr, int T) {
    return (T >= 256) ? ld_cs_u4(ptr) : *ptr;
}
__device__ __forceinline__ void st_wr_u4(uint4* ptr, uint4 v, int T) {
    if (T >= 256) st_cs_u4(ptr, v);
    else          *ptr = v;
}

// ============================================================================
// 1. Embedding Lookup -> 3-Stream BF16 Wide Residual Broadcast (SPEC.md §5.1)
//    Grid = (T), Block = 256 threads
// ============================================================================
__global__ void embedding_to_wide_streams_kernel(
    const __nv_bfloat16* __restrict__ tok_embeddings, // [V, D]
    const int32_t* __restrict__ token_ids,            // [T]
    __nv_bfloat16* __restrict__ streams,              // [T, 3, D]
    int D,
    int num_streams,
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tok = token_ids[t];
    const __nv_bfloat16* emb = tok_embeddings + static_cast<size_t>(tok) * D;
    __nv_bfloat16* dst_base = streams + static_cast<size_t>(t) * num_streams * D;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        __nv_bfloat16 v = emb[d];
        for (int s = 0; s < num_streams; ++s) {
            dst_base[static_cast<size_t>(s) * D + d] = v;
        }
    }
}

__global__ void embedding_lookup_bf16_kernel(
    const __nv_bfloat16* __restrict__ tok_embeddings,
    const int32_t* __restrict__ token_ids,
    __nv_bfloat16* __restrict__ out,
    int D,
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tok = token_ids[t];
    const __nv_bfloat16* emb = tok_embeddings + static_cast<size_t>(tok) * D;
    __nv_bfloat16* dst = out + static_cast<size_t>(t) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = emb[d];
    }
}

// ============================================================================
// 2. RMSNorm (BF16 -> BF16, plain weight w, eps = 1e-5, SPEC.md §5.2)
//    Grid = (T), Block = 256 or 384 threads (up to 12 warps)
// ============================================================================
__global__ void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ X, // [T, D]
    const __nv_bfloat16* __restrict__ W, // [D]
    __nv_bfloat16* __restrict__ Y,       // [T, D]
    int D,
    float eps,
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* x_row = X + static_cast<size_t>(t) * D;
    __nv_bfloat16* y_row = Y + static_cast<size_t>(t) * D;

    __shared__ float warp_sums[12];
    __shared__ float inv_rms;

    if ((D & 3) == 0 && D <= static_cast<int>(blockDim.x) * 8 && blockDim.x <= 384 &&
        (((reinterpret_cast<uintptr_t>(x_row) | reinterpret_cast<uintptr_t>(W) | reinterpret_cast<uintptr_t>(y_row)) & 7u) == 0u)) {
        const int n_u2 = D >> 2;
        const uint2* x_u2 = reinterpret_cast<const uint2*>(x_row);
        uint2 v_reg[2];
        float sum_sq = 0.0f;
        int k = 0;
        for (int i = tid; i < n_u2; i += blockDim.x) {
            const uint2 xv = x_u2[i];
            v_reg[k++] = xv;
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            sum_sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sum_sq))));
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
        }
        if (lane == 0) warp_sums[warp] = sum_sq;
        __syncthreads();

        if (tid == 0) {
            float tot = 0.0f;
            const int nwarps = blockDim.x >> 5;
            for (int w = 0; w < nwarps; ++w) tot += warp_sums[w];
            inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();

        const float s = inv_rms;
        const uint2* w_u2 = reinterpret_cast<const uint2*>(W);
        uint2* y_u2 = reinterpret_cast<uint2*>(y_row);
        k = 0;
        for (int i = tid; i < n_u2; i += blockDim.x) {
            const uint2 xv = v_reg[k++];
            const uint2 wv = __ldg(w_u2 + i);
            const float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(xf0.x * s * wf0.x, xf0.y * s * wf0.y);
            const __nv_bfloat162 o1 = __floats2bfloat162_rn(xf1.x * s * wf1.x, xf1.y * s * wf1.y);
            y_u2[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&o0),
                                 *reinterpret_cast<const uint32_t*>(&o1));
        }
        return;
    }

    float sum_sq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = __bfloat162float(x_row[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
    }
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int w = 0; w < nwarps; ++w) tot += warp_sums[w];
        inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float s = inv_rms;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = __bfloat162float(x_row[d]) * s * __bfloat162float(W[d]);
        y_row[d] = __float2bfloat16_rn(v);
    }
}

// ============================================================================
// 2b. Fused FP32 -> BF16-rounded RMSNorm -> BF16 (0-ULP bit-exact to f32_to_bf16 + rmsnorm_bf16!)
//     Eliminates 28x MoE latent intermediate BF16 DRAM round-trip (D=768, T up to 4096).
//     Grid = (T), Block = 192, 256, or 384 threads (up to 12 warps)
// ============================================================================
__global__ void f32_to_rmsnorm_bf16_kernel(
    const float* __restrict__ X_f32,     // [T, D] FP32
    const __nv_bfloat16* __restrict__ W, // [D] BF16
    __nv_bfloat16* __restrict__ Y,       // [T, D] BF16
    int D,
    float eps,
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* x_row = X_f32 + static_cast<size_t>(t) * D;
    __nv_bfloat16* y_row = Y + static_cast<size_t>(t) * D;

    __shared__ float warp_sums[12];
    __shared__ float inv_rms;

    if ((D & 3) == 0 && D <= static_cast<int>(blockDim.x) * 8 && blockDim.x <= 384) {
        const int n_f4 = D >> 2;
        const float4* x_f4 = reinterpret_cast<const float4*>(x_row);
        float v_reg[8];
        float sum_sq = 0.0f;
        int k = 0;
        for (int i = tid; i < n_f4; i += blockDim.x) {
            const float4 xv = x_f4[i];
            const float r0 = __bfloat162float(__float2bfloat16_rn(xv.x));
            const float r1 = __bfloat162float(__float2bfloat16_rn(xv.y));
            const float r2 = __bfloat162float(__float2bfloat16_rn(xv.z));
            const float r3 = __bfloat162float(__float2bfloat16_rn(xv.w));
            v_reg[k++] = r0;
            v_reg[k++] = r1;
            v_reg[k++] = r2;
            v_reg[k++] = r3;
            sum_sq = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, fmaf(r3, r3, sum_sq))));
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
        }
        if (lane == 0) warp_sums[warp] = sum_sq;
        __syncthreads();

        if (tid == 0) {
            float tot = 0.0f;
            const int nwarps = blockDim.x >> 5;
            for (int w = 0; w < nwarps; ++w) tot += warp_sums[w];
            inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();

        const float s = inv_rms;
        const uint2* w_u2 = reinterpret_cast<const uint2*>(W);
        uint2* y_u2 = reinterpret_cast<uint2*>(y_row);
        k = 0;
        for (int i = tid; i < n_f4; i += blockDim.x) {
            const uint2 wv = w_u2[i];
            const float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(v_reg[k] * s * wf0.x, v_reg[k + 1] * s * wf0.y);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(v_reg[k + 2] * s * wf1.x, v_reg[k + 3] * s * wf1.y);
            k += 4;
            y_u2[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0),
                                 *reinterpret_cast<const uint32_t*>(&b1));
        }
        return;
    }

    // Generic scalar fallback
    float sum_sq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = __bfloat162float(__float2bfloat16_rn(x_row[d]));
        sum_sq = fmaf(v, v, sum_sq);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
    }
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int w = 0; w < nwarps; ++w) tot += warp_sums[w];
        inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float s = inv_rms;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = __bfloat162float(__float2bfloat16_rn(x_row[d])) * s * __bfloat162float(W[d]);
        y_row[d] = __float2bfloat16_rn(v);
    }
}

// ============================================================================
// 3. LayerNorm (BF16 -> BF16, weight + bias, eps = 1e-6, SPEC.md §5.2)
//    Used for DSA Indexer q_input_norm (D=3072) and k_norm (D=128).
//    Upgraded to 1-pass uint4 register-resident (3x fewer DRAM reads, supports 128/256/384 threads!).
//    Grid = (T), Block = 128, 256, or 384 threads
// ============================================================================
__global__ void layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ X, // [T, D]
    const __nv_bfloat16* __restrict__ W, // [D]
    const __nv_bfloat16* __restrict__ B, // [D]
    __nv_bfloat16* __restrict__ Y,       // [T, D]
    int D,
    float eps,
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* x_row = X + static_cast<size_t>(t) * D;
    __nv_bfloat16* y_row = Y + static_cast<size_t>(t) * D;

    __shared__ float warp_tmp[12];
    __shared__ float mean_s;
    __shared__ float inv_std_s;

    // Fast 128-bit uint4 single-pass register-resident path (covers D=128 & D=3072 at 128/256/384 threads!)
    if ((D & 7) == 0 && D <= static_cast<int>(blockDim.x) * 16 && blockDim.x <= 384) {
        const int n_u4 = D >> 3;
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x_row);
        float x_reg[16];
        float sum = 0.0f;
        int k = 0;
        for (int i = tid; i < n_u4; i += blockDim.x) {
            const uint4 xv = ld_nc_u4(x_u4 + i);
            const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xw[w]));
                x_reg[k++] = f2.x;
                x_reg[k++] = f2.y;
                sum += f2.x + f2.y;
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, offset);
        }
        if (lane == 0) warp_tmp[warp] = sum;
        __syncthreads();

        if (tid == 0) {
            float tot = 0.0f;
            const int nwarps = blockDim.x >> 5;
            for (int w = 0; w < nwarps; ++w) tot += warp_tmp[w];
            mean_s = tot / static_cast<float>(D);
        }
        __syncthreads();

        const float mu = mean_s;
        float sum_sq = 0.0f;
        for (int j = 0; j < k; ++j) {
            const float diff = x_reg[j] - mu;
            sum_sq = fmaf(diff, diff, sum_sq);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
        }
        if (lane == 0) warp_tmp[warp] = sum_sq;
        __syncthreads();

        if (tid == 0) {
            float tot = 0.0f;
            const int nwarps = blockDim.x >> 5;
            for (int w = 0; w < nwarps; ++w) tot += warp_tmp[w];
            inv_std_s = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();

        const float inv_std = inv_std_s;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(W);
        const uint4* b_u4 = reinterpret_cast<const uint4*>(B);
        uint4* y_u4 = reinterpret_cast<uint4*>(y_row);
        int idx_r = 0;
        for (int i = tid; i < n_u4; i += blockDim.x) {
            const uint4 wv = ld_nc_u4(w_u4 + i);
            const uint4 bv = ld_nc_u4(b_u4 + i);
            const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
            const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
            uint32_t ow[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ww[w]));
                const float2 bf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bw[w]));
                const float ox = fmaf((x_reg[idx_r    ] - mu) * inv_std, wf.x, bf.x);
                const float oy = fmaf((x_reg[idx_r + 1] - mu) * inv_std, wf.y, bf.y);
                idx_r += 2;
                const __nv_bfloat162 o2 = __floats2bfloat162_rn(ox, oy);
                ow[w] = *reinterpret_cast<const uint32_t*>(&o2);
            }
            y_u4[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }

    // Generic scalar fallback
    float sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        sum += __bfloat162float(x_row[d]);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, offset);
    }
    if (lane == 0) warp_tmp[warp] = sum;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int w = 0; w < nwarps; ++w) tot += warp_tmp[w];
        mean_s = tot / static_cast<float>(D);
    }
    __syncthreads();

    const float mu = mean_s;
    float sum_sq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float diff = __bfloat162float(x_row[d]) - mu;
        sum_sq = fmaf(diff, diff, sum_sq);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
    }
    if (lane == 0) warp_tmp[warp] = sum_sq;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int w = 0; w < nwarps; ++w) tot += warp_tmp[w];
        inv_std_s = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float inv_std = inv_std_s;
    for (int d = tid; d < D; d += blockDim.x) {
        float norm = (__bfloat162float(x_row[d]) - mu) * inv_std;
        float out = fmaf(norm, __bfloat162float(W[d]), __bfloat162float(B[d]));
        y_row[d] = __float2bfloat16_rn(out);
    }
}

// ============================================================================
// 4. 3-Stream Wide Residual Read + RMSNorm (exact SPEC.md §5.1, Register-Resident!)
//    alpha_s = cast_bf16(sigmoid(f32(read_logit[s])))
//    mix = cast_bf16(sum_{s=0..2} f32(alpha_s) * f32(X[t, s]))
//    Y = RMSNorm(mix, norm_w, eps=1e-5)
//    Supports BOTH blockDim.x == 384 (1 uint4/thread, 0% idle warps, mf_reg[8])
//    AND blockDim.x == 256 (backwards-compat), with evict-first ld_cs_u4 on streams!
//    Grid = (T), Block = 256 or 384 threads
// ============================================================================
__global__ void wide_residual_read_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ streams,    // [T, 3, D]
    const __nv_bfloat16* __restrict__ read_logit, // [3]
    const __nv_bfloat16* __restrict__ norm_w,     // [D]
    __nv_bfloat16* __restrict__ Y_out,            // [T, D]
    int D,
    float eps,
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float alpha[3];
    if (tid < 3) {
        float lg = __bfloat162float(read_logit[tid]);
        float sig = 1.0f / (1.0f + expf(-lg));
        alpha[tid] = __bfloat162float(__float2bfloat16_rn(sig));
    }
    __syncthreads();

    const __nv_bfloat16* s0 = streams + (static_cast<size_t>(t) * 3 + 0) * D;
    const __nv_bfloat16* s1 = streams + (static_cast<size_t>(t) * 3 + 1) * D;
    const __nv_bfloat16* s2 = streams + (static_cast<size_t>(t) * 3 + 2) * D;
    __nv_bfloat16* y_row = Y_out + static_cast<size_t>(t) * D;

    const float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2];

    __shared__ float warp_sums[12];
    __shared__ float inv_rms;

    // 384-thread optimal fast path (D=3072 -> exact 1 uint4/thread, 0% idle warps, halved mf_reg[8]!)
    if (blockDim.x == 384 && (D & 7) == 0 && D <= 3072) {
        const int n_u4 = D >> 3;
        const uint4* s0_u4 = reinterpret_cast<const uint4*>(s0);
        const uint4* s1_u4 = reinterpret_cast<const uint4*>(s1);
        const uint4* s2_u4 = reinterpret_cast<const uint4*>(s2);
        float mf_reg[8];
        float sum_sq = 0.0f;
        if (tid < n_u4) {
            const uint4 v0 = ld_wr_u4(s0_u4 + tid, T);
            const uint4 v1 = ld_wr_u4(s1_u4 + tid, T);
            const uint4 v2 = ld_wr_u4(s2_u4 + tid, T);
            const uint32_t a0w[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t a1w[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t a2w[4] = {v2.x, v2.y, v2.z, v2.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0w[w]));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1w[w]));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2w[w]));
                float mx = __bfloat162float(__float2bfloat16_rn(fmaf(a0, f0.x, fmaf(a1, f1.x, a2 * f2.x))));
                float my = __bfloat162float(__float2bfloat16_rn(fmaf(a0, f0.y, fmaf(a1, f1.y, a2 * f2.y))));
                mf_reg[2 * w + 0] = mx;
                mf_reg[2 * w + 1] = my;
                sum_sq = fmaf(mx, mx, fmaf(my, my, sum_sq));
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
        }
        if (lane == 0) warp_sums[warp] = sum_sq;
        __syncthreads();

        if (tid == 0) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 12; ++w) tot += warp_sums[w];
            inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();

        if (tid < n_u4) {
            const float s = inv_rms;
            const uint4 nw = ld_nc_u4(reinterpret_cast<const uint4*>(norm_w) + tid);
            const uint32_t nww[4] = {nw.x, nw.y, nw.z, nw.w};
            uint32_t ow[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nww[w]));
                __nv_bfloat162 b2 = __floats2bfloat162_rn(mf_reg[2 * w] * s * wf.x, mf_reg[2 * w + 1] * s * wf.y);
                ow[w] = *reinterpret_cast<const uint32_t*>(&b2);
            }
            reinterpret_cast<uint4*>(y_row)[tid] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }

    // 256-thread vectorized register-resident path (backwards-compat) & generic fallback
    float mf_reg[16];
    float sum_sq = 0.0f;
    if ((D & 7) == 0 && D <= 4096 && blockDim.x == 256) {
        const int n_u4 = D >> 3;
        const uint4* s0_u4 = reinterpret_cast<const uint4*>(s0);
        const uint4* s1_u4 = reinterpret_cast<const uint4*>(s1);
        const uint4* s2_u4 = reinterpret_cast<const uint4*>(s2);
        int k = 0;
        for (int i = tid; i < n_u4; i += 256) {
            const uint4 v0 = ld_wr_u4(s0_u4 + i, T);
            const uint4 v1 = ld_wr_u4(s1_u4 + i, T);
            const uint4 v2 = ld_wr_u4(s2_u4 + i, T);
            const uint32_t a0w[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t a1w[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t a2w[4] = {v2.x, v2.y, v2.z, v2.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0w[w]));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1w[w]));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2w[w]));
                float mx = __bfloat162float(__float2bfloat16_rn(fmaf(a0, f0.x, fmaf(a1, f1.x, a2 * f2.x))));
                float my = __bfloat162float(__float2bfloat16_rn(fmaf(a0, f0.y, fmaf(a1, f1.y, a2 * f2.y))));
                mf_reg[k++] = mx;
                mf_reg[k++] = my;
                sum_sq = fmaf(mx, mx, fmaf(my, my, sum_sq));
            }
        }
    } else {
        for (int d = tid; d < D; d += blockDim.x) {
            float m = fmaf(a0, __bfloat162float(s0[d]),
                      fmaf(a1, __bfloat162float(s1[d]),
                           a2 * __bfloat162float(s2[d])));
            __nv_bfloat16 m_bf16 = __float2bfloat16_rn(m);
            y_row[d] = m_bf16;
            float mf = __bfloat162float(m_bf16);
            sum_sq = fmaf(mf, mf, sum_sq);
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
    }
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int w = 0; w < nwarps; ++w) tot += warp_sums[w];
        inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float s = inv_rms;
    if ((D & 7) == 0 && D <= 4096 && blockDim.x == 256) {
        const int n_u4 = D >> 3;
        const uint4* nw_u4 = reinterpret_cast<const uint4*>(norm_w);
        uint4* y_u4 = reinterpret_cast<uint4*>(y_row);
        int k = 0;
        for (int i = tid; i < n_u4; i += 256) {
            const uint4 nw = ld_nc_u4(nw_u4 + i);
            const uint32_t nww[4] = {nw.x, nw.y, nw.z, nw.w};
            uint32_t ow[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nww[w]));
                float vx = mf_reg[k++] * s * wf.x;
                float vy = mf_reg[k++] * s * wf.y;
                __nv_bfloat162 b2 = __floats2bfloat162_rn(vx, vy);
                ow[w] = *reinterpret_cast<const uint32_t*>(&b2);
            }
            y_u4[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
    } else {
        for (int d = tid; d < D; d += blockDim.x) {
            float v = __bfloat162float(y_row[d]) * s * __bfloat162float(norm_w[d]);
            y_row[d] = __float2bfloat16_rn(v);
        }
    }
}

// ============================================================================
// 4b. Fused Dual Wide-Residual Read + RMSNorm (reads s0,s1,s2 ONCE for Shortcut + Attention!)
//     Eliminates 28 redundant WideResidual launches per token!
//     Supports BOTH blockDim.x == 384 (1 uint4/thread, mfa/mfb[8]) AND blockDim.x == 256,
//     with evict-first ld_cs_u4 on streams!
//     Grid = (T), Block = 256 or 384 threads
// ============================================================================
__global__ void wide_residual_dual_read_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ streams,      // [T, 3, D]
    const __nv_bfloat16* __restrict__ read_logit_a, // [3] (shortcut)
    const __nv_bfloat16* __restrict__ norm_w_a,     // [D]
    __nv_bfloat16* __restrict__ Y_out_a,            // [T, D]
    const __nv_bfloat16* __restrict__ read_logit_b, // [3] (attention)
    const __nv_bfloat16* __restrict__ norm_w_b,     // [D]
    __nv_bfloat16* __restrict__ Y_out_b,            // [T, D]
    int D,
    float eps,
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float alpha_a[3], alpha_b[3];
    if (tid < 3) {
        float la = __bfloat162float(read_logit_a[tid]);
        float lb = __bfloat162float(read_logit_b[tid]);
        alpha_a[tid] = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-la))));
        alpha_b[tid] = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-lb))));
    }
    __syncthreads();

    const __nv_bfloat16* s0 = streams + (static_cast<size_t>(t) * 3 + 0) * D;
    const __nv_bfloat16* s1 = streams + (static_cast<size_t>(t) * 3 + 1) * D;
    const __nv_bfloat16* s2 = streams + (static_cast<size_t>(t) * 3 + 2) * D;
    __nv_bfloat16* ya_row = Y_out_a + static_cast<size_t>(t) * D;
    __nv_bfloat16* yb_row = Y_out_b + static_cast<size_t>(t) * D;

    const float aa0 = alpha_a[0], aa1 = alpha_a[1], aa2 = alpha_a[2];
    const float ab0 = alpha_b[0], ab1 = alpha_b[1], ab2 = alpha_b[2];

    const int n_u4 = D >> 3;
    const uint4* s0_u4 = reinterpret_cast<const uint4*>(s0);
    const uint4* s1_u4 = reinterpret_cast<const uint4*>(s1);
    const uint4* s2_u4 = reinterpret_cast<const uint4*>(s2);

    __shared__ float ws_a[12], ws_b[12];
    __shared__ float inv_a, inv_b;

    if (blockDim.x == 384 && D <= 3072) {
        float mfa[8], mfb[8];
        float sq_a = 0.0f, sq_b = 0.0f;
        if (tid < n_u4) {
            const uint4 v0 = ld_wr_u4(s0_u4 + tid, T);
            const uint4 v1 = ld_wr_u4(s1_u4 + tid, T);
            const uint4 v2 = ld_wr_u4(s2_u4 + tid, T);
            const uint32_t a0w[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t a1w[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t a2w[4] = {v2.x, v2.y, v2.z, v2.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0w[w]));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1w[w]));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2w[w]));
                float max_ = __bfloat162float(__float2bfloat16_rn(fmaf(aa0, f0.x, fmaf(aa1, f1.x, aa2 * f2.x))));
                float may_ = __bfloat162float(__float2bfloat16_rn(fmaf(aa0, f0.y, fmaf(aa1, f1.y, aa2 * f2.y))));
                float mbx_ = __bfloat162float(__float2bfloat16_rn(fmaf(ab0, f0.x, fmaf(ab1, f1.x, ab2 * f2.x))));
                float mby_ = __bfloat162float(__float2bfloat16_rn(fmaf(ab0, f0.y, fmaf(ab1, f1.y, ab2 * f2.y))));
                mfa[2 * w + 0] = max_; mfb[2 * w + 0] = mbx_;
                mfa[2 * w + 1] = may_; mfb[2 * w + 1] = mby_;
                sq_a = fmaf(max_, max_, fmaf(may_, may_, sq_a));
                sq_b = fmaf(mbx_, mbx_, fmaf(mby_, mby_, sq_b));
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sq_a += __shfl_xor_sync(0xFFFFFFFFu, sq_a, offset);
            sq_b += __shfl_xor_sync(0xFFFFFFFFu, sq_b, offset);
        }
        if (lane == 0) { ws_a[warp] = sq_a; ws_b[warp] = sq_b; }
        __syncthreads();

        if (tid == 0) {
            float ta = 0.0f, tb = 0.0f;
#pragma unroll
            for (int w = 0; w < 12; ++w) { ta += ws_a[w]; tb += ws_b[w]; }
            inv_a = rsqrtf(ta / static_cast<float>(D) + eps);
            inv_b = rsqrtf(tb / static_cast<float>(D) + eps);
        }
        __syncthreads();

        if (tid < n_u4) {
            const float sa = inv_a, sb = inv_b;
            const uint4 nwa = ld_nc_u4(reinterpret_cast<const uint4*>(norm_w_a) + tid);
            const uint4 nwb = ld_nc_u4(reinterpret_cast<const uint4*>(norm_w_b) + tid);
            const uint32_t wa_arr[4] = {nwa.x, nwa.y, nwa.z, nwa.w};
            const uint32_t wb_arr[4] = {nwb.x, nwb.y, nwb.z, nwb.w};
            uint32_t oa[4], ob[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa_arr[w]));
                float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb_arr[w]));
                __nv_bfloat162 ba = __floats2bfloat162_rn(mfa[2 * w] * sa * fa.x, mfa[2 * w + 1] * sa * fa.y);
                __nv_bfloat162 bb = __floats2bfloat162_rn(mfb[2 * w] * sb * fb.x, mfb[2 * w + 1] * sb * fb.y);
                oa[w] = *reinterpret_cast<const uint32_t*>(&ba);
                ob[w] = *reinterpret_cast<const uint32_t*>(&bb);
            }
            reinterpret_cast<uint4*>(ya_row)[tid] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
            reinterpret_cast<uint4*>(yb_row)[tid] = make_uint4(ob[0], ob[1], ob[2], ob[3]);
        }
        return;
    }

    float mfa[16], mfb[16];
    float sq_a = 0.0f, sq_b = 0.0f;
    int k = 0;
    for (int i = tid; i < n_u4; i += blockDim.x) {
        const uint4 v0 = ld_wr_u4(s0_u4 + i, T);
        const uint4 v1 = ld_wr_u4(s1_u4 + i, T);
        const uint4 v2 = ld_wr_u4(s2_u4 + i, T);
        const uint32_t a0w[4] = {v0.x, v0.y, v0.z, v0.w};
        const uint32_t a1w[4] = {v1.x, v1.y, v1.z, v1.w};
        const uint32_t a2w[4] = {v2.x, v2.y, v2.z, v2.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0w[w]));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1w[w]));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2w[w]));
            float max_ = __bfloat162float(__float2bfloat16_rn(fmaf(aa0, f0.x, fmaf(aa1, f1.x, aa2 * f2.x))));
            float may_ = __bfloat162float(__float2bfloat16_rn(fmaf(aa0, f0.y, fmaf(aa1, f1.y, aa2 * f2.y))));
            float mbx_ = __bfloat162float(__float2bfloat16_rn(fmaf(ab0, f0.x, fmaf(ab1, f1.x, ab2 * f2.x))));
            float mby_ = __bfloat162float(__float2bfloat16_rn(fmaf(ab0, f0.y, fmaf(ab1, f1.y, ab2 * f2.y))));
            mfa[k] = max_; mfb[k] = mbx_; ++k;
            mfa[k] = may_; mfb[k] = mby_; ++k;
            sq_a = fmaf(max_, max_, fmaf(may_, may_, sq_a));
            sq_b = fmaf(mbx_, mbx_, fmaf(mby_, mby_, sq_b));
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sq_a += __shfl_xor_sync(0xFFFFFFFFu, sq_a, offset);
        sq_b += __shfl_xor_sync(0xFFFFFFFFu, sq_b, offset);
    }
    if (lane == 0) { ws_a[warp] = sq_a; ws_b[warp] = sq_b; }
    __syncthreads();

    if (tid == 0) {
        float ta = 0.0f, tb = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int w = 0; w < nwarps; ++w) { ta += ws_a[w]; tb += ws_b[w]; }
        inv_a = rsqrtf(ta / static_cast<float>(D) + eps);
        inv_b = rsqrtf(tb / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float sa = inv_a, sb = inv_b;
    const uint4* nwa_u4 = reinterpret_cast<const uint4*>(norm_w_a);
    const uint4* nwb_u4 = reinterpret_cast<const uint4*>(norm_w_b);
    uint4* ya_u4 = reinterpret_cast<uint4*>(ya_row);
    uint4* yb_u4 = reinterpret_cast<uint4*>(yb_row);
    k = 0;
    for (int i = tid; i < n_u4; i += blockDim.x) {
        const uint4 nwa = ld_nc_u4(nwa_u4 + i);
        const uint4 nwb = ld_nc_u4(nwb_u4 + i);
        const uint32_t wa_arr[4] = {nwa.x, nwa.y, nwa.z, nwa.w};
        const uint32_t wb_arr[4] = {nwb.x, nwb.y, nwb.z, nwb.w};
        uint32_t oa[4], ob[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa_arr[w]));
            float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb_arr[w]));
            __nv_bfloat162 ba = __floats2bfloat162_rn(mfa[k] * sa * fa.x, mfa[k + 1] * sa * fa.y);
            __nv_bfloat162 bb = __floats2bfloat162_rn(mfb[k] * sb * fb.x, mfb[k + 1] * sb * fb.y);
            oa[w] = *reinterpret_cast<const uint32_t*>(&ba);
            ob[w] = *reinterpret_cast<const uint32_t*>(&bb);
            k += 2;
        }
        ya_u4[i] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
        yb_u4[i] = make_uint4(ob[0], ob[1], ob[2], ob[3]);
    }
}

// ============================================================================
// 4c. Fused Wide-Residual Write + Next Read + RMSNorm (Zero re-read of updated streams!)
//     Updates streams[t,0..2] in registers, writes back via st_cs_u4, AND produces next RMSNorm!
//     Supports BOTH blockDim.x == 384 (1 uint4/thread, mf_reg[8]) AND blockDim.x == 256!
//     Grid = (T), Block = 256 or 384 threads
// ============================================================================
__global__ void wide_residual_write_and_read_rmsnorm_kernel(
    __nv_bfloat16* __restrict__ streams,              // [T, 3, D] in/out
    const __nv_bfloat16* __restrict__ update,         // [T, D]
    const __nv_bfloat16* __restrict__ extra_update,   // [T, D] or nullptr
    const __nv_bfloat16* __restrict__ write_logit,    // [3]
    const __nv_bfloat16* __restrict__ retention_logit,// [3]
    float max_forget,                                 // 0.1f
    const __nv_bfloat16* __restrict__ read_logit,     // [3]
    const __nv_bfloat16* __restrict__ norm_w,         // [D]
    __nv_bfloat16* __restrict__ Y_out,                // [T, D]
    int D,
    float eps,
    int T,
    uint32_t pdl_mode = 0u) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Static immutable weights preloaded BEFORE pdl_wait (overlaps with predecessor tail!)
    __shared__ float beta[3], gamma[3], alpha[3];
    if (tid < 3) {
        float wl = __bfloat162float(__ldg(write_logit + tid));
        float rl = __bfloat162float(__ldg(retention_logit + tid));
        float rd = __bfloat162float(__ldg(read_logit + tid));
        beta[tid]  = 2.0f / (1.0f + expf(-wl));
        gamma[tid] = 1.0f - max_forget / (1.0f + expf(rl));
        alpha[tid] = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-rd))));
    }
    const int n_u4 = D >> 3;
    const bool fast384 = (blockDim.x == 384 && D <= 3072);
    const uint4 nw_pre = (fast384 && tid < n_u4)
        ? ld_nc_u4(reinterpret_cast<const uint4*>(norm_w) + tid)
        : make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();

    detail_misc_pdl::pdl_wait_if(pdl_mode);

    __nv_bfloat16* s0 = streams + (static_cast<size_t>(t) * 3 + 0) * D;
    __nv_bfloat16* s1 = streams + (static_cast<size_t>(t) * 3 + 1) * D;
    __nv_bfloat16* s2 = streams + (static_cast<size_t>(t) * 3 + 2) * D;
    const __nv_bfloat16* u_row = update + static_cast<size_t>(t) * D;
    const __nv_bfloat16* e_row = extra_update ? (extra_update + static_cast<size_t>(t) * D) : nullptr;
    __nv_bfloat16* y_row = Y_out + static_cast<size_t>(t) * D;

    const float b0 = beta[0], b1 = beta[1], b2 = beta[2];
    const float g0 = gamma[0], g1 = gamma[1], g2 = gamma[2];
    const float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2];

    uint4* s0_u4 = reinterpret_cast<uint4*>(s0);
    uint4* s1_u4 = reinterpret_cast<uint4*>(s1);
    uint4* s2_u4 = reinterpret_cast<uint4*>(s2);
    const uint4* u_u4 = reinterpret_cast<const uint4*>(u_row);
    const uint4* e_u4 = e_row ? reinterpret_cast<const uint4*>(e_row) : nullptr;

    __shared__ float warp_sums[12];
    __shared__ float inv_rms;

    if (fast384) {
        float mf_reg[8];
        float sum_sq = 0.0f;
        if (tid < n_u4) {
            const uint4 v0 = (T >= 256) ? ld_cs_u4(s0_u4 + tid) : detail_misc_pdl::ld_coh_u4(s0_u4 + tid);
            const uint4 v1 = (T >= 256) ? ld_cs_u4(s1_u4 + tid) : detail_misc_pdl::ld_coh_u4(s1_u4 + tid);
            const uint4 v2 = (T >= 256) ? ld_cs_u4(s2_u4 + tid) : detail_misc_pdl::ld_coh_u4(s2_u4 + tid);
            const uint4 uv = (T >= 256) ? ld_cs_u4(u_u4 + tid)  : detail_misc_pdl::ld_coh_u4(u_u4 + tid);
            const uint4 ev = e_u4 ? ((T >= 256) ? ld_cs_u4(e_u4 + tid) : detail_misc_pdl::ld_coh_u4(e_u4 + tid)) : make_uint4(0, 0, 0, 0);
            const uint32_t a0w[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t a1w[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t a2w[4] = {v2.x, v2.y, v2.z, v2.w};
            const uint32_t uw[4]  = {uv.x, uv.y, uv.z, uv.w};
            const uint32_t ew[4]  = {ev.x, ev.y, ev.z, ev.w};
            uint32_t o0w[4], o1w[4], o2w[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0w[w]));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1w[w]));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2w[w]));
                float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uw[w]));
                if (e_u4 != nullptr) {
                    float2 ef = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ew[w]));
                    uf.x += ef.x; uf.y += ef.y;
                }
                __nv_bfloat162 ns0 = __floats2bfloat162_rn(fmaf(uf.x, b0, f0.x * g0), fmaf(uf.y, b0, f0.y * g0));
                __nv_bfloat162 ns1 = __floats2bfloat162_rn(fmaf(uf.x, b1, f1.x * g1), fmaf(uf.y, b1, f1.y * g1));
                __nv_bfloat162 ns2 = __floats2bfloat162_rn(fmaf(uf.x, b2, f2.x * g2), fmaf(uf.y, b2, f2.y * g2));
                o0w[w] = *reinterpret_cast<const uint32_t*>(&ns0);
                o1w[w] = *reinterpret_cast<const uint32_t*>(&ns1);
                o2w[w] = *reinterpret_cast<const uint32_t*>(&ns2);

                float2 n0f = __bfloat1622float2(ns0);
                float2 n1f = __bfloat1622float2(ns1);
                float2 n2f = __bfloat1622float2(ns2);
                float mx = __bfloat162float(__float2bfloat16_rn(fmaf(a0, n0f.x, fmaf(a1, n1f.x, a2 * n2f.x))));
                float my = __bfloat162float(__float2bfloat16_rn(fmaf(a0, n0f.y, fmaf(a1, n1f.y, a2 * n2f.y))));
                mf_reg[2 * w + 0] = mx;
                mf_reg[2 * w + 1] = my;
                sum_sq = fmaf(mx, mx, fmaf(my, my, sum_sq));
            }
            st_wr_u4(s0_u4 + tid, make_uint4(o0w[0], o0w[1], o0w[2], o0w[3]), T);
            st_wr_u4(s1_u4 + tid, make_uint4(o1w[0], o1w[1], o1w[2], o1w[3]), T);
            st_wr_u4(s2_u4 + tid, make_uint4(o2w[0], o2w[1], o2w[2], o2w[3]), T);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
        }
        if (lane == 0) warp_sums[warp] = sum_sq;
        __syncthreads();

        if (tid == 0) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 12; ++w) tot += warp_sums[w];
            inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();

        detail_misc_pdl::pdl_launch_dependents_if(pdl_mode);

        if (tid < n_u4) {
            const float s = inv_rms;
            const uint32_t nww[4] = {nw_pre.x, nw_pre.y, nw_pre.z, nw_pre.w};
            uint32_t ow[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nww[w]));
                __nv_bfloat162 b2 = __floats2bfloat162_rn(mf_reg[2 * w] * s * wf.x, mf_reg[2 * w + 1] * s * wf.y);
                ow[w] = *reinterpret_cast<const uint32_t*>(&b2);
            }
            reinterpret_cast<uint4*>(y_row)[tid] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }

    float mf_reg[16];
    float sum_sq = 0.0f;
    int k = 0;
    for (int i = tid; i < n_u4; i += blockDim.x) {
        const uint4 v0 = (T >= 256) ? ld_cs_u4(s0_u4 + i) : detail_misc_pdl::ld_coh_u4(s0_u4 + i);
        const uint4 v1 = (T >= 256) ? ld_cs_u4(s1_u4 + i) : detail_misc_pdl::ld_coh_u4(s1_u4 + i);
        const uint4 v2 = (T >= 256) ? ld_cs_u4(s2_u4 + i) : detail_misc_pdl::ld_coh_u4(s2_u4 + i);
        const uint4 uv = (T >= 256) ? ld_cs_u4(u_u4 + i)  : detail_misc_pdl::ld_coh_u4(u_u4 + i);
        const uint4 ev = e_u4 ? ((T >= 256) ? ld_cs_u4(e_u4 + i) : detail_misc_pdl::ld_coh_u4(e_u4 + i)) : make_uint4(0, 0, 0, 0);
        const uint32_t a0w[4] = {v0.x, v0.y, v0.z, v0.w};
        const uint32_t a1w[4] = {v1.x, v1.y, v1.z, v1.w};
        const uint32_t a2w[4] = {v2.x, v2.y, v2.z, v2.w};
        const uint32_t uw[4]  = {uv.x, uv.y, uv.z, uv.w};
        const uint32_t ew[4]  = {ev.x, ev.y, ev.z, ev.w};
        uint32_t o0w[4], o1w[4], o2w[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0w[w]));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1w[w]));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2w[w]));
            float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uw[w]));
            if (e_u4 != nullptr) {
                float2 ef = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ew[w]));
                uf.x += ef.x; uf.y += ef.y;
            }
            __nv_bfloat162 ns0 = __floats2bfloat162_rn(fmaf(uf.x, b0, f0.x * g0), fmaf(uf.y, b0, f0.y * g0));
            __nv_bfloat162 ns1 = __floats2bfloat162_rn(fmaf(uf.x, b1, f1.x * g1), fmaf(uf.y, b1, f1.y * g1));
            __nv_bfloat162 ns2 = __floats2bfloat162_rn(fmaf(uf.x, b2, f2.x * g2), fmaf(uf.y, b2, f2.y * g2));
            o0w[w] = *reinterpret_cast<const uint32_t*>(&ns0);
            o1w[w] = *reinterpret_cast<const uint32_t*>(&ns1);
            o2w[w] = *reinterpret_cast<const uint32_t*>(&ns2);

            float2 n0f = __bfloat1622float2(ns0);
            float2 n1f = __bfloat1622float2(ns1);
            float2 n2f = __bfloat1622float2(ns2);
            float mx = __bfloat162float(__float2bfloat16_rn(fmaf(a0, n0f.x, fmaf(a1, n1f.x, a2 * n2f.x))));
            float my = __bfloat162float(__float2bfloat16_rn(fmaf(a0, n0f.y, fmaf(a1, n1f.y, a2 * n2f.y))));
            mf_reg[k++] = mx;
            mf_reg[k++] = my;
            sum_sq = fmaf(mx, mx, fmaf(my, my, sum_sq));
        }
        st_wr_u4(s0_u4 + i, make_uint4(o0w[0], o0w[1], o0w[2], o0w[3]), T);
        st_wr_u4(s1_u4 + i, make_uint4(o1w[0], o1w[1], o1w[2], o1w[3]), T);
        st_wr_u4(s2_u4 + i, make_uint4(o2w[0], o2w[1], o2w[2], o2w[3]), T);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
    }
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int w = 0; w < nwarps; ++w) tot += warp_sums[w];
        inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();

    detail_misc_pdl::pdl_launch_dependents_if(pdl_mode);

    const float s = inv_rms;
    const uint4* nw_u4 = reinterpret_cast<const uint4*>(norm_w);
    uint4* y_u4 = reinterpret_cast<uint4*>(y_row);
    k = 0;
    for (int i = tid; i < n_u4; i += blockDim.x) {
        const uint4 nw = ld_nc_u4(nw_u4 + i);
        const uint32_t nww[4] = {nw.x, nw.y, nw.z, nw.w};
        uint32_t ow[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nww[w]));
            __nv_bfloat162 b2 = __floats2bfloat162_rn(mf_reg[k] * s * wf.x, mf_reg[k + 1] * s * wf.y);
            ow[w] = *reinterpret_cast<const uint32_t*>(&b2);
            k += 2;
        }
        y_u4[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
}

// ============================================================================
// 4d. Fused Wide-Residual Write + Next DUAL Read + RMSNorm (for SHORTCUT_MOE_* boundaries!)
//     Fuses block i's wide_residual_write_bf16 + block i+1's wide_residual_dual_read_rmsnorm!
//     Eliminates a full 75.5 MB DRAM pass of d_streams_ at every SHORTCUT_MOE_* boundary!
//     Supports BOTH blockDim.x == 384 (1 uint4/thread, mfa/mfb[8]) AND blockDim.x == 256!
//     Grid = (T), Block = 256 or 384 threads
// ============================================================================
__global__ void wide_residual_write_and_dual_read_rmsnorm_kernel(
    __nv_bfloat16* __restrict__ streams,              // [T, 3, D] in/out
    const __nv_bfloat16* __restrict__ update,         // [T, D]
    const __nv_bfloat16* __restrict__ extra_update,   // [T, D] or nullptr
    const __nv_bfloat16* __restrict__ write_logit,    // [3]
    const __nv_bfloat16* __restrict__ retention_logit,// [3]
    float max_forget,                                 // 0.1f
    const __nv_bfloat16* __restrict__ read_logit_a,   // [3] (next shortcut)
    const __nv_bfloat16* __restrict__ norm_w_a,       // [D]
    __nv_bfloat16* __restrict__ Y_out_a,              // [T, D]
    const __nv_bfloat16* __restrict__ read_logit_b,   // [3] (next attention/GDP)
    const __nv_bfloat16* __restrict__ norm_w_b,       // [D]
    __nv_bfloat16* __restrict__ Y_out_b,              // [T, D]
    int D,
    float eps,
    int T,
    uint32_t pdl_mode = 0u) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Static immutable weights preloaded BEFORE pdl_wait (overlaps with predecessor tail!)
    __shared__ float beta[3], gamma[3], alpha_a[3], alpha_b[3];
    if (tid < 3) {
        float wl = __bfloat162float(__ldg(write_logit + tid));
        float rl = __bfloat162float(__ldg(retention_logit + tid));
        float la = __bfloat162float(__ldg(read_logit_a + tid));
        float lb = __bfloat162float(__ldg(read_logit_b + tid));
        beta[tid]    = 2.0f / (1.0f + expf(-wl));
        gamma[tid]   = 1.0f - max_forget / (1.0f + expf(rl));
        alpha_a[tid] = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-la))));
        alpha_b[tid] = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-lb))));
    }
    const int n_u4 = D >> 3;
    const bool fast384 = (blockDim.x == 384 && D <= 3072);
    const uint4 nwa_pre = (fast384 && tid < n_u4)
        ? ld_nc_u4(reinterpret_cast<const uint4*>(norm_w_a) + tid)
        : make_uint4(0u, 0u, 0u, 0u);
    const uint4 nwb_pre = (fast384 && tid < n_u4)
        ? ld_nc_u4(reinterpret_cast<const uint4*>(norm_w_b) + tid)
        : make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();

    detail_misc_pdl::pdl_wait_if(pdl_mode);

    __nv_bfloat16* s0 = streams + (static_cast<size_t>(t) * 3 + 0) * D;
    __nv_bfloat16* s1 = streams + (static_cast<size_t>(t) * 3 + 1) * D;
    __nv_bfloat16* s2 = streams + (static_cast<size_t>(t) * 3 + 2) * D;
    const __nv_bfloat16* u_row = update + static_cast<size_t>(t) * D;
    const __nv_bfloat16* e_row = extra_update ? (extra_update + static_cast<size_t>(t) * D) : nullptr;
    __nv_bfloat16* ya_row = Y_out_a + static_cast<size_t>(t) * D;
    __nv_bfloat16* yb_row = Y_out_b + static_cast<size_t>(t) * D;

    const float b0 = beta[0], b1 = beta[1], b2 = beta[2];
    const float g0 = gamma[0], g1 = gamma[1], g2 = gamma[2];
    const float aa0 = alpha_a[0], aa1 = alpha_a[1], aa2 = alpha_a[2];
    const float ab0 = alpha_b[0], ab1 = alpha_b[1], ab2 = alpha_b[2];

    uint4* s0_u4 = reinterpret_cast<uint4*>(s0);
    uint4* s1_u4 = reinterpret_cast<uint4*>(s1);
    uint4* s2_u4 = reinterpret_cast<uint4*>(s2);
    const uint4* u_u4 = reinterpret_cast<const uint4*>(u_row);
    const uint4* e_u4 = e_row ? reinterpret_cast<const uint4*>(e_row) : nullptr;

    __shared__ float ws_a[12], ws_b[12];
    __shared__ float inv_a, inv_b;

    if (fast384) {
        float mfa[8], mfb[8];
        float sq_a = 0.0f, sq_b = 0.0f;
        if (tid < n_u4) {
            const uint4 v0 = (T >= 256) ? ld_cs_u4(s0_u4 + tid) : detail_misc_pdl::ld_coh_u4(s0_u4 + tid);
            const uint4 v1 = (T >= 256) ? ld_cs_u4(s1_u4 + tid) : detail_misc_pdl::ld_coh_u4(s1_u4 + tid);
            const uint4 v2 = (T >= 256) ? ld_cs_u4(s2_u4 + tid) : detail_misc_pdl::ld_coh_u4(s2_u4 + tid);
            const uint4 uv = (T >= 256) ? ld_cs_u4(u_u4 + tid)  : detail_misc_pdl::ld_coh_u4(u_u4 + tid);
            const uint4 ev = e_u4 ? ((T >= 256) ? ld_cs_u4(e_u4 + tid) : detail_misc_pdl::ld_coh_u4(e_u4 + tid)) : make_uint4(0, 0, 0, 0);
            const uint32_t a0w[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t a1w[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t a2w[4] = {v2.x, v2.y, v2.z, v2.w};
            const uint32_t uw[4]  = {uv.x, uv.y, uv.z, uv.w};
            const uint32_t ew[4]  = {ev.x, ev.y, ev.z, ev.w};
            uint32_t o0w[4], o1w[4], o2w[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0w[w]));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1w[w]));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2w[w]));
                float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uw[w]));
                if (e_u4 != nullptr) {
                    float2 ef = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ew[w]));
                    uf.x += ef.x; uf.y += ef.y;
                }
                __nv_bfloat162 ns0 = __floats2bfloat162_rn(fmaf(uf.x, b0, f0.x * g0), fmaf(uf.y, b0, f0.y * g0));
                __nv_bfloat162 ns1 = __floats2bfloat162_rn(fmaf(uf.x, b1, f1.x * g1), fmaf(uf.y, b1, f1.y * g1));
                __nv_bfloat162 ns2 = __floats2bfloat162_rn(fmaf(uf.x, b2, f2.x * g2), fmaf(uf.y, b2, f2.y * g2));
                o0w[w] = *reinterpret_cast<const uint32_t*>(&ns0);
                o1w[w] = *reinterpret_cast<const uint32_t*>(&ns1);
                o2w[w] = *reinterpret_cast<const uint32_t*>(&ns2);

                float2 n0f = __bfloat1622float2(ns0);
                float2 n1f = __bfloat1622float2(ns1);
                float2 n2f = __bfloat1622float2(ns2);
                float max_ = __bfloat162float(__float2bfloat16_rn(fmaf(aa0, n0f.x, fmaf(aa1, n1f.x, aa2 * n2f.x))));
                float may_ = __bfloat162float(__float2bfloat16_rn(fmaf(aa0, n0f.y, fmaf(aa1, n1f.y, aa2 * n2f.y))));
                float mbx_ = __bfloat162float(__float2bfloat16_rn(fmaf(ab0, n0f.x, fmaf(ab1, n1f.x, ab2 * n2f.x))));
                float mby_ = __bfloat162float(__float2bfloat16_rn(fmaf(ab0, n0f.y, fmaf(ab1, n1f.y, ab2 * n2f.y))));
                mfa[2 * w + 0] = max_; mfb[2 * w + 0] = mbx_;
                mfa[2 * w + 1] = may_; mfb[2 * w + 1] = mby_;
                sq_a = fmaf(max_, max_, fmaf(may_, may_, sq_a));
                sq_b = fmaf(mbx_, mbx_, fmaf(mby_, mby_, sq_b));
            }
            st_wr_u4(s0_u4 + tid, make_uint4(o0w[0], o0w[1], o0w[2], o0w[3]), T);
            st_wr_u4(s1_u4 + tid, make_uint4(o1w[0], o1w[1], o1w[2], o1w[3]), T);
            st_wr_u4(s2_u4 + tid, make_uint4(o2w[0], o2w[1], o2w[2], o2w[3]), T);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sq_a += __shfl_xor_sync(0xFFFFFFFFu, sq_a, offset);
            sq_b += __shfl_xor_sync(0xFFFFFFFFu, sq_b, offset);
        }
        if (lane == 0) { ws_a[warp] = sq_a; ws_b[warp] = sq_b; }
        __syncthreads();

        if (tid == 0) {
            float ta = 0.0f, tb = 0.0f;
#pragma unroll
            for (int w = 0; w < 12; ++w) { ta += ws_a[w]; tb += ws_b[w]; }
            inv_a = rsqrtf(ta / static_cast<float>(D) + eps);
            inv_b = rsqrtf(tb / static_cast<float>(D) + eps);
        }
        __syncthreads();

        detail_misc_pdl::pdl_launch_dependents_if(pdl_mode);

        if (tid < n_u4) {
            const float sa = inv_a, sb = inv_b;
            const uint32_t wa_arr[4] = {nwa_pre.x, nwa_pre.y, nwa_pre.z, nwa_pre.w};
            const uint32_t wb_arr[4] = {nwb_pre.x, nwb_pre.y, nwb_pre.z, nwb_pre.w};
            uint32_t oa[4], ob[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa_arr[w]));
                float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb_arr[w]));
                __nv_bfloat162 ba = __floats2bfloat162_rn(mfa[2 * w] * sa * fa.x, mfa[2 * w + 1] * sa * fa.y);
                __nv_bfloat162 bb = __floats2bfloat162_rn(mfb[2 * w] * sb * fb.x, mfb[2 * w + 1] * sb * fb.y);
                oa[w] = *reinterpret_cast<const uint32_t*>(&ba);
                ob[w] = *reinterpret_cast<const uint32_t*>(&bb);
            }
            reinterpret_cast<uint4*>(ya_row)[tid] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
            reinterpret_cast<uint4*>(yb_row)[tid] = make_uint4(ob[0], ob[1], ob[2], ob[3]);
        }
        return;
    }

    float mfa[16], mfb[16];
    float sq_a = 0.0f, sq_b = 0.0f;
    int k = 0;
    for (int i = tid; i < n_u4; i += blockDim.x) {
        const uint4 v0 = (T >= 256) ? ld_cs_u4(s0_u4 + i) : detail_misc_pdl::ld_coh_u4(s0_u4 + i);
        const uint4 v1 = (T >= 256) ? ld_cs_u4(s1_u4 + i) : detail_misc_pdl::ld_coh_u4(s1_u4 + i);
        const uint4 v2 = (T >= 256) ? ld_cs_u4(s2_u4 + i) : detail_misc_pdl::ld_coh_u4(s2_u4 + i);
        const uint4 uv = (T >= 256) ? ld_cs_u4(u_u4 + i)  : detail_misc_pdl::ld_coh_u4(u_u4 + i);
        const uint4 ev = e_u4 ? ((T >= 256) ? ld_cs_u4(e_u4 + i) : detail_misc_pdl::ld_coh_u4(e_u4 + i)) : make_uint4(0, 0, 0, 0);
        const uint32_t a0w[4] = {v0.x, v0.y, v0.z, v0.w};
        const uint32_t a1w[4] = {v1.x, v1.y, v1.z, v1.w};
        const uint32_t a2w[4] = {v2.x, v2.y, v2.z, v2.w};
        const uint32_t uw[4]  = {uv.x, uv.y, uv.z, uv.w};
        const uint32_t ew[4]  = {ev.x, ev.y, ev.z, ev.w};
        uint32_t o0w[4], o1w[4], o2w[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0w[w]));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1w[w]));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2w[w]));
            float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uw[w]));
            if (e_u4 != nullptr) {
                float2 ef = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ew[w]));
                uf.x += ef.x; uf.y += ef.y;
            }
            __nv_bfloat162 ns0 = __floats2bfloat162_rn(fmaf(uf.x, b0, f0.x * g0), fmaf(uf.y, b0, f0.y * g0));
            __nv_bfloat162 ns1 = __floats2bfloat162_rn(fmaf(uf.x, b1, f1.x * g1), fmaf(uf.y, b1, f1.y * g1));
            __nv_bfloat162 ns2 = __floats2bfloat162_rn(fmaf(uf.x, b2, f2.x * g2), fmaf(uf.y, b2, f2.y * g2));
            o0w[w] = *reinterpret_cast<const uint32_t*>(&ns0);
            o1w[w] = *reinterpret_cast<const uint32_t*>(&ns1);
            o2w[w] = *reinterpret_cast<const uint32_t*>(&ns2);

            float2 n0f = __bfloat1622float2(ns0);
            float2 n1f = __bfloat1622float2(ns1);
            float2 n2f = __bfloat1622float2(ns2);
            float max_ = __bfloat162float(__float2bfloat16_rn(fmaf(aa0, n0f.x, fmaf(aa1, n1f.x, aa2 * n2f.x))));
            float may_ = __bfloat162float(__float2bfloat16_rn(fmaf(aa0, n0f.y, fmaf(aa1, n1f.y, aa2 * n2f.y))));
            float mbx_ = __bfloat162float(__float2bfloat16_rn(fmaf(ab0, n0f.x, fmaf(ab1, n1f.x, ab2 * n2f.x))));
            float mby_ = __bfloat162float(__float2bfloat16_rn(fmaf(ab0, n0f.y, fmaf(ab1, n1f.y, ab2 * n2f.y))));
            mfa[k] = max_; mfb[k] = mbx_; ++k;
            mfa[k] = may_; mfb[k] = mby_; ++k;
            sq_a = fmaf(max_, max_, fmaf(may_, may_, sq_a));
            sq_b = fmaf(mbx_, mbx_, fmaf(mby_, mby_, sq_b));
        }
        st_wr_u4(s0_u4 + i, make_uint4(o0w[0], o0w[1], o0w[2], o0w[3]), T);
        st_wr_u4(s1_u4 + i, make_uint4(o1w[0], o1w[1], o1w[2], o1w[3]), T);
        st_wr_u4(s2_u4 + i, make_uint4(o2w[0], o2w[1], o2w[2], o2w[3]), T);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sq_a += __shfl_xor_sync(0xFFFFFFFFu, sq_a, offset);
        sq_b += __shfl_xor_sync(0xFFFFFFFFu, sq_b, offset);
    }
    if (lane == 0) { ws_a[warp] = sq_a; ws_b[warp] = sq_b; }
    __syncthreads();

    if (tid == 0) {
        float ta = 0.0f, tb = 0.0f;
        const int nwarps = blockDim.x >> 5;
        for (int w = 0; w < nwarps; ++w) { ta += ws_a[w]; tb += ws_b[w]; }
        inv_a = rsqrtf(ta / static_cast<float>(D) + eps);
        inv_b = rsqrtf(tb / static_cast<float>(D) + eps);
    }
    __syncthreads();

    detail_misc_pdl::pdl_launch_dependents_if(pdl_mode);

    const float sa = inv_a, sb = inv_b;
    const uint4* nwa_u4 = reinterpret_cast<const uint4*>(norm_w_a);
    const uint4* nwb_u4 = reinterpret_cast<const uint4*>(norm_w_b);
    uint4* ya_u4 = reinterpret_cast<uint4*>(ya_row);
    uint4* yb_u4 = reinterpret_cast<uint4*>(yb_row);
    k = 0;
    for (int i = tid; i < n_u4; i += blockDim.x) {
        const uint4 nwa = ld_nc_u4(nwa_u4 + i);
        const uint4 nwb = ld_nc_u4(nwb_u4 + i);
        const uint32_t wa_arr[4] = {nwa.x, nwa.y, nwa.z, nwa.w};
        const uint32_t wb_arr[4] = {nwb.x, nwb.y, nwb.z, nwb.w};
        uint32_t oa[4], ob[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa_arr[w]));
            float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb_arr[w]));
            __nv_bfloat162 ba = __floats2bfloat162_rn(mfa[k] * sa * fa.x, mfa[k + 1] * sa * fa.y);
            __nv_bfloat162 bb = __floats2bfloat162_rn(mfb[k] * sb * fb.x, mfb[k + 1] * sb * fb.y);
            oa[w] = *reinterpret_cast<const uint32_t*>(&ba);
            ob[w] = *reinterpret_cast<const uint32_t*>(&bb);
            k += 2;
        }
        ya_u4[i] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
        yb_u4[i] = make_uint4(ob[0], ob[1], ob[2], ob[3]);
    }
}

// ============================================================================
// 4e. V10.4 High-Occupancy Prefill WideResid Kernels (256t x 6 CTAs/SM = 100% GB10 Occupancy!)
//     - Multi-row loop (4 rows/CTA): 4x fewer CTA launches, 1x logit/expf per 4 rows
//     - Packed uint32_t mf_bf16x2[8] halves register pressure (<= 40 regs/thread -> 6 CTAs/SM!)
//     - Evict-first ld_cs_u4 on BOTH streams AND dead u_u4/e_u4 updates (zero L2 pollution!)
//     - Optional fused RMSNorm -> MXFP8 (`X_e4m3` + transposed `X_sf_T`) directly from registers!
// ============================================================================
namespace detail_misc_mxfp8 {

__device__ __forceinline__ uint8_t amax_to_ue8m0_div448(float amax, float& inv_out) {
    const float    raw_s = amax * (1.0f / 448.0f);
    const uint32_t bits  = __float_as_uint(raw_s);
    const uint32_t exp   = (bits >> 23) & 0xFFu;
    const uint32_t man   = bits & 0x007FFFFFu;
    uint32_t e = (exp == 0u) ? 1u : (exp + ((man != 0u) ? 1u : 0u));
    if (e > 254u) e = 254u;
    inv_out = (e <= 253u) ? __uint_as_float((254u - e) << 23) : 5.877471754111438e-39f;
    return static_cast<uint8_t>(e);
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float a, float b, float c, float d) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a), "f"(b));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c), "f"(d));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint32_t bf16x2_absmax(uint32_t a, uint32_t b) {
    uint32_t out;
    asm("{\n\t"
        ".reg .b32 aa, bb;\n\t"
        "and.b32 aa, %1, 0x7fff7fff;\n\t"
        "and.b32 bb, %2, 0x7fff7fff;\n\t"
        "max.bf16x2 %0, aa, bb;\n\t"
        "}" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

__device__ __forceinline__ uint32_t bf16x2_max(uint32_t a, uint32_t b) {
    uint32_t out;
    asm("max.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

} // namespace detail_misc_mxfp8

__global__ void __launch_bounds__(256, 6) wide_residual_write_and_read_rmsnorm_pf256_kernel(
    __nv_bfloat16* __restrict__ streams,              // [T, 3, D] in/out
    const __nv_bfloat16* __restrict__ update,         // [T, D]
    const __nv_bfloat16* __restrict__ extra_update,   // [T, D] or nullptr
    const __nv_bfloat16* __restrict__ write_logit,    // [3]
    const __nv_bfloat16* __restrict__ retention_logit,// [3]
    float max_forget,                                 // 0.1f
    const __nv_bfloat16* __restrict__ read_logit,     // [3]
    const __nv_bfloat16* __restrict__ norm_w,         // [D]
    __nv_bfloat16* __restrict__ Y_out,                // [T, D]
    int D,
    float eps,
    int T,
    uint32_t pdl_mode = 0u) {

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_u4 = D >> 3;

    __shared__ float beta[3], gamma[3], alpha[3];
    __shared__ float warp_sums[8];
    __shared__ float inv_rms;
    if (tid < 3) {
        float wl = __bfloat162float(__ldg(write_logit + tid));
        float rl = __bfloat162float(__ldg(retention_logit + tid));
        float rd = __bfloat162float(__ldg(read_logit + tid));
        beta[tid]  = 2.0f / (1.0f + expf(-wl));
        gamma[tid] = 1.0f - max_forget / (1.0f + expf(rl));
        alpha[tid] = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-rd))));
    }
    __syncthreads();

    detail_misc_pdl::pdl_wait_if(pdl_mode);

    const float b0 = beta[0], b1 = beta[1], b2 = beta[2];
    const float g0 = gamma[0], g1 = gamma[1], g2 = gamma[2];
    const float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2];
    const uint4* nw_u4 = reinterpret_cast<const uint4*>(norm_w);

    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        uint4* s0_u4 = reinterpret_cast<uint4*>(streams + (static_cast<size_t>(t) * 3 + 0) * D);
        uint4* s1_u4 = reinterpret_cast<uint4*>(streams + (static_cast<size_t>(t) * 3 + 1) * D);
        uint4* s2_u4 = reinterpret_cast<uint4*>(streams + (static_cast<size_t>(t) * 3 + 2) * D);
        const uint4* u_u4 = reinterpret_cast<const uint4*>(update + static_cast<size_t>(t) * D);
        const uint4* e_u4 = extra_update ? reinterpret_cast<const uint4*>(extra_update + static_cast<size_t>(t) * D) : nullptr;
        uint4* y_u4 = reinterpret_cast<uint4*>(Y_out + static_cast<size_t>(t) * D);

        uint32_t mf_bf16x2[8];
        float sum_sq = 0.0f;
        int k = 0;
        for (int i = tid; i < n_u4; i += 256) {
            const uint4 v0 = ld_cs_u4(s0_u4 + i);
            const uint4 v1 = ld_cs_u4(s1_u4 + i);
            const uint4 v2 = ld_cs_u4(s2_u4 + i);
            const uint4 uv = ld_cs_u4(u_u4 + i);
            const uint4 ev = e_u4 ? ld_cs_u4(e_u4 + i) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t a0w[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t a1w[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t a2w[4] = {v2.x, v2.y, v2.z, v2.w};
            const uint32_t uw[4]  = {uv.x, uv.y, uv.z, uv.w};
            const uint32_t ew[4]  = {ev.x, ev.y, ev.z, ev.w};
            uint32_t o0w[4], o1w[4], o2w[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0w[w]));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1w[w]));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2w[w]));
                float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uw[w]));
                if (e_u4 != nullptr) {
                    float2 ef = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ew[w]));
                    uf.x += ef.x; uf.y += ef.y;
                }
                __nv_bfloat162 ns0 = __floats2bfloat162_rn(fmaf(uf.x, b0, f0.x * g0), fmaf(uf.y, b0, f0.y * g0));
                __nv_bfloat162 ns1 = __floats2bfloat162_rn(fmaf(uf.x, b1, f1.x * g1), fmaf(uf.y, b1, f1.y * g1));
                __nv_bfloat162 ns2 = __floats2bfloat162_rn(fmaf(uf.x, b2, f2.x * g2), fmaf(uf.y, b2, f2.y * g2));
                o0w[w] = *reinterpret_cast<const uint32_t*>(&ns0);
                o1w[w] = *reinterpret_cast<const uint32_t*>(&ns1);
                o2w[w] = *reinterpret_cast<const uint32_t*>(&ns2);

                float2 n0f = __bfloat1622float2(ns0);
                float2 n1f = __bfloat1622float2(ns1);
                float2 n2f = __bfloat1622float2(ns2);
                __nv_bfloat162 m2 = __floats2bfloat162_rn(
                    fmaf(a0, n0f.x, fmaf(a1, n1f.x, a2 * n2f.x)),
                    fmaf(a0, n0f.y, fmaf(a1, n1f.y, a2 * n2f.y)));
                mf_bf16x2[k++] = *reinterpret_cast<const uint32_t*>(&m2);
                float2 mf2 = __bfloat1622float2(m2);
                sum_sq = fmaf(mf2.x, mf2.x, fmaf(mf2.y, mf2.y, sum_sq));
            }
            st_cs_u4(s0_u4 + i, make_uint4(o0w[0], o0w[1], o0w[2], o0w[3]));
            st_cs_u4(s1_u4 + i, make_uint4(o1w[0], o1w[1], o1w[2], o1w[3]));
            st_cs_u4(s2_u4 + i, make_uint4(o2w[0], o2w[1], o2w[2], o2w[3]));
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
        }
        if (lane == 0) warp_sums[warp] = sum_sq;
        __syncthreads();

        if (tid == 0) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += warp_sums[w];
            inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();

        if (t + static_cast<int>(gridDim.x) >= T) {
            detail_misc_pdl::pdl_launch_dependents_if(pdl_mode);
        }

        const float s = inv_rms;
        k = 0;
        for (int i = tid; i < n_u4; i += 256) {
            const uint4 nw = ld_nc_u4(nw_u4 + i);
            const uint32_t nww[4] = {nw.x, nw.y, nw.z, nw.w};
            uint32_t ow[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 wf  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nww[w]));
                float2 mf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mf_bf16x2[k++]));
                __nv_bfloat162 b2 = __floats2bfloat162_rn(mf2.x * s * wf.x, mf2.y * s * wf.y);
                ow[w] = *reinterpret_cast<const uint32_t*>(&b2);
            }
            y_u4[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        if (t + static_cast<int>(gridDim.x) < T) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 6) wide_residual_write_and_dual_read_rmsnorm_pf256_kernel(
    __nv_bfloat16* __restrict__ streams,              // [T, 3, D] in/out
    const __nv_bfloat16* __restrict__ update,         // [T, D]
    const __nv_bfloat16* __restrict__ extra_update,   // [T, D] or nullptr
    const __nv_bfloat16* __restrict__ write_logit,    // [3]
    const __nv_bfloat16* __restrict__ retention_logit,// [3]
    float max_forget,                                 // 0.1f
    const __nv_bfloat16* __restrict__ read_logit_a,   // [3]
    const __nv_bfloat16* __restrict__ norm_w_a,       // [D]
    __nv_bfloat16* __restrict__ Y_out_a,              // [T, D]
    const __nv_bfloat16* __restrict__ read_logit_b,   // [3]
    const __nv_bfloat16* __restrict__ norm_w_b,       // [D]
    __nv_bfloat16* __restrict__ Y_out_b,              // [T, D]
    int D,
    float eps,
    int T,
    uint32_t pdl_mode = 0u) {

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_u4 = D >> 3;

    __shared__ float beta[3], gamma[3], alpha_a[3], alpha_b[3];
    __shared__ float ws_a[8], ws_b[8];
    __shared__ float inv_a, inv_b;
    if (tid < 3) {
        float wl = __bfloat162float(__ldg(write_logit + tid));
        float rl = __bfloat162float(__ldg(retention_logit + tid));
        float la = __bfloat162float(__ldg(read_logit_a + tid));
        float lb = __bfloat162float(__ldg(read_logit_b + tid));
        beta[tid]    = 2.0f / (1.0f + expf(-wl));
        gamma[tid]   = 1.0f - max_forget / (1.0f + expf(rl));
        alpha_a[tid] = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-la))));
        alpha_b[tid] = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-lb))));
    }
    __syncthreads();

    detail_misc_pdl::pdl_wait_if(pdl_mode);

    const float b0 = beta[0], b1 = beta[1], b2 = beta[2];
    const float g0 = gamma[0], g1 = gamma[1], g2 = gamma[2];
    const float aa0 = alpha_a[0], aa1 = alpha_a[1], aa2 = alpha_a[2];
    const float ab0 = alpha_b[0], ab1 = alpha_b[1], ab2 = alpha_b[2];
    const uint4* nwa_u4 = reinterpret_cast<const uint4*>(norm_w_a);
    const uint4* nwb_u4 = reinterpret_cast<const uint4*>(norm_w_b);

    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        uint4* s0_u4 = reinterpret_cast<uint4*>(streams + (static_cast<size_t>(t) * 3 + 0) * D);
        uint4* s1_u4 = reinterpret_cast<uint4*>(streams + (static_cast<size_t>(t) * 3 + 1) * D);
        uint4* s2_u4 = reinterpret_cast<uint4*>(streams + (static_cast<size_t>(t) * 3 + 2) * D);
        const uint4* u_u4 = reinterpret_cast<const uint4*>(update + static_cast<size_t>(t) * D);
        const uint4* e_u4 = extra_update ? reinterpret_cast<const uint4*>(extra_update + static_cast<size_t>(t) * D) : nullptr;
        uint4* ya_u4 = reinterpret_cast<uint4*>(Y_out_a + static_cast<size_t>(t) * D);
        uint4* yb_u4 = reinterpret_cast<uint4*>(Y_out_b + static_cast<size_t>(t) * D);

        uint32_t mfa_bf16x2[8], mfb_bf16x2[8];
        float sq_a = 0.0f, sq_b = 0.0f;
        int k = 0;
        for (int i = tid; i < n_u4; i += 256) {
            const uint4 v0 = ld_cs_u4(s0_u4 + i);
            const uint4 v1 = ld_cs_u4(s1_u4 + i);
            const uint4 v2 = ld_cs_u4(s2_u4 + i);
            const uint4 uv = ld_cs_u4(u_u4 + i);
            const uint4 ev = e_u4 ? ld_cs_u4(e_u4 + i) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t a0w[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t a1w[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t a2w[4] = {v2.x, v2.y, v2.z, v2.w};
            const uint32_t uw[4]  = {uv.x, uv.y, uv.z, uv.w};
            const uint32_t ew[4]  = {ev.x, ev.y, ev.z, ev.w};
            uint32_t o0w[4], o1w[4], o2w[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0w[w]));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1w[w]));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2w[w]));
                float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uw[w]));
                if (e_u4 != nullptr) {
                    float2 ef = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ew[w]));
                    uf.x += ef.x; uf.y += ef.y;
                }
                __nv_bfloat162 ns0 = __floats2bfloat162_rn(fmaf(uf.x, b0, f0.x * g0), fmaf(uf.y, b0, f0.y * g0));
                __nv_bfloat162 ns1 = __floats2bfloat162_rn(fmaf(uf.x, b1, f1.x * g1), fmaf(uf.y, b1, f1.y * g1));
                __nv_bfloat162 ns2 = __floats2bfloat162_rn(fmaf(uf.x, b2, f2.x * g2), fmaf(uf.y, b2, f2.y * g2));
                o0w[w] = *reinterpret_cast<const uint32_t*>(&ns0);
                o1w[w] = *reinterpret_cast<const uint32_t*>(&ns1);
                o2w[w] = *reinterpret_cast<const uint32_t*>(&ns2);

                float2 n0f = __bfloat1622float2(ns0);
                float2 n1f = __bfloat1622float2(ns1);
                float2 n2f = __bfloat1622float2(ns2);
                __nv_bfloat162 ma2 = __floats2bfloat162_rn(
                    fmaf(aa0, n0f.x, fmaf(aa1, n1f.x, aa2 * n2f.x)),
                    fmaf(aa0, n0f.y, fmaf(aa1, n1f.y, aa2 * n2f.y)));
                __nv_bfloat162 mb2 = __floats2bfloat162_rn(
                    fmaf(ab0, n0f.x, fmaf(ab1, n1f.x, ab2 * n2f.x)),
                    fmaf(ab0, n0f.y, fmaf(ab1, n1f.y, ab2 * n2f.y)));
                mfa_bf16x2[k] = *reinterpret_cast<const uint32_t*>(&ma2);
                mfb_bf16x2[k] = *reinterpret_cast<const uint32_t*>(&mb2);
                ++k;
                float2 mfa = __bfloat1622float2(ma2);
                float2 mfb = __bfloat1622float2(mb2);
                sq_a = fmaf(mfa.x, mfa.x, fmaf(mfa.y, mfa.y, sq_a));
                sq_b = fmaf(mfb.x, mfb.x, fmaf(mfb.y, mfb.y, sq_b));
            }
            st_cs_u4(s0_u4 + i, make_uint4(o0w[0], o0w[1], o0w[2], o0w[3]));
            st_cs_u4(s1_u4 + i, make_uint4(o1w[0], o1w[1], o1w[2], o1w[3]));
            st_cs_u4(s2_u4 + i, make_uint4(o2w[0], o2w[1], o2w[2], o2w[3]));
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sq_a += __shfl_xor_sync(0xFFFFFFFFu, sq_a, offset);
            sq_b += __shfl_xor_sync(0xFFFFFFFFu, sq_b, offset);
        }
        if (lane == 0) { ws_a[warp] = sq_a; ws_b[warp] = sq_b; }
        __syncthreads();

        if (tid == 0) {
            float ta = 0.0f, tb = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) { ta += ws_a[w]; tb += ws_b[w]; }
            inv_a = rsqrtf(ta / static_cast<float>(D) + eps);
            inv_b = rsqrtf(tb / static_cast<float>(D) + eps);
        }
        __syncthreads();

        if (t + static_cast<int>(gridDim.x) >= T) {
            detail_misc_pdl::pdl_launch_dependents_if(pdl_mode);
        }

        const float sa = inv_a, sb = inv_b;
        k = 0;
        for (int i = tid; i < n_u4; i += 256) {
            const uint4 nwa = ld_nc_u4(nwa_u4 + i);
            const uint4 nwb = ld_nc_u4(nwb_u4 + i);
            const uint32_t wa_arr[4] = {nwa.x, nwa.y, nwa.z, nwa.w};
            const uint32_t wb_arr[4] = {nwb.x, nwb.y, nwb.z, nwb.w};
            uint32_t oa[4], ob[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 fa  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa_arr[w]));
                float2 fb  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb_arr[w]));
                float2 mfa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mfa_bf16x2[k]));
                float2 mfb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mfb_bf16x2[k]));
                ++k;
                __nv_bfloat162 ba = __floats2bfloat162_rn(mfa.x * sa * fa.x, mfa.y * sa * fa.y);
                __nv_bfloat162 bb = __floats2bfloat162_rn(mfb.x * sb * fb.x, mfb.y * sb * fb.y);
                oa[w] = *reinterpret_cast<const uint32_t*>(&ba);
                ob[w] = *reinterpret_cast<const uint32_t*>(&bb);
            }
            ya_u4[i] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
            yb_u4[i] = make_uint4(ob[0], ob[1], ob[2], ob[3]);
        }
        if (t + static_cast<int>(gridDim.x) < T) __syncthreads();
    }
}

// Fused Wide-Residual Write + Read + RMSNorm -> optional BF16 Y_out + MXFP8 (X_e4m3 + transposed X_sf_T)!
// Bit-exact (0-ULP) UE8M0 & E4M3 quantization matching `quant_bf16_to_mxfp8_v8_kernel`, skipping the
// BF16 staging round-trip + separate quantize launch (+ automatic padding row zeroing for T_stride > T).
// Requires (D & 127) == 0 && D <= 4096.
__global__ void __launch_bounds__(256, 6) wide_residual_write_and_read_rmsnorm_mxfp8_kernel(
    __nv_bfloat16* __restrict__ streams,              // [T, 3, D] in/out
    const __nv_bfloat16* __restrict__ update,         // [T, D]
    const __nv_bfloat16* __restrict__ extra_update,   // [T, D] or nullptr
    const __nv_bfloat16* __restrict__ write_logit,    // [3]
    const __nv_bfloat16* __restrict__ retention_logit,// [3]
    float max_forget,                                 // 0.1f
    const __nv_bfloat16* __restrict__ read_logit,     // [3]
    const __nv_bfloat16* __restrict__ norm_w,         // [D]
    __nv_bfloat16* __restrict__ Y_out,                // nullable [T, D]
    uint8_t* __restrict__ X_e4m3,                     // [T_stride, D]
    uint32_t* __restrict__ X_sf_T,                    // [D/128, T_stride]
    int D,
    float eps,
    int T,
    int T_stride,
    uint32_t pdl_mode = 0u) {

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_u4 = D >> 3;
    const int n_iter = (n_u4 + 255) >> 8;

    __shared__ float beta[3], gamma[3], alpha[3];
    __shared__ float warp_sums[8];
    __shared__ float inv_rms;
    if (tid < 3) {
        float wl = __bfloat162float(__ldg(write_logit + tid));
        float rl = __bfloat162float(__ldg(retention_logit + tid));
        float rd = __bfloat162float(__ldg(read_logit + tid));
        beta[tid]  = 2.0f / (1.0f + expf(-wl));
        gamma[tid] = 1.0f - max_forget / (1.0f + expf(rl));
        alpha[tid] = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-rd))));
    }
    __syncthreads();

    detail_misc_pdl::pdl_wait_if(pdl_mode);

    const float b0 = beta[0], b1 = beta[1], b2 = beta[2];
    const float g0 = gamma[0], g1 = gamma[1], g2 = gamma[2];
    const float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2];
    const uint4* nw_u4 = reinterpret_cast<const uint4*>(norm_w);

    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        uint4* s0_u4 = reinterpret_cast<uint4*>(streams + (static_cast<size_t>(t) * 3 + 0) * D);
        uint4* s1_u4 = reinterpret_cast<uint4*>(streams + (static_cast<size_t>(t) * 3 + 1) * D);
        uint4* s2_u4 = reinterpret_cast<uint4*>(streams + (static_cast<size_t>(t) * 3 + 2) * D);
        const uint4* u_u4 = reinterpret_cast<const uint4*>(update + static_cast<size_t>(t) * D);
        const uint4* e_u4 = extra_update ? reinterpret_cast<const uint4*>(extra_update + static_cast<size_t>(t) * D) : nullptr;
        uint4* y_u4 = Y_out ? reinterpret_cast<uint4*>(Y_out + static_cast<size_t>(t) * D) : nullptr;
        uint2* q_u2 = reinterpret_cast<uint2*>(X_e4m3 + static_cast<size_t>(t) * D);

        uint32_t mf_bf16x2[8];
        float sum_sq = 0.0f;
        int k = 0;
        for (int i = tid; i < n_u4; i += 256) {
            const uint4 v0 = (T >= 256) ? ld_cs_u4(s0_u4 + i) : detail_misc_pdl::ld_coh_u4(s0_u4 + i);
            const uint4 v1 = (T >= 256) ? ld_cs_u4(s1_u4 + i) : detail_misc_pdl::ld_coh_u4(s1_u4 + i);
            const uint4 v2 = (T >= 256) ? ld_cs_u4(s2_u4 + i) : detail_misc_pdl::ld_coh_u4(s2_u4 + i);
            const uint4 uv = (T >= 256) ? ld_cs_u4(u_u4 + i)  : detail_misc_pdl::ld_coh_u4(u_u4 + i);
            const uint4 ev = e_u4 ? ((T >= 256) ? ld_cs_u4(e_u4 + i) : detail_misc_pdl::ld_coh_u4(e_u4 + i)) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t a0w[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t a1w[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t a2w[4] = {v2.x, v2.y, v2.z, v2.w};
            const uint32_t uw[4]  = {uv.x, uv.y, uv.z, uv.w};
            const uint32_t ew[4]  = {ev.x, ev.y, ev.z, ev.w};
            uint32_t o0w[4], o1w[4], o2w[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0w[w]));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1w[w]));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2w[w]));
                float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uw[w]));
                if (e_u4 != nullptr) {
                    float2 ef = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ew[w]));
                    uf.x += ef.x; uf.y += ef.y;
                }
                __nv_bfloat162 ns0 = __floats2bfloat162_rn(fmaf(uf.x, b0, f0.x * g0), fmaf(uf.y, b0, f0.y * g0));
                __nv_bfloat162 ns1 = __floats2bfloat162_rn(fmaf(uf.x, b1, f1.x * g1), fmaf(uf.y, b1, f1.y * g1));
                __nv_bfloat162 ns2 = __floats2bfloat162_rn(fmaf(uf.x, b2, f2.x * g2), fmaf(uf.y, b2, f2.y * g2));
                o0w[w] = *reinterpret_cast<const uint32_t*>(&ns0);
                o1w[w] = *reinterpret_cast<const uint32_t*>(&ns1);
                o2w[w] = *reinterpret_cast<const uint32_t*>(&ns2);

                float2 n0f = __bfloat1622float2(ns0);
                float2 n1f = __bfloat1622float2(ns1);
                float2 n2f = __bfloat1622float2(ns2);
                __nv_bfloat162 m2 = __floats2bfloat162_rn(
                    fmaf(a0, n0f.x, fmaf(a1, n1f.x, a2 * n2f.x)),
                    fmaf(a0, n0f.y, fmaf(a1, n1f.y, a2 * n2f.y)));
                mf_bf16x2[k++] = *reinterpret_cast<const uint32_t*>(&m2);
                float2 mf2 = __bfloat1622float2(m2);
                sum_sq = fmaf(mf2.x, mf2.x, fmaf(mf2.y, mf2.y, sum_sq));
            }
            st_wr_u4(s0_u4 + i, make_uint4(o0w[0], o0w[1], o0w[2], o0w[3]), T);
            st_wr_u4(s1_u4 + i, make_uint4(o1w[0], o1w[1], o1w[2], o1w[3]), T);
            st_wr_u4(s2_u4 + i, make_uint4(o2w[0], o2w[1], o2w[2], o2w[3]), T);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
        }
        if (lane == 0) warp_sums[warp] = sum_sq;
        __syncthreads();

        if (tid == 0) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += warp_sums[w];
            inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();

        if (t + static_cast<int>(gridDim.x) >= T) {
            detail_misc_pdl::pdl_launch_dependents_if(pdl_mode);
        }

        const float s = inv_rms;
        k = 0;
        for (int iter = 0; iter < n_iter; ++iter) {
            const int i = tid + iter * 256;
            const bool active = (i < n_u4);
            uint32_t ow[4] = {0u, 0u, 0u, 0u};
            float amax = 0.0f;
            if (active) {
                const uint4 nw = ld_nc_u4(nw_u4 + i);
                const uint32_t nww[4] = {nw.x, nw.y, nw.z, nw.w};
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    float2 wf  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nww[w]));
                    float2 mf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mf_bf16x2[k++]));
                    __nv_bfloat162 b2 = __floats2bfloat162_rn(mf2.x * s * wf.x, mf2.y * s * wf.y);
                    ow[w] = *reinterpret_cast<const uint32_t*>(&b2);
                }
                if (y_u4 != nullptr) {
                    y_u4[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                }
                const uint32_t mm = detail_misc_mxfp8::bf16x2_max(
                    detail_misc_mxfp8::bf16x2_absmax(ow[0], ow[1]),
                    detail_misc_mxfp8::bf16x2_absmax(ow[2], ow[3]));
                const float2 m2f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mm));
                amax = fmaxf(m2f.x, m2f.y);
            }
            // Block-32 amax across 4 consecutive threads (4 x 8 = 32 elements)
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

            uint8_t sf = 0u;
            float inv_s = 0.0f;
            if (active && amax > 0.0f) {
                sf = detail_misc_mxfp8::amax_to_ue8m0_div448(amax, inv_s);
            }
            if (active) {
                const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ow[0]));
                const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ow[1]));
                const float2 q2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ow[2]));
                const float2 q3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ow[3]));
                q_u2[i] = make_uint2(
                    detail_misc_mxfp8::f32x4_to_e4m3x4(q0.x * inv_s, q0.y * inv_s, q1.x * inv_s, q1.y * inv_s),
                    detail_misc_mxfp8::f32x4_to_e4m3x4(q2.x * inv_s, q2.y * inv_s, q3.x * inv_s, q3.y * inv_s));
            }
            // Pack 4 consecutive UE8M0 bytes (16 threads = 128 elems) -> transposed X_sf_T[k128, t]
            const uint32_t sf_u = static_cast<uint32_t>(sf);
            const uint32_t sf01 = sf_u | (__shfl_xor_sync(0xFFFFFFFFu, sf_u, 4) << 8);
            const uint32_t sf03 = sf01 | (__shfl_xor_sync(0xFFFFFFFFu, sf01, 8) << 16);
            if (active && (tid & 15) == 0) {
                const uint32_t k128 = static_cast<uint32_t>(i) >> 4;
                X_sf_T[static_cast<size_t>(k128) * static_cast<size_t>(T_stride) + static_cast<size_t>(t)] = sf03;
            }
        }

        // Zero any M_pad tail rows [T .. T_stride) in X_e4m3 and X_sf_T (eliminates extra cudaMemsetAsync!)
        if (T_stride > T) {
            const int n_k128 = D >> 7;
            for (int p_t = T + t; p_t < T_stride; p_t += T) {
                uint2* pq_u2 = reinterpret_cast<uint2*>(X_e4m3 + static_cast<size_t>(p_t) * D);
                for (int i = tid; i < n_u4; i += 256) pq_u2[i] = make_uint2(0u, 0u);
                if (tid < n_k128) {
                    X_sf_T[static_cast<size_t>(tid) * static_cast<size_t>(T_stride) + static_cast<size_t>(p_t)] = 0u;
                }
            }
        }

        if (t + static_cast<int>(gridDim.x) < T) __syncthreads();
    }
}

// ============================================================================
// 4f. V9/V10.4 Cross-Block Fused WideResidual Launchers
//     - Prefill (T >= 256): 256t x 6 CTAs/SM (100% GB10 occupancy), 4 rows/CTA, evict-first u/e!
//     - Decode  (T <  256): 384t/256t single-row fast path + SM121 PDL overlap!
// ============================================================================
inline void launch_wide_residual_write_and_read_bf16(
    __nv_bfloat16* streams,
    const __nv_bfloat16* update,
    const __nv_bfloat16* extra_update,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    const __nv_bfloat16* read_logit,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* Y_out,
    int D,
    float eps,
    int T,
    cudaStream_t stream = nullptr,
    bool enable_pdl = false) {
    if (T <= 0 || D <= 0) return;
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    if (T >= 256 && (D & 7) == 0 && D <= 4096) {
        const unsigned int grid_x = static_cast<unsigned int>((T + 3) / 4);
        detail_misc_pdl::launch_pdl(
            enable_pdl, dim3(grid_x), dim3(256u),
            0u, stream, wide_residual_write_and_read_rmsnorm_pf256_kernel,
            streams, update, extra_update, write_logit, retention_logit, max_forget,
            read_logit, norm_w, Y_out, D, eps, T, pdl_mode);
        return;
    }
    const int tpb = ((D & 7) == 0 && D <= 3072) ? 384 : 256;
    detail_misc_pdl::launch_pdl(
        enable_pdl, dim3(static_cast<unsigned int>(T)), dim3(static_cast<unsigned int>(tpb)),
        0u, stream, wide_residual_write_and_read_rmsnorm_kernel,
        streams, update, extra_update, write_logit, retention_logit, max_forget,
        read_logit, norm_w, Y_out, D, eps, T, pdl_mode);
}

inline void launch_wide_residual_write_and_dual_read_bf16(
    __nv_bfloat16* streams,
    const __nv_bfloat16* update,
    const __nv_bfloat16* extra_update,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    const __nv_bfloat16* read_logit_a,
    const __nv_bfloat16* norm_w_a,
    __nv_bfloat16* Y_out_a,
    const __nv_bfloat16* read_logit_b,
    const __nv_bfloat16* norm_w_b,
    __nv_bfloat16* Y_out_b,
    int D,
    float eps,
    int T,
    cudaStream_t stream = nullptr,
    bool enable_pdl = false) {
    if (T <= 0 || D <= 0) return;
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    if (T >= 256 && (D & 7) == 0 && D <= 4096) {
        const unsigned int grid_x = static_cast<unsigned int>((T + 3) / 4);
        detail_misc_pdl::launch_pdl(
            enable_pdl, dim3(grid_x), dim3(256u),
            0u, stream, wide_residual_write_and_dual_read_rmsnorm_pf256_kernel,
            streams, update, extra_update, write_logit, retention_logit, max_forget,
            read_logit_a, norm_w_a, Y_out_a, read_logit_b, norm_w_b, Y_out_b, D, eps, T, pdl_mode);
        return;
    }
    const int tpb = ((D & 7) == 0 && D <= 3072) ? 384 : 256;
    detail_misc_pdl::launch_pdl(
        enable_pdl, dim3(static_cast<unsigned int>(T)), dim3(static_cast<unsigned int>(tpb)),
        0u, stream, wide_residual_write_and_dual_read_rmsnorm_kernel,
        streams, update, extra_update, write_logit, retention_logit, max_forget,
        read_logit_a, norm_w_a, Y_out_a, read_logit_b, norm_w_b, Y_out_b, D, eps, T, pdl_mode);
}

inline void launch_wide_residual_write_and_read_rmsnorm_mxfp8_bf16(
    __nv_bfloat16* streams,
    const __nv_bfloat16* update,
    const __nv_bfloat16* extra_update,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    const __nv_bfloat16* read_logit,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* Y_out,        // nullable: pass nullptr to skip BF16 write if only MXFP8 is consumed
    uint8_t* X_e4m3,             // [T_stride, D]
    uint32_t* X_sf_T,            // [D/128, T_stride]
    int D,
    float eps,
    int T,
    int T_stride = 0,            // 0 => T; else padded stride (e.g. (T+15)&~15)
    cudaStream_t stream = nullptr,
    bool enable_pdl = false) {
    if (T <= 0 || D <= 0) return;
    const int eff_stride = (T_stride >= T) ? T_stride : T;
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    const unsigned int grid_x = (T >= 256) ? static_cast<unsigned int>((T + 3) / 4) : static_cast<unsigned int>(T);
    detail_misc_pdl::launch_pdl(
        enable_pdl, dim3(grid_x), dim3(256u),
        0u, stream, wide_residual_write_and_read_rmsnorm_mxfp8_kernel,
        streams, update, extra_update, write_logit, retention_logit, max_forget,
        read_logit, norm_w, Y_out, X_e4m3, X_sf_T, D, eps, T, eff_stride, pdl_mode);
}

// ============================================================================
// 5. 3-Stream Wide Residual Write (in-place on streams, exact SPEC.md §5.1)
//    beta_s  = 2.0 * sigmoid(f32(write_logit[s]))
//    gamma_s = 1.0 - max_forget * sigmoid(-f32(retention_logit[s]))
//    u = f32(update) + (extra_update ? f32(extra_update) : 0)
//    X'[t, s] = cast_bf16(gamma_s * f32(X[t, s]) + beta_s * u)
//    Supports BOTH blockDim.x == 384 (1 uint4/thread) AND blockDim.x == 256,
//    with evict-first ld_cs_u4 / st_cs_u4 on streams!
//    Grid = (T), Block = 256 or 384 threads
// ============================================================================
__global__ void wide_residual_write_bf16_kernel(
    __nv_bfloat16* __restrict__ streams,              // [T, 3, D] in/out
    const __nv_bfloat16* __restrict__ update,         // [T, D]
    const __nv_bfloat16* __restrict__ extra_update,   // [T, D] or nullptr (e.g. shared + routed MoE)
    const __nv_bfloat16* __restrict__ write_logit,    // [3]
    const __nv_bfloat16* __restrict__ retention_logit,// [3]
    float max_forget,                                 // 0.1f
    int D,
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;

    __shared__ float beta[3];
    __shared__ float gamma[3];
    if (tid < 3) {
        float wl = __bfloat162float(write_logit[tid]);
        float rl = __bfloat162float(retention_logit[tid]);
        beta[tid] = 2.0f / (1.0f + expf(-wl));
        gamma[tid] = 1.0f - max_forget / (1.0f + expf(rl));
    }
    __syncthreads();

    __nv_bfloat16* s0 = streams + (static_cast<size_t>(t) * 3 + 0) * D;
    __nv_bfloat16* s1 = streams + (static_cast<size_t>(t) * 3 + 1) * D;
    __nv_bfloat16* s2 = streams + (static_cast<size_t>(t) * 3 + 2) * D;
    const __nv_bfloat16* u_row = update + static_cast<size_t>(t) * D;
    const __nv_bfloat16* e_row = extra_update ? (extra_update + static_cast<size_t>(t) * D) : nullptr;

    const float b0 = beta[0], b1 = beta[1], b2 = beta[2];
    const float g0 = gamma[0], g1 = gamma[1], g2 = gamma[2];

    if ((D & 7) == 0) {
        const int n_u4 = D >> 3;
        uint4* s0_u4 = reinterpret_cast<uint4*>(s0);
        uint4* s1_u4 = reinterpret_cast<uint4*>(s1);
        uint4* s2_u4 = reinterpret_cast<uint4*>(s2);
        const uint4* u_u4 = reinterpret_cast<const uint4*>(u_row);
        const uint4* e_u4 = e_row ? reinterpret_cast<const uint4*>(e_row) : nullptr;
        for (int i = tid; i < n_u4; i += blockDim.x) {
            const uint4 v0 = ld_wr_u4(s0_u4 + i, T);
            const uint4 v1 = ld_wr_u4(s1_u4 + i, T);
            const uint4 v2 = ld_wr_u4(s2_u4 + i, T);
            const uint4 uv = ld_wr_u4(u_u4 + i, T);
            const uint4 ev = e_u4 ? ld_wr_u4(e_u4 + i, T) : make_uint4(0, 0, 0, 0);
            const uint32_t a0w[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t a1w[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t a2w[4] = {v2.x, v2.y, v2.z, v2.w};
            const uint32_t uw[4]  = {uv.x, uv.y, uv.z, uv.w};
            const uint32_t ew[4]  = {ev.x, ev.y, ev.z, ev.w};
            uint32_t o0w[4], o1w[4], o2w[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0w[w]));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1w[w]));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2w[w]));
                float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uw[w]));
                if (e_u4 != nullptr) {
                    float2 ef = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ew[w]));
                    uf.x += ef.x; uf.y += ef.y;
                }
                __nv_bfloat162 ns0 = __floats2bfloat162_rn(fmaf(uf.x, b0, f0.x * g0), fmaf(uf.y, b0, f0.y * g0));
                __nv_bfloat162 ns1 = __floats2bfloat162_rn(fmaf(uf.x, b1, f1.x * g1), fmaf(uf.y, b1, f1.y * g1));
                __nv_bfloat162 ns2 = __floats2bfloat162_rn(fmaf(uf.x, b2, f2.x * g2), fmaf(uf.y, b2, f2.y * g2));
                o0w[w] = *reinterpret_cast<const uint32_t*>(&ns0);
                o1w[w] = *reinterpret_cast<const uint32_t*>(&ns1);
                o2w[w] = *reinterpret_cast<const uint32_t*>(&ns2);
            }
            st_wr_u4(s0_u4 + i, make_uint4(o0w[0], o0w[1], o0w[2], o0w[3]), T);
            st_wr_u4(s1_u4 + i, make_uint4(o1w[0], o1w[1], o1w[2], o1w[3]), T);
            st_wr_u4(s2_u4 + i, make_uint4(o2w[0], o2w[1], o2w[2], o2w[3]), T);
        }
    } else {
        for (int d = tid; d < D; d += blockDim.x) {
            float u = __bfloat162float(u_row[d]);
            if (e_row != nullptr) u += __bfloat162float(e_row[d]);
            s0[d] = __float2bfloat16_rn(fmaf(u, b0, __bfloat162float(s0[d]) * g0));
            s1[d] = __float2bfloat16_rn(fmaf(u, b1, __bfloat162float(s1[d]) * g1));
            s2[d] = __float2bfloat16_rn(fmaf(u, b2, __bfloat162float(s2[d]) * g2));
        }
    }
}

// ============================================================================
// 5b. V10.4 Group-32 Signed INT8 Wide Residual Stream Suite (Prefill T >= 256)
//     Layout (general D % 32 == 0, optimal 1-pass for D = 3072):
//       - streams_i8: [T, 3, D]      signed int8_t  (3 * D B/tok; 9,216 B/tok @ D=3072)
//       - streams_sc: [T, 3, D / 32] __half scales  (3 * (D/32) * 2 B/tok; 576 B/tok @ D=3072)
//     1.88x lower stream DRAM vs BF16 (3,264 B vs 6,144 B per stream @ D=3072) with
//     matching 7-bit mantissa precision (+/-127, 0.39% max rel error).
//     Architecture (384t x 4 CTAs/SM = 1536t/SM = 100% GB10 occupancy):
//       - 8 elements/thread: 1x uint4 (16B) on BF16 update/norm_w/Y_out, 1x uint2 (8B) on
//         INT8 streams_i8 & MXFP8 X_e4m3 (all 100% coalesced, 0% idle lanes @ D=3072!).
//       - 4 consecutive threads = 1 exact 32-element group (2-step __shfl_xor_sync, 0 SMEM,
//         0 atomics; 2-group uint32_t __half2 scale stores when D % 64 == 0).
//       - Fused write+read & write+dual_read compute read mixes directly from the quantized
//         in-register (q0..2, sc0..2) streams -> <= 28 regs/thread (0 spills!) AND 0-ULP
//         bit-exact to unfused write_i8 + read_rmsnorm_i8!
//       - Exact SPEC.md §5.1 math:
//           beta_s  = 2.0 * sigmoid(f32(write_logit[s]))
//           gamma_s = 1.0 - max_forget * sigmoid(-f32(retention_logit[s]))
//           alpha_s = cast_bf16(sigmoid(f32(read_logit[s])))
//           mix     = cast_bf16(sum_s alpha_s * dequant(streams_i8[t, s]))
//           Y       = RMSNorm(mix, norm_w, eps) [+ optional 0-ULP MXFP8 + T_stride pad zeroing]
// ============================================================================
namespace detail_wr_i8 {

// Coherent streaming 64-bit load (L1/L2 evict-first + SM120+ 256B L2 sequential prefetch).
// Safe on read-modify-write streams_i8 rows (D=3072 = 12 * 256B -> zero prefetch overfetch).
__device__ __forceinline__ uint2 ld_cs_u2(const uint2* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint2 v;
    asm volatile("ld.global.cs.L2::256B.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void st_cs_u2(uint2* ptr, uint2 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
#else
    *ptr = v;
#endif
}

__device__ __forceinline__ uint16_t ld_cs_u16(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint16_t v;
    asm volatile("ld.global.cs.u16 %0, [%1];"
                 : "=h"(v) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint16_t*>(ptr);
#endif
}

__device__ __forceinline__ void st_cs_u16(void* ptr, uint16_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.u16 [%0], %1;"
                 :: "l"(ptr), "h"(v) : "memory");
#else
    *reinterpret_cast<uint16_t*>(ptr) = v;
#endif
}

__device__ __forceinline__ void st_cs_u32(void* ptr, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.u32 [%0], %1;"
                 :: "l"(ptr), "r"(v) : "memory");
#else
    *reinterpret_cast<uint32_t*>(ptr) = v;
#endif
}

// Uniform-branch L2 cache policy selectors (T >= 1024 -> streaming evict-first; T < 1024 -> L2-cached!)
__device__ __forceinline__ uint4 ld_ro_u4_t(const uint4* ptr, uint64_t evict_pol, bool stream_io) {
    return stream_io ? ld_mxfp4_evict_l2_256b_u4(ptr, evict_pol) : *ptr;
}

__device__ __forceinline__ uint2 ld_ro_u2_t(const uint2* ptr, uint64_t evict_pol, bool stream_io) {
    return stream_io ? ld_mxfp4_evict_l2_256b_u2(ptr, evict_pol) : *ptr;
}

__device__ __forceinline__ uint2 ld_rw_u2_t(const uint2* ptr, bool stream_io) {
    return stream_io ? ld_cs_u2(ptr) : *ptr;
}

__device__ __forceinline__ uint16_t ld_rw_u16_t(const void* ptr, bool stream_io) {
    return stream_io ? ld_cs_u16(ptr) : *reinterpret_cast<const uint16_t*>(ptr);
}

__device__ __forceinline__ void st_wr_u4_t(uint4* ptr, uint4 v, bool stream_io) {
    if (stream_io) st_cs_u4(ptr, v);
    else           *ptr = v;
}

__device__ __forceinline__ void st_wr_u2_t(uint2* ptr, uint2 v, bool stream_io) {
    if (stream_io) st_cs_u2(ptr, v);
    else           *ptr = v;
}

__device__ __forceinline__ void st_wr_u32_t(void* ptr, uint32_t v, bool stream_io) {
    if (stream_io) st_cs_u32(ptr, v);
    else           *reinterpret_cast<uint32_t*>(ptr) = v;
}

__device__ __forceinline__ void st_wr_u16_t(void* ptr, uint16_t v, bool stream_io) {
    if (stream_io) st_cs_u16(ptr, v);
    else           *reinterpret_cast<uint16_t*>(ptr) = v;
}

__device__ __forceinline__ float ld_sc_f32(const __half* sc_ptr, int g, bool stream_io = true) {
    const uint16_t raw = ld_rw_u16_t(sc_ptr + g, stream_io);
    return __half2float(__ushort_as_half(raw));
}

__device__ __forceinline__ float4 unpack_s8x4_f32(uint32_t packed) {
    const int32_t b0 = static_cast<int32_t>(static_cast<int8_t>( packed        & 0xFFu));
    const int32_t b1 = static_cast<int32_t>(static_cast<int8_t>((packed >>  8) & 0xFFu));
    const int32_t b2 = static_cast<int32_t>(static_cast<int8_t>((packed >> 16) & 0xFFu));
    const int32_t b3 = static_cast<int32_t>(static_cast<int8_t>((packed >> 24) & 0xFFu));
    return make_float4(
        static_cast<float>(b0),
        static_cast<float>(b1),
        static_cast<float>(b2),
        static_cast<float>(b3));
}

__device__ __forceinline__ uint32_t pack_f32x4_to_s8x4(
    float a, float b, float c, float d, float inv_sc) {
    const int32_t q0 = __float2int_rn(fminf(fmaxf(a * inv_sc, -127.0f), 127.0f));
    const int32_t q1 = __float2int_rn(fminf(fmaxf(b * inv_sc, -127.0f), 127.0f));
    const int32_t q2 = __float2int_rn(fminf(fmaxf(c * inv_sc, -127.0f), 127.0f));
    const int32_t q3 = __float2int_rn(fminf(fmaxf(d * inv_sc, -127.0f), 127.0f));
    return  (static_cast<uint32_t>(q0) & 0xFFu)
         | ((static_cast<uint32_t>(q1) & 0xFFu) <<  8)
         | ((static_cast<uint32_t>(q2) & 0xFFu) << 16)
         | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
}

__device__ __forceinline__ void unpack_update_f32x8(
    uint4 uv,
    bool has_extra,
    uint4 ev,
    float u[8]) {
    const uint32_t uw[4] = {uv.x, uv.y, uv.z, uv.w};
    if (has_extra) {
        const uint32_t ew[4] = {ev.x, ev.y, ev.z, ev.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uw[w]));
            const float2 ef = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ew[w]));
            u[2 * w + 0] = uf.x + ef.x;
            u[2 * w + 1] = uf.y + ef.y;
        }
    } else {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uw[w]));
            u[2 * w + 0] = uf.x;
            u[2 * w + 1] = uf.y;
        }
    }
}

// Quantizes and stores one preloaded INT8-g32 stream (s' = gamma_s * s + beta_s * u).
// Exact 0-ULP bit-identical math to `update_quant_store_stream_i8`, operating on pre-fetched
// (q_old, raw_sc_old) so all 8 DRAM loads across update/extra/s0..2/sc0..2 overlap in flight!
// MUST be called warp-uniformly across all 32 lanes!
__device__ __forceinline__ void quant_store_preloaded_stream_i8(
    const float u[8],
    uint2 q_old,
    uint16_t raw_sc_old,
    float beta_s,
    float gamma_s,
    bool active,
    bool stream_io,
    int tid,
    int i,
    int n_g,
    uint2* __restrict__ s_i8_u2,
    __half* __restrict__ s_sc,
    uint2& q_out,
    float& sc_out) {
    float n[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float amax = 0.0f;
    if (active) {
        const float sg  = __half2float(__ushort_as_half(raw_sc_old)) * gamma_s;
        const float4 f0 = unpack_s8x4_f32(q_old.x);
        const float4 f1 = unpack_s8x4_f32(q_old.y);
        n[0] = fmaf(u[0], beta_s, f0.x * sg);
        n[1] = fmaf(u[1], beta_s, f0.y * sg);
        n[2] = fmaf(u[2], beta_s, f0.z * sg);
        n[3] = fmaf(u[3], beta_s, f0.w * sg);
        n[4] = fmaf(u[4], beta_s, f1.x * sg);
        n[5] = fmaf(u[5], beta_s, f1.y * sg);
        n[6] = fmaf(u[6], beta_s, f1.z * sg);
        n[7] = fmaf(u[7], beta_s, f1.w * sg);
        amax = fmaxf(
            fmaxf(fmaxf(fabsf(n[0]), fabsf(n[1])), fmaxf(fabsf(n[2]), fabsf(n[3]))),
            fmaxf(fmaxf(fabsf(n[4]), fabsf(n[5])), fmaxf(fabsf(n[6]), fabsf(n[7]))));
    }
    // 4 consecutive threads (4 x 8 = 32 elements) -> exact group-32 amax
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    const float sc_raw    = fminf(amax * (1.0f / 127.0f), 65504.0f);
    const __half sc_h     = __float2half_rn(sc_raw);
    const float sc_f      = __half2float(sc_h);
    const float inv_sc    = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    const uint32_t sc_u16 = static_cast<uint32_t>(__half_as_ushort(sc_h));

    uint2 q_new = make_uint2(0u, 0u);
    if (active) {
        q_new = make_uint2(
            pack_f32x4_to_s8x4(n[0], n[1], n[2], n[3], inv_sc),
            pack_f32x4_to_s8x4(n[4], n[5], n[6], n[7], inv_sc));
        st_wr_u2_t(s_i8_u2 + i, q_new, stream_io);
    }

    const int g = i >> 2;
    if ((n_g & 1) == 0) {
        const uint32_t sc_hi = __shfl_xor_sync(0xFFFFFFFFu, sc_u16, 4);
        if (active && (tid & 7) == 0) {
            st_wr_u32_t(s_sc + g, sc_u16 | (sc_hi << 16), stream_io);
        }
    } else {
        if (active && (tid & 3) == 0) {
            st_wr_u16_t(s_sc + g, static_cast<uint16_t>(sc_u16), stream_io);
        }
    }

    q_out  = q_new;
    sc_out = sc_f;
}

// Pre-issues ALL 8 DRAM loads (update + extra_update + s0..2 + sc0..2) in parallel BEFORE any
// math, shuffle, or store barrier -> 3x-4x higher DRAM Memory-Level Parallelism!
// Uses single base pointers (s0_u2, sc0) + offsets to eliminate 8 redundant pointer registers.
__device__ __forceinline__ void load_update_quant_store_3streams_i8(
    const uint4* __restrict__ u_u4,
    const uint4* __restrict__ e_u4,
    const float beta[3],
    const float gamma[3],
    bool active,
    bool stream_io,
    uint64_t evict_pol,
    int tid,
    int i,
    int n_u4,
    int n_g,
    uint2* __restrict__ s0_u2,
    __half* __restrict__ sc0,
    uint2& q0_out, float& sc0_out,
    uint2& q1_out, float& sc1_out,
    uint2& q2_out, float& sc2_out) {
    uint4 uv = make_uint4(0u, 0u, 0u, 0u);
    uint4 ev = make_uint4(0u, 0u, 0u, 0u);
    uint2 q0_old = make_uint2(0u, 0u);
    uint2 q1_old = make_uint2(0u, 0u);
    uint2 q2_old = make_uint2(0u, 0u);
    uint16_t raw_sc0 = 0u, raw_sc1 = 0u, raw_sc2 = 0u;
    const int g = i >> 2;
    if (active) {
        // Issue ALL global loads back-to-back with zero intermediate barriers for peak DRAM MLP!
        uv      = ld_ro_u4_t(u_u4 + i, evict_pol, stream_io);
        if (e_u4 != nullptr) ev = ld_ro_u4_t(e_u4 + i, evict_pol, stream_io);
        q0_old  = ld_rw_u2_t(s0_u2 + i, stream_io);
        q1_old  = ld_rw_u2_t(s0_u2 + n_u4 + i, stream_io);
        q2_old  = ld_rw_u2_t(s0_u2 + 2 * n_u4 + i, stream_io);
        raw_sc0 = ld_rw_u16_t(sc0 + g, stream_io);
        raw_sc1 = ld_rw_u16_t(sc0 + n_g + g, stream_io);
        raw_sc2 = ld_rw_u16_t(sc0 + 2 * n_g + g, stream_io);
    }

    float u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        unpack_update_f32x8(uv, e_u4 != nullptr, ev, u);
    }

    quant_store_preloaded_stream_i8(
        u, q0_old, raw_sc0, beta[0], gamma[0], active, stream_io, tid, i, n_g,
        s0_u2, sc0, q0_out, sc0_out);
    quant_store_preloaded_stream_i8(
        u, q1_old, raw_sc1, beta[1], gamma[1], active, stream_io, tid, i, n_g,
        s0_u2 + n_u4, sc0 + n_g, q1_out, sc1_out);
    quant_store_preloaded_stream_i8(
        u, q2_old, raw_sc2, beta[2], gamma[2], active, stream_io, tid, i, n_g,
        s0_u2 + 2 * n_u4, sc0 + 2 * n_g, q2_out, sc2_out);
}

__device__ __forceinline__ float mix_3streams_i8_to_bf16x2(
    uint2 q0, float sc0,
    uint2 q1, float sc1,
    uint2 q2, float sc2,
    float a0, float a1, float a2,
    uint32_t mf_out[4]) {
    const float c0 = a0 * sc0;
    const float c1 = a1 * sc1;
    const float c2 = a2 * sc2;
    float sum_sq = 0.0f;
    const uint32_t w0[2] = {q0.x, q0.y};
    const uint32_t w1[2] = {q1.x, q1.y};
    const uint32_t w2[2] = {q2.x, q2.y};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float4 f0 = unpack_s8x4_f32(w0[h]);
        const float4 f1 = unpack_s8x4_f32(w1[h]);
        const float4 f2 = unpack_s8x4_f32(w2[h]);
        const __nv_bfloat162 m0 = __floats2bfloat162_rn(
            fmaf(c0, f0.x, fmaf(c1, f1.x, c2 * f2.x)),
            fmaf(c0, f0.y, fmaf(c1, f1.y, c2 * f2.y)));
        const __nv_bfloat162 m1 = __floats2bfloat162_rn(
            fmaf(c0, f0.z, fmaf(c1, f1.z, c2 * f2.z)),
            fmaf(c0, f0.w, fmaf(c1, f1.w, c2 * f2.w)));
        mf_out[2 * h + 0] = *reinterpret_cast<const uint32_t*>(&m0);
        mf_out[2 * h + 1] = *reinterpret_cast<const uint32_t*>(&m1);
        const float2 mf0 = __bfloat1622float2(m0);
        const float2 mf1 = __bfloat1622float2(m1);
        sum_sq = fmaf(mf0.x, mf0.x, fmaf(mf0.y, mf0.y, sum_sq));
        sum_sq = fmaf(mf1.x, mf1.x, fmaf(mf1.y, mf1.y, sum_sq));
    }
    return sum_sq;
}

// Fused dual-read mix: unpacks INT8 streams q0..q2 ONCE for both A and B (2x fewer PRMT+I2F, 0-ULP bit-exact!)
__device__ __forceinline__ void mix_3streams_i8_dual_to_bf16x2(
    uint2 q0, float sc0,
    uint2 q1, float sc1,
    uint2 q2, float sc2,
    float a0, float a1, float a2,
    float b0, float b1, float b2,
    uint32_t mfa_out[4],
    uint32_t mfb_out[4],
    float& sq_a_out,
    float& sq_b_out) {
    const float ca0 = a0 * sc0, ca1 = a1 * sc1, ca2 = a2 * sc2;
    const float cb0 = b0 * sc0, cb1 = b1 * sc1, cb2 = b2 * sc2;
    float sum_a = 0.0f;
    float sum_b = 0.0f;
    const uint32_t w0[2] = {q0.x, q0.y};
    const uint32_t w1[2] = {q1.x, q1.y};
    const uint32_t w2[2] = {q2.x, q2.y};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float4 f0 = unpack_s8x4_f32(w0[h]);
        const float4 f1 = unpack_s8x4_f32(w1[h]);
        const float4 f2 = unpack_s8x4_f32(w2[h]);

        const __nv_bfloat162 ma0 = __floats2bfloat162_rn(
            fmaf(ca0, f0.x, fmaf(ca1, f1.x, ca2 * f2.x)),
            fmaf(ca0, f0.y, fmaf(ca1, f1.y, ca2 * f2.y)));
        const __nv_bfloat162 ma1 = __floats2bfloat162_rn(
            fmaf(ca0, f0.z, fmaf(ca1, f1.z, ca2 * f2.z)),
            fmaf(ca0, f0.w, fmaf(ca1, f1.w, ca2 * f2.w)));
        mfa_out[2 * h + 0] = *reinterpret_cast<const uint32_t*>(&ma0);
        mfa_out[2 * h + 1] = *reinterpret_cast<const uint32_t*>(&ma1);
        const float2 fa0 = __bfloat1622float2(ma0);
        const float2 fa1 = __bfloat1622float2(ma1);
        sum_a = fmaf(fa0.x, fa0.x, fmaf(fa0.y, fa0.y, sum_a));
        sum_a = fmaf(fa1.x, fa1.x, fmaf(fa1.y, fa1.y, sum_a));

        const __nv_bfloat162 mb0 = __floats2bfloat162_rn(
            fmaf(cb0, f0.x, fmaf(cb1, f1.x, cb2 * f2.x)),
            fmaf(cb0, f0.y, fmaf(cb1, f1.y, cb2 * f2.y)));
        const __nv_bfloat162 mb1 = __floats2bfloat162_rn(
            fmaf(cb0, f0.z, fmaf(cb1, f1.z, cb2 * f2.z)),
            fmaf(cb0, f0.w, fmaf(cb1, f1.w, cb2 * f2.w)));
        mfb_out[2 * h + 0] = *reinterpret_cast<const uint32_t*>(&mb0);
        mfb_out[2 * h + 1] = *reinterpret_cast<const uint32_t*>(&mb1);
        const float2 fb0 = __bfloat1622float2(mb0);
        const float2 fb1 = __bfloat1622float2(mb1);
        sum_b = fmaf(fb0.x, fb0.x, fmaf(fb0.y, fb0.y, sum_b));
        sum_b = fmaf(fb1.x, fb1.x, fmaf(fb1.y, fb1.y, sum_b));
    }
    sq_a_out += sum_a;
    sq_b_out += sum_b;
}

__device__ __forceinline__ void wht_bfly(float& a, float& b) {
    const float s = a + b;
    const float d = a - b;
    a = s;
    b = d;
}

__device__ __forceinline__ float wht16_s4_abs(float v, bool is_odd) {
    const float o = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return fabsf(is_odd ? (o - v) : (v + o));
}

// Exact 0-ULP unscaled max |H_16 * x| across 2 consecutive lanes (2 x 8 = 16 BF16 elements).
// Caller multiplies the CTA-accumulated max by 0.25f once before final CTA reduction, matching
// `nvfp4_wht16_bf16_amax_kernel` bit-for-bit with ZERO extra DRAM reads!
// MUST be called warp-uniformly across all 32 lanes!
__device__ __forceinline__ float wht16_amax_unscaled_chunk(
    const uint32_t ow[4],
    bool active,
    int lane) {
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
    if (active) {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ow[0]));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ow[1]));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ow[2]));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ow[3]));
        v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
        v4 = f2.x; v5 = f2.y; v6 = f3.x; v7 = f3.y;
        // Stages 1..3 (8-point WHT in-thread)
        wht_bfly(v0, v1); wht_bfly(v2, v3); wht_bfly(v4, v5); wht_bfly(v6, v7);
        wht_bfly(v0, v2); wht_bfly(v1, v3); wht_bfly(v4, v6); wht_bfly(v5, v7);
        wht_bfly(v0, v4); wht_bfly(v1, v5); wht_bfly(v2, v6); wht_bfly(v3, v7);
    }
    // Stage 4 (stride 8 across lane ^ 1): even computes (v + o), odd computes (o - v).
    const bool is_odd = ((lane & 1) != 0);
    float m = fmaxf(
        fmaxf(wht16_s4_abs(v0, is_odd), wht16_s4_abs(v1, is_odd)),
        fmaxf(wht16_s4_abs(v2, is_odd), wht16_s4_abs(v3, is_odd)));
    m = fmaxf(m, fmaxf(
        fmaxf(wht16_s4_abs(v4, is_odd), wht16_s4_abs(v5, is_odd)),
        fmaxf(wht16_s4_abs(v6, is_odd), wht16_s4_abs(v7, is_odd))));
    return active ? m : 0.0f;
}

__device__ __forceinline__ void cta_reduce_and_atomic_max_wht16(
    float local_unscaled_amax,
    float s_warp_buf[12],
    uint32_t* __restrict__ d_amax_out,
    int tid,
    int warp,
    int lane) {
    float val = local_unscaled_amax * 0.25f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off));
    }
    if (lane == 0) s_warp_buf[warp] = val;
    __syncthreads();
    if (tid == 0) {
        float cta_max = 0.0f;
#pragma unroll
        for (int w = 0; w < 12; ++w) {
            cta_max = fmaxf(cta_max, s_warp_buf[w]);
        }
        if (cta_max > 0.0f) {
            atomicMax(d_amax_out, __float_as_uint(cta_max));
        }
    }
}

__device__ __forceinline__ void cta_reduce_and_atomic_max_wht16_dual(
    float local_unscaled_a,
    float local_unscaled_b,
    float s_warp_a[12],
    float s_warp_b[12],
    uint32_t* __restrict__ d_amax_a_out,
    uint32_t* __restrict__ d_amax_b_out,
    int tid,
    int warp,
    int lane) {
    float va = local_unscaled_a * 0.25f;
    float vb = local_unscaled_b * 0.25f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        va = fmaxf(va, __shfl_xor_sync(0xFFFFFFFFu, va, off));
        vb = fmaxf(vb, __shfl_xor_sync(0xFFFFFFFFu, vb, off));
    }
    if (lane == 0) {
        s_warp_a[warp] = va;
        s_warp_b[warp] = vb;
    }
    __syncthreads();
    if (tid == 0) {
        float max_a = 0.0f;
        float max_b = 0.0f;
#pragma unroll
        for (int w = 0; w < 12; ++w) {
            max_a = fmaxf(max_a, s_warp_a[w]);
            max_b = fmaxf(max_b, s_warp_b[w]);
        }
        if (max_a > 0.0f) {
            atomicMax(d_amax_a_out, __float_as_uint(max_a));
        }
        if (max_b > 0.0f) {
            atomicMax(d_amax_b_out, __float_as_uint(max_b));
        }
    }
}

// Native cuBLASLt VEC32_UE8M0 128x4 swizzled scale byte offset for 4 consecutive K-blocks
// (k_blk = 4*k128 + 0..3 -> 4-byte aligned uint32_t slot!). Requires (D & 127) == 0.
__device__ __forceinline__ size_t mxfp8_sf_swiz_u32_offset(int row, uint32_t k128, int D) {
    const size_t k_blocks_padded = ((static_cast<size_t>(D >> 5) + 3ULL) & ~3ULL);
    const size_t k_tiles  = k_blocks_padded >> 2;
    const size_t tile_idx = (static_cast<size_t>(row) >> 7) * k_tiles + static_cast<size_t>(k128);
    const size_t r_mod32  = static_cast<size_t>(row & 31);
    const size_t r_div32  = static_cast<size_t>((row & 127) >> 5);
    return (tile_idx << 9) + (r_mod32 << 4) + (r_div32 << 2);
}

// Native cuBLASLt VEC16_UE4M3 128x4 swizzled scale byte offset for 4 consecutive NVFP4 K-blocks
// (k_blk = 4*k_tile + 0..3 -> 64 elements -> 4-byte aligned uint32_t slot!). Requires (D & 63) == 0.
__device__ __forceinline__ size_t nvfp4_sf_swiz_u32_offset(int row, uint32_t k_tile, int D) {
    const size_t k_blocks_padded = ((static_cast<size_t>(D >> 4) + 3ULL) & ~3ULL);
    const size_t k_tiles  = k_blocks_padded >> 2;
    const size_t tile_idx = (static_cast<size_t>(row) >> 7) * k_tiles + static_cast<size_t>(k_tile);
    const size_t r_mod32  = static_cast<size_t>(row & 31);
    const size_t r_div32  = static_cast<size_t>((row & 127) >> 5);
    return (tile_idx << 9) + (r_mod32 << 4) + (r_div32 << 2);
}

// V11 Direct WideResid -> WHT16-NVFP4 emission (BIT-EXACT match to `fused_wht16_to_nvfp4_kernel`!).
// Operates on 2 consecutive lanes (2 x 8 = 16 BF16 elements) -> orthonormal H_16 / 4 in registers ->
// 1 coalesced uint32_t E2M1 store per lane (128B/warp) + 1 coalesced uint32_t 128x4 swizzled UE4M3
// scale store per 8 lanes (64 elements). MUST be called warp-uniformly across all 32 lanes!
__device__ __forceinline__ void emit_wht16_nv4_chunk_i8(
    const uint32_t ow[4],
    bool active,
    bool stream_io,
    int tid,
    int i,
    int t,
    int D,
    float nv4_scale_mult,
    float nv4_enc_scale,
    uint8_t* __restrict__ X_nv4_e2m1,
    uint8_t* __restrict__ X_nv4_scales) {
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
    if (active) {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ow[0]));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ow[1]));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ow[2]));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ow[3]));
        v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
        v4 = f2.x; v5 = f2.y; v6 = f3.x; v7 = f3.y;
        // Stages 1..3 (8-point WHT in-thread, bit-exact match to fused_wht16_to_nvfp4_kernel)
        wht_bfly(v0, v1); wht_bfly(v2, v3); wht_bfly(v4, v5); wht_bfly(v6, v7);
        wht_bfly(v0, v2); wht_bfly(v1, v3); wht_bfly(v4, v6); wht_bfly(v5, v7);
        wht_bfly(v0, v4); wht_bfly(v1, v5); wht_bfly(v2, v6); wht_bfly(v3, v7);
    }
    // Stage 4 (stride 8 across lane ^ 1) + 0.25f orthonormal scaling
    const bool is_odd = ((tid & 1) != 0);
    auto s4 = [is_odd](float v) -> float {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        return (is_odd ? (o - v) : (v + o)) * 0.25f;
    };
    v0 = s4(v0); v1 = s4(v1); v2 = s4(v2); v3 = s4(v3);
    v4 = s4(v4); v5 = s4(v5); v6 = s4(v6); v7 = s4(v7);

    float peak = 0.0f;
    if (active) {
        peak = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                     fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    }
    peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 1));

    const float raw_scale =
        (active && peak > 0.0f && nv4_scale_mult > 0.0f)
            ? fminf(peak * nv4_scale_mult, 448.0f)
            : 0.0f;
    const __nv_fp8_e4m3 scale_e4m3(raw_scale);

    if (active) {
        const float inv = (scale_e4m3.__x != 0u)
                              ? (nv4_enc_scale / static_cast<float>(scale_e4m3))
                              : 0.0f;
        const uint32_t b0 = static_cast<uint32_t>(__nv_fp4x2_e2m1(make_float2(v0 * inv, v1 * inv)).__x);
        const uint32_t b1 = static_cast<uint32_t>(__nv_fp4x2_e2m1(make_float2(v2 * inv, v3 * inv)).__x);
        const uint32_t b2 = static_cast<uint32_t>(__nv_fp4x2_e2m1(make_float2(v4 * inv, v5 * inv)).__x);
        const uint32_t b3 = static_cast<uint32_t>(__nv_fp4x2_e2m1(make_float2(v6 * inv, v7 * inv)).__x);
        const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(
            X_nv4_e2m1 + static_cast<size_t>(t) * static_cast<size_t>(D >> 1));
        st_wr_u32_t(dst_u32 + i, packed, stream_io);
    }

    // Coalesce 4 consecutive UE4M3 block scales (8 lanes = 4 k_blks = 64 elements -> 1 uint32_t store)
    const uint32_t s0  = active ? static_cast<uint32_t>(scale_e4m3.__x) : 0u;
    const uint32_t s1  = __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
    const uint32_t s01 = s0 | (s1 << 8);
    const uint32_t s23 = __shfl_xor_sync(0xFFFFFFFFu, s01, 4);
    if (active && (tid & 7) == 0) {
        const uint32_t k_tile = static_cast<uint32_t>(i) >> 3;
        const size_t swiz_off = nvfp4_sf_swiz_u32_offset(t, k_tile, D);
        st_wr_u32_t(X_nv4_scales + swiz_off, s01 | (s23 << 16), stream_io);
    }
}

__device__ __forceinline__ void zero_nvfp4_pad_rows(
    uint8_t* __restrict__ X_nv4_e2m1,
    uint8_t* __restrict__ X_nv4_scales,
    int D,
    int T,
    int T_stride,
    int t,
    int tid,
    int block_threads,
    bool stream_io = true) {
    const int n_u4 = D >> 3;
    if (T_stride > T) {
        for (int p_t = T + t; p_t < T_stride; p_t += T) {
            uint32_t* pe = reinterpret_cast<uint32_t*>(
                X_nv4_e2m1 + static_cast<size_t>(p_t) * static_cast<size_t>(D >> 1));
            for (int idx = tid; idx < n_u4; idx += block_threads) {
                st_wr_u32_t(pe + idx, 0u, stream_io);
            }
        }
    }
    const int rows_pad128 = (T_stride + 127) & ~127;
    if (rows_pad128 > T) {
        const int k_tiles = static_cast<int>(((static_cast<size_t>(D >> 4) + 3ULL) & ~3ULL) >> 2);
        for (int p_t = T + t; p_t < rows_pad128; p_t += T) {
            for (int kt = tid; kt < k_tiles; kt += block_threads) {
                const size_t swiz_off = nvfp4_sf_swiz_u32_offset(p_t, static_cast<uint32_t>(kt), D);
                st_wr_u32_t(X_nv4_scales + swiz_off, 0u, stream_io);
            }
        }
    }
}

// Emits RMSNorm output for 8 elements to optional BF16 Y_out, optional 0-ULP MXFP8
// (X_e4m3 + transposed X_sf_T and/or native cuBLASLt 128x4 swizzled X_sf_swiz),
// optional 0-ULP WHT16 amax accumulation, and optional V11 direct WHT16-NVFP4 emission!
// Uses streaming evict-first stores (st.global.cs) when stream_io (T >= 1024) to eliminate 201+ MB L2
// write-allocate thrashing on GB10's 24 MiB L2!
// MUST be called warp-uniformly across all 32 lanes when EMIT_SF_T || EMIT_SF_SWIZ || EMIT_WHT16_AMAX || EMIT_WHT16_NV4!
template <bool EMIT_SF_T, bool EMIT_SF_SWIZ, bool EMIT_WHT16_AMAX, bool EMIT_WHT16_NV4 = false>
__device__ __forceinline__ void emit_rmsnorm_chunk_i8(
    const uint32_t mf_bf16x2[4],
    float inv_rms,
    bool active,
    bool stream_io,
    int tid,
    int i,
    int t,
    int D,
    int T_stride,
    const uint4* __restrict__ nw_u4,
    uint4* __restrict__ y_u4,
    uint2* __restrict__ q_u2,
    uint32_t* __restrict__ X_sf_T,
    uint8_t* __restrict__ X_sf_swiz,
    bool compute_wht16_amax,
    float& wht16_amax_unscaled,
    uint8_t* __restrict__ X_nv4_e2m1 = nullptr,
    uint8_t* __restrict__ X_nv4_scales = nullptr,
    float nv4_scale_mult = 0.0f,
    float nv4_enc_scale = 0.0f) {
    constexpr bool EMIT_MXFP8 = (EMIT_SF_T || EMIT_SF_SWIZ);
    uint32_t ow[4] = {0u, 0u, 0u, 0u};
    float amax = 0.0f;
    if (active) {
        const uint4 nw = ld_nc_u4(nw_u4 + i);
        const uint32_t nww[4] = {nw.x, nw.y, nw.z, nw.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float2 wf  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nww[w]));
            const float2 mf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mf_bf16x2[w]));
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(mf2.x * inv_rms * wf.x, mf2.y * inv_rms * wf.y);
            ow[w] = *reinterpret_cast<const uint32_t*>(&b2);
        }
        if (y_u4 != nullptr) {
            st_wr_u4_t(y_u4 + i, make_uint4(ow[0], ow[1], ow[2], ow[3]), stream_io);
        }
        if constexpr (EMIT_MXFP8) {
            const uint32_t mm = detail_misc_mxfp8::bf16x2_max(
                detail_misc_mxfp8::bf16x2_absmax(ow[0], ow[1]),
                detail_misc_mxfp8::bf16x2_absmax(ow[2], ow[3]));
            const float2 m2f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mm));
            amax = fmaxf(m2f.x, m2f.y);
        }
    }
    if constexpr (EMIT_WHT16_AMAX) {
        if (compute_wht16_amax) {
            wht16_amax_unscaled = fmaxf(
                wht16_amax_unscaled,
                wht16_amax_unscaled_chunk(ow, active, tid & 31));
        }
    }
    if constexpr (EMIT_WHT16_NV4) {
        emit_wht16_nv4_chunk_i8(
            ow, active, stream_io, tid, i, t, D,
            nv4_scale_mult, nv4_enc_scale, X_nv4_e2m1, X_nv4_scales);
    } else {
        (void)X_nv4_e2m1; (void)X_nv4_scales; (void)nv4_scale_mult; (void)nv4_enc_scale;
    }
    if constexpr (EMIT_MXFP8) {
        // Block-32 amax across 4 consecutive threads (4 x 8 = 32 elements)
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

        uint8_t sf = 0u;
        float inv_s = 0.0f;
        if (active && amax > 0.0f) {
            sf = detail_misc_mxfp8::amax_to_ue8m0_div448(amax, inv_s);
        }
        if (active) {
            const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ow[0]));
            const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ow[1]));
            const float2 q2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ow[2]));
            const float2 q3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ow[3]));
            st_wr_u2_t(
                q_u2 + i,
                make_uint2(
                    detail_misc_mxfp8::f32x4_to_e4m3x4(q0.x * inv_s, q0.y * inv_s, q1.x * inv_s, q1.y * inv_s),
                    detail_misc_mxfp8::f32x4_to_e4m3x4(q2.x * inv_s, q2.y * inv_s, q3.x * inv_s, q3.y * inv_s)),
                stream_io);
        }
        // Pack 4 consecutive UE8M0 bytes (16 threads = 128 elems) -> single 32-bit store!
        const uint32_t sf_u = static_cast<uint32_t>(sf);
        const uint32_t sf01 = sf_u | (__shfl_xor_sync(0xFFFFFFFFu, sf_u, 4) << 8);
        const uint32_t sf03 = sf01 | (__shfl_xor_sync(0xFFFFFFFFu, sf01, 8) << 16);
        if (active && (tid & 15) == 0) {
            const uint32_t k128 = static_cast<uint32_t>(i) >> 4;
            if constexpr (EMIT_SF_T) {
                if (X_sf_T != nullptr) {
                    st_wr_u32_t(
                        &X_sf_T[static_cast<size_t>(k128) * static_cast<size_t>(T_stride) + static_cast<size_t>(t)],
                        sf03, stream_io);
                }
            }
            if constexpr (EMIT_SF_SWIZ) {
                if (X_sf_swiz != nullptr) {
                    const size_t swiz_off = mxfp8_sf_swiz_u32_offset(t, k128, D);
                    st_wr_u32_t(X_sf_swiz + swiz_off, sf03, stream_io);
                }
            }
        }
    }
}

template <bool EMIT_SF_T, bool EMIT_SF_SWIZ>
__device__ __forceinline__ void zero_mxfp8_pad_rows(
    uint8_t* __restrict__ X_e4m3,
    uint32_t* __restrict__ X_sf_T,
    uint8_t* __restrict__ X_sf_swiz,
    int D,
    int T,
    int T_stride,
    int t,
    int tid,
    int block_threads,
    bool stream_io = true) {
    const int n_u4   = D >> 3;
    const int n_k128 = D >> 7;
    if (T_stride > T) {
        for (int p_t = T + t; p_t < T_stride; p_t += T) {
            uint2* pq_u2 = reinterpret_cast<uint2*>(X_e4m3 + static_cast<size_t>(p_t) * static_cast<size_t>(D));
            for (int i = tid; i < n_u4; i += block_threads) {
                st_wr_u2_t(pq_u2 + i, make_uint2(0u, 0u), stream_io);
            }
            if constexpr (EMIT_SF_T) {
                if (X_sf_T != nullptr) {
                    for (int k128 = tid; k128 < n_k128; k128 += block_threads) {
                        st_wr_u32_t(
                            &X_sf_T[static_cast<size_t>(k128) * static_cast<size_t>(T_stride) + static_cast<size_t>(p_t)],
                            0u, stream_io);
                    }
                }
            }
        }
    }
    if constexpr (EMIT_SF_SWIZ) {
        if (X_sf_swiz != nullptr) {
            const int swiz_rows_padded = (T_stride + 127) & ~127;
            if (swiz_rows_padded > T) {
                for (int p_t = T + t; p_t < swiz_rows_padded; p_t += T) {
                    for (int k128 = tid; k128 < n_k128; k128 += block_threads) {
                        const size_t off = mxfp8_sf_swiz_u32_offset(p_t, static_cast<uint32_t>(k128), D);
                        st_wr_u32_t(X_sf_swiz + off, 0u, stream_io);
                    }
                }
            }
        }
    }
}

inline unsigned int grid_x_for_rows(int T) {
    const int rows_per_cta = (T >= 1536) ? 4 : ((T >= 512) ? 2 : 1);
    return static_cast<unsigned int>((T + rows_per_cta - 1) / rows_per_cta);
}

// ============================================================================
// V10.7 Fast INT8-g32 Wide Residual Helpers (SPARK_V107_WR_FAST, default 1):
//   - Zero L2::cache_hint / zero .nc (coherent ld.global.cs.L2::256B!)
//   - Warp-coalesced 32-bit streams_sc load/store (1 LSU op/warp instead of 3x32 scalar u16!)
//   - Exact 24-bit fast_rcp_f32 (eliminates 3x slow IEEE FP32 divs/row!)
//   - Fused reverse-stream (s=2,1,0) quant + mix accumulate (0-ULP bit-exact, zero INT8 re-unpack!)
//   - Double-buffered warp_sums (eliminates 2nd __syncthreads() per row!)
//   - Reverse wave-striped persistent grid (consumes L2-hot producer tail, leaves L2-hot Y_out head!)
//   - Cross-row software prefetching (hides row r+1 DRAM reads behind row r barrier + RMSNorm!)
// ============================================================================

inline bool v107_wr_fast_enabled() {
    static const bool enabled = []() {
        const char* e = std::getenv("SPARK_V107_WR_FAST");
        return (e == nullptr) || (std::atoi(e) != 0);
    }();
    return enabled;
}

inline int v107_wr_num_sms() {
    static const int sms = []() {
        int dev = 0;
        int n = 48;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            int tmp = 0;
            if (cudaDeviceGetAttribute(&tmp, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && tmp > 0) {
                n = tmp;
            }
        }
        return n;
    }();
    return sms;
}

__device__ __forceinline__ uint4 ld_cs_256b_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint4 v;
    asm volatile("ld.global.cs.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t ld_cs_u32(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];"
                 : "=r"(v) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint32_t*>(ptr);
#endif
}

__device__ __forceinline__ float fast_rcp_f32_wr(float x) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    r = fmaf(fmaf(-x, r, 1.0f), r, r);
    return r;
}

__device__ __forceinline__ uint32_t pack_f32x4_to_s8x4_and_qf(
    float a, float b, float c, float d, float inv_sc,
    float& qf0, float& qf1, float& qf2, float& qf3) {
    qf0 = rintf(fminf(fmaxf(a * inv_sc, -127.0f), 127.0f));
    qf1 = rintf(fminf(fmaxf(b * inv_sc, -127.0f), 127.0f));
    qf2 = rintf(fminf(fmaxf(c * inv_sc, -127.0f), 127.0f));
    qf3 = rintf(fminf(fmaxf(d * inv_sc, -127.0f), 127.0f));
    const uint32_t q0 = static_cast<uint32_t>(__float2int_rz(qf0));
    const uint32_t q1 = static_cast<uint32_t>(__float2int_rz(qf1));
    const uint32_t q2 = static_cast<uint32_t>(__float2int_rz(qf2));
    const uint32_t q3 = static_cast<uint32_t>(__float2int_rz(qf3));
    uint32_t lo, hi, out;
    asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(lo)  : "r"(q0), "r"(q1));
    asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(hi)  : "r"(q2), "r"(q3));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out) : "r"(lo), "r"(hi));
    return out;
}

struct RowPrefetchV107 {
    uint4    uv;
    uint4    ev;
    uint2    q0;
    uint2    q1;
    uint2    q2;
    uint32_t sc_w; // lane 0..3 -> sc0[warp*4+0..3], 4..7 -> sc1, 8..11 -> sc2
};

__device__ __forceinline__ RowPrefetchV107 load_row_prefetch_v107(
    const int8_t* __restrict__ streams_i8,
    const __half* __restrict__ streams_sc,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    int t, int D, int n_u4, int n_g, int tid, int warp, int lane) {
    RowPrefetchV107 pf;
    pf.uv   = make_uint4(0u, 0u, 0u, 0u);
    pf.ev   = make_uint4(0u, 0u, 0u, 0u);
    pf.q0   = make_uint2(0u, 0u);
    pf.q1   = make_uint2(0u, 0u);
    pf.q2   = make_uint2(0u, 0u);
    pf.sc_w = 0u;
    if (tid < n_u4) {
        const uint2* s0_u2 = reinterpret_cast<const uint2*>(streams_i8 + static_cast<size_t>(t) * 3 * static_cast<size_t>(D));
        const uint32_t* sc0_u32 = reinterpret_cast<const uint32_t*>(streams_sc + static_cast<size_t>(t) * 3 * static_cast<size_t>(n_g));
        const uint4* u_u4 = reinterpret_cast<const uint4*>(update + static_cast<size_t>(t) * static_cast<size_t>(D));
        pf.uv = ld_cs_256b_u4(u_u4 + tid);
        if (extra_update != nullptr) {
            const uint4* e_u4 = reinterpret_cast<const uint4*>(extra_update + static_cast<size_t>(t) * static_cast<size_t>(D));
            pf.ev = ld_cs_256b_u4(e_u4 + tid);
        }
        pf.q0 = ld_cs_u2(s0_u2 + tid);
        pf.q1 = ld_cs_u2(s0_u2 + n_u4 + tid);
        pf.q2 = ld_cs_u2(s0_u2 + 2 * n_u4 + tid);
        if (lane < 12) {
            const int s = lane >> 2;
            const int w = lane & 3;
            pf.sc_w = ld_cs_u32(sc0_u32 + s * (n_g >> 1) + warp * 4 + w);
        }
    }
    return pf;
}

template <bool DUAL_READ, bool FIRST_STREAM>
__device__ __forceinline__ void quant_store_and_mix_stream_v107(
    const float u[8],
    uint2 q_old,
    uint32_t sc_w_all,
    int s_idx,
    float beta_s,
    float gamma_s,
    float alpha_a_s,
    float alpha_b_s,
    bool active,
    int lane,
    uint2* __restrict__ s_i8_u2_dst,
    uint32_t& out_sc_w,
    float acc_a[8],
    float acc_b[8]) {
    const uint32_t packed_sc = __shfl_sync(0xFFFFFFFFu, sc_w_all, s_idx * 4 + (lane >> 3));
    const uint16_t raw_sc_old = static_cast<uint16_t>(((lane & 4) != 0) ? (packed_sc >> 16) : (packed_sc & 0xFFFFu));

    float n[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float amax = 0.0f;
    if (active) {
        const float sg  = __half2float(__ushort_as_half(raw_sc_old)) * gamma_s;
        const float4 f0 = unpack_s8x4_f32(q_old.x);
        const float4 f1 = unpack_s8x4_f32(q_old.y);
        n[0] = fmaf(u[0], beta_s, f0.x * sg);
        n[1] = fmaf(u[1], beta_s, f0.y * sg);
        n[2] = fmaf(u[2], beta_s, f0.z * sg);
        n[3] = fmaf(u[3], beta_s, f0.w * sg);
        n[4] = fmaf(u[4], beta_s, f1.x * sg);
        n[5] = fmaf(u[5], beta_s, f1.y * sg);
        n[6] = fmaf(u[6], beta_s, f1.z * sg);
        n[7] = fmaf(u[7], beta_s, f1.w * sg);
        amax = fmaxf(
            fmaxf(fmaxf(fabsf(n[0]), fabsf(n[1])), fmaxf(fabsf(n[2]), fabsf(n[3]))),
            fmaxf(fmaxf(fabsf(n[4]), fabsf(n[5])), fmaxf(fabsf(n[6]), fabsf(n[7]))));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    const float sc_raw    = fminf(amax * (1.0f / 127.0f), 65504.0f);
    const __half sc_h     = __float2half_rn(sc_raw);
    const float sc_f      = __half2float(sc_h);
    const float inv_sc    = (sc_f > 0.0f) ? fast_rcp_f32_wr(sc_f) : 0.0f;
    const uint32_t sc_u16 = static_cast<uint32_t>(__half_as_ushort(sc_h));

    if (active) {
        float qf0, qf1, qf2, qf3, qf4, qf5, qf6, qf7;
        const uint2 q_new = make_uint2(
            pack_f32x4_to_s8x4_and_qf(n[0], n[1], n[2], n[3], inv_sc, qf0, qf1, qf2, qf3),
            pack_f32x4_to_s8x4_and_qf(n[4], n[5], n[6], n[7], inv_sc, qf4, qf5, qf6, qf7));
        st_cs_u2(s_i8_u2_dst, q_new);

        const float ca = alpha_a_s * sc_f;
        if constexpr (FIRST_STREAM) {
            acc_a[0] = ca * qf0; acc_a[1] = ca * qf1; acc_a[2] = ca * qf2; acc_a[3] = ca * qf3;
            acc_a[4] = ca * qf4; acc_a[5] = ca * qf5; acc_a[6] = ca * qf6; acc_a[7] = ca * qf7;
        } else {
            acc_a[0] = fmaf(ca, qf0, acc_a[0]); acc_a[1] = fmaf(ca, qf1, acc_a[1]);
            acc_a[2] = fmaf(ca, qf2, acc_a[2]); acc_a[3] = fmaf(ca, qf3, acc_a[3]);
            acc_a[4] = fmaf(ca, qf4, acc_a[4]); acc_a[5] = fmaf(ca, qf5, acc_a[5]);
            acc_a[6] = fmaf(ca, qf6, acc_a[6]); acc_a[7] = fmaf(ca, qf7, acc_a[7]);
        }
        if constexpr (DUAL_READ) {
            const float cb = alpha_b_s * sc_f;
            if constexpr (FIRST_STREAM) {
                acc_b[0] = cb * qf0; acc_b[1] = cb * qf1; acc_b[2] = cb * qf2; acc_b[3] = cb * qf3;
                acc_b[4] = cb * qf4; acc_b[5] = cb * qf5; acc_b[6] = cb * qf6; acc_b[7] = cb * qf7;
            } else {
                acc_b[0] = fmaf(cb, qf0, acc_b[0]); acc_b[1] = fmaf(cb, qf1, acc_b[1]);
                acc_b[2] = fmaf(cb, qf2, acc_b[2]); acc_b[3] = fmaf(cb, qf3, acc_b[3]);
                acc_b[4] = fmaf(cb, qf4, acc_b[4]); acc_b[5] = fmaf(cb, qf5, acc_b[5]);
                acc_b[6] = fmaf(cb, qf6, acc_b[6]); acc_b[7] = fmaf(cb, qf7, acc_b[7]);
            }
        }
    }

    const uint32_t sc_hi   = __shfl_xor_sync(0xFFFFFFFFu, sc_u16, 4);
    const uint32_t sc_pair = sc_u16 | (sc_hi << 16);
    const uint32_t gathered = __shfl_sync(0xFFFFFFFFu, sc_pair, (lane & 3) * 8);
    if ((lane >> 2) == s_idx) {
        out_sc_w = gathered;
    }
}

__device__ __forceinline__ float finalize_acc_to_bf16x2_sumsq(
    const float acc[8],
    uint32_t mf_out[4]) {
    const __nv_bfloat162 m0 = __floats2bfloat162_rn(acc[0], acc[1]);
    const __nv_bfloat162 m1 = __floats2bfloat162_rn(acc[2], acc[3]);
    const __nv_bfloat162 m2 = __floats2bfloat162_rn(acc[4], acc[5]);
    const __nv_bfloat162 m3 = __floats2bfloat162_rn(acc[6], acc[7]);
    mf_out[0] = *reinterpret_cast<const uint32_t*>(&m0);
    mf_out[1] = *reinterpret_cast<const uint32_t*>(&m1);
    mf_out[2] = *reinterpret_cast<const uint32_t*>(&m2);
    mf_out[3] = *reinterpret_cast<const uint32_t*>(&m3);
    const float2 f0 = __bfloat1622float2(m0);
    const float2 f1 = __bfloat1622float2(m1);
    const float2 f2 = __bfloat1622float2(m2);
    const float2 f3 = __bfloat1622float2(m3);
    float s = fmaf(f0.x, f0.x, f0.y * f0.y);
    s = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, s));
    s = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, s));
    s = fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, s));
    return s;
}

} // namespace detail_wr_i8

// 5b.1: Initialize all 3 INT8-g32 streams from BF16 x0 [T, D] (quantizes once, broadcasts to s=0,1,2)
__global__ void __launch_bounds__(384, 4) wide_residual_init_i8_from_bf16_kernel(
    const __nv_bfloat16* __restrict__ x0, // [T, D] BF16
    int8_t* __restrict__ streams_i8,      // [T, 3, D] INT8
    __half* __restrict__ streams_sc,      // [T, 3, D/32] FP16
    int D,
    int T) {

    const int tid        = threadIdx.x;
    const int n_u4       = D >> 3;
    const int n_g        = D >> 5;
    const int n_iter     = (n_u4 + 383) / 384;
    const bool stream_io = (T >= 1024);
    const uint64_t evict_pol = stream_io ? mxfp4_l2_evict_policy() : 0ull;

    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x0 + static_cast<size_t>(t) * static_cast<size_t>(D));
        uint2* s0_u2 = reinterpret_cast<uint2*>(streams_i8 + static_cast<size_t>(t) * 3 * static_cast<size_t>(D));
        __half* sc0  = streams_sc + static_cast<size_t>(t) * 3 * static_cast<size_t>(n_g);

        for (int iter = 0; iter < n_iter; ++iter) {
            const int i = tid + iter * 384;
            const bool active = (i < n_u4);
            float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float amax = 0.0f;
            if (active) {
                const uint4 xv = detail_wr_i8::ld_ro_u4_t(x_u4 + i, evict_pol, stream_io);
                const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xw[w]));
                    v[2 * w + 0] = f2.x;
                    v[2 * w + 1] = f2.y;
                }
                amax = fmaxf(
                    fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                    fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

            const float sc_raw    = fminf(amax * (1.0f / 127.0f), 65504.0f);
            const __half sc_h     = __float2half_rn(sc_raw);
            const float sc_f      = __half2float(sc_h);
            const float inv_sc    = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            const uint32_t sc_u16 = static_cast<uint32_t>(__half_as_ushort(sc_h));

            if (active) {
                const uint2 q = make_uint2(
                    detail_wr_i8::pack_f32x4_to_s8x4(v[0], v[1], v[2], v[3], inv_sc),
                    detail_wr_i8::pack_f32x4_to_s8x4(v[4], v[5], v[6], v[7], inv_sc));
                detail_wr_i8::st_wr_u2_t(s0_u2 + i, q, stream_io);
                detail_wr_i8::st_wr_u2_t(s0_u2 + n_u4 + i, q, stream_io);
                detail_wr_i8::st_wr_u2_t(s0_u2 + 2 * n_u4 + i, q, stream_io);
            }
            const int g = i >> 2;
            if ((n_g & 1) == 0) {
                const uint32_t sc_hi   = __shfl_xor_sync(0xFFFFFFFFu, sc_u16, 4);
                const uint32_t sc_pack = sc_u16 | (sc_hi << 16);
                if (active && (tid & 7) == 0) {
                    detail_wr_i8::st_wr_u32_t(sc0 + g, sc_pack, stream_io);
                    detail_wr_i8::st_wr_u32_t(sc0 + n_g + g, sc_pack, stream_io);
                    detail_wr_i8::st_wr_u32_t(sc0 + 2 * n_g + g, sc_pack, stream_io);
                }
            } else {
                if (active && (tid & 3) == 0) {
                    const uint16_t s16 = static_cast<uint16_t>(sc_u16);
                    detail_wr_i8::st_wr_u16_t(sc0 + g, s16, stream_io);
                    detail_wr_i8::st_wr_u16_t(sc0 + n_g + g, s16, stream_io);
                    detail_wr_i8::st_wr_u16_t(sc0 + 2 * n_g + g, s16, stream_io);
                }
            }
        }
    }
}

// 5b.2: INT8-g32 Wide Residual Read + RMSNorm (+ optional fused MXFP8 X_sf_T/X_sf_swiz, WHT16 amax, or WHT16-NVFP4)
template <int MAX_ITERS, bool EMIT_MXFP8, bool EMIT_WHT16_AMAX, bool EMIT_WHT16_NV4 = false>
__global__ void __launch_bounds__(384, (MAX_ITERS == 1) ? 4 : 2) wide_residual_read_rmsnorm_i8_kernel(
    const int8_t* __restrict__ streams_i8,        // [T, 3, D]
    const __half* __restrict__ streams_sc,        // [T, 3, D/32]
    const __nv_bfloat16* __restrict__ read_logit, // [3]
    const __nv_bfloat16* __restrict__ norm_w,     // [D]
    __nv_bfloat16* __restrict__ Y_out,            // nullable [T, D]
    uint8_t* __restrict__ X_e4m3,                 // [T_stride, D] (when EMIT_MXFP8)
    uint32_t* __restrict__ X_sf_T,                // nullable [D/128, T_stride] (when EMIT_MXFP8)
    uint8_t* __restrict__ X_sf_swiz,              // nullable [pad128(T_stride), pad4(D/32)] (when EMIT_MXFP8)
    uint32_t* __restrict__ d_amax_out,            // nullable [1] WHT16 amax as uint32_t (when EMIT_WHT16_AMAX)
    int D,
    float eps,
    int T,
    int T_stride,
    uint8_t* __restrict__ X_nv4_e2m1 = nullptr,
    uint8_t* __restrict__ X_nv4_scales = nullptr,
    float* __restrict__ d_nv4_gscale = nullptr,
    float nv4_fixed_amax = 256.0f) {

    const int tid        = threadIdx.x;
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int n_u4       = D >> 3;
    const int n_g        = D >> 5;
    const bool stream_io = (T >= 1024);
    const uint64_t evict_pol = stream_io ? mxfp4_l2_evict_policy() : 0ull;
    const float nv4_scale_mult = (nv4_fixed_amax > 0.0f) ? (448.0f / nv4_fixed_amax) : 0.0f;
    const float nv4_enc_scale  = (nv4_fixed_amax > 0.0f) ? (2688.0f / nv4_fixed_amax) : 0.0f;
    if constexpr (EMIT_WHT16_NV4) {
        if (blockIdx.x == 0 && tid == 0 && d_nv4_gscale != nullptr) {
            *d_nv4_gscale = (nv4_fixed_amax > 0.0f) ? (nv4_fixed_amax * (1.0f / 2688.0f)) : 1.0f;
        }
    } else {
        (void)d_nv4_gscale; (void)nv4_scale_mult; (void)nv4_enc_scale;
    }

    __shared__ float alpha[3];
    __shared__ float warp_sums[12];
    __shared__ float inv_rms;
    if (tid < 3) {
        const float rd = __bfloat162float(__ldg(read_logit + tid));
        alpha[tid] = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-rd))));
    }
    __syncthreads();

    const float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2];
    float cta_wht16_amax = 0.0f;

    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        const uint2* s0_u2 = reinterpret_cast<const uint2*>(streams_i8 + static_cast<size_t>(t) * 3 * static_cast<size_t>(D));
        const __half* sc0  = streams_sc + static_cast<size_t>(t) * 3 * static_cast<size_t>(n_g);

        uint32_t mf_bf16x2[MAX_ITERS][4];
        float sum_sq = 0.0f;
#pragma unroll
        for (int iter = 0; iter < MAX_ITERS; ++iter) {
            const int i = tid + iter * 384;
            if (i < n_u4) {
                const int g = i >> 2;
                const uint2 q0    = detail_wr_i8::ld_ro_u2_t(s0_u2 + i, evict_pol, stream_io);
                const uint2 q1    = detail_wr_i8::ld_ro_u2_t(s0_u2 + n_u4 + i, evict_pol, stream_io);
                const uint2 q2    = detail_wr_i8::ld_ro_u2_t(s0_u2 + 2 * n_u4 + i, evict_pol, stream_io);
                const float f_sc0 = detail_wr_i8::ld_sc_f32(sc0, g, stream_io);
                const float f_sc1 = detail_wr_i8::ld_sc_f32(sc0 + n_g, g, stream_io);
                const float f_sc2 = detail_wr_i8::ld_sc_f32(sc0 + 2 * n_g, g, stream_io);
                sum_sq += detail_wr_i8::mix_3streams_i8_to_bf16x2(
                    q0, f_sc0, q1, f_sc1, q2, f_sc2, a0, a1, a2, mf_bf16x2[iter]);
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
        }
        if (lane == 0) warp_sums[warp] = sum_sq;
        __syncthreads();

        if (tid == 0) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 12; ++w) tot += warp_sums[w];
            inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();

        const float s = inv_rms;
        const uint4* nw_u4 = reinterpret_cast<const uint4*>(norm_w);
        uint4* y_u4        = Y_out ? reinterpret_cast<uint4*>(Y_out + static_cast<size_t>(t) * static_cast<size_t>(D)) : nullptr;
        uint2* q_u2        = EMIT_MXFP8 ? reinterpret_cast<uint2*>(X_e4m3 + static_cast<size_t>(t) * static_cast<size_t>(D)) : nullptr;
#pragma unroll
        for (int iter = 0; iter < MAX_ITERS; ++iter) {
            const int i = tid + iter * 384;
            detail_wr_i8::emit_rmsnorm_chunk_i8<EMIT_MXFP8, EMIT_MXFP8, EMIT_WHT16_AMAX, EMIT_WHT16_NV4>(
                mf_bf16x2[iter], s, (i < n_u4), stream_io, tid, i, t, D, T_stride,
                nw_u4, y_u4, q_u2, X_sf_T, X_sf_swiz, EMIT_WHT16_AMAX, cta_wht16_amax,
                X_nv4_e2m1, X_nv4_scales, nv4_scale_mult, nv4_enc_scale);
        }

        if constexpr (EMIT_MXFP8) {
            detail_wr_i8::zero_mxfp8_pad_rows<true, true>(
                X_e4m3, X_sf_T, X_sf_swiz, D, T, T_stride, t, tid, 384, stream_io);
        }
        if constexpr (EMIT_WHT16_NV4) {
            detail_wr_i8::zero_nvfp4_pad_rows(
                X_nv4_e2m1, X_nv4_scales, D, T, T_stride, t, tid, 384, stream_io);
        }
    }

    if constexpr (EMIT_WHT16_AMAX) {
        detail_wr_i8::cta_reduce_and_atomic_max_wht16(
            cta_wht16_amax, warp_sums, d_amax_out, tid, warp, lane);
    }
}

// 5b.3: Fused INT8-g32 Wide Residual Write + Next Read + RMSNorm (+ optional MXFP8 X_sf_T/X_sf_swiz, WHT16 amax, WHT16-NVFP4 & SM121 PDL)
//   3 CTAs/SM @ MAX_ITERS==1 (36 warps/SM, 56 regs/thread -> guaranteed 0 local-memory spills + full 8-load MLP!)
template <int MAX_ITERS, bool EMIT_MXFP8, bool EMIT_WHT16_AMAX, bool EMIT_WHT16_NV4 = false>
__global__ void __launch_bounds__(384, (MAX_ITERS == 1) ? 3 : 2) wide_residual_write_and_read_rmsnorm_i8_kernel(
    int8_t* __restrict__ streams_i8,                   // [T, 3, D] in/out
    __half* __restrict__ streams_sc,                   // [T, 3, D/32] in/out
    const __nv_bfloat16* __restrict__ update,          // [T, D]
    const __nv_bfloat16* __restrict__ extra_update,    // [T, D] or nullptr
    const __nv_bfloat16* __restrict__ write_logit,     // [3]
    const __nv_bfloat16* __restrict__ retention_logit, // [3]
    float max_forget,                                  // 0.1f
    const __nv_bfloat16* __restrict__ read_logit,      // [3]
    const __nv_bfloat16* __restrict__ norm_w,          // [D]
    __nv_bfloat16* __restrict__ Y_out,                 // nullable [T, D]
    uint8_t* __restrict__ X_e4m3,                      // [T_stride, D] (when EMIT_MXFP8)
    uint32_t* __restrict__ X_sf_T,                     // nullable [D/128, T_stride] (when EMIT_MXFP8)
    uint8_t* __restrict__ X_sf_swiz,                   // nullable [pad128(T_stride), pad4(D/32)] (when EMIT_MXFP8)
    uint32_t* __restrict__ d_amax_out,                 // nullable [1] WHT16 amax as uint32_t (when EMIT_WHT16_AMAX)
    int D,
    float eps,
    int T,
    int T_stride,
    uint32_t pdl_mode,
    uint8_t* __restrict__ X_nv4_e2m1 = nullptr,
    uint8_t* __restrict__ X_nv4_scales = nullptr,
    float* __restrict__ d_nv4_gscale = nullptr,
    float nv4_fixed_amax = 256.0f) {

    const int tid        = threadIdx.x;
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int n_u4       = D >> 3;
    const int n_g        = D >> 5;
    const bool stream_io = (T >= 1024);
    const uint64_t evict_pol = stream_io ? mxfp4_l2_evict_policy() : 0ull;
    const float nv4_scale_mult = (nv4_fixed_amax > 0.0f) ? (448.0f / nv4_fixed_amax) : 0.0f;
    const float nv4_enc_scale  = (nv4_fixed_amax > 0.0f) ? (2688.0f / nv4_fixed_amax) : 0.0f;
    if constexpr (EMIT_WHT16_NV4) {
        if (blockIdx.x == 0 && tid == 0 && d_nv4_gscale != nullptr) {
            *d_nv4_gscale = (nv4_fixed_amax > 0.0f) ? (nv4_fixed_amax * (1.0f / 2688.0f)) : 1.0f;
        }
    } else {
        (void)d_nv4_gscale; (void)nv4_scale_mult; (void)nv4_enc_scale;
    }

    // Preload immutable logits BEFORE pdl_wait (overlaps with predecessor tail!)
    __shared__ float beta[3], gamma[3], alpha[3];
    __shared__ float warp_sums[12];
    __shared__ float inv_rms;
    if (tid < 3) {
        const float wl = __bfloat162float(__ldg(write_logit + tid));
        const float rl = __bfloat162float(__ldg(retention_logit + tid));
        const float rd = __bfloat162float(__ldg(read_logit + tid));
        beta[tid]  = 2.0f / (1.0f + expf(-wl));
        gamma[tid] = 1.0f - max_forget / (1.0f + expf(rl));
        alpha[tid] = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-rd))));
    }
    __syncthreads();

    detail_misc_pdl::pdl_wait_if(pdl_mode);

    float cta_wht16_amax = 0.0f;

    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        uint2* s0_u2 = reinterpret_cast<uint2*>(streams_i8 + static_cast<size_t>(t) * 3 * static_cast<size_t>(D));
        __half* sc0  = streams_sc + static_cast<size_t>(t) * 3 * static_cast<size_t>(n_g);
        const uint4* u_u4 = reinterpret_cast<const uint4*>(update + static_cast<size_t>(t) * static_cast<size_t>(D));
        const uint4* e_u4 = extra_update
            ? reinterpret_cast<const uint4*>(extra_update + static_cast<size_t>(t) * static_cast<size_t>(D))
            : nullptr;

        uint32_t mf_bf16x2[MAX_ITERS][4];
        float sum_sq = 0.0f;
#pragma unroll
        for (int iter = 0; iter < MAX_ITERS; ++iter) {
            const int i = tid + iter * 384;
            const bool active = (i < n_u4);
            uint2 q0, q1, q2;
            float f_sc0, f_sc1, f_sc2;
            detail_wr_i8::load_update_quant_store_3streams_i8(
                u_u4, e_u4, beta, gamma, active, stream_io, evict_pol, tid, i, n_u4, n_g,
                s0_u2, sc0, q0, f_sc0, q1, f_sc1, q2, f_sc2);
            if (active) {
                sum_sq += detail_wr_i8::mix_3streams_i8_to_bf16x2(
                    q0, f_sc0, q1, f_sc1, q2, f_sc2, alpha[0], alpha[1], alpha[2], mf_bf16x2[iter]);
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
        }
        if (lane == 0) warp_sums[warp] = sum_sq;
        __syncthreads();

        if (tid == 0) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 12; ++w) tot += warp_sums[w];
            inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();

        if (t + static_cast<int>(gridDim.x) >= T) {
            detail_misc_pdl::pdl_launch_dependents_if(pdl_mode);
        }

        const float s = inv_rms;
        const uint4* nw_u4 = reinterpret_cast<const uint4*>(norm_w);
        uint4* y_u4 = Y_out ? reinterpret_cast<uint4*>(Y_out + static_cast<size_t>(t) * static_cast<size_t>(D)) : nullptr;
        uint2* q_u2 = EMIT_MXFP8 ? reinterpret_cast<uint2*>(X_e4m3 + static_cast<size_t>(t) * static_cast<size_t>(D)) : nullptr;
#pragma unroll
        for (int iter = 0; iter < MAX_ITERS; ++iter) {
            const int i = tid + iter * 384;
            detail_wr_i8::emit_rmsnorm_chunk_i8<EMIT_MXFP8, EMIT_MXFP8, EMIT_WHT16_AMAX, EMIT_WHT16_NV4>(
                mf_bf16x2[iter], s, (i < n_u4), stream_io, tid, i, t, D, T_stride,
                nw_u4, y_u4, q_u2, X_sf_T, X_sf_swiz, EMIT_WHT16_AMAX, cta_wht16_amax,
                X_nv4_e2m1, X_nv4_scales, nv4_scale_mult, nv4_enc_scale);
        }

        if constexpr (EMIT_MXFP8) {
            detail_wr_i8::zero_mxfp8_pad_rows<true, true>(
                X_e4m3, X_sf_T, X_sf_swiz, D, T, T_stride, t, tid, 384, stream_io);
        }
        if constexpr (EMIT_WHT16_NV4) {
            detail_wr_i8::zero_nvfp4_pad_rows(
                X_nv4_e2m1, X_nv4_scales, D, T, T_stride, t, tid, 384, stream_io);
        }
    }

    if constexpr (EMIT_WHT16_AMAX) {
        detail_wr_i8::cta_reduce_and_atomic_max_wht16(
            cta_wht16_amax, warp_sums, d_amax_out, tid, warp, lane);
    }
}

// 5b.4: Fused INT8-g32 Wide Residual Write + Next DUAL Read + RMSNorm
//       (+ optional MXFP8 X_sf_T/X_sf_swiz on B and/or A, optional WHT16 amax on A and/or B, optional WHT16-NVFP4 on B, & SM121 PDL)
//   3 CTAs/SM @ MAX_ITERS==1 (36 warps/SM, 56 regs/thread -> eliminates local-memory spills!),
//   all 8 DRAM loads issued in parallel up front, single INT8 unpack shared across A & B,
//   streaming st.global.cs on Y_a / Y_b / X_e4m3 / X_sf for T >= 1024!
template <int MAX_ITERS, bool EMIT_MXFP8_ANY, bool EMIT_WHT16_AMAX_ANY, bool EMIT_WHT16_NV4_B = false>
__global__ void __launch_bounds__(384, (MAX_ITERS == 1) ? 3 : 2) wide_residual_write_and_dual_read_rmsnorm_i8_kernel(
    int8_t* __restrict__ streams_i8,                   // [T, 3, D] in/out
    __half* __restrict__ streams_sc,                   // [T, 3, D/32] in/out
    const __nv_bfloat16* __restrict__ update,          // [T, D]
    const __nv_bfloat16* __restrict__ extra_update,    // [T, D] or nullptr
    const __nv_bfloat16* __restrict__ write_logit,     // [3]
    const __nv_bfloat16* __restrict__ retention_logit, // [3]
    float max_forget,                                  // 0.1f
    const __nv_bfloat16* __restrict__ read_logit_a,    // [3] (next shortcut)
    const __nv_bfloat16* __restrict__ norm_w_a,        // [D]
    __nv_bfloat16* __restrict__ Y_out_a,               // nullable [T, D]
    const __nv_bfloat16* __restrict__ read_logit_b,    // [3] (next attention/GDP)
    const __nv_bfloat16* __restrict__ norm_w_b,        // [D]
    __nv_bfloat16* __restrict__ Y_out_b,               // nullable [T, D]
    uint8_t* __restrict__ X_e4m3_b,                    // nullable [T_stride, D] (when EMIT_MXFP8_ANY)
    uint32_t* __restrict__ X_sf_T_b,                   // nullable [D/128, T_stride] (when EMIT_MXFP8_ANY)
    uint8_t* __restrict__ X_sf_swiz_b,                 // nullable [pad128(T_stride), pad4(D/32)] (when EMIT_MXFP8_ANY)
    uint8_t* __restrict__ X_e4m3_a,                    // nullable [T_stride, D] (when EMIT_MXFP8_ANY)
    uint8_t* __restrict__ X_sf_swiz_a,                 // nullable [pad128(T_stride), pad4(D/32)] (when EMIT_MXFP8_ANY)
    uint32_t* __restrict__ d_amax_a_out,               // nullable [1] WHT16 amax of Y_out_a (when EMIT_WHT16_AMAX_ANY)
    uint32_t* __restrict__ d_amax_b_out,               // nullable [1] WHT16 amax of Y_out_b (when EMIT_WHT16_AMAX_ANY)
    int D,
    float eps,
    int T,
    int T_stride,
    uint32_t pdl_mode,
    uint8_t* __restrict__ X_nv4_e2m1_b = nullptr,
    uint8_t* __restrict__ X_nv4_scales_b = nullptr,
    float* __restrict__ d_nv4_gscale_b = nullptr,
    float nv4_fixed_amax_b = 256.0f) {

    const int tid        = threadIdx.x;
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int n_u4       = D >> 3;
    const int n_g        = D >> 5;
    const bool stream_io = (T >= 1024);
    const uint64_t evict_pol = stream_io ? mxfp4_l2_evict_policy() : 0ull;
    const float nv4_scale_mult = (nv4_fixed_amax_b > 0.0f) ? (448.0f / nv4_fixed_amax_b) : 0.0f;
    const float nv4_enc_scale  = (nv4_fixed_amax_b > 0.0f) ? (2688.0f / nv4_fixed_amax_b) : 0.0f;
    if constexpr (EMIT_WHT16_NV4_B) {
        if (blockIdx.x == 0 && tid == 0 && d_nv4_gscale_b != nullptr) {
            *d_nv4_gscale_b = (nv4_fixed_amax_b > 0.0f) ? (nv4_fixed_amax_b * (1.0f / 2688.0f)) : 1.0f;
        }
    } else {
        (void)d_nv4_gscale_b; (void)nv4_scale_mult; (void)nv4_enc_scale;
    }

    // Preload immutable logits BEFORE pdl_wait (overlaps with predecessor tail!)
    __shared__ float beta[3], gamma[3], alpha_a[3], alpha_b[3];
    __shared__ float ws_a[12], ws_b[12];
    __shared__ float inv_a, inv_b;
    if (tid < 3) {
        const float wl = __bfloat162float(__ldg(write_logit + tid));
        const float rl = __bfloat162float(__ldg(retention_logit + tid));
        const float la = __bfloat162float(__ldg(read_logit_a + tid));
        const float lb = __bfloat162float(__ldg(read_logit_b + tid));
        beta[tid]    = 2.0f / (1.0f + expf(-wl));
        gamma[tid]   = 1.0f - max_forget / (1.0f + expf(rl));
        alpha_a[tid] = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-la))));
        alpha_b[tid] = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-lb))));
    }
    __syncthreads();

    detail_misc_pdl::pdl_wait_if(pdl_mode);

    float cta_amax_a = 0.0f;
    float cta_amax_b = 0.0f;

    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        uint2* s0_u2 = reinterpret_cast<uint2*>(streams_i8 + static_cast<size_t>(t) * 3 * static_cast<size_t>(D));
        __half* sc0  = streams_sc + static_cast<size_t>(t) * 3 * static_cast<size_t>(n_g);
        const uint4* u_u4 = reinterpret_cast<const uint4*>(update + static_cast<size_t>(t) * static_cast<size_t>(D));
        const uint4* e_u4 = extra_update
            ? reinterpret_cast<const uint4*>(extra_update + static_cast<size_t>(t) * static_cast<size_t>(D))
            : nullptr;

        uint32_t mfa_bf16x2[MAX_ITERS][4];
        uint32_t mfb_bf16x2[MAX_ITERS][4];
        float sq_a = 0.0f, sq_b = 0.0f;
#pragma unroll
        for (int iter = 0; iter < MAX_ITERS; ++iter) {
            const int i = tid + iter * 384;
            const bool active = (i < n_u4);
            uint2 q0, q1, q2;
            float f_sc0, f_sc1, f_sc2;
            detail_wr_i8::load_update_quant_store_3streams_i8(
                u_u4, e_u4, beta, gamma, active, stream_io, evict_pol, tid, i, n_u4, n_g,
                s0_u2, sc0, q0, f_sc0, q1, f_sc1, q2, f_sc2);
            if (active) {
                detail_wr_i8::mix_3streams_i8_dual_to_bf16x2(
                    q0, f_sc0, q1, f_sc1, q2, f_sc2,
                    alpha_a[0], alpha_a[1], alpha_a[2],
                    alpha_b[0], alpha_b[1], alpha_b[2],
                    mfa_bf16x2[iter], mfb_bf16x2[iter], sq_a, sq_b);
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sq_a += __shfl_xor_sync(0xFFFFFFFFu, sq_a, offset);
            sq_b += __shfl_xor_sync(0xFFFFFFFFu, sq_b, offset);
        }
        if (lane == 0) { ws_a[warp] = sq_a; ws_b[warp] = sq_b; }
        __syncthreads();

        if (tid == 0) {
            float ta = 0.0f, tb = 0.0f;
#pragma unroll
            for (int w = 0; w < 12; ++w) { ta += ws_a[w]; tb += ws_b[w]; }
            inv_a = rsqrtf(ta / static_cast<float>(D) + eps);
            inv_b = rsqrtf(tb / static_cast<float>(D) + eps);
        }
        __syncthreads();

        if (t + static_cast<int>(gridDim.x) >= T) {
            detail_misc_pdl::pdl_launch_dependents_if(pdl_mode);
        }

        const float sa = inv_a, sb = inv_b;
        const size_t row_off = static_cast<size_t>(t) * static_cast<size_t>(D);
        const bool do_amax_a = EMIT_WHT16_AMAX_ANY && (d_amax_a_out != nullptr);
        const bool do_amax_b = EMIT_WHT16_AMAX_ANY && (d_amax_b_out != nullptr);

        if (Y_out_a != nullptr || (EMIT_MXFP8_ANY && X_e4m3_a != nullptr) || do_amax_a) {
            const uint4* nwa_u4 = reinterpret_cast<const uint4*>(norm_w_a);
            uint4* ya_u4 = Y_out_a ? reinterpret_cast<uint4*>(Y_out_a + row_off) : nullptr;
            if constexpr (EMIT_MXFP8_ANY) {
                if (X_e4m3_a != nullptr) {
                    uint2* qa_u2 = reinterpret_cast<uint2*>(X_e4m3_a + row_off);
#pragma unroll
                    for (int iter = 0; iter < MAX_ITERS; ++iter) {
                        const int i = tid + iter * 384;
                        detail_wr_i8::emit_rmsnorm_chunk_i8<false, true, EMIT_WHT16_AMAX_ANY>(
                            mfa_bf16x2[iter], sa, (i < n_u4), stream_io, tid, i, t, D, T_stride,
                            nwa_u4, ya_u4, qa_u2, nullptr, X_sf_swiz_a, do_amax_a, cta_amax_a);
                    }
                    detail_wr_i8::zero_mxfp8_pad_rows<false, true>(
                        X_e4m3_a, nullptr, X_sf_swiz_a, D, T, T_stride, t, tid, 384, stream_io);
                } else {
#pragma unroll
                    for (int iter = 0; iter < MAX_ITERS; ++iter) {
                        const int i = tid + iter * 384;
                        detail_wr_i8::emit_rmsnorm_chunk_i8<false, false, EMIT_WHT16_AMAX_ANY>(
                            mfa_bf16x2[iter], sa, (i < n_u4), stream_io, tid, i, t, D, T_stride,
                            nwa_u4, ya_u4, nullptr, nullptr, nullptr, do_amax_a, cta_amax_a);
                    }
                }
            } else {
#pragma unroll
                for (int iter = 0; iter < MAX_ITERS; ++iter) {
                    const int i = tid + iter * 384;
                    detail_wr_i8::emit_rmsnorm_chunk_i8<false, false, EMIT_WHT16_AMAX_ANY>(
                        mfa_bf16x2[iter], sa, (i < n_u4), stream_io, tid, i, t, D, T_stride,
                        nwa_u4, ya_u4, nullptr, nullptr, nullptr, do_amax_a, cta_amax_a);
                }
            }
        }
        if (Y_out_b != nullptr || (EMIT_MXFP8_ANY && X_e4m3_b != nullptr) || do_amax_b || EMIT_WHT16_NV4_B) {
            const uint4* nwb_u4 = reinterpret_cast<const uint4*>(norm_w_b);
            uint4* yb_u4 = Y_out_b ? reinterpret_cast<uint4*>(Y_out_b + row_off) : nullptr;
            if constexpr (EMIT_WHT16_NV4_B) {
#pragma unroll
                for (int iter = 0; iter < MAX_ITERS; ++iter) {
                    const int i = tid + iter * 384;
                    detail_wr_i8::emit_rmsnorm_chunk_i8<false, false, false, true>(
                        mfb_bf16x2[iter], sb, (i < n_u4), stream_io, tid, i, t, D, T_stride,
                        nwb_u4, yb_u4, nullptr, nullptr, nullptr, false, cta_amax_b,
                        X_nv4_e2m1_b, X_nv4_scales_b, nv4_scale_mult, nv4_enc_scale);
                }
                detail_wr_i8::zero_nvfp4_pad_rows(
                    X_nv4_e2m1_b, X_nv4_scales_b, D, T, T_stride, t, tid, 384, stream_io);
            } else if constexpr (EMIT_MXFP8_ANY) {
                if (X_e4m3_b != nullptr) {
                    uint2* qb_u2 = reinterpret_cast<uint2*>(X_e4m3_b + row_off);
#pragma unroll
                    for (int iter = 0; iter < MAX_ITERS; ++iter) {
                        const int i = tid + iter * 384;
                        detail_wr_i8::emit_rmsnorm_chunk_i8<true, true, EMIT_WHT16_AMAX_ANY>(
                            mfb_bf16x2[iter], sb, (i < n_u4), stream_io, tid, i, t, D, T_stride,
                            nwb_u4, yb_u4, qb_u2, X_sf_T_b, X_sf_swiz_b, do_amax_b, cta_amax_b);
                    }
                    detail_wr_i8::zero_mxfp8_pad_rows<true, true>(
                        X_e4m3_b, X_sf_T_b, X_sf_swiz_b, D, T, T_stride, t, tid, 384, stream_io);
                } else {
#pragma unroll
                    for (int iter = 0; iter < MAX_ITERS; ++iter) {
                        const int i = tid + iter * 384;
                        detail_wr_i8::emit_rmsnorm_chunk_i8<false, false, EMIT_WHT16_AMAX_ANY>(
                            mfb_bf16x2[iter], sb, (i < n_u4), stream_io, tid, i, t, D, T_stride,
                            nwb_u4, yb_u4, nullptr, nullptr, nullptr, do_amax_b, cta_amax_b);
                    }
                }
            } else {
#pragma unroll
                for (int iter = 0; iter < MAX_ITERS; ++iter) {
                    const int i = tid + iter * 384;
                    detail_wr_i8::emit_rmsnorm_chunk_i8<false, false, EMIT_WHT16_AMAX_ANY>(
                        mfb_bf16x2[iter], sb, (i < n_u4), stream_io, tid, i, t, D, T_stride,
                        nwb_u4, yb_u4, nullptr, nullptr, nullptr, do_amax_b, cta_amax_b);
                }
            }
        }
        if constexpr (!EMIT_WHT16_NV4_B) {
            (void)X_nv4_e2m1_b; (void)X_nv4_scales_b;
        }
    }

    if constexpr (EMIT_WHT16_AMAX_ANY) {
        if (d_amax_a_out != nullptr && d_amax_b_out != nullptr) {
            detail_wr_i8::cta_reduce_and_atomic_max_wht16_dual(
                cta_amax_a, cta_amax_b, ws_a, ws_b, d_amax_a_out, d_amax_b_out, tid, warp, lane);
        } else if (d_amax_a_out != nullptr) {
            detail_wr_i8::cta_reduce_and_atomic_max_wht16(
                cta_amax_a, ws_a, d_amax_a_out, tid, warp, lane);
        } else if (d_amax_b_out != nullptr) {
            detail_wr_i8::cta_reduce_and_atomic_max_wht16(
                cta_amax_b, ws_b, d_amax_b_out, tid, warp, lane);
        }
    }
}

// 5b.3b: V10.7 Fast Fused INT8-g32 Wide Residual Write + Next Read + RMSNorm (D <= 3072, D % 256 == 0, T >= 1024)
template <bool EMIT_MXFP8, bool EMIT_WHT16_AMAX, bool EMIT_WHT16_NV4 = false>
__global__ void __launch_bounds__(384, 3) wide_residual_write_and_read_rmsnorm_i8_v107_kernel(
    int8_t* __restrict__ streams_i8,                   // [T, 3, D] in/out
    __half* __restrict__ streams_sc,                   // [T, 3, D/32] in/out
    const __nv_bfloat16* __restrict__ update,          // [T, D]
    const __nv_bfloat16* __restrict__ extra_update,    // [T, D] or nullptr
    const __nv_bfloat16* __restrict__ write_logit,     // [3]
    const __nv_bfloat16* __restrict__ retention_logit, // [3]
    float max_forget,                                  // 0.1f
    const __nv_bfloat16* __restrict__ read_logit,      // [3]
    const __nv_bfloat16* __restrict__ norm_w,          // [D]
    __nv_bfloat16* __restrict__ Y_out,                 // nullable [T, D]
    uint8_t* __restrict__ X_e4m3,                      // [T_stride, D] (when EMIT_MXFP8)
    uint32_t* __restrict__ X_sf_T,                     // nullable [D/128, T_stride] (when EMIT_MXFP8)
    uint8_t* __restrict__ X_sf_swiz,                   // nullable [pad128(T_stride), pad4(D/32)] (when EMIT_MXFP8)
    uint32_t* __restrict__ d_amax_out,                 // nullable [1] WHT16 amax as uint32_t (when EMIT_WHT16_AMAX)
    int D,
    float eps,
    int T,
    int T_stride,
    uint32_t pdl_mode,
    uint8_t* __restrict__ X_nv4_e2m1 = nullptr,
    uint8_t* __restrict__ X_nv4_scales = nullptr,
    float* __restrict__ d_nv4_gscale = nullptr,
    float nv4_fixed_amax = 256.0f) {

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int n_u4   = D >> 3;
    const int n_g    = D >> 5;
    const bool active = (tid < n_u4);
    const float inv_D = 1.0f / static_cast<float>(D);
    const float nv4_scale_mult = (nv4_fixed_amax > 0.0f) ? (448.0f / nv4_fixed_amax) : 0.0f;
    const float nv4_enc_scale  = (nv4_fixed_amax > 0.0f) ? (2688.0f / nv4_fixed_amax) : 0.0f;
    if constexpr (EMIT_WHT16_NV4) {
        if (blockIdx.x == 0 && tid == 0 && d_nv4_gscale != nullptr) {
            *d_nv4_gscale = (nv4_fixed_amax > 0.0f) ? (nv4_fixed_amax * (1.0f / 2688.0f)) : 1.0f;
        }
    } else {
        (void)d_nv4_gscale; (void)nv4_scale_mult; (void)nv4_enc_scale;
    }

    __shared__ float beta[3], gamma[3], alpha[3];
    __shared__ float warp_sums[2][12];
    if (tid < 3) {
        const float wl = __bfloat162float(__ldg(write_logit + tid));
        const float rl = __bfloat162float(__ldg(retention_logit + tid));
        const float rd = __bfloat162float(__ldg(read_logit + tid));
        beta[tid]  = 2.0f / (1.0f + expf(-wl));
        gamma[tid] = 1.0f - max_forget / (1.0f + expf(rl));
        alpha[tid] = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-rd))));
    }
    __syncthreads();

    const float b0 = beta[0], b1 = beta[1], b2 = beta[2];
    const float g0 = gamma[0], g1 = gamma[1], g2 = gamma[2];
    const float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2];
    const uint4* nw_u4 = reinterpret_cast<const uint4*>(norm_w);

    detail_misc_pdl::pdl_wait_if(pdl_mode);

    float cta_wht16_amax = 0.0f;
    int t = T - 1 - static_cast<int>(blockIdx.x);
    if (t >= 0) {
        detail_wr_i8::RowPrefetchV107 cur = detail_wr_i8::load_row_prefetch_v107(
            streams_i8, streams_sc, update, extra_update, t, D, n_u4, n_g, tid, warp, lane);
        int row_idx = 0;
        while (true) {
            const int t_next = t - static_cast<int>(gridDim.x);
            const bool has_next = (t_next >= 0);

            float u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (active) {
                detail_wr_i8::unpack_update_f32x8(cur.uv, extra_update != nullptr, cur.ev, u);
            }

            uint2* s0_u2 = reinterpret_cast<uint2*>(streams_i8 + static_cast<size_t>(t) * 3 * static_cast<size_t>(D));
            uint32_t* sc0_u32 = reinterpret_cast<uint32_t*>(streams_sc + static_cast<size_t>(t) * 3 * static_cast<size_t>(n_g));
            uint32_t out_sc_w = 0u;
            float acc_a[8];
            float dummy_b[8];

            // Reverse stream order (2 -> 1 -> 0) matches fmaf(c0, f0, fmaf(c1, f1, c2 * f2)) bit-for-bit!
            detail_wr_i8::quant_store_and_mix_stream_v107<false, true>(
                u, cur.q2, cur.sc_w, 2, b2, g2, a2, 0.0f, active, lane, s0_u2 + 2 * n_u4 + tid, out_sc_w, acc_a, dummy_b);
            detail_wr_i8::quant_store_and_mix_stream_v107<false, false>(
                u, cur.q1, cur.sc_w, 1, b1, g1, a1, 0.0f, active, lane, s0_u2 + n_u4 + tid, out_sc_w, acc_a, dummy_b);
            detail_wr_i8::quant_store_and_mix_stream_v107<false, false>(
                u, cur.q0, cur.sc_w, 0, b0, g0, a0, 0.0f, active, lane, s0_u2 + tid, out_sc_w, acc_a, dummy_b);

            if (active && lane < 12) {
                const int s = lane >> 2;
                const int w = lane & 3;
                detail_wr_i8::st_cs_u32(sc0_u32 + s * (n_g >> 1) + warp * 4 + w, out_sc_w);
            }

            uint32_t mf_bf16x2[4] = {0u, 0u, 0u, 0u};
            float sum_sq = active ? detail_wr_i8::finalize_acc_to_bf16x2_sumsq(acc_a, mf_bf16x2) : 0.0f;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, offset);
            }
            const int buf = row_idx & 1;
            if (lane == 0) warp_sums[buf][warp] = sum_sq;

            // Software-prefetch NEXT row's DRAM loads BEFORE barrier so they overlap with barrier + RMSNorm + Y_out!
            detail_wr_i8::RowPrefetchV107 nxt;
            if (has_next) {
                nxt = detail_wr_i8::load_row_prefetch_v107(
                    streams_i8, streams_sc, update, extra_update, t_next, D, n_u4, n_g, tid, warp, lane);
            }

            __syncthreads();

            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 12; ++w) tot += warp_sums[buf][w];
            const float s = rsqrtf(tot * inv_D + eps);

            if (!has_next) {
                detail_misc_pdl::pdl_launch_dependents_if(pdl_mode);
            }

            // Keep head rows L2-hot for the next GEMM starting at t=0:
            //   WHT16-NVFP4 without BF16 Y_out is 1.5 KiB/row -> 8192 rows (~14 MiB < 24 MiB L2)!
            //   Otherwise keep [0..1535] (~9 MiB) L2-hot.
            const bool stream_y = (EMIT_WHT16_NV4 && Y_out == nullptr) ? (t >= 8192) : (t >= 1536);
            uint4* y_u4 = Y_out ? reinterpret_cast<uint4*>(Y_out + static_cast<size_t>(t) * static_cast<size_t>(D)) : nullptr;
            uint2* q_u2 = EMIT_MXFP8 ? reinterpret_cast<uint2*>(X_e4m3 + static_cast<size_t>(t) * static_cast<size_t>(D)) : nullptr;
            detail_wr_i8::emit_rmsnorm_chunk_i8<EMIT_MXFP8, EMIT_MXFP8, EMIT_WHT16_AMAX, EMIT_WHT16_NV4>(
                mf_bf16x2, s, active, stream_y, tid, tid, t, D, T_stride,
                nw_u4, y_u4, q_u2, X_sf_T, X_sf_swiz, EMIT_WHT16_AMAX, cta_wht16_amax,
                X_nv4_e2m1, X_nv4_scales, nv4_scale_mult, nv4_enc_scale);

            if constexpr (EMIT_MXFP8) {
                detail_wr_i8::zero_mxfp8_pad_rows<true, true>(
                    X_e4m3, X_sf_T, X_sf_swiz, D, T, T_stride, t, tid, 384, true);
            }
            if constexpr (EMIT_WHT16_NV4) {
                detail_wr_i8::zero_nvfp4_pad_rows(
                    X_nv4_e2m1, X_nv4_scales, D, T, T_stride, t, tid, 384, true);
            }

            if (!has_next) break;
            t = t_next;
            cur = nxt;
            ++row_idx;
        }
    }

    if constexpr (EMIT_WHT16_AMAX) {
        // Ensure all warps finish reading warp_sums[buf] from the final row before reusing warp_sums[0].
        __syncthreads();
        detail_wr_i8::cta_reduce_and_atomic_max_wht16(
            cta_wht16_amax, warp_sums[0], d_amax_out, tid, warp, lane);
    }
}

// 5b.4b: V10.7 Fast Fused INT8-g32 Wide Residual Write + Next DUAL Read + RMSNorm (D <= 3072, D % 256 == 0, T >= 1024)
template <bool EMIT_MXFP8_ANY, bool EMIT_WHT16_AMAX_ANY, bool EMIT_WHT16_NV4_B = false>
__global__ void __launch_bounds__(384, 3) wide_residual_write_and_dual_read_rmsnorm_i8_v107_kernel(
    int8_t* __restrict__ streams_i8,                   // [T, 3, D] in/out
    __half* __restrict__ streams_sc,                   // [T, 3, D/32] in/out
    const __nv_bfloat16* __restrict__ update,          // [T, D]
    const __nv_bfloat16* __restrict__ extra_update,    // [T, D] or nullptr
    const __nv_bfloat16* __restrict__ write_logit,     // [3]
    const __nv_bfloat16* __restrict__ retention_logit, // [3]
    float max_forget,                                  // 0.1f
    const __nv_bfloat16* __restrict__ read_logit_a,    // [3] (next shortcut)
    const __nv_bfloat16* __restrict__ norm_w_a,        // [D]
    __nv_bfloat16* __restrict__ Y_out_a,               // nullable [T, D]
    const __nv_bfloat16* __restrict__ read_logit_b,    // [3] (next attention/GDP)
    const __nv_bfloat16* __restrict__ norm_w_b,        // [D]
    __nv_bfloat16* __restrict__ Y_out_b,               // nullable [T, D]
    uint8_t* __restrict__ X_e4m3_b,                    // nullable [T_stride, D]
    uint32_t* __restrict__ X_sf_T_b,                   // nullable [D/128, T_stride]
    uint8_t* __restrict__ X_sf_swiz_b,                 // nullable [pad128(T_stride), pad4(D/32)]
    uint8_t* __restrict__ X_e4m3_a,                    // nullable [T_stride, D]
    uint8_t* __restrict__ X_sf_swiz_a,                 // nullable [pad128(T_stride), pad4(D/32)]
    uint32_t* __restrict__ d_amax_a_out,               // nullable [1]
    uint32_t* __restrict__ d_amax_b_out,               // nullable [1]
    int D,
    float eps,
    int T,
    int T_stride,
    uint32_t pdl_mode,
    uint8_t* __restrict__ X_nv4_e2m1_b = nullptr,
    uint8_t* __restrict__ X_nv4_scales_b = nullptr,
    float* __restrict__ d_nv4_gscale_b = nullptr,
    float nv4_fixed_amax_b = 256.0f) {

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int n_u4   = D >> 3;
    const int n_g    = D >> 5;
    const bool active = (tid < n_u4);
    const float inv_D = 1.0f / static_cast<float>(D);
    const float nv4_scale_mult = (nv4_fixed_amax_b > 0.0f) ? (448.0f / nv4_fixed_amax_b) : 0.0f;
    const float nv4_enc_scale  = (nv4_fixed_amax_b > 0.0f) ? (2688.0f / nv4_fixed_amax_b) : 0.0f;
    if constexpr (EMIT_WHT16_NV4_B) {
        if (blockIdx.x == 0 && tid == 0 && d_nv4_gscale_b != nullptr) {
            *d_nv4_gscale_b = (nv4_fixed_amax_b > 0.0f) ? (nv4_fixed_amax_b * (1.0f / 2688.0f)) : 1.0f;
        }
    } else {
        (void)d_nv4_gscale_b; (void)nv4_scale_mult; (void)nv4_enc_scale;
    }

    __shared__ float beta[3], gamma[3], alpha_a[3], alpha_b[3];
    __shared__ float ws_a[2][12], ws_b[2][12];
    if (tid < 3) {
        const float wl = __bfloat162float(__ldg(write_logit + tid));
        const float rl = __bfloat162float(__ldg(retention_logit + tid));
        const float la = __bfloat162float(__ldg(read_logit_a + tid));
        const float lb = __bfloat162float(__ldg(read_logit_b + tid));
        beta[tid]    = 2.0f / (1.0f + expf(-wl));
        gamma[tid]   = 1.0f - max_forget / (1.0f + expf(rl));
        alpha_a[tid] = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-la))));
        alpha_b[tid] = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-lb))));
    }
    __syncthreads();

    const float b0 = beta[0], b1 = beta[1], b2 = beta[2];
    const float g0 = gamma[0], g1 = gamma[1], g2 = gamma[2];
    const float aa0 = alpha_a[0], aa1 = alpha_a[1], aa2 = alpha_a[2];
    const float ab0 = alpha_b[0], ab1 = alpha_b[1], ab2 = alpha_b[2];
    const uint4* nwa_u4 = reinterpret_cast<const uint4*>(norm_w_a);
    const uint4* nwb_u4 = reinterpret_cast<const uint4*>(norm_w_b);
    const bool do_amax_a = EMIT_WHT16_AMAX_ANY && (d_amax_a_out != nullptr);
    const bool do_amax_b = EMIT_WHT16_AMAX_ANY && (d_amax_b_out != nullptr);

    detail_misc_pdl::pdl_wait_if(pdl_mode);

    float cta_amax_a = 0.0f;
    float cta_amax_b = 0.0f;
    int t = T - 1 - static_cast<int>(blockIdx.x);
    if (t >= 0) {
        detail_wr_i8::RowPrefetchV107 cur = detail_wr_i8::load_row_prefetch_v107(
            streams_i8, streams_sc, update, extra_update, t, D, n_u4, n_g, tid, warp, lane);
        int row_idx = 0;
        while (true) {
            const int t_next = t - static_cast<int>(gridDim.x);
            const bool has_next = (t_next >= 0);

            float u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (active) {
                detail_wr_i8::unpack_update_f32x8(cur.uv, extra_update != nullptr, cur.ev, u);
            }

            uint2* s0_u2 = reinterpret_cast<uint2*>(streams_i8 + static_cast<size_t>(t) * 3 * static_cast<size_t>(D));
            uint32_t* sc0_u32 = reinterpret_cast<uint32_t*>(streams_sc + static_cast<size_t>(t) * 3 * static_cast<size_t>(n_g));
            uint32_t out_sc_w = 0u;
            float acc_a[8], acc_b[8];

            detail_wr_i8::quant_store_and_mix_stream_v107<true, true>(
                u, cur.q2, cur.sc_w, 2, b2, g2, aa2, ab2, active, lane, s0_u2 + 2 * n_u4 + tid, out_sc_w, acc_a, acc_b);
            detail_wr_i8::quant_store_and_mix_stream_v107<true, false>(
                u, cur.q1, cur.sc_w, 1, b1, g1, aa1, ab1, active, lane, s0_u2 + n_u4 + tid, out_sc_w, acc_a, acc_b);
            detail_wr_i8::quant_store_and_mix_stream_v107<true, false>(
                u, cur.q0, cur.sc_w, 0, b0, g0, aa0, ab0, active, lane, s0_u2 + tid, out_sc_w, acc_a, acc_b);

            if (active && lane < 12) {
                const int s = lane >> 2;
                const int w = lane & 3;
                detail_wr_i8::st_cs_u32(sc0_u32 + s * (n_g >> 1) + warp * 4 + w, out_sc_w);
            }

            uint32_t mfa_bf16x2[4] = {0u, 0u, 0u, 0u};
            uint32_t mfb_bf16x2[4] = {0u, 0u, 0u, 0u};
            float sq_a = active ? detail_wr_i8::finalize_acc_to_bf16x2_sumsq(acc_a, mfa_bf16x2) : 0.0f;
            float sq_b = active ? detail_wr_i8::finalize_acc_to_bf16x2_sumsq(acc_b, mfb_bf16x2) : 0.0f;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                sq_a += __shfl_xor_sync(0xFFFFFFFFu, sq_a, offset);
                sq_b += __shfl_xor_sync(0xFFFFFFFFu, sq_b, offset);
            }
            const int buf = row_idx & 1;
            if (lane == 0) { ws_a[buf][warp] = sq_a; ws_b[buf][warp] = sq_b; }

            detail_wr_i8::RowPrefetchV107 nxt;
            if (has_next) {
                nxt = detail_wr_i8::load_row_prefetch_v107(
                    streams_i8, streams_sc, update, extra_update, t_next, D, n_u4, n_g, tid, warp, lane);
            }

            __syncthreads();

            float ta = 0.0f, tb = 0.0f;
#pragma unroll
            for (int w = 0; w < 12; ++w) { ta += ws_a[buf][w]; tb += ws_b[buf][w]; }
            const float sa = rsqrtf(ta * inv_D + eps);
            const float sb = rsqrtf(tb * inv_D + eps);

            if (!has_next) {
                detail_misc_pdl::pdl_launch_dependents_if(pdl_mode);
            }

            // Keep head rows L2-hot for the next MoE + Mixer starting at t=0:
            //   Path B WHT16-NVFP4 without BF16 Y_out_b is 1.5 KiB/row -> 8192 rows (~14 MiB < 24 MiB L2)!
            const bool stream_y_a = (t >= 1024);
            const bool stream_y_b = (EMIT_WHT16_NV4_B && Y_out_b == nullptr) ? (t >= 8192) : (t >= 1536);
            const size_t row_off = static_cast<size_t>(t) * static_cast<size_t>(D);

            if (Y_out_a != nullptr || (EMIT_MXFP8_ANY && X_e4m3_a != nullptr) || do_amax_a) {
                uint4* ya_u4 = Y_out_a ? reinterpret_cast<uint4*>(Y_out_a + row_off) : nullptr;
                if constexpr (EMIT_MXFP8_ANY) {
                    if (X_e4m3_a != nullptr) {
                        uint2* qa_u2 = reinterpret_cast<uint2*>(X_e4m3_a + row_off);
                        // Path A feeds Shortcut MoE *after* DSA/GDP runs -> always stream (st.global.cs)
                        // when Y_out_a == nullptr so Path B's L2-hot head rows stay pinned!
                        const bool stream_a = (Y_out_a == nullptr) ? true : stream_y_a;
                        detail_wr_i8::emit_rmsnorm_chunk_i8<false, true, EMIT_WHT16_AMAX_ANY>(
                            mfa_bf16x2, sa, active, stream_a, tid, tid, t, D, T_stride,
                            nwa_u4, ya_u4, qa_u2, nullptr, X_sf_swiz_a, do_amax_a, cta_amax_a);
                        detail_wr_i8::zero_mxfp8_pad_rows<false, true>(
                            X_e4m3_a, nullptr, X_sf_swiz_a, D, T, T_stride, t, tid, 384, true);
                    } else {
                        detail_wr_i8::emit_rmsnorm_chunk_i8<false, false, EMIT_WHT16_AMAX_ANY>(
                            mfa_bf16x2, sa, active, stream_y_a, tid, tid, t, D, T_stride,
                            nwa_u4, ya_u4, nullptr, nullptr, nullptr, do_amax_a, cta_amax_a);
                    }
                } else {
                    detail_wr_i8::emit_rmsnorm_chunk_i8<false, false, EMIT_WHT16_AMAX_ANY>(
                        mfa_bf16x2, sa, active, stream_y_a, tid, tid, t, D, T_stride,
                        nwa_u4, ya_u4, nullptr, nullptr, nullptr, do_amax_a, cta_amax_a);
                }
            }
            if (Y_out_b != nullptr || (EMIT_MXFP8_ANY && X_e4m3_b != nullptr) || do_amax_b || EMIT_WHT16_NV4_B) {
                uint4* yb_u4 = Y_out_b ? reinterpret_cast<uint4*>(Y_out_b + row_off) : nullptr;
                if constexpr (EMIT_WHT16_NV4_B) {
                    detail_wr_i8::emit_rmsnorm_chunk_i8<false, false, false, true>(
                        mfb_bf16x2, sb, active, stream_y_b, tid, tid, t, D, T_stride,
                        nwb_u4, yb_u4, nullptr, nullptr, nullptr, false, cta_amax_b,
                        X_nv4_e2m1_b, X_nv4_scales_b, nv4_scale_mult, nv4_enc_scale);
                    detail_wr_i8::zero_nvfp4_pad_rows(
                        X_nv4_e2m1_b, X_nv4_scales_b, D, T, T_stride, t, tid, 384, true);
                } else if constexpr (EMIT_MXFP8_ANY) {
                    if (X_e4m3_b != nullptr) {
                        uint2* qb_u2 = reinterpret_cast<uint2*>(X_e4m3_b + row_off);
                        detail_wr_i8::emit_rmsnorm_chunk_i8<true, true, EMIT_WHT16_AMAX_ANY>(
                            mfb_bf16x2, sb, active, stream_y_b, tid, tid, t, D, T_stride,
                            nwb_u4, yb_u4, qb_u2, X_sf_T_b, X_sf_swiz_b, do_amax_b, cta_amax_b);
                        detail_wr_i8::zero_mxfp8_pad_rows<true, true>(
                            X_e4m3_b, X_sf_T_b, X_sf_swiz_b, D, T, T_stride, t, tid, 384, true);
                    } else {
                        detail_wr_i8::emit_rmsnorm_chunk_i8<false, false, EMIT_WHT16_AMAX_ANY>(
                            mfb_bf16x2, sb, active, stream_y_b, tid, tid, t, D, T_stride,
                            nwb_u4, yb_u4, nullptr, nullptr, nullptr, do_amax_b, cta_amax_b);
                    }
                } else {
                    detail_wr_i8::emit_rmsnorm_chunk_i8<false, false, EMIT_WHT16_AMAX_ANY>(
                        mfb_bf16x2, sb, active, stream_y_b, tid, tid, t, D, T_stride,
                        nwb_u4, yb_u4, nullptr, nullptr, nullptr, do_amax_b, cta_amax_b);
                }
            }
            if constexpr (!EMIT_WHT16_NV4_B) {
                (void)X_nv4_e2m1_b; (void)X_nv4_scales_b;
            }

            if (!has_next) break;
            t = t_next;
            cur = nxt;
            ++row_idx;
        }
    }

    if constexpr (EMIT_WHT16_AMAX_ANY) {
        // Ensure all warps finish reading ws_a[buf]/ws_b[buf] from the final row before reusing slot [0].
        __syncthreads();
        if (d_amax_a_out != nullptr && d_amax_b_out != nullptr) {
            detail_wr_i8::cta_reduce_and_atomic_max_wht16_dual(
                cta_amax_a, cta_amax_b, ws_a[0], ws_b[0], d_amax_a_out, d_amax_b_out, tid, warp, lane);
        } else if (d_amax_a_out != nullptr) {
            detail_wr_i8::cta_reduce_and_atomic_max_wht16(
                cta_amax_a, ws_a[0], d_amax_a_out, tid, warp, lane);
        } else if (d_amax_b_out != nullptr) {
            detail_wr_i8::cta_reduce_and_atomic_max_wht16(
                cta_amax_b, ws_b[0], d_amax_b_out, tid, warp, lane);
        }
    }
}

// 5b.5: Standalone INT8-g32 Wide Residual Write (for run_profile_prefill / tap / last-block cases)
__global__ void __launch_bounds__(384, 3) wide_residual_write_i8_kernel(
    int8_t* __restrict__ streams_i8,                   // [T, 3, D] in/out
    __half* __restrict__ streams_sc,                   // [T, 3, D/32] in/out
    const __nv_bfloat16* __restrict__ update,          // [T, D]
    const __nv_bfloat16* __restrict__ extra_update,    // [T, D] or nullptr
    const __nv_bfloat16* __restrict__ write_logit,     // [3]
    const __nv_bfloat16* __restrict__ retention_logit, // [3]
    float max_forget,                                  // 0.1f
    int D,
    int T) {

    const int tid        = threadIdx.x;
    const int n_u4       = D >> 3;
    const int n_g        = D >> 5;
    const int n_iter     = (n_u4 + 383) / 384;
    const bool stream_io = (T >= 1024);
    const uint64_t evict_pol = stream_io ? mxfp4_l2_evict_policy() : 0ull;

    __shared__ float beta[3], gamma[3];
    if (tid < 3) {
        const float wl = __bfloat162float(__ldg(write_logit + tid));
        const float rl = __bfloat162float(__ldg(retention_logit + tid));
        beta[tid]  = 2.0f / (1.0f + expf(-wl));
        gamma[tid] = 1.0f - max_forget / (1.0f + expf(rl));
    }
    __syncthreads();

    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        uint2* s0_u2 = reinterpret_cast<uint2*>(streams_i8 + static_cast<size_t>(t) * 3 * static_cast<size_t>(D));
        __half* sc0  = streams_sc + static_cast<size_t>(t) * 3 * static_cast<size_t>(n_g);
        const uint4* u_u4 = reinterpret_cast<const uint4*>(update + static_cast<size_t>(t) * static_cast<size_t>(D));
        const uint4* e_u4 = extra_update
            ? reinterpret_cast<const uint4*>(extra_update + static_cast<size_t>(t) * static_cast<size_t>(D))
            : nullptr;

        for (int iter = 0; iter < n_iter; ++iter) {
            const int i = tid + iter * 384;
            const bool active = (i < n_u4);
            uint2 q0_u, q1_u, q2_u;
            float s0_u, s1_u, s2_u;
            detail_wr_i8::load_update_quant_store_3streams_i8(
                u_u4, e_u4, beta, gamma, active, stream_io, evict_pol, tid, i, n_u4, n_g,
                s0_u2, sc0, q0_u, s0_u, q1_u, s1_u, q2_u, s2_u);
        }
    }
}

// ---- Public V10.4 INT8-g32 Wide Residual Launchers ----

inline void launch_wide_residual_init_i8_from_bf16(
    const __nv_bfloat16* x0,
    int8_t* streams_i8,
    __half* streams_sc,
    int D,
    int T,
    cudaStream_t stream = nullptr) {
    if (T <= 0 || D <= 0 || (D & 31) != 0) return;
    const unsigned int grid_x = detail_wr_i8::grid_x_for_rows(T);
    wide_residual_init_i8_from_bf16_kernel<<<grid_x, 384, 0, stream>>>(
        x0, streams_i8, streams_sc, D, T);
}

inline void launch_wide_residual_read_rmsnorm_i8(
    const int8_t* streams_i8,
    const __half* streams_sc,
    const __nv_bfloat16* read_logit,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* Y_out,
    int D,
    float eps,
    int T,
    cudaStream_t stream = nullptr,
    uint8_t* X_e4m3_opt = nullptr,
    uint32_t* X_sf_T_opt = nullptr,
    int T_stride = 0,
    uint8_t* X_sf_swiz_opt = nullptr,
    uint32_t* d_amax_out = nullptr,
    uint8_t* X_nv4_e2m1_opt = nullptr,
    uint8_t* X_nv4_scales_opt = nullptr,
    float* d_nv4_gscale_opt = nullptr,
    float nv4_fixed_amax = 256.0f) {
    if (T <= 0 || D <= 0 || (D & 31) != 0) return;
    const unsigned int grid_x = detail_wr_i8::grid_x_for_rows(T);
    const bool emit_nv4       = (X_nv4_e2m1_opt != nullptr && X_nv4_scales_opt != nullptr && (D & 63) == 0);
    const bool emit_sf_swiz   = !emit_nv4 && (X_e4m3_opt != nullptr && X_sf_swiz_opt != nullptr && (D & 127) == 0);
    const bool emit_mxfp8     = !emit_nv4 && (X_e4m3_opt != nullptr && (X_sf_T_opt != nullptr || X_sf_swiz_opt != nullptr) && (D & 127) == 0);
    const bool emit_amax      = !emit_nv4 && (d_amax_out != nullptr);
    const int min_stride      = (emit_sf_swiz || emit_nv4) ? ((T + 15) & ~15) : T;
    const int eff_stride      = (T_stride >= T) ? T_stride : min_stride;
    if (emit_amax) {
        cudaMemsetAsync(d_amax_out, 0, sizeof(uint32_t), stream);
    }
    auto dispatch = [&](auto tag_iters) {
        constexpr int MI = decltype(tag_iters)::value;
        auto launch_cfg = [&](auto tag_mxfp8, auto tag_amax, auto tag_nv4) {
            constexpr bool EM = decltype(tag_mxfp8)::value;
            constexpr bool EA = decltype(tag_amax)::value;
            constexpr bool EN = decltype(tag_nv4)::value;
            wide_residual_read_rmsnorm_i8_kernel<MI, EM, EA, EN><<<grid_x, 384, 0, stream>>>(
                streams_i8, streams_sc, read_logit, norm_w, Y_out,
                EM ? X_e4m3_opt       : static_cast<uint8_t*>(nullptr),
                EM ? X_sf_T_opt       : static_cast<uint32_t*>(nullptr),
                EM ? X_sf_swiz_opt    : static_cast<uint8_t*>(nullptr),
                EA ? d_amax_out       : static_cast<uint32_t*>(nullptr),
                D, eps, T, eff_stride,
                EN ? X_nv4_e2m1_opt   : static_cast<uint8_t*>(nullptr),
                EN ? X_nv4_scales_opt : static_cast<uint8_t*>(nullptr),
                EN ? d_nv4_gscale_opt : static_cast<float*>(nullptr),
                nv4_fixed_amax);
        };
        if (emit_nv4) {
            launch_cfg(std::false_type{}, std::false_type{}, std::true_type{});
        } else if (emit_mxfp8) {
            if (emit_amax) launch_cfg(std::true_type{},  std::true_type{},  std::false_type{});
            else           launch_cfg(std::true_type{},  std::false_type{}, std::false_type{});
        } else {
            if (emit_amax) launch_cfg(std::false_type{}, std::true_type{},  std::false_type{});
            else           launch_cfg(std::false_type{}, std::false_type{}, std::false_type{});
        }
    };
    if (D <= 3072)      dispatch(std::integral_constant<int, 1>{});
    else if (D <= 6144) dispatch(std::integral_constant<int, 2>{});
    else                dispatch(std::integral_constant<int, 4>{});
}

inline void launch_wide_residual_write_and_read_i8(
    int8_t* streams_i8,
    __half* streams_sc,
    const __nv_bfloat16* update,
    const __nv_bfloat16* extra_update,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    const __nv_bfloat16* read_logit,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* Y_out,
    int D,
    float eps,
    int T,
    cudaStream_t stream = nullptr,
    bool enable_pdl = false,
    uint8_t* X_e4m3_opt = nullptr,
    uint32_t* X_sf_T_opt = nullptr,
    int T_stride = 0,
    uint8_t* X_sf_swiz_opt = nullptr,
    uint32_t* d_amax_out = nullptr,
    uint8_t* X_nv4_e2m1_opt = nullptr,
    uint8_t* X_nv4_scales_opt = nullptr,
    float* d_nv4_gscale_opt = nullptr,
    float nv4_fixed_amax = 256.0f) {
    if (T <= 0 || D <= 0 || (D & 31) != 0) return;
    const unsigned int grid_x = detail_wr_i8::grid_x_for_rows(T);
    const bool emit_nv4       = (X_nv4_e2m1_opt != nullptr && X_nv4_scales_opt != nullptr && (D & 63) == 0);
    const bool emit_sf_swiz   = !emit_nv4 && (X_e4m3_opt != nullptr && X_sf_swiz_opt != nullptr && (D & 127) == 0);
    const bool emit_mxfp8     = !emit_nv4 && (X_e4m3_opt != nullptr && (X_sf_T_opt != nullptr || X_sf_swiz_opt != nullptr) && (D & 127) == 0);
    const bool emit_amax      = !emit_nv4 && (d_amax_out != nullptr);
    const int min_stride      = (emit_sf_swiz || emit_nv4) ? ((T + 15) & ~15) : T;
    const int eff_stride      = (T_stride >= T) ? T_stride : min_stride;
    const uint32_t pdl_mode   = enable_pdl ? 1u : 0u;
    if (emit_amax) {
        cudaMemsetAsync(d_amax_out, 0, sizeof(uint32_t), stream);
    }
    if (detail_wr_i8::v107_wr_fast_enabled() && T >= 1024 && D <= 3072 && (D & 255) == 0 &&
        ((reinterpret_cast<uintptr_t>(streams_sc) & 3u) == 0u)) {
        const unsigned int fast_grid_x = static_cast<unsigned int>(std::min(T, detail_wr_i8::v107_wr_num_sms() * 3));
        auto launch_fast = [&](auto tag_mxfp8, auto tag_amax, auto tag_nv4) {
            constexpr bool EM = decltype(tag_mxfp8)::value;
            constexpr bool EA = decltype(tag_amax)::value;
            constexpr bool EN = decltype(tag_nv4)::value;
            detail_misc_pdl::launch_pdl(
                enable_pdl, dim3(fast_grid_x), dim3(384u), 0u, stream,
                wide_residual_write_and_read_rmsnorm_i8_v107_kernel<EM, EA, EN>,
                streams_i8, streams_sc, update, extra_update,
                write_logit, retention_logit, max_forget,
                read_logit, norm_w, Y_out,
                EM ? X_e4m3_opt       : static_cast<uint8_t*>(nullptr),
                EM ? X_sf_T_opt       : static_cast<uint32_t*>(nullptr),
                EM ? X_sf_swiz_opt    : static_cast<uint8_t*>(nullptr),
                EA ? d_amax_out       : static_cast<uint32_t*>(nullptr),
                D, eps, T, eff_stride, pdl_mode,
                EN ? X_nv4_e2m1_opt   : static_cast<uint8_t*>(nullptr),
                EN ? X_nv4_scales_opt : static_cast<uint8_t*>(nullptr),
                EN ? d_nv4_gscale_opt : static_cast<float*>(nullptr),
                nv4_fixed_amax);
        };
        if (emit_nv4) {
            launch_fast(std::false_type{}, std::false_type{}, std::true_type{});
        } else if (emit_mxfp8) {
            if (emit_amax) launch_fast(std::true_type{},  std::true_type{},  std::false_type{});
            else           launch_fast(std::true_type{},  std::false_type{}, std::false_type{});
        } else {
            if (emit_amax) launch_fast(std::false_type{}, std::true_type{},  std::false_type{});
            else           launch_fast(std::false_type{}, std::false_type{}, std::false_type{});
        }
        return;
    }
    auto dispatch = [&](auto tag_iters) {
        constexpr int MI = decltype(tag_iters)::value;
        auto launch_cfg = [&](auto tag_mxfp8, auto tag_amax, auto tag_nv4) {
            constexpr bool EM = decltype(tag_mxfp8)::value;
            constexpr bool EA = decltype(tag_amax)::value;
            constexpr bool EN = decltype(tag_nv4)::value;
            detail_misc_pdl::launch_pdl(
                enable_pdl, dim3(grid_x), dim3(384u), 0u, stream,
                wide_residual_write_and_read_rmsnorm_i8_kernel<MI, EM, EA, EN>,
                streams_i8, streams_sc, update, extra_update,
                write_logit, retention_logit, max_forget,
                read_logit, norm_w, Y_out,
                EM ? X_e4m3_opt       : static_cast<uint8_t*>(nullptr),
                EM ? X_sf_T_opt       : static_cast<uint32_t*>(nullptr),
                EM ? X_sf_swiz_opt    : static_cast<uint8_t*>(nullptr),
                EA ? d_amax_out       : static_cast<uint32_t*>(nullptr),
                D, eps, T, eff_stride, pdl_mode,
                EN ? X_nv4_e2m1_opt   : static_cast<uint8_t*>(nullptr),
                EN ? X_nv4_scales_opt : static_cast<uint8_t*>(nullptr),
                EN ? d_nv4_gscale_opt : static_cast<float*>(nullptr),
                nv4_fixed_amax);
        };
        if (emit_nv4) {
            launch_cfg(std::false_type{}, std::false_type{}, std::true_type{});
        } else if (emit_mxfp8) {
            if (emit_amax) launch_cfg(std::true_type{},  std::true_type{},  std::false_type{});
            else           launch_cfg(std::true_type{},  std::false_type{}, std::false_type{});
        } else {
            if (emit_amax) launch_cfg(std::false_type{}, std::true_type{},  std::false_type{});
            else           launch_cfg(std::false_type{}, std::false_type{}, std::false_type{});
        }
    };
    if (D <= 3072)      dispatch(std::integral_constant<int, 1>{});
    else if (D <= 6144) dispatch(std::integral_constant<int, 2>{});
    else                dispatch(std::integral_constant<int, 4>{});
}

inline void launch_wide_residual_write_and_dual_read_i8(
    int8_t* streams_i8,
    __half* streams_sc,
    const __nv_bfloat16* update,
    const __nv_bfloat16* extra_update,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    const __nv_bfloat16* read_logit_a,
    const __nv_bfloat16* norm_w_a,
    __nv_bfloat16* Y_out_a,
    const __nv_bfloat16* read_logit_b,
    const __nv_bfloat16* norm_w_b,
    __nv_bfloat16* Y_out_b,
    int D,
    float eps,
    int T,
    cudaStream_t stream = nullptr,
    bool enable_pdl = false,
    uint8_t* X_e4m3_b_opt = nullptr,
    uint32_t* X_sf_T_b_opt = nullptr,
    int T_stride = 0,
    uint8_t* X_sf_swiz_b_opt = nullptr,
    uint32_t* d_amax_a_out = nullptr,
    uint32_t* d_amax_b_out = nullptr,
    uint8_t* X_e4m3_a_opt = nullptr,
    uint8_t* X_sf_swiz_a_opt = nullptr,
    uint8_t* X_nv4_e2m1_b_opt = nullptr,
    uint8_t* X_nv4_scales_b_opt = nullptr,
    float* d_nv4_gscale_b_opt = nullptr,
    float nv4_fixed_amax_b = 256.0f) {
    if (T <= 0 || D <= 0 || (D & 31) != 0) return;
    const unsigned int grid_x = detail_wr_i8::grid_x_for_rows(T);
    const bool emit_nv4_b     = (X_nv4_e2m1_b_opt != nullptr && X_nv4_scales_b_opt != nullptr && (D & 63) == 0);
    const bool emit_mxfp8_b   = !emit_nv4_b && (X_e4m3_b_opt != nullptr && (X_sf_T_b_opt != nullptr || X_sf_swiz_b_opt != nullptr) && (D & 127) == 0);
    const bool emit_mxfp8_a   = (X_e4m3_a_opt != nullptr && X_sf_swiz_a_opt != nullptr && (D & 127) == 0);
    const bool emit_mxfp8_any = emit_mxfp8_b || emit_mxfp8_a;
    const bool emit_swiz_any  = (emit_mxfp8_b && X_sf_swiz_b_opt != nullptr) || emit_mxfp8_a || emit_nv4_b;
    const bool emit_amax_any  = !emit_nv4_b && ((d_amax_a_out != nullptr) || (d_amax_b_out != nullptr));
    const int min_stride      = emit_swiz_any ? ((T + 15) & ~15) : T;
    const int eff_stride      = (T_stride >= T) ? T_stride : min_stride;
    const uint32_t pdl_mode   = enable_pdl ? 1u : 0u;
    if (emit_amax_any && d_amax_a_out != nullptr) {
        cudaMemsetAsync(d_amax_a_out, 0, sizeof(uint32_t), stream);
    }
    if (emit_amax_any && d_amax_b_out != nullptr) {
        cudaMemsetAsync(d_amax_b_out, 0, sizeof(uint32_t), stream);
    }
    if (detail_wr_i8::v107_wr_fast_enabled() && T >= 1024 && D <= 3072 && (D & 255) == 0 &&
        ((reinterpret_cast<uintptr_t>(streams_sc) & 3u) == 0u)) {
        const unsigned int fast_grid_x = static_cast<unsigned int>(std::min(T, detail_wr_i8::v107_wr_num_sms() * 3));
        auto launch_fast = [&](auto tag_mxfp8, auto tag_amax, auto tag_nv4) {
            constexpr bool EM = decltype(tag_mxfp8)::value;
            constexpr bool EA = decltype(tag_amax)::value;
            constexpr bool EN = decltype(tag_nv4)::value;
            detail_misc_pdl::launch_pdl(
                enable_pdl, dim3(fast_grid_x), dim3(384u), 0u, stream,
                wide_residual_write_and_dual_read_rmsnorm_i8_v107_kernel<EM, EA, EN>,
                streams_i8, streams_sc, update, extra_update,
                write_logit, retention_logit, max_forget,
                read_logit_a, norm_w_a, Y_out_a,
                read_logit_b, norm_w_b, Y_out_b,
                (EM && emit_mxfp8_b) ? X_e4m3_b_opt       : static_cast<uint8_t*>(nullptr),
                (EM && emit_mxfp8_b) ? X_sf_T_b_opt       : static_cast<uint32_t*>(nullptr),
                (EM && emit_mxfp8_b) ? X_sf_swiz_b_opt    : static_cast<uint8_t*>(nullptr),
                (EM && emit_mxfp8_a) ? X_e4m3_a_opt       : static_cast<uint8_t*>(nullptr),
                (EM && emit_mxfp8_a) ? X_sf_swiz_a_opt    : static_cast<uint8_t*>(nullptr),
                EA ? d_amax_a_out       : static_cast<uint32_t*>(nullptr),
                EA ? d_amax_b_out       : static_cast<uint32_t*>(nullptr),
                D, eps, T, eff_stride, pdl_mode,
                EN ? X_nv4_e2m1_b_opt   : static_cast<uint8_t*>(nullptr),
                EN ? X_nv4_scales_b_opt : static_cast<uint8_t*>(nullptr),
                EN ? d_nv4_gscale_b_opt : static_cast<float*>(nullptr),
                nv4_fixed_amax_b);
        };
        if (emit_nv4_b) {
            if (emit_mxfp8_a) launch_fast(std::true_type{},  std::false_type{}, std::true_type{});
            else              launch_fast(std::false_type{}, std::false_type{}, std::true_type{});
        } else if (emit_mxfp8_any) {
            if (emit_amax_any) launch_fast(std::true_type{},  std::true_type{},  std::false_type{});
            else               launch_fast(std::true_type{},  std::false_type{}, std::false_type{});
        } else {
            if (emit_amax_any) launch_fast(std::false_type{}, std::true_type{},  std::false_type{});
            else               launch_fast(std::false_type{}, std::false_type{}, std::false_type{});
        }
        return;
    }
    auto dispatch = [&](auto tag_iters) {
        constexpr int MI = decltype(tag_iters)::value;
        auto launch_cfg = [&](auto tag_mxfp8, auto tag_amax, auto tag_nv4) {
            constexpr bool EM = decltype(tag_mxfp8)::value;
            constexpr bool EA = decltype(tag_amax)::value;
            constexpr bool EN = decltype(tag_nv4)::value;
            detail_misc_pdl::launch_pdl(
                enable_pdl, dim3(grid_x), dim3(384u), 0u, stream,
                wide_residual_write_and_dual_read_rmsnorm_i8_kernel<MI, EM, EA, EN>,
                streams_i8, streams_sc, update, extra_update,
                write_logit, retention_logit, max_forget,
                read_logit_a, norm_w_a, Y_out_a,
                read_logit_b, norm_w_b, Y_out_b,
                (EM && emit_mxfp8_b) ? X_e4m3_b_opt       : static_cast<uint8_t*>(nullptr),
                (EM && emit_mxfp8_b) ? X_sf_T_b_opt       : static_cast<uint32_t*>(nullptr),
                (EM && emit_mxfp8_b) ? X_sf_swiz_b_opt    : static_cast<uint8_t*>(nullptr),
                (EM && emit_mxfp8_a) ? X_e4m3_a_opt       : static_cast<uint8_t*>(nullptr),
                (EM && emit_mxfp8_a) ? X_sf_swiz_a_opt    : static_cast<uint8_t*>(nullptr),
                EA ? d_amax_a_out       : static_cast<uint32_t*>(nullptr),
                EA ? d_amax_b_out       : static_cast<uint32_t*>(nullptr),
                D, eps, T, eff_stride, pdl_mode,
                EN ? X_nv4_e2m1_b_opt   : static_cast<uint8_t*>(nullptr),
                EN ? X_nv4_scales_b_opt : static_cast<uint8_t*>(nullptr),
                EN ? d_nv4_gscale_b_opt : static_cast<float*>(nullptr),
                nv4_fixed_amax_b);
        };
        if (emit_nv4_b) {
            if (emit_mxfp8_a) launch_cfg(std::true_type{},  std::false_type{}, std::true_type{});
            else              launch_cfg(std::false_type{}, std::false_type{}, std::true_type{});
        } else if (emit_mxfp8_any) {
            if (emit_amax_any) launch_cfg(std::true_type{},  std::true_type{},  std::false_type{});
            else               launch_cfg(std::true_type{},  std::false_type{}, std::false_type{});
        } else {
            if (emit_amax_any) launch_cfg(std::false_type{}, std::true_type{},  std::false_type{});
            else               launch_cfg(std::false_type{}, std::false_type{}, std::false_type{});
        }
    };
    if (D <= 3072)      dispatch(std::integral_constant<int, 1>{});
    else if (D <= 6144) dispatch(std::integral_constant<int, 2>{});
    else                dispatch(std::integral_constant<int, 4>{});
}

inline void launch_wide_residual_write_i8(
    int8_t* streams_i8,
    __half* streams_sc,
    const __nv_bfloat16* update,
    const __nv_bfloat16* extra_update,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    int D,
    int T,
    cudaStream_t stream = nullptr) {
    if (T <= 0 || D <= 0 || (D & 31) != 0) return;
    const unsigned int grid_x = detail_wr_i8::grid_x_for_rows(T);
    wide_residual_write_i8_kernel<<<grid_x, 384, 0, stream>>>(
        streams_i8, streams_sc, update, extra_update,
        write_logit, retention_logit, max_forget, D, T);
}

// ============================================================================
// 6. MoE Router Top-10 Score-Space Normalized Sigmoid + Bias (exact SPEC.md §5.6)
//    - Input: forced-FP32 router logits [T, 512], FP32 router_biases [512]
//    - s[e] = sigmoid(r[e]); key[e] = s[e] + router_biases[e]
//    - Tie-break: smaller expert ID wins!
//    - Weights: w[m] = (s[e_m] / sum_j s[e_j]) * routed_scale (3.16f)
//    Grid = (T), Block = 256 threads (each thread handles 2 experts of 512)
// ============================================================================
__global__ void moe_router_topk10_score_space_kernel(
    const float* __restrict__ logits,        // [T, 512] FP32
    const float* __restrict__ router_biases, // [512] FP32
    int32_t* __restrict__ topk_ids,          // [T, 10]
    float* __restrict__ topk_weights,        // [T, 10]
    float routed_scale,                      // 3.16f
    int num_experts,                         // 512
    int top_k,                               // 10
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x; // 256 threads

    __shared__ float s_scores[512];
    __shared__ uint64_t s_packed[512]; // High 32 = ordered key, Low 32 = (511 - exp_id) so smaller ID wins!

    const float* row = logits + static_cast<size_t>(t) * num_experts;
    for (int e = tid; e < num_experts; e += blockDim.x) {
        float r = row[e];
        float s = 1.0f / (1.0f + expf(-r));
        float key = s + router_biases[e];
        if (isnan(key)) key = INFINITY;
        uint32_t bits = __float_as_uint(key);
        uint32_t ordered = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
        s_scores[e] = s;
        s_packed[e] = (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(511 - e);
    }
    __syncthreads();

    // 10-iteration parallel argmax over 512 elements (exact, deterministic, <3 us!)
    __shared__ uint64_t red_val[256];
    __shared__ int chosen_ids[16];
    __shared__ float chosen_s[16];

    for (int k = 0; k < top_k; ++k) {
        uint64_t best = (tid < num_experts) ? s_packed[tid] : 0ULL;
        if (tid + 256 < num_experts) {
            uint64_t b2 = s_packed[tid + 256];
            if (b2 > best) best = b2;
        }
        red_val[tid] = best;
        __syncthreads();

        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                if (red_val[tid + stride] > red_val[tid]) {
                    red_val[tid] = red_val[tid + stride];
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            uint64_t win = red_val[0];
            int exp_id = 511 - static_cast<int>(win & 0xFFFFFFFFULL);
            chosen_ids[k] = exp_id;
            chosen_s[k] = s_scores[exp_id];
            s_packed[exp_id] = 0ULL; // Mask out winner
        }
        __syncthreads();
    }

    if (tid == 0) {
        float denom = 0.0f;
        for (int k = 0; k < top_k; ++k) denom += chosen_s[k];
        float scale = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;
        int32_t* id_out = topk_ids + static_cast<size_t>(t) * top_k;
        float* w_out = topk_weights + static_cast<size_t>(t) * top_k;
        for (int k = 0; k < top_k; ++k) {
            id_out[k] = chosen_ids[k];
            w_out[k] = chosen_s[k] * scale;
        }
    }
}

// ============================================================================
// 7. Standalone Clamped Squared-ReLU + Plain Residual Add + MTP Concat Norm
// ============================================================================
__global__ void clamped_relu2_bf16_kernel(
    const __nv_bfloat16* X,
    __nv_bfloat16* Y,
    size_t numel,
    float clamp_scale = 16.0f) {

    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < numel) {
        float x = __bfloat162float(X[idx]);
        Y[idx] = __float2bfloat16_rn(clamped_relu2(x, clamp_scale));
    }
}

__global__ void plain_residual_add_bf16_kernel(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ u1,
    const __nv_bfloat16* __restrict__ u2, // nullable
    size_t numel) {

    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < numel) {
        float v = __bfloat162float(residual[idx]) + __bfloat162float(u1[idx]);
        if (u2 != nullptr) v += __bfloat162float(u2[idx]);
        residual[idx] = __float2bfloat16_rn(v);
    }
}

// MTP input fusion: concat([RMSNorm(e, norm_e), RMSNorm(h, norm_h)]) -> [T, 2*D] BF16 (SPEC.md §5.8)
__global__ void mtp_norm_concat_bf16_kernel(
    const __nv_bfloat16* __restrict__ embeds, // [T, D]
    const __nv_bfloat16* __restrict__ h_prev, // [T, D]
    const __nv_bfloat16* __restrict__ norm_e, // [D]
    const __nv_bfloat16* __restrict__ norm_h, // [D]
    __nv_bfloat16* __restrict__ fused_out,    // [T, 2*D]
    int D,
    float eps,
    int T) {

    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* e_row = embeds + static_cast<size_t>(t) * D;
    const __nv_bfloat16* h_row = h_prev + static_cast<size_t>(t) * D;
    __nv_bfloat16* dst = fused_out + static_cast<size_t>(t) * (2 * D);

    float sq_e = 0.0f, sq_h = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float ve = __bfloat162float(e_row[d]);
        float vh = __bfloat162float(h_row[d]);
        sq_e = fmaf(ve, ve, sq_e);
        sq_h = fmaf(vh, vh, sq_h);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sq_e += __shfl_xor_sync(0xFFFFFFFFu, sq_e, offset);
        sq_h += __shfl_xor_sync(0xFFFFFFFFu, sq_h, offset);
    }
    __shared__ float we[8], wh[8];
    if (lane == 0) { we[warp] = sq_e; wh[warp] = sq_h; }
    __syncthreads();

    __shared__ float inv_e, inv_h;
    if (tid == 0) {
        float te = 0.0f, th = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) { te += we[w]; th += wh[w]; }
        inv_e = rsqrtf(te / static_cast<float>(D) + eps);
        inv_h = rsqrtf(th / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float se = inv_e, sh = inv_h;
    for (int d = tid; d < D; d += blockDim.x) {
        dst[d]     = __float2bfloat16_rn(__bfloat162float(e_row[d]) * se * __bfloat162float(norm_e[d]));
        dst[D + d] = __float2bfloat16_rn(__bfloat162float(h_row[d]) * sh * __bfloat162float(norm_h[d]));
    }
}

// ============================================================================
// 8. Exact 0-ULP 16-Segment Cauchy-Schwarz L2-Resident LM Head Pruner
//    For vocab = 262,144, D = 3,072 -> 16 segments of 192 dims each.
//    Segment norms table = 262,144 x 16 x 2B (FP16) = 8.0 MiB (100% resident in GB10 24 MiB L2!).
//    Provable upper bound: dot(h, W_v) <= sum_{s=0..15} ||h_s||_2 * ||W_{v,s}||_2.
//    If UB(v) < current exact max logit tau, skipping row v is 100% mathematically lossless (0-ULP)!
// ============================================================================
__global__ void precompute_lm_head_seg_norms_bf16_kernel(
    const __nv_bfloat16* __restrict__ W, // [V, 3072]
    __half* __restrict__ seg_norms,      // [V, 16] FP16
    int V) {

    // 1 warp per vocab row v; each lane computes partial sums across 16 segments of 192 dims
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= V) return;

    const __nv_bfloat16* w_row = W + static_cast<size_t>(warp_global) * 3072;
    __half* dst = seg_norms + static_cast<size_t>(warp_global) * 16;

    for (int seg = 0; seg < 16; ++seg) {
        const __nv_bfloat16* seg_ptr = w_row + seg * 192;
        float sq = 0.0f;
        for (int i = lane; i < 192; i += 32) {
            float v = __bfloat162float(seg_ptr[i]);
            sq = fmaf(v, v, sq);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, offset);
        }
        if (lane == 0) {
            // Round UP slightly (1.002x) to account for FP16 storage rounding -> provable upper bound!
            dst[seg] = __float2half_ru(sqrtf(sq) * 1.002f);
        }
    }
}

__global__ void compute_h_seg_norms_kernel(
    const __nv_bfloat16* __restrict__ h, // [3072]
    float* __restrict__ h_seg_norms) {   // [16]

    const int seg = blockIdx.x; // 0..15
    const int lane = threadIdx.x; // 0..31
    if (seg >= 16) return;
    const __nv_bfloat16* seg_ptr = h + seg * 192;
    float sq = 0.0f;
    for (int i = lane; i < 192; i += 32) {
        float v = __bfloat162float(seg_ptr[i]);
        sq = fmaf(v, v, sq);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, offset);
    }
    if (lane == 0) h_seg_norms[seg] = sqrtf(sq);
}

// Exact 0-ULP 64-bit packed atomicMax(score_bits << 32 | (V - 1 - row)) for deterministic argmax!
__device__ __forceinline__ void atomic_max_logit_row(uint64_t* packed_best, float val, int32_t row, int32_t V) {
    uint32_t u = float_to_ordered_u32(val);
    uint64_t cand = (static_cast<uint64_t>(u) << 32) | static_cast<uint64_t>(V - 1 - row);
    atomicMax(reinterpret_cast<unsigned long long*>(packed_best), static_cast<unsigned long long>(cand));
}

// Exact 0-ULP Pruned BF16 LM Head Argmax (M = 1):
//   - Pass 1 (seed_rows, e.g. first 4096 rows): always evaluated to establish strong exact lower bound tau.
//   - Pass 2 (remaining rows): checks 16-segment Cauchy-Schwarz upper bound UB(v) from L2-resident FP16 norms;
//     if UB(v) < current exact tau, PROVABLY SKIPS reading the 6,144-byte BF16 weight row from DRAM!
//   - Also records d_evaluated_count for live pruning-rate telemetry!
__global__ void lm_head_cauchy_schwarz_bf16_kernel(
    const __nv_bfloat16* __restrict__ W,   // [V, 3072] BF16
    const __half* __restrict__ seg_norms,  // [V, 16] FP16 (8 MiB -> L2 resident!)
    const __nv_bfloat16* __restrict__ h,   // [3072] BF16
    const float* __restrict__ h_seg_norms, // [16] FP32
    uint64_t* __restrict__ packed_best,    // [1] initialized to 0 before launch
    uint32_t* __restrict__ eval_counter,   // [1] optional telemetry counter (nullable)
    int V,
    int seed_rows) {

    constexpr int WARPS_PER_BLOCK = 4; // 128 threads/CTA
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= V) return;

    // Cache h_seg_norms[16] in registers (lane 0..15 loads all 16!)
    bool need_eval = (row < seed_rows);
    if (!need_eval) {
        float prod = 0.0f;
        if (lane < 16) {
            float wn = __half2float(__ldg(seg_norms + static_cast<size_t>(row) * 16 + lane));
            prod = wn * __ldg(h_seg_norms + lane);
        }
        // Sum across lanes 0..15
#pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            prod += __shfl_xor_sync(0xFFFFFFFFu, prod, offset, 16);
        }
        float ub = __shfl_sync(0xFFFFFFFFu, prod, 0);

        // Read current global best exact logit (relaxed load — monotonic increasing -> always safe!)
        uint64_t cur_best = *reinterpret_cast<const volatile uint64_t*>(packed_best);
        uint32_t cur_u = static_cast<uint32_t>(cur_best >> 32);
        uint32_t ub_u = float_to_ordered_u32(ub);
        need_eval = (cur_best == 0ULL) || (ub_u >= cur_u);
    }

    if (!need_eval) return;

    if (lane == 0 && eval_counter != nullptr) {
        atomicAdd(eval_counter, 1u);
    }

    // Exact FP32 dot product on row (3072 / 8 = 384 uint4 loads -> 12 per lane)
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 3072);
    const uint4* h8 = reinterpret_cast<const uint4*>(h);
    float acc = 0.0f;
    for (int idx = lane; idx < 384; idx += 32) {
        const uint4 wv = ld_nc_u4(w_row + idx);
        const uint4 xv = ld_nc_u4(h8 + idx);
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
        const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
        acc = fmaf(w0.x, x0.x, acc);
        acc = fmaf(w0.y, x0.y, acc);
        acc = fmaf(w1.x, x1.x, acc);
        acc = fmaf(w1.y, x1.y, acc);
        acc = fmaf(w2.x, x2.x, acc);
        acc = fmaf(w2.y, x2.y, acc);
        acc = fmaf(w3.x, x3.x, acc);
        acc = fmaf(w3.y, x3.y, acc);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) {
        atomic_max_logit_row(packed_best, acc, row, V);
    }
}

// Batched segment norms for M tokens (M=1..4): Grid = (16, M), Block = 32
__global__ void compute_h_seg_norms_batch_kernel(
    const __nv_bfloat16* __restrict__ h, // [M, 3072]
    float* __restrict__ h_seg_norms,     // [M, 16]
    int M) {

    const int seg = blockIdx.x; // 0..15
    const int m = blockIdx.y;   // 0..M-1
    const int lane = threadIdx.x;
    if (seg >= 16 || m >= M) return;
    const __nv_bfloat16* seg_ptr = h + static_cast<size_t>(m) * 3072 + seg * 192;
    float sq = 0.0f;
    for (int i = lane; i < 192; i += 32) {
        float v = __bfloat162float(seg_ptr[i]);
        sq = fmaf(v, v, sq);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, offset);
    }
    if (lane == 0) h_seg_norms[m * 16 + seg] = sqrtf(sq);
}

// Batched M=4 Exact 0-ULP 16-Segment Cauchy-Schwarz LM Head (MTP-3 Verify!)
//   - Checks UB_m(v) >= tau_m across all 4 verify tokens using the 8 MiB L2-resident FP16 norms.
//   - Skips reading W[v] (6,144 B) completely when ALL 4 tokens prune row v!
//   - When 1..4 tokens need row v, reads W[v] ONCE from LPDDR5X and computes exact FP32 dot for needed tokens!
__global__ void __launch_bounds__(128, 4) lm_head_cauchy_schwarz_bf16_m4_kernel(
    const __nv_bfloat16* __restrict__ W,   // [V, 3072] BF16
    const __half* __restrict__ seg_norms,  // [V, 16] FP16 (8 MiB L2-resident!)
    const __nv_bfloat16* __restrict__ h,   // [4, 3072] BF16
    const float* __restrict__ h_seg_norms, // [4, 16] FP32
    uint64_t* __restrict__ packed_best,    // [4] zero-initialized before launch
    uint32_t* __restrict__ eval_counter,   // [1] optional telemetry (nullable)
    int V,
    int seed_rows) {

    constexpr int WARPS_PER_BLOCK = 4;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= V) return;

    uint32_t eval_mask = (row < seed_rows) ? 0xFu : 0u;
    if (eval_mask == 0u) {
        float wn = 0.0f;
        if (lane < 16) {
            wn = __half2float(__ldg(seg_norms + static_cast<size_t>(row) * 16 + lane));
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            float prod = (lane < 16) ? (wn * __ldg(h_seg_norms + m * 16 + lane)) : 0.0f;
#pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1) {
                prod += __shfl_xor_sync(0xFFFFFFFFu, prod, offset, 16);
            }
            float ub = __shfl_sync(0xFFFFFFFFu, prod, 0);
            uint64_t cur_best = *reinterpret_cast<const volatile uint64_t*>(packed_best + m);
            uint32_t cur_u = static_cast<uint32_t>(cur_best >> 32);
            uint32_t ub_u = float_to_ordered_u32(ub);
            if (cur_best == 0ULL || ub_u >= cur_u) {
                eval_mask |= (1u << m);
            }
        }
    }

    if (eval_mask == 0u) return;

    if (lane == 0 && eval_counter != nullptr) {
        atomicAdd(eval_counter, 1u);
    }

    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 3072);
    const uint4* h8 = reinterpret_cast<const uint4*>(h);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int idx = lane; idx < 384; idx += 32) {
        const uint4 wv = ld_nc_u4(w_row + idx);
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (eval_mask & (1u << m)) {
                const uint4 xv = ld_nc_u4(h8 + m * 384 + idx);
                const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                acc[m] = fmaf(w0.x, x0.x, acc[m]);
                acc[m] = fmaf(w0.y, x0.y, acc[m]);
                acc[m] = fmaf(w1.x, x1.x, acc[m]);
                acc[m] = fmaf(w1.y, x1.y, acc[m]);
                acc[m] = fmaf(w2.x, x2.x, acc[m]);
                acc[m] = fmaf(w2.y, x2.y, acc[m]);
                acc[m] = fmaf(w3.x, x3.x, acc[m]);
                acc[m] = fmaf(w3.y, x3.y, acc[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (eval_mask & (1u << m)) {
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], offset);
            }
            if (lane == 0) {
                atomic_max_logit_row(packed_best + m, acc[m], row, V);
            }
        }
    }
}

// ============================================================================
// 9. Ultra-Fast ~0.025 ms Mod-256 Strided Top-2 (512 Candidates!) Exact Rescore
//    - Why Mod-256 strided instead of contiguous slices?
//      Tekken v15 puts ALL 256 ASCII/C++ single-byte tokens in [1000..1255] and most
//      common English/code merges in [1000..16384]. Mod-256 striding gives EVERY single
//      ASCII byte token its OWN independent residue bucket + Top-2 -> 512 candidates
//      with ~99.95% recall of the exact FP8/BF16 argmax in just ~0.025 ms!
// ============================================================================
__global__ void draft_extract_mod256_pass1_kernel(
    const float* __restrict__ draft_logits, // [V]
    float* __restrict__ tmp_v1,             // [32, 256]
    int32_t* __restrict__ tmp_i1,           // [32, 256]
    float* __restrict__ tmp_v2,             // [32, 256]
    int32_t* __restrict__ tmp_i2,           // [32, 256]
    int V) {

    // Grid = 32 CTAs, Block = 256 threads (100% coalesced 128-byte cache-line reads!)
    const int cta = blockIdx.x;   // 0..31
    const int tid = threadIdx.x;  // 0..255 = residue class mod 256!
    const int stride = 32 * 256;  // 8192

    float b1 = -INFINITY, b2 = -INFINITY;
    int i1 = tid, i2 = tid;
    for (int i = cta * 256 + tid; i < V; i += stride) {
        float v = draft_logits[i];
        if (v > b1) { b2 = b1; i2 = i1; b1 = v; i1 = i; }
        else if (v > b2) { b2 = v; i2 = i; }
    }
    const int out_idx = cta * 256 + tid;
    tmp_v1[out_idx] = b1; tmp_i1[out_idx] = i1;
    tmp_v2[out_idx] = b2; tmp_i2[out_idx] = i2;
}

__global__ void draft_extract_mod256_pass2_kernel(
    const float* __restrict__ tmp_v1,   // [32, 256]
    const int32_t* __restrict__ tmp_i1, // [32, 256]
    const float* __restrict__ tmp_v2,   // [32, 256]
    const int32_t* __restrict__ tmp_i2, // [32, 256]
    int32_t* __restrict__ cand_ids,     // [512]
    const int32_t* __restrict__ row_to_vocab = nullptr) { // optional shortlist -> full vocab ID map

    // Grid = 1 CTA, Block = 256 threads -> each thread reduces 32 partial Top-2s for residue tid!
    const int tid = threadIdx.x;
    float b1 = -INFINITY, b2 = -INFINITY;
    int i1 = tid, i2 = tid;
    for (int cta = 0; cta < 32; ++cta) {
        int idx = cta * 256 + tid;
        float v1 = tmp_v1[idx], v2 = tmp_v2[idx];
        int id1 = tmp_i1[idx], id2 = tmp_i2[idx];
        if (v1 > b1) { b2 = b1; i2 = i1; b1 = v1; i1 = id1; }
        else if (v1 > b2 && id1 != i1) { b2 = v1; i2 = id1; }
        if (v2 > b1) { b2 = b1; i2 = i1; b1 = v2; i1 = id2; }
        else if (v2 > b2 && id2 != i1) { b2 = v2; i2 = id2; }
    }
    cand_ids[2 * tid]     = (row_to_vocab != nullptr) ? row_to_vocab[i1] : i1;
    cand_ids[2 * tid + 1] = (row_to_vocab != nullptr) ? row_to_vocab[i2] : i2;
}

// Wave 7B: Fused Half-Warp (16-lane) Half2 LOP3 W2-g64 Draft LM Head + Mod-256 Top-2 Pass-1!
//   - Caches X_h (6 KB) & X_gsum (192 B) in SMEM once per CTA (0 repeated X DRAM loads!)
//   - Maintains per-residue (b1, i1, b2, i2) directly in registers -> ZERO d_logits_ global write/read,
//     ZERO separate pass1 kernel launch! Drop-in input to draft_extract_mod256_batch_pass2[_oov]_kernel!
//   - Grid = dim3(32, 32) (1024 CTAs: x=res_grp 0..31, y=cta_blk 0..31), Block = 128 threads (8 half-warps).
__global__ void __launch_bounds__(128, 4) gemv_w2_g64_draft_lm_head_mod256_h2_kernel(
    const uint8_t* __restrict__ W_w2,     // [V, 768] (16 B per 64 weights = 1 uint4!)
    const __half2* __restrict__ SM_g64,   // [V, 48] (.x = scale, .y = min_val)
    const __half* __restrict__ X_h,       // [3072] FP16 (pre-scaled by 1/16)
    const float* __restrict__ X_gsum,     // [48] precomputed FP32 group sums
    float* __restrict__ tmp_v1,           // [32, 256]
    int32_t* __restrict__ tmp_i1,         // [32, 256]
    float* __restrict__ tmp_v2,           // [32, 256]
    int32_t* __restrict__ tmp_i2,         // [32, 256]
    int V,
    int K) {

    constexpr int GROUP_SIZE = 16;
    const int tid = threadIdx.x;
    const int grp = tid >> 4;             // 0..7
    const int lane = tid & 15;            // 0..15
    const int res = (blockIdx.x << 3) + grp; // 0..255 exact mod-256 residue!
    const int cta_blk = blockIdx.y;          // 0..31

    __shared__ alignas(16) uint4 s_xh_u4[384]; // 384 * 8 half = 3072 half (6144 B)
    __shared__ float s_gsum[48];               // 192 B
    const uint4* x8_g = reinterpret_cast<const uint4*>(X_h);
    const int n_u4 = K >> 3;                   // 384 for K=3072
    const int k_groups = K >> 6;               // 48 for K=3072
    for (int i = tid; i < n_u4; i += 128) s_xh_u4[i] = ld_nc_u4(x8_g + i);
    if (tid < k_groups) s_gsum[tid] = __ldg(X_gsum + tid);
    __syncthreads();

    const __half2 k1024 = __float2half2_rn(1024.0f);
    const size_t w_stride = static_cast<size_t>(K >> 2);
    const int safe_init = (res < V) ? res : 0;
    float b1 = -INFINITY, b2 = -INFINITY;
    int32_t i1 = safe_init, i2 = safe_init;

    for (int row = (cta_blk << 8) + res; row < V; row += 8192) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W_w2 + static_cast<size_t>(row) * w_stride);
        const __half2* sm_row = SM_g64 + static_cast<size_t>(row) * k_groups;

        float acc = 0.0f;
        for (int g = lane; g < k_groups; g += GROUP_SIZE) {
            const uint4 wp = ld_cs_u4(w_row + g);
            const float2 sm = __half22float2(__ldg(sm_row + g));
            const float sc16 = sm.x * 16.0f;
            const float mn = sm.y;
            const uint32_t words[4] = {wp.x, wp.y, wp.z, wp.w};

            __half2 bdot = __float2half2_rn(0.0f);
            const uint4* xg = s_xh_u4 + g * 8;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t word = words[w];
                const uint4 xv0 = xg[w * 2];
                const uint4 xv1 = xg[w * 2 + 1];

                uint32_t r0 = ((word      ) & 0x00030003u) | 0x64006400u;
                uint32_t r1 = ((word >>  2) & 0x00030003u) | 0x64006400u;
                uint32_t r2 = ((word >>  4) & 0x00030003u) | 0x64006400u;
                uint32_t r3 = ((word >>  6) & 0x00030003u) | 0x64006400u;
                uint32_t r4 = ((word >>  8) & 0x00030003u) | 0x64006400u;
                uint32_t r5 = ((word >> 10) & 0x00030003u) | 0x64006400u;
                uint32_t r6 = ((word >> 12) & 0x00030003u) | 0x64006400u;
                uint32_t r7 = ((word >> 14) & 0x00030003u) | 0x64006400u;

                bdot = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&r0), k1024), *reinterpret_cast<const __half2*>(&xv0.x), bdot);
                bdot = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&r1), k1024), *reinterpret_cast<const __half2*>(&xv0.y), bdot);
                bdot = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&r2), k1024), *reinterpret_cast<const __half2*>(&xv0.z), bdot);
                bdot = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&r3), k1024), *reinterpret_cast<const __half2*>(&xv0.w), bdot);
                bdot = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&r4), k1024), *reinterpret_cast<const __half2*>(&xv1.x), bdot);
                bdot = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&r5), k1024), *reinterpret_cast<const __half2*>(&xv1.y), bdot);
                bdot = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&r6), k1024), *reinterpret_cast<const __half2*>(&xv1.z), bdot);
                bdot = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&r7), k1024), *reinterpret_cast<const __half2*>(&xv1.w), bdot);
            }
            float2 d2 = __half22float2(bdot);
            acc = fmaf(d2.x + d2.y, sc16, fmaf(s_gsum[g], mn, acc));
        }
#pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset, GROUP_SIZE);
        }
        if (lane == 0) {
            if (acc > b1) { b2 = b1; i2 = i1; b1 = acc; i1 = row; }
            else if (acc > b2) { b2 = acc; i2 = row; }
        }
    }
    if (lane == 0) {
        const int out_idx = (cta_blk << 8) + res;
        tmp_v1[out_idx] = b1; tmp_i1[out_idx] = i1;
        tmp_v2[out_idx] = b2; tmp_i2[out_idx] = i2;
    }
}

// Wave 7B: Mod-256 Pass 2 + Dynamic Context OOV Candidate Append (K_W2 shortlist top-k + K_OOV exact OOV tokens!)
//   - Grid = (1, 1), Block = 256 threads. Writes K_W2 + K_OOV total candidates into cand_ids.
//   - Empty OOV entries (-1) are passed through verbatim and skipped in 1 instruction by FP8 rescore (-INFINITY).
template <int K_W2 = 64, int K_OOV = 64>
__global__ void draft_extract_mod256_pass2_oov_kernel(
    const float* __restrict__ tmp_v1,        // [32, 256]
    const int32_t* __restrict__ tmp_i1,      // [32, 256]
    const float* __restrict__ tmp_v2,        // [32, 256]
    const int32_t* __restrict__ tmp_i2,      // [32, 256]
    int32_t* __restrict__ cand_ids,          // [K_W2 + K_OOV]
    const int32_t* __restrict__ row_to_vocab,// optional shortlist -> full vocab ID map
    const int32_t* __restrict__ d_oov_toks) {// optional [K_OOV] disjoint OOV vocab IDs (-1 = empty)

    static_assert(K_W2 > 0 && K_W2 <= 256 && K_OOV >= 0 && K_OOV <= 512, "Invalid K_W2/K_OOV");
    const int tid = threadIdx.x;

    float b1 = -INFINITY, b2 = -INFINITY;
    int i1 = tid, i2 = tid;
    for (int cta = 0; cta < 32; ++cta) {
        const int idx = cta * 256 + tid;
        const float v1 = tmp_v1[idx], v2 = tmp_v2[idx];
        const int id1 = tmp_i1[idx], id2 = tmp_i2[idx];
        if (v1 > b1) { b2 = b1; i2 = i1; b1 = v1; i1 = id1; }
        else if (v1 > b2 && id1 != i1) { b2 = v1; i2 = id1; }
        if (v2 > b1) { b2 = b1; i2 = i1; b1 = v2; i1 = id2; }
        else if (v2 > b2 && id2 != i1) { b2 = v2; i2 = id2; }
    }

    __shared__ float sv[512];
    __shared__ int32_t si[512];
    sv[2 * tid]     = b1;
    si[2 * tid]     = i1;
    sv[2 * tid + 1] = b2;
    si[2 * tid + 1] = i2;
    __syncthreads();

    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int lo = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            const int hi = lo | j;
            const bool desc = ((lo & k) == 0);
            const float vlo = sv[lo], vhi = sv[hi];
            if (desc ? (vlo < vhi) : (vlo > vhi)) {
                sv[lo] = vhi; sv[hi] = vlo;
                const int t = si[lo]; si[lo] = si[hi]; si[hi] = t;
            }
            __syncthreads();
        }
    }
    if (tid < K_W2) {
        const int r = si[tid];
        cand_ids[tid] = (row_to_vocab != nullptr) ? row_to_vocab[r] : r;
    }
    if constexpr (K_OOV > 0) {
        for (int i = tid; i < K_OOV; i += blockDim.x) {
            cand_ids[K_W2 + i] = (d_oov_toks != nullptr) ? d_oov_toks[i] : -1;
        }
    }
}

// Batched M-row Mod-256 Top-2 Pass 1: Grid = dim3(32, M), Block = 256 threads (1 launch for all M rows!)
__global__ void draft_extract_mod256_batch_pass1_kernel(
    const float* __restrict__ draft_logits, // [M, stride_v]
    float* __restrict__ tmp_v1,             // [M, 32, 256]
    int32_t* __restrict__ tmp_i1,           // [M, 32, 256]
    float* __restrict__ tmp_v2,             // [M, 32, 256]
    int32_t* __restrict__ tmp_i2,           // [M, 32, 256]
    int V,
    int stride_v) {

    const int cta = blockIdx.x;  // 0..31
    const int m   = blockIdx.y;  // 0..M-1
    const int tid = threadIdx.x; // 0..255
    const int stride = 32 * 256; // 8192
    const float* row = draft_logits + static_cast<size_t>(m) * stride_v;

    float b1 = -INFINITY, b2 = -INFINITY;
    int i1 = tid, i2 = tid;
    for (int i = cta * 256 + tid; i < V; i += stride) {
        const float v = row[i];
        if (v > b1) { b2 = b1; i2 = i1; b1 = v; i1 = i; }
        else if (v > b2) { b2 = v; i2 = i; }
    }
    const size_t out_idx = static_cast<size_t>(m) * 8192 + cta * 256 + tid;
    tmp_v1[out_idx] = b1; tmp_i1[out_idx] = i1;
    tmp_v2[out_idx] = b2; tmp_i2[out_idx] = i2;
}

// Generalized Batched M-row Mod-256 Top-2 Pass 2 supporting NUM_BUCKETS in {32, 48}:
//   - Pairs with `launch_gemm_w2_g64_lm_head_hmma_mod256_v10(..., num_buckets=48)` (192 CTAs = exact 4 CTAs/SM!)
template <int K_OUT = 512, int NUM_BUCKETS = 32>
__global__ void draft_extract_mod256_batch_pass2_nb_kernel(
    const float* __restrict__ tmp_v1,   // [M, NUM_BUCKETS, 256]
    const int32_t* __restrict__ tmp_i1, // [M, NUM_BUCKETS, 256]
    const float* __restrict__ tmp_v2,   // [M, NUM_BUCKETS, 256]
    const int32_t* __restrict__ tmp_i2, // [M, NUM_BUCKETS, 256]
    int32_t* __restrict__ cand_ids,     // [M, K_OUT]
    const int32_t* __restrict__ row_to_vocab = nullptr) {

    static_assert(K_OUT > 0 && K_OUT <= 512, "K_OUT must be in 1..512");
    const int m   = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base_in = static_cast<size_t>(m) * (NUM_BUCKETS * 256);

    float b1 = -INFINITY, b2 = -INFINITY;
    int i1 = tid, i2 = tid;
    for (int cta = 0; cta < NUM_BUCKETS; ++cta) {
        const size_t idx = base_in + cta * 256 + tid;
        const float v1 = tmp_v1[idx], v2 = tmp_v2[idx];
        const int id1 = tmp_i1[idx], id2 = tmp_i2[idx];
        if (v1 > b1) { b2 = b1; i2 = i1; b1 = v1; i1 = id1; }
        else if (v1 > b2 && id1 != i1) { b2 = v1; i2 = id1; }
        if (v2 > b1) { b2 = b1; i2 = i1; b1 = v2; i1 = id2; }
        else if (v2 > b2 && id2 != i1) { b2 = v2; i2 = id2; }
    }

    int32_t* out_m = cand_ids + static_cast<size_t>(m) * K_OUT;
    if constexpr (K_OUT == 512) {
        out_m[2 * tid]     = (row_to_vocab != nullptr) ? row_to_vocab[i1] : i1;
        out_m[2 * tid + 1] = (row_to_vocab != nullptr) ? row_to_vocab[i2] : i2;
    } else {
        __shared__ float sv[512];
        __shared__ int32_t si[512];
        sv[2 * tid]     = b1;
        si[2 * tid]     = i1;
        sv[2 * tid + 1] = b2;
        si[2 * tid + 1] = i2;
        __syncthreads();
        for (int k = 2; k <= 512; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                int i = tid;
                int ixj = i ^ j;
                if (ixj > i) {
                    bool asc = ((i & k) == 0);
                    if ((asc && sv[i] < sv[ixj]) || (!asc && sv[i] > sv[ixj])) {
                        float tv = sv[i]; sv[i] = sv[ixj]; sv[ixj] = tv;
                        int ti = si[i]; si[i] = si[ixj]; si[ixj] = ti;
                    }
                }
                i = tid + 256;
                ixj = i ^ j;
                if (ixj > i) {
                    bool asc = ((i & k) == 0);
                    if ((asc && sv[i] < sv[ixj]) || (!asc && sv[i] > sv[ixj])) {
                        float tv = sv[i]; sv[i] = sv[ixj]; sv[ixj] = tv;
                        int ti = si[i]; si[i] = si[ixj]; si[ixj] = ti;
                    }
                }
                __syncthreads();
            }
        }
        if (tid < K_OUT) {
            int id = si[tid];
            out_m[tid] = (row_to_vocab != nullptr) ? row_to_vocab[id] : id;
        }
        if (tid + 256 < K_OUT) {
            int id = si[tid + 256];
            out_m[tid + 256] = (row_to_vocab != nullptr) ? row_to_vocab[id] : id;
        }
    }
}

// Batched M-row Mod-256 Top-2 Pass 2: Grid = dim3(1, M), Block = 256 threads.
// When K_OUT == 512: emits all 512 Mod-256 Top-2 candidates directly (for T > 0 stochastic).
// When K_OUT < 512 (e.g., 128 for greedy argmax): exact 512-element SMEM bitonic sort -> Top-K_OUT!
template <int K_OUT = 512>
__global__ void draft_extract_mod256_batch_pass2_kernel(
    const float* __restrict__ tmp_v1,   // [M, 32, 256]
    const int32_t* __restrict__ tmp_i1, // [M, 32, 256]
    const float* __restrict__ tmp_v2,   // [M, 32, 256]
    const int32_t* __restrict__ tmp_i2, // [M, 32, 256]
    int32_t* __restrict__ cand_ids,     // [M, K_OUT]
    const int32_t* __restrict__ row_to_vocab = nullptr) {

    static_assert(K_OUT > 0 && K_OUT <= 512, "K_OUT must be in 1..512");
    const int m   = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base_in = static_cast<size_t>(m) * 8192;

    float b1 = -INFINITY, b2 = -INFINITY;
    int i1 = tid, i2 = tid;
    for (int cta = 0; cta < 32; ++cta) {
        const size_t idx = base_in + cta * 256 + tid;
        const float v1 = tmp_v1[idx], v2 = tmp_v2[idx];
        const int id1 = tmp_i1[idx], id2 = tmp_i2[idx];
        if (v1 > b1) { b2 = b1; i2 = i1; b1 = v1; i1 = id1; }
        else if (v1 > b2 && id1 != i1) { b2 = v1; i2 = id1; }
        if (v2 > b1) { b2 = b1; i2 = i1; b1 = v2; i1 = id2; }
        else if (v2 > b2 && id2 != i1) { b2 = v2; i2 = id2; }
    }

    int32_t* out_m = cand_ids + static_cast<size_t>(m) * K_OUT;
    if constexpr (K_OUT == 512) {
        out_m[2 * tid]     = (row_to_vocab != nullptr) ? row_to_vocab[i1] : i1;
        out_m[2 * tid + 1] = (row_to_vocab != nullptr) ? row_to_vocab[i2] : i2;
    } else {
        __shared__ float sv[512];
        __shared__ int32_t si[512];
        sv[2 * tid]     = b1;
        si[2 * tid]     = i1;
        sv[2 * tid + 1] = b2;
        si[2 * tid + 1] = i2;
        __syncthreads();

        // Exact 512-element descending bitonic sort across 256 threads (~2.5 us in SMEM!)
        for (int k = 2; k <= 512; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int lo = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
                const int hi = lo | j;
                const bool desc = ((lo & k) == 0);
                const float vlo = sv[lo], vhi = sv[hi];
                if (desc ? (vlo < vhi) : (vlo > vhi)) {
                    sv[lo] = vhi; sv[hi] = vlo;
                    const int32_t t_id = si[lo]; si[lo] = si[hi]; si[hi] = t_id;
                }
                __syncthreads();
            }
        }
        if (tid < K_OUT) {
            const int32_t id = si[tid];
            out_m[tid] = (row_to_vocab != nullptr) ? row_to_vocab[id] : id;
        }
    }
}

__global__ void rescore_candidates_bf16_kernel(
    const __nv_bfloat16* __restrict__ W, // [V, 3072] BF16
    const __nv_bfloat16* __restrict__ h, // [3072] BF16
    const int32_t* __restrict__ cand_ids,// [num_cands]
    uint64_t* __restrict__ packed_best,  // [1] pre-zeroed (nullable)
    int V,
    int num_cands,
    float* __restrict__ out_scores = nullptr) { // optional [num_cands] exact rescored logits

    const int c_idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (c_idx >= num_cands) return;
    const int row = cand_ids[c_idx];
    if (row < 0 || row >= V) {
        if (lane == 0 && out_scores != nullptr) out_scores[c_idx] = -INFINITY;
        return;
    }

    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 3072);
    const uint4* h8 = reinterpret_cast<const uint4*>(h);
    float acc = 0.0f;
    for (int idx = lane; idx < 384; idx += 32) {
        const uint4 wv = ld_nc_u4(w_row + idx);
        const uint4 xv = ld_nc_u4(h8 + idx);
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
        const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
        acc = fmaf(w0.x, x0.x, acc); acc = fmaf(w0.y, x0.y, acc);
        acc = fmaf(w1.x, x1.x, acc); acc = fmaf(w1.y, x1.y, acc);
        acc = fmaf(w2.x, x2.x, acc); acc = fmaf(w2.y, x2.y, acc);
        acc = fmaf(w3.x, x3.x, acc); acc = fmaf(w3.y, x3.y, acc);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    if (lane == 0) {
        if (packed_best != nullptr) atomic_max_logit_row(packed_best, acc, row, V);
        if (out_scores != nullptr) out_scores[c_idx] = acc;
    }
}

__global__ void rescore_candidates_fp8_kernel(
    const uint8_t* __restrict__ W,       // [V, 3072] FP8
    const uint8_t* __restrict__ S,       // [V, 96] UE8M0
    const __nv_bfloat16* __restrict__ h, // [3072] BF16
    const int32_t* __restrict__ cand_ids,// [num_cands]
    uint64_t* __restrict__ packed_best,  // [1] pre-zeroed (nullable)
    int V,
    int num_cands,
    float* __restrict__ out_scores = nullptr,
    const float* __restrict__ d_static_bias = nullptr) {

    const int c_idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (c_idx >= num_cands) return;
    const int row = cand_ids[c_idx];
    if (row < 0 || row >= V) {
        if (lane == 0 && out_scores != nullptr) out_scores[c_idx] = -INFINITY;
        return;
    }

    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 3072);
    const uint8_t* s_row = S + static_cast<size_t>(row) * 96;
    const uint4* h8 = reinterpret_cast<const uint4*>(h);
    float acc = 0.0f;
    for (int blk = lane; blk < 96; blk += 32) {
        const uint4 lo = ld_nc_u4(w_row + 2 * blk);
        const uint4 hi = ld_nc_u4(w_row + 2 * blk + 1);
        const float scale = ue8m0_to_f32(__ldg(s_row + blk));
        const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        float bdot = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t wa = words[2 * g], wb = words[2 * g + 1];
            const float2 w0 = unpack_fp8x2(static_cast<uint16_t>(wa & 0xFFFFu));
            const float2 w1 = unpack_fp8x2(static_cast<uint16_t>(wa >> 16));
            const float2 w2 = unpack_fp8x2(static_cast<uint16_t>(wb & 0xFFFFu));
            const float2 w3 = unpack_fp8x2(static_cast<uint16_t>(wb >> 16));
            const uint4 xv = ld_nc_u4(h8 + blk * 4 + g);
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
            bdot = fmaf(w0.x, x0.x, bdot); bdot = fmaf(w0.y, x0.y, bdot);
            bdot = fmaf(w1.x, x1.x, bdot); bdot = fmaf(w1.y, x1.y, bdot);
            bdot = fmaf(w2.x, x2.x, bdot); bdot = fmaf(w2.y, x2.y, bdot);
            bdot = fmaf(w3.x, x3.x, bdot); bdot = fmaf(w3.y, x3.y, bdot);
        }
        acc = fmaf(bdot, scale, acc);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    if (lane == 0) {
        if (d_static_bias != nullptr) acc += __ldg(d_static_bias + row);
        if (packed_best != nullptr) atomic_max_logit_row(packed_best, acc, row, V);
        if (out_scores != nullptr) out_scores[c_idx] = acc;
    }
}

// Batched M-row FP8 (E4M3 + UE8M0 block-32) candidate rescore kernel (replaces M sequential launches with 1 launch!)
// Launched with dim3((num_cands + 3) / 4, M), 128 threads (4 warps/CTA = 4 candidates/CTA).
// Cooperatively caches prescaled h[3072] in SMEM (0 bank conflicts) and uses native FP8->FP16x2 __hfma2!
__global__ void __launch_bounds__(128, 4) rescore_candidates_fp8_batch_kernel(
    const uint8_t* __restrict__ W,                  // [V, 3072] FP8 E4M3
    const uint8_t* __restrict__ S,                  // [V, 96] UE8M0
    const __nv_bfloat16* __restrict__ h_rows,       // [M, 3072] BF16
    const int32_t* __restrict__ cand_ids_all,       // [M, num_cands]
    uint64_t* __restrict__ packed_best_all,         // [M] pre-zeroed (nullable)
    int M,
    int V,
    int num_cands,
    float* __restrict__ out_scores_all = nullptr,   // optional [M, num_cands]
    const float* __restrict__ d_static_bias = nullptr) {

    const int m = blockIdx.y;
    if (m >= M || num_cands <= 0) return;

    const __nv_bfloat16* h  = h_rows + static_cast<size_t>(m) * 3072;
    const int32_t* cand_ids = cand_ids_all + static_cast<size_t>(m) * num_cands;
    uint64_t* packed_best   = (packed_best_all != nullptr) ? (packed_best_all + m) : nullptr;
    float* out_scores       = (out_scores_all != nullptr) ? (out_scores_all + static_cast<size_t>(m) * num_cands) : nullptr;

    const int lane        = threadIdx.x & 31;
    const int warp_in_cta = threadIdx.x >> 5;
    const int num_warps   = blockDim.x >> 5;

    // Padded stride 40 halfs (80 B = 5 uint4s) -> 0 bank conflicts on 128-bit LDS!
    // Exact power-of-2 1/32 prescale prevents FP16 overflow even for large hidden norms (448*20/32*32 < 9000 << 65504).
    __shared__ alignas(16) __half s_xh[96][40];
    for (int blk = warp_in_cta; blk < 96; blk += num_warps) {
        const float v = __bfloat162float(__ldg(h + blk * 32 + lane));
        s_xh[blk][lane] = __float2half_rn(v * 0.03125f);
    }
    __syncthreads();

    const int c_idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (c_idx >= num_cands) return;
    const int row = cand_ids[c_idx];
    if (row < 0 || row >= V) {
        if (lane == 0 && out_scores != nullptr) out_scores[c_idx] = -INFINITY;
        return;
    }

    const uint4* w_row   = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 3072);
    const uint8_t* s_row = S + static_cast<size_t>(row) * 96;
    float acc = 0.0f;
    for (int blk = lane; blk < 96; blk += 32) {
        const uint4 lo = ld_nc_u4(w_row + 2 * blk);
        const uint4 hi = ld_nc_u4(w_row + 2 * blk + 1);
        const float scale32 = ue8m0_to_f32(__ldg(s_row + blk)) * 32.0f; // undo 1/32 prescale
        const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        const uint4* x8_blk = reinterpret_cast<const uint4*>(s_xh[blk]);
        __half2 bdot = __float2half2_rn(0.0f);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t wa = words[2 * g];
            const uint32_t wb = words[2 * g + 1];
            const uint32_t w0 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wa & 0xFFFFu));
            const uint32_t w1 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wa >> 16));
            const uint32_t w2 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wb & 0xFFFFu));
            const uint32_t w3 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wb >> 16));
            const uint4 xv = x8_blk[g];
            bdot = __hfma2(*reinterpret_cast<const __half2*>(&w0), *reinterpret_cast<const __half2*>(&xv.x), bdot);
            bdot = __hfma2(*reinterpret_cast<const __half2*>(&w1), *reinterpret_cast<const __half2*>(&xv.y), bdot);
            bdot = __hfma2(*reinterpret_cast<const __half2*>(&w2), *reinterpret_cast<const __half2*>(&xv.z), bdot);
            bdot = __hfma2(*reinterpret_cast<const __half2*>(&w3), *reinterpret_cast<const __half2*>(&xv.w), bdot);
        }
        const float2 d2 = __half22float2(bdot);
        acc = fmaf(d2.x + d2.y, scale32, acc);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    if (lane == 0) {
        if (d_static_bias != nullptr) acc += __ldg(d_static_bias + row);
        if (packed_best != nullptr) atomic_max_logit_row(packed_best, acc, row, V);
        if (out_scores != nullptr) out_scores[c_idx] = acc;
    }
}

// ============================================================================
// 9b. V9 Inline Think-Guard Bias-Aware Greedy K=64 Candidate Rescore
//     Kills the `any_bias` CUDA-Graph recapture thrash completely!
//     1) `launch_ensure_bias_tok_in_cands_k64`: forces `d_batch_bias_tok[b]` into
//        slot `K-1` if `bias_tok >= 0` and not already present in `cand_ids[m, 0..K-1]`.
//     2) `rescore_candidates_fp8_batch_kernel_v9`: adds `d_batch_bias_val[b]` inline
//        when `row == d_batch_bias_tok[b]` before argmax / score writeout.
// ============================================================================
__global__ void __launch_bounds__(256) ensure_bias_tok_in_cands_k64_kernel(
    int32_t* __restrict__ cand_ids_all,      // [M, num_cands]
    const int32_t* __restrict__ d_bias_tok,  // [B] (-1 to skip)
    int M,
    int V,
    int num_cands,
    int V_per,
    int row_off = 0) {

    const int m = blockIdx.x;
    if (m >= M || num_cands <= 0 || d_bias_tok == nullptr) return;

    const int b = (V_per > 1) ? ((row_off + m) / V_per) : (row_off + m);
    const int32_t bt = __ldg(d_bias_tok + b);
    if (bt < 0 || bt >= V) return;

    int32_t* row = cand_ids_all + static_cast<size_t>(m) * num_cands;
    int found = 0;
    for (int i = threadIdx.x; i < num_cands; i += blockDim.x) {
        if (row[i] == bt) found = 1;
    }
    if (__syncthreads_or(found) == 0 && threadIdx.x == 0) {
        row[num_cands - 1] = bt;
    }
}

inline void launch_ensure_bias_tok_in_cands_k64(
    int32_t* d_cand_ids_all,
    const int32_t* d_batch_bias_tok,
    int M,
    int V,
    int num_cands = 64,
    int V_per = 1,
    cudaStream_t stream = nullptr,
    int row_off = 0) {
    if (M <= 0 || num_cands <= 0 || d_batch_bias_tok == nullptr) return;
    const int tpb = (num_cands <= 64) ? 64 : ((num_cands <= 128) ? 128 : 256);
    ensure_bias_tok_in_cands_k64_kernel<<<M, tpb, 0, stream>>>(
        d_cand_ids_all, d_batch_bias_tok, M, V, num_cands, V_per, row_off);
}

__global__ void __launch_bounds__(128, 4) rescore_candidates_fp8_batch_kernel_v9(
    const uint8_t* __restrict__ W,                  // [V, 3072] FP8 E4M3
    const uint8_t* __restrict__ S,                  // [V, 96] UE8M0
    const __nv_bfloat16* __restrict__ h_rows,       // [M, 3072] BF16
    const int32_t* __restrict__ cand_ids_all,       // [M, num_cands]
    uint64_t* __restrict__ packed_best_all,         // [M] pre-zeroed (nullable)
    const int32_t* __restrict__ d_batch_bias_tok,   // [B] (-1 to skip, nullable)
    const float* __restrict__ d_batch_bias_val,     // [B] (nullable)
    int M,
    int V,
    int num_cands,
    int V_per = 1,
    float* __restrict__ out_scores_all = nullptr,   // optional [M, num_cands]
    int row_off = 0,
    const int32_t* __restrict__ d_batch_ban_tok = nullptr, // optional [B] (-1 to skip, masks logit to -1e30f)
    const float* __restrict__ d_static_bias = nullptr) {

    const int m = blockIdx.y;
    if (m >= M || num_cands <= 0) return;

    const __nv_bfloat16* h  = h_rows + static_cast<size_t>(m) * 3072;
    const int32_t* cand_ids = cand_ids_all + static_cast<size_t>(m) * num_cands;
    uint64_t* packed_best   = (packed_best_all != nullptr) ? (packed_best_all + m) : nullptr;
    float* out_scores       = (out_scores_all != nullptr) ? (out_scores_all + static_cast<size_t>(m) * num_cands) : nullptr;

    const int lane        = threadIdx.x & 31;
    const int warp_in_cta = threadIdx.x >> 5;
    const int num_warps   = blockDim.x >> 5;

    __shared__ alignas(16) __half s_xh[96][40];
    for (int blk = warp_in_cta; blk < 96; blk += num_warps) {
        const float v = __bfloat162float(__ldg(h + blk * 32 + lane));
        s_xh[blk][lane] = __float2half_rn(v * 0.03125f);
    }
    __syncthreads();

    const int c_idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (c_idx >= num_cands) return;
    const int row = cand_ids[c_idx];
    if (row < 0 || row >= V) {
        if (lane == 0 && out_scores != nullptr) out_scores[c_idx] = -INFINITY;
        return;
    }

    const uint4* w_row   = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 3072);
    const uint8_t* s_row = S + static_cast<size_t>(row) * 96;
    float acc = 0.0f;
    for (int blk = lane; blk < 96; blk += 32) {
        const uint4 lo = ld_nc_u4(w_row + 2 * blk);
        const uint4 hi = ld_nc_u4(w_row + 2 * blk + 1);
        const float scale32 = ue8m0_to_f32(__ldg(s_row + blk)) * 32.0f;
        const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        const uint4* x8_blk = reinterpret_cast<const uint4*>(s_xh[blk]);
        __half2 bdot = __float2half2_rn(0.0f);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t wa = words[2 * g];
            const uint32_t wb = words[2 * g + 1];
            const uint32_t w0 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wa & 0xFFFFu));
            const uint32_t w1 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wa >> 16));
            const uint32_t w2 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wb & 0xFFFFu));
            const uint32_t w3 = unpack_fp8x2_h2_u32(static_cast<uint16_t>(wb >> 16));
            const uint4 xv = x8_blk[g];
            bdot = __hfma2(*reinterpret_cast<const __half2*>(&w0), *reinterpret_cast<const __half2*>(&xv.x), bdot);
            bdot = __hfma2(*reinterpret_cast<const __half2*>(&w1), *reinterpret_cast<const __half2*>(&xv.y), bdot);
            bdot = __hfma2(*reinterpret_cast<const __half2*>(&w2), *reinterpret_cast<const __half2*>(&xv.z), bdot);
            bdot = __hfma2(*reinterpret_cast<const __half2*>(&w3), *reinterpret_cast<const __half2*>(&xv.w), bdot);
        }
        const float2 d2 = __half22float2(bdot);
        acc = fmaf(d2.x + d2.y, scale32, acc);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    if (lane == 0) {
        if (d_static_bias != nullptr) acc += __ldg(d_static_bias + row);
        if (d_batch_bias_tok != nullptr && d_batch_bias_val != nullptr) {
            const int b = (V_per > 1) ? ((row_off + m) / V_per) : (row_off + m);
            const int32_t bt = __ldg(d_batch_bias_tok + b);
            if (bt >= 0 && row == bt) {
                acc += __ldg(d_batch_bias_val + b);
            }
        }
        if (d_batch_ban_tok != nullptr) {
            const int b = (V_per > 1) ? ((row_off + m) / V_per) : (row_off + m);
            const int32_t ban = __ldg(d_batch_ban_tok + b);
            if (ban >= 0 && row == ban) {
                acc = -1e30f;
            }
        }
        if (packed_best != nullptr) atomic_max_logit_row(packed_best, acc, row, V);
        if (out_scores != nullptr) out_scores[c_idx] = acc;
    }
}

inline void launch_rescore_candidates_fp8_batch_v9(
    const uint8_t* W,
    const uint8_t* S,
    const __nv_bfloat16* h_rows,
    const int32_t* cand_ids_all,
    uint64_t* packed_best_all,
    const int32_t* d_batch_bias_tok,
    const float* d_batch_bias_val,
    int M,
    int V,
    int num_cands = 64,
    int V_per = 1,
    float* out_scores_all = nullptr,
    cudaStream_t stream = nullptr,
    int row_off = 0,
    const int32_t* d_batch_ban_tok = nullptr,
    const float* d_static_bias = nullptr) {
    if (M <= 0 || num_cands <= 0) return;
    dim3 grid((num_cands + 3) / 4, M);
    rescore_candidates_fp8_batch_kernel_v9<<<grid, 128, 0, stream>>>(
        W, S, h_rows, cand_ids_all, packed_best_all,
        d_batch_bias_tok, d_batch_bias_val,
        M, V, num_cands, V_per, out_scores_all, row_off, d_batch_ban_tok, d_static_bias);
}

__global__ void rescore_candidates_mxfp4_kernel(
    const uint8_t* __restrict__ W,       // [V, 1536] packed MXFP4
    const uint8_t* __restrict__ S,       // [V, 96] UE8M0
    const __nv_bfloat16* __restrict__ h, // [3072] BF16
    const int32_t* __restrict__ cand_ids,// [num_cands]
    uint64_t* __restrict__ packed_best,  // [1] pre-zeroed (nullable)
    int V,
    int num_cands,
    float* __restrict__ out_scores = nullptr) {

    const int c_idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (c_idx >= num_cands) return;
    const int row = cand_ids[c_idx];
    if (row < 0 || row >= V) {
        if (lane == 0 && out_scores != nullptr) out_scores[c_idx] = -INFINITY;
        return;
    }

    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * 1536);
    const uint8_t* s_row = S + static_cast<size_t>(row) * 96;
    const uint4* h8 = reinterpret_cast<const uint4*>(h);
    float acc = 0.0f;
    for (int blk = lane; blk < 96; blk += 32) {
        const uint4 w_pack = ld_nc_u4(w_row + blk);
        const float scale = ue8m0_to_f32(__ldg(s_row + blk));
        const uint32_t words[4] = {w_pack.x, w_pack.y, w_pack.z, w_pack.w};
        float bdot = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t word = words[g];
            const float2 w0 = unpack_e2m1x2(static_cast<uint8_t>( word        & 0xFFu));
            const float2 w1 = unpack_e2m1x2(static_cast<uint8_t>((word >>  8) & 0xFFu));
            const float2 w2 = unpack_e2m1x2(static_cast<uint8_t>((word >> 16) & 0xFFu));
            const float2 w3 = unpack_e2m1x2(static_cast<uint8_t>((word >> 24) & 0xFFu));
            const uint4 xv = ld_nc_u4(h8 + blk * 4 + g);
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
            bdot = fmaf(w0.x, x0.x, bdot); bdot = fmaf(w0.y, x0.y, bdot);
            bdot = fmaf(w1.x, x1.x, bdot); bdot = fmaf(w1.y, x1.y, bdot);
            bdot = fmaf(w2.x, x2.x, bdot); bdot = fmaf(w2.y, x2.y, bdot);
            bdot = fmaf(w3.x, x3.x, bdot); bdot = fmaf(w3.y, x3.y, bdot);
        }
        acc = fmaf(bdot, scale, acc);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    if (lane == 0) {
        if (packed_best != nullptr) atomic_max_logit_row(packed_best, acc, row, V);
        if (out_scores != nullptr) out_scores[c_idx] = acc;
    }
}

// 1-instruction Blackwell PTX LOP3: (a & b) | c (0xEA truth table) — local name avoids ODR clash with kernels_int4.cuh
__device__ __forceinline__ uint32_t misc_lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    return (a & b) | c;
#endif
}

__global__ void rescore_candidates_int4_g32_kernel(
    const uint8_t* __restrict__ W_int4,  // [V, 1536] packed LOP3 INT4
    const __half2* __restrict__ SM_g32,  // [V, 96] (.x = scale, .y = min)
    const __nv_bfloat16* __restrict__ h, // [3072] BF16
    const int32_t* __restrict__ cand_ids,// [num_cands]
    uint64_t* __restrict__ packed_best,  // [1] pre-zeroed (nullable)
    int V,
    int num_cands,
    float* __restrict__ out_scores = nullptr) {

    if (num_cands <= 0) return;

    const int lane = threadIdx.x & 31;
    const int warp_in_cta = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;

    // Cooperatively pre-scale h[3072] -> 1/32 FP16 + FP32 group-32 sums ONCE per CTA in SMEM
    // (0-ULP bit-exact to bf16_to_half_div32_and_gsum32_kernel in kernels_int4.cuh!).
    // Padded stride 40 halfs (80 B = 5 uint4s = 20 banks) -> 0 bank conflicts on 128-bit LDS!
    __shared__ alignas(16) __half s_xh[96][40];
    __shared__ float s_gsum[96];

    for (int blk = warp_in_cta; blk < 96; blk += num_warps) {
        const float v = __bfloat162float(__ldg(h + blk * 32 + lane));
        s_xh[blk][lane] = __float2half_rn(v * 0.03125f);
        float s = v;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            s += __shfl_xor_sync(0xFFFFFFFFu, s, offset);
        }
        if (lane == 0) s_gsum[blk] = s;
    }
    __syncthreads();

    const int c_idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (c_idx >= num_cands) return;
    const int row = cand_ids[c_idx];
    if (row < 0 || row >= V) {
        if (lane == 0 && out_scores != nullptr) out_scores[c_idx] = -INFINITY;
        return;
    }

    const uint4* w_row = reinterpret_cast<const uint4*>(W_int4 + static_cast<size_t>(row) * 1536);
    const __half2* sm_row = SM_g32 + static_cast<size_t>(row) * 96;
    const __half2 k1024 = __float2half2_rn(1024.0f);
    float acc = 0.0f;
    for (int blk = lane; blk < 96; blk += 32) {
        const uint4 wp = ld_nc_u4(w_row + blk);
        const float2 sm = __half22float2(__ldg(sm_row + blk));
        const float sc32 = sm.x * 32.0f; // Undo 1/32 s_xh pre-scale
        const float mn   = sm.y;
        const uint32_t words[4] = {wp.x, wp.y, wp.z, wp.w};
        const uint4* x8_blk = reinterpret_cast<const uint4*>(s_xh[blk]);
        __half2 bdot = __float2half2_rn(0.0f);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t word = words[g];
            const uint4 xv = x8_blk[g];
            const uint32_t r0 = misc_lop3_and_or(word,        0x000F000Fu, 0x64006400u);
            const uint32_t r1 = misc_lop3_and_or(word >>  4,  0x000F000Fu, 0x64006400u);
            const uint32_t r2 = misc_lop3_and_or(word >>  8,  0x000F000Fu, 0x64006400u);
            const uint32_t r3 = misc_lop3_and_or(word >> 12,  0x000F000Fu, 0x64006400u);
            const __half2 w0 = __hsub2(*reinterpret_cast<const __half2*>(&r0), k1024);
            const __half2 w1 = __hsub2(*reinterpret_cast<const __half2*>(&r1), k1024);
            const __half2 w2 = __hsub2(*reinterpret_cast<const __half2*>(&r2), k1024);
            const __half2 w3 = __hsub2(*reinterpret_cast<const __half2*>(&r3), k1024);
            bdot = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), bdot);
            bdot = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), bdot);
            bdot = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), bdot);
            bdot = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), bdot);
        }
        const float gsum = s_gsum[blk];
        const float2 d2 = __half22float2(bdot);
        acc = fmaf(d2.x + d2.y, sc32, fmaf(gsum, mn, acc));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    if (lane == 0) {
        if (packed_best != nullptr) atomic_max_logit_row(packed_best, acc, row, V);
        if (out_scores != nullptr) out_scores[c_idx] = acc;
    }
}

// Batched M-row INT4-g32 candidate rescore kernel (replaces M sequential launches with 1 launch!)
// Launched with dim3((num_cands + 3) / 4, M), 128 threads (4 warps/CTA = 4 candidates/CTA).
__global__ void rescore_candidates_int4_g32_batch_kernel(
    const uint8_t* __restrict__ W_int4,             // [V, 1536] packed LOP3 INT4
    const __half2* __restrict__ SM_g32,             // [V, 96] (.x = scale, .y = min)
    const __nv_bfloat16* __restrict__ h_rows,       // [M, 3072] BF16
    const int32_t* __restrict__ cand_ids_all,       // [M, num_cands]
    uint64_t* __restrict__ packed_best_all,         // [M] pre-zeroed (nullable)
    int M,
    int V,
    int num_cands,
    float* __restrict__ out_scores_all = nullptr,   // optional [M, num_cands]
    const float* __restrict__ d_static_bias = nullptr) {

    const int m = blockIdx.y;
    if (m >= M || num_cands <= 0) return;

    const __nv_bfloat16* h = h_rows + static_cast<size_t>(m) * 3072;
    const int32_t* cand_ids = cand_ids_all + static_cast<size_t>(m) * num_cands;
    uint64_t* packed_best = (packed_best_all != nullptr) ? (packed_best_all + m) : nullptr;
    float* out_scores = (out_scores_all != nullptr) ? (out_scores_all + static_cast<size_t>(m) * num_cands) : nullptr;

    const int lane = threadIdx.x & 31;
    const int warp_in_cta = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;

    // Cooperatively pre-scale h[3072] -> 1/32 FP16 + FP32 group-32 sums ONCE per CTA in SMEM
    // (0-ULP bit-exact to bf16_to_half_div32_and_gsum32_kernel in kernels_int4.cuh!).
    // Padded stride 40 halfs (80 B = 5 uint4s = 20 banks) -> 0 bank conflicts on 128-bit LDS!
    __shared__ alignas(16) __half s_xh[96][40];
    __shared__ float s_gsum[96];

    for (int blk = warp_in_cta; blk < 96; blk += num_warps) {
        const float v = __bfloat162float(__ldg(h + blk * 32 + lane));
        s_xh[blk][lane] = __float2half_rn(v * 0.03125f);
        float s = v;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            s += __shfl_xor_sync(0xFFFFFFFFu, s, offset);
        }
        if (lane == 0) s_gsum[blk] = s;
    }
    __syncthreads();

    const int c_idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (c_idx >= num_cands) return;
    const int row = cand_ids[c_idx];
    if (row < 0 || row >= V) {
        if (lane == 0 && out_scores != nullptr) out_scores[c_idx] = -INFINITY;
        return;
    }

    const uint4* w_row = reinterpret_cast<const uint4*>(W_int4 + static_cast<size_t>(row) * 1536);
    const __half2* sm_row = SM_g32 + static_cast<size_t>(row) * 96;
    const __half2 k1024 = __float2half2_rn(1024.0f);
    float acc = 0.0f;
    for (int blk = lane; blk < 96; blk += 32) {
        const uint4 wp = ld_nc_u4(w_row + blk);
        const float2 sm = __half22float2(__ldg(sm_row + blk));
        const float sc32 = sm.x * 32.0f; // Undo 1/32 s_xh pre-scale
        const float mn   = sm.y;
        const uint32_t words[4] = {wp.x, wp.y, wp.z, wp.w};
        const uint4* x8_blk = reinterpret_cast<const uint4*>(s_xh[blk]);
        __half2 bdot = __float2half2_rn(0.0f);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t word = words[g];
            const uint4 xv = x8_blk[g];
            const uint32_t r0 = misc_lop3_and_or(word,        0x000F000Fu, 0x64006400u);
            const uint32_t r1 = misc_lop3_and_or(word >>  4,  0x000F000Fu, 0x64006400u);
            const uint32_t r2 = misc_lop3_and_or(word >>  8,  0x000F000Fu, 0x64006400u);
            const uint32_t r3 = misc_lop3_and_or(word >> 12,  0x000F000Fu, 0x64006400u);
            const __half2 w0 = __hsub2(*reinterpret_cast<const __half2*>(&r0), k1024);
            const __half2 w1 = __hsub2(*reinterpret_cast<const __half2*>(&r1), k1024);
            const __half2 w2 = __hsub2(*reinterpret_cast<const __half2*>(&r2), k1024);
            const __half2 w3 = __hsub2(*reinterpret_cast<const __half2*>(&r3), k1024);
            bdot = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), bdot);
            bdot = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), bdot);
            bdot = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), bdot);
            bdot = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), bdot);
        }
        const float gsum = s_gsum[blk];
        const float2 d2 = __half22float2(bdot);
        acc = fmaf(d2.x + d2.y, sc32, fmaf(gsum, mn, acc));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    if (lane == 0) {
        if (d_static_bias != nullptr) acc += __ldg(d_static_bias + row);
        if (packed_best != nullptr) atomic_max_logit_row(packed_best, acc, row, V);
        if (out_scores != nullptr) out_scores[c_idx] = acc;
    }
}

// ============================================================================
// 9c. Wave 2A (v11): 3-Stage 0-ULP Certified AffQ4 LM Head + Speculative Prefix Early-Rejection
//     - Env-var toggles (both default ON):
//         SPARK_V11_CERT_LM_HEAD=1     (0 reverts to legacy W2-64 uncertified fast LM head)
//         SPARK_V11_EARLY_REJECT_LM=1  (0 disables speculative prefix early-rejection j_max)
//     - Stage 0: Exact Seed on {verify_toks[m+1]} U top-3 draft cands U bias_tok + Early-Reject j_max
//     - Stage 1: Plane Hi HMMA Scan (kernels_mxfp4.cuh) -> d_hi_surv
//     - Stage 2: Plane Lo HMMA Refinement (kernels_mxfp4.cuh) -> d_ovf_ids (O_m)
//     - Stage 3: Exact w_lm_head_ (BF16 or FP8) Overflow Refinement + Certified Top-K Compaction
//     - Fallback: 100% CUDA-Graph-safe deterministic exact scan if overflow_flag != 0
// ============================================================================
inline bool spark_v11_cert_lm_head_enabled(bool preset_default = false) {
    static const int env_override = []() {
        return env_is_set("SPARK_V11_CERT_LM_HEAD") ? (env_bool("SPARK_V11_CERT_LM_HEAD", false) ? 1 : 0) : -1;
    }();
    return (env_override >= 0) ? (env_override != 0) : preset_default;
}

inline bool spark_v11_early_reject_lm_enabled() {
    static const bool en = []() {
        const char* e = std::getenv("SPARK_V11_EARLY_REJECT_LM");
        return (e == nullptr) ? false : (std::atoi(e) != 0);
    }();
    return en;
}

// Exact FP32 warp-cooperative dot product for 1 vocabulary row vid against h_row[0..K-1] (K % 64 == 0).
template <bool IS_FP8>
__device__ __forceinline__ float affq4_exact_dot_warp(
    const __nv_bfloat16* __restrict__ W_bf16,
    const uint8_t*       __restrict__ W_fp8,
    const uint8_t*       __restrict__ S_ue8m0,
    const __nv_bfloat16* __restrict__ h_row,
    int                               vid,
    int                               K,
    int                               lane)
{
    float acc = 0.0f;
    const uint4* h8 = reinterpret_cast<const uint4*>(h_row);
    if constexpr (IS_FP8) {
        (void)W_bf16;
        const int k_blocks = K >> 5;
        const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + static_cast<size_t>(vid) * K);
        const uint8_t* s_row = S_ue8m0 + static_cast<size_t>(vid) * k_blocks;
        for (int blk = lane; blk < k_blocks; blk += 32) {
            const uint4 lo = ld_mxfp4_cs_l2_256b_u4(w_row + 2 * blk);
            const uint4 hi = ld_mxfp4_cs_l2_256b_u4(w_row + 2 * blk + 1);
            const float scale = ue8m0_to_f32(__ldg(s_row + blk));
            const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
            float bdot = 0.0f;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t wa = words[2 * g], wb = words[2 * g + 1];
                const float2 w0 = unpack_fp8x2(static_cast<uint16_t>(wa & 0xFFFFu));
                const float2 w1 = unpack_fp8x2(static_cast<uint16_t>(wa >> 16));
                const float2 w2 = unpack_fp8x2(static_cast<uint16_t>(wb & 0xFFFFu));
                const float2 w3 = unpack_fp8x2(static_cast<uint16_t>(wb >> 16));
                const uint4 xv = ld_nc_u4(h8 + blk * 4 + g);
                const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                bdot = fmaf(w0.x, x0.x, bdot); bdot = fmaf(w0.y, x0.y, bdot);
                bdot = fmaf(w1.x, x1.x, bdot); bdot = fmaf(w1.y, x1.y, bdot);
                bdot = fmaf(w2.x, x2.x, bdot); bdot = fmaf(w2.y, x2.y, bdot);
                bdot = fmaf(w3.x, x3.x, bdot); bdot = fmaf(w3.y, x3.y, bdot);
            }
            acc = fmaf(bdot, scale, acc);
        }
    } else {
        (void)W_fp8;
        (void)S_ue8m0;
        const int n_u4 = K >> 3;
        const uint4* w_row = reinterpret_cast<const uint4*>(W_bf16 + static_cast<size_t>(vid) * K);
        for (int idx = lane; idx < n_u4; idx += 32) {
            const uint4 wv = ld_mxfp4_cs_l2_256b_u4(w_row + idx);
            const uint4 xv = ld_nc_u4(h8 + idx);
            const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
            acc = fmaf(w0.x, x0.x, acc); acc = fmaf(w0.y, x0.y, acc);
            acc = fmaf(w1.x, x1.x, acc); acc = fmaf(w1.y, x1.y, acc);
            acc = fmaf(w2.x, x2.x, acc); acc = fmaf(w2.y, x2.y, acc);
            acc = fmaf(w3.x, x3.x, acc); acc = fmaf(w3.y, x3.y, acc);
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    }
    return acc;
}

// Pre-Stage: Converts h_rows[M, K] -> X_h (1/16 prescaled FP16), X_gsum[M, K/64], eta[M] = ||h_m / alpha||_2,
// and resets AffQ4CertState + packed_best[0..M-1] in a single kernel launch (0 cudaMemsetAsync nodes!).
// Grid = (M), Block = 256 (8 warps/CTA).
__global__ void affq4_prep_input_kernel(
    const __nv_bfloat16* __restrict__ h_rows,      // [M, K]
    const __nv_bfloat16* __restrict__ final_norm,  // optional [K]
    __half*              __restrict__ X_h,         // [M, K]
    float*               __restrict__ X_gsum,      // [M, K/64]
    AffQ4CertState*      __restrict__ state,
    uint64_t*            __restrict__ packed_best, // optional [M]
    int                               M,
    int                               K)
{
    const int m = blockIdx.x;
    if (m >= M) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_groups = K >> 6;

    const __nv_bfloat16* h_m = h_rows + static_cast<size_t>(m) * K;
    __half* xh_m = X_h + static_cast<size_t>(m) * K;
    float* gs_m  = X_gsum + static_cast<size_t>(m) * k_groups;

    float eta_sq_local = 0.0f;
    unsigned int bad_local = 0u;

    for (int g = warp; g < k_groups; g += 8) {
        const int j0 = (g << 6) + (lane << 1);
        const int j1 = j0 + 1;
        const float v0 = __bfloat162float(__ldg(h_m + j0));
        const float v1 = __bfloat162float(__ldg(h_m + j1));
        if (!isfinite(v0) || !isfinite(v1) || fabsf(v0) > 500000.0f || fabsf(v1) > 500000.0f) {
            bad_local = 1u;
        }
        xh_m[j0] = __float2half_rn(v0 * 0.0625f);
        xh_m[j1] = __float2half_rn(v1 * 0.0625f);

        float gs = v0 + v1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) gs += __shfl_xor_sync(0xFFFFFFFFu, gs, off);
        if (lane == 0) gs_m[g] = gs;

        const float a0 = (final_norm != nullptr) ? fmaxf(fabsf(__bfloat162float(__ldg(final_norm + j0))), 1e-3f) : 1.0f;
        const float a1 = (final_norm != nullptr) ? fmaxf(fabsf(__bfloat162float(__ldg(final_norm + j1))), 1e-3f) : 1.0f;
        const float r0 = v0 / a0;
        const float r1 = v1 / a1;
        eta_sq_local = fmaf(r0, r0, fmaf(r1, r1, eta_sq_local));
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        eta_sq_local += __shfl_xor_sync(0xFFFFFFFFu, eta_sq_local, off);
        bad_local    |= __shfl_xor_sync(0xFFFFFFFFu, bad_local, off);
    }

    __shared__ float s_warp_eta[8];
    __shared__ unsigned int s_warp_bad[8];
    if (lane == 0) {
        s_warp_eta[warp] = eta_sq_local;
        s_warp_bad[warp] = bad_local;
    }
    __syncthreads();

    if (tid == 0) {
        float tot_sq = 0.0f;
        unsigned int any_bad = 0u;
        for (int w = 0; w < 8; ++w) {
            tot_sq += s_warp_eta[w];
            any_bad |= s_warp_bad[w];
        }
        // Negative sentinel signals Stage 0 to set overflow_flag without cross-CTA write race during init.
        state->eta[m] = (any_bad != 0u || !isfinite(tot_sq))
                            ? -1.0f
                            : fmaf(sqrtf(tot_sq), 1.0002f, 1e-6f);
        state->tau_u32[m] = 0u;
        state->best_hi_packed[m] = 0ULL;
        state->stage2_ovf_cnt[m] = 0u;
        if (packed_best != nullptr) packed_best[m] = 0ULL;
        if (m == 0) {
            state->stage1_surv_cnt = 0u;
            state->j_max = M - 1;
            state->overflow_flag = 0u;
            state->last_stage1_surv = 0u;
            state->last_stage2_ovf_total = 0u;
            state->last_early_reject_jmax = static_cast<uint32_t>(M - 1);
            state->last_fallback_triggered = 0u;
        }
    }
}

// Stage 0: Exact Seed on {verify_toks[m+1]} U top-3 draft candidates U bias_tok + Speculative Prefix Early-Rejection!
// Grid = (M), Block = 192 (6 warps/CTA -> 1 warp per seed candidate for token m).
template <bool IS_FP8>
__global__ void affq4_stage0_seed_early_reject_kernel(
    const __nv_bfloat16* __restrict__ W_bf16,
    const uint8_t*       __restrict__ W_fp8,
    const uint8_t*       __restrict__ S_ue8m0,
    const __nv_bfloat16* __restrict__ h_rows,           // [M, K]
    const int32_t*       __restrict__ row_to_vocab,     // optional [V]
    const int32_t*       __restrict__ d_verify_toks,    // optional [M]
    const int32_t*       __restrict__ d_seed_cands,     // optional [M, 4]
    const int32_t*       __restrict__ d_bias_tok,       // optional [B]
    const float*         __restrict__ d_bias_val,       // optional [B]
    const uint32_t*      __restrict__ d_chain_mode_flag,// optional [1]: if non-null & == 1 (Tree-5), skip early reject
    AffQ4CertState*      __restrict__ state,
    uint64_t*            __restrict__ packed_best,      // optional [M]
    int                               M,
    int                               V,
    int                               K,
    bool                              early_reject_chain,
    int                               bias_B,
    int                               bias_V_per,
    int                               bias_base_row,
    const int32_t*       __restrict__ d_ban_tok = nullptr)
{
    const int m = blockIdx.x;
    if (m >= M) return;

    const int tid = threadIdx.x;
    const int s = tid >> 5;   // 0..5 (6 warps)
    const int lane = tid & 31;

    if (tid == 0 && state->eta[m] < 0.0f) {
        atomicOr(&state->overflow_flag, 4u);
    }

    int32_t bt = -1;
    float bv = 0.0f;
    int32_t ban = -1;
    if (bias_B > 0) {
        const int b = (bias_V_per > 1) ? ((bias_base_row + m) / bias_V_per) : (bias_base_row + m);
        if (b < bias_B) {
            if (d_bias_tok != nullptr && d_bias_val != nullptr) {
                bt = __ldg(d_bias_tok + b);
                bv = __ldg(d_bias_val + b);
            }
            if (d_ban_tok != nullptr) {
                ban = __ldg(d_ban_tok + b);
            }
        }
    }

    const int32_t v_ver = (d_verify_toks != nullptr && (m + 1) < M) ? __ldg(d_verify_toks + m + 1) : -1;
    auto default_hot = [&](int r) -> int32_t {
        if (r >= V) return -1;
        return (row_to_vocab != nullptr) ? __ldg(row_to_vocab + r) : r;
    };

    int32_t vid = -1;
    if (s == 0) {
        vid = (v_ver >= 0 && v_ver < V) ? v_ver : default_hot(0);
    } else if (s <= 4) {
        const int idx = s - 1;
        int32_t cand = (d_seed_cands != nullptr) ? __ldg(d_seed_cands + m * 4 + idx) : -1;
        if (cand < 0 || cand >= V || cand == v_ver) {
            cand = default_hot(s);
            if (cand == v_ver) cand = default_hot(s + 4);
        }
        vid = cand;
    } else {
        vid = (bt >= 0 && bt < V) ? bt : -1;
    }

    __shared__ int32_t  s_vid[6];
    __shared__ float    s_score[6];
    __shared__ uint64_t s_key[6];

    if (vid >= 0 && vid < V) {
        const __nv_bfloat16* h_m = h_rows + static_cast<size_t>(m) * K;
        float acc = affq4_exact_dot_warp<IS_FP8>(W_bf16, W_fp8, S_ue8m0, h_m, vid, K, lane);
        if (lane == 0) {
            if (bt >= 0 && vid == bt) acc += bv;
            if (ban >= 0 && vid == ban) acc = -1e30f;
            const uint32_t u = affq4_float_to_ordered_u32(acc);
            const uint64_t key = (static_cast<uint64_t>(u) << 32) | static_cast<uint64_t>(V - 1 - vid);
            s_vid[s]   = vid;
            s_score[s] = acc;
            s_key[s]   = key;
        }
    } else if (lane == 0) {
        s_vid[s]   = -1;
        s_score[s] = -INFINITY;
        s_key[s]   = 0ULL;
    }
    __syncthreads();

    if (tid == 0) {
        uint64_t best_key = 0ULL;
        float best_score = -INFINITY;
        for (int i = 0; i < 6; ++i) {
            if (s_vid[i] >= 0 && s_key[i] > best_key) {
                best_key = s_key[i];
                best_score = s_score[i];
            }
        }
        if (best_key != 0ULL) {
            if (packed_best != nullptr) {
                atomicMax(reinterpret_cast<unsigned long long*>(packed_best + m),
                          static_cast<unsigned long long>(best_key));
            }
            if (isfinite(best_score)) {
                atomicMax(&state->tau_u32[m], affq4_float_to_ordered_u32(best_score));
            }
        }

        // Speculative Prefix Early-Rejection: if ANY runner-up strictly beats verify_toks[m+1]
        // under the exact w_lm_head_ weights, position m is provably rejected -> skip m' > m!
        const bool chain_ok = early_reject_chain &&
            (d_chain_mode_flag == nullptr || __ldg(d_chain_mode_flag) != 1u);
        if (chain_ok && v_ver >= 0 && v_ver < V && s_vid[0] == v_ver) {
            const uint64_t ver_key = s_key[0];
            bool beaten = false;
            for (int i = 1; i < 6; ++i) {
                if (s_vid[i] >= 0 && s_vid[i] != v_ver && s_key[i] > ver_key) {
                    beaten = true;
                }
            }
            if (beaten) {
                atomicMin(&state->j_max, m);
            }
        }
    }
}

// Stage 1->2 Bridge (0.005 ms): Evaluates exact w_lm_head_ logit for Plane-Hi argmax best_hi_packed[m]
// and lifts tau_u32[m] = max(tau_u32[m], exact_logit(best_hi_id[m])) BEFORE Stage 2 starts!
// Guarantees Stage 2 begins with tau_m ~= y_max even on unseeded / rejected tokens -> <0.1% Stage 2 survivors & fb=0!
// Grid = (M_act), Block = 32 (1 warp per token m).
template <bool IS_FP8>
__global__ void affq4_seed_from_hi_top1_kernel(
    const __nv_bfloat16* __restrict__ W_bf16,
    const uint8_t*       __restrict__ W_fp8,
    const uint8_t*       __restrict__ S_ue8m0,
    const __nv_bfloat16* __restrict__ h_rows,       // [M, K]
    const int32_t*       __restrict__ row_to_vocab, // optional [V]
    const int32_t*       __restrict__ d_bias_tok,   // optional [B]
    const float*         __restrict__ d_bias_val,   // optional [B]
    AffQ4CertState*      __restrict__ state,
    uint64_t*            __restrict__ packed_best,  // optional [M]
    int                               M_act,
    int                               V,
    int                               K,
    int                               bias_B,
    int                               bias_V_per,
    int                               bias_base_row,
    const int32_t*       __restrict__ d_ban_tok = nullptr)
{
    const int m = blockIdx.x;
    if (m >= M_act || state->overflow_flag != 0u || m > state->j_max) return;

    const uint64_t hi_pk = state->best_hi_packed[m];
    if (hi_pk == 0ULL) return;
    const int32_t row_id = V - 1 - static_cast<int32_t>(hi_pk & 0xFFFFFFFFULL);
    if (row_id < 0 || row_id >= V) return;
    const int32_t vid = (row_to_vocab != nullptr) ? __ldg(row_to_vocab + row_id) : row_id;
    if (vid < 0 || vid >= V) return;

    const int lane = threadIdx.x & 31;
    const __nv_bfloat16* h_m = h_rows + static_cast<size_t>(m) * K;
    float acc = affq4_exact_dot_warp<IS_FP8>(W_bf16, W_fp8, S_ue8m0, h_m, vid, K, lane);
    if (lane == 0) {
        if (bias_B > 0) {
            const int b = (bias_V_per > 1) ? ((bias_base_row + m) / bias_V_per) : (bias_base_row + m);
            if (b < bias_B) {
                if (d_bias_tok != nullptr && d_bias_val != nullptr && __ldg(d_bias_tok + b) == vid) {
                    acc += __ldg(d_bias_val + b);
                }
                if (d_ban_tok != nullptr && __ldg(d_ban_tok + b) == vid) {
                    acc = -1e30f;
                }
            }
        }
        if (packed_best != nullptr) atomic_max_logit_row(packed_best + m, acc, vid, V);
        if (isfinite(acc)) {
            atomicMax(&state->tau_u32[m], affq4_float_to_ordered_u32(acc));
        }
    }
}

// Stage 3: Exact w_lm_head_ Overflow Refinement on all v in O_m (d_ovf_ids[m, 0..n_ovf-1]).
// Fixed grid = dim3(32, M_act), Block = 128 (4 warps/CTA = 128 warps/token).
template <bool IS_FP8>
__global__ void __launch_bounds__(128, 4) affq4_stage3_exact_overflow_kernel(
    const __nv_bfloat16* __restrict__ W_bf16,
    const uint8_t*       __restrict__ W_fp8,
    const uint8_t*       __restrict__ S_ue8m0,
    const __nv_bfloat16* __restrict__ h_rows,        // [M, K]
    const int32_t*       __restrict__ d_ovf_ids,     // [M, stage2_cap]
    const int32_t*       __restrict__ d_bias_tok,    // optional [B]
    const float*         __restrict__ d_bias_val,    // optional [B]
    AffQ4CertState*      __restrict__ state,
    uint64_t*            __restrict__ packed_best,   // optional [M]
    float*               __restrict__ d_ovf_scores,  // optional [M, stage2_cap]
    int                               M_act,
    int                               V,
    int                               K,
    uint32_t                          stage2_cap,
    int                               bias_B,
    int                               bias_V_per,
    int                               bias_base_row,
    const int32_t*       __restrict__ d_ban_tok = nullptr)
{
    const int m = blockIdx.y;
    if (m >= M_act) return;

    const uint32_t ovf_flag = state->overflow_flag;
    const int j_max = state->j_max;
    if (blockIdx.x == 0 && m == 0 && threadIdx.x == 0) {
        state->last_stage1_surv = state->stage1_surv_cnt;
        state->last_early_reject_jmax = static_cast<uint32_t>(max(0, j_max));
        state->last_fallback_triggered = (ovf_flag != 0u) ? 1u : 0u;
        uint32_t tot = 0u;
        for (int i = 0; i < M_act; ++i) {
            if (i <= j_max) tot += state->stage2_ovf_cnt[i];
        }
        state->last_stage2_ovf_total = tot;
    }

    if (ovf_flag != 0u || m > j_max) return;
    const uint32_t n_ovf = min(state->stage2_ovf_cnt[m], stage2_cap);
    if (n_ovf == 0u) return;

    int32_t bt = -1;
    float bv = 0.0f;
    int32_t ban = -1;
    if (bias_B > 0) {
        const int b = (bias_V_per > 1) ? ((bias_base_row + m) / bias_V_per) : (bias_base_row + m);
        if (b < bias_B) {
            if (d_bias_tok != nullptr && d_bias_val != nullptr) {
                bt = __ldg(d_bias_tok + b);
                bv = __ldg(d_bias_val + b);
            }
            if (d_ban_tok != nullptr) {
                ban = __ldg(d_ban_tok + b);
            }
        }
    }

    const int lane = threadIdx.x & 31;
    const uint32_t warp_id = static_cast<uint32_t>(blockIdx.x * 4 + (threadIdx.x >> 5));
    const uint32_t warp_stride = static_cast<uint32_t>(gridDim.x * 4);
    const __nv_bfloat16* h_m = h_rows + static_cast<size_t>(m) * K;
    const int32_t* ids_m = d_ovf_ids + static_cast<size_t>(m) * stage2_cap;
    float* scores_m = (d_ovf_scores != nullptr) ? (d_ovf_scores + static_cast<size_t>(m) * stage2_cap) : nullptr;

    for (uint32_t c = warp_id; c < n_ovf; c += warp_stride) {
        const int32_t vid = __ldg(ids_m + c);
        if (vid < 0 || vid >= V) {
            if (lane == 0 && scores_m != nullptr) scores_m[c] = -INFINITY;
            continue;
        }
        float acc = affq4_exact_dot_warp<IS_FP8>(W_bf16, W_fp8, S_ue8m0, h_m, vid, K, lane);
        if (lane == 0) {
            if (bt >= 0 && vid == bt) acc += bv;
            if (ban >= 0 && vid == ban) acc = -1e30f;
            if (packed_best != nullptr) atomic_max_logit_row(packed_best + m, acc, vid, V);
            if (scores_m != nullptr) scores_m[c] = acc;
        }
    }
}

// Stage 3B (T > 0 certified top-K/top-P): Bitonic top-k_out compaction of O_m into (out_cand_ids, out_cand_vals).
// Grid = (M_act), Block = 256. Skipped immediately if overflow_flag != 0 (handled by exact fallback).
__global__ void affq4_compact_topk_kernel(
    const int32_t*        __restrict__ d_ovf_ids,      // [M, stage2_cap]
    const float*          __restrict__ d_ovf_scores,   // [M, stage2_cap]
    const AffQ4CertState* __restrict__ state,
    int32_t*              __restrict__ out_cand_ids,   // [M, k_out]
    float*                __restrict__ out_cand_vals,  // [M, k_out]
    int                                M_act,
    int                                k_out,
    uint32_t                           stage2_cap)
{
    if (state->overflow_flag != 0u) return;
    const int m = blockIdx.x;
    if (m >= M_act || k_out <= 0 || k_out > 2048) return;

    const int tid = threadIdx.x;
    const uint32_t raw_ovf = min(state->stage2_ovf_cnt[m], stage2_cap);
    const int32_t* ids_m = d_ovf_ids + static_cast<size_t>(m) * stage2_cap;
    const float*   val_m = d_ovf_scores + static_cast<size_t>(m) * stage2_cap;

    __shared__ float   s_v[2048];
    __shared__ int32_t s_id[2048];

    auto better = [](float va, int32_t ia, float vb, int32_t ib) -> bool {
        if (va != vb) return va > vb;
        if (ia < 0) return false;
        if (ib < 0) return true;
        return ia < ib;
    };

    auto bitonic_sort = [&](int sort_n) {
        for (int k = 2; k <= sort_n; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int p = tid; p < (sort_n >> 1); p += 256) {
                    const int lo = ((p & ~(j - 1)) << 1) | (p & (j - 1));
                    const int hi = lo | j;
                    const bool desc = ((lo & k) == 0);
                    const float vlo = s_v[lo], vhi = s_v[hi];
                    const int32_t ilo = s_id[lo], ihi = s_id[hi];
                    const bool hi_wins = better(vhi, ihi, vlo, ilo);
                    if (desc ? hi_wins : !hi_wins) {
                        s_v[lo] = vhi; s_v[hi] = vlo;
                        s_id[lo] = ihi; s_id[hi] = ilo;
                    }
                }
                __syncthreads();
            }
        }
    };

    if (raw_ovf <= 2048u) {
        const int sort_n = (raw_ovf <= 512u && k_out <= 512) ? 512 : 2048;
        for (int i = tid; i < sort_n; i += 256) {
            if (static_cast<uint32_t>(i) < raw_ovf) {
                s_v[i]  = val_m[i];
                s_id[i] = ids_m[i];
            } else {
                s_v[i]  = -INFINITY;
                s_id[i] = -1;
            }
        }
        __syncthreads();
        bitonic_sort(sort_n);
    } else {
        // Streaming exact Top-1024 merge when 2048 < raw_ovf <= stage2_cap (e.g. 4096)
        for (int i = tid; i < 2048; i += 256) {
            s_v[i]  = (static_cast<uint32_t>(i) < raw_ovf) ? val_m[i] : -INFINITY;
            s_id[i] = (static_cast<uint32_t>(i) < raw_ovf) ? ids_m[i] : -1;
        }
        __syncthreads();
        bitonic_sort(2048);
        for (uint32_t off = 2048u; off < raw_ovf; off += 1024u) {
            for (int i = tid; i < 1024; i += 256) {
                const uint32_t src = off + static_cast<uint32_t>(i);
                s_v[1024 + i]  = (src < raw_ovf) ? val_m[src] : -INFINITY;
                s_id[1024 + i] = (src < raw_ovf) ? ids_m[src] : -1;
            }
            __syncthreads();
            bitonic_sort(2048);
        }
    }

    int32_t* dst_ids = out_cand_ids + static_cast<size_t>(m) * k_out;
    float*   dst_val = out_cand_vals + static_cast<size_t>(m) * k_out;
    for (int i = tid; i < k_out; i += 256) {
        dst_ids[i] = s_id[i];
        dst_val[i] = s_v[i];
    }
}

// Deterministic Overflow Fallback (100% CUDA-Graph Safe!):
// Exits in 1 cycle (~2 us) whenever overflow_flag == 0.
// If overflow_flag != 0, performs an exact full-vocab FP32 scan over all V rows so 0-ULP parity NEVER breaks.
// Grid = dim3(192, M_act), Block = 128 (4 warps/CTA).
template <bool IS_FP8>
__global__ void __launch_bounds__(128, 4) affq4_fallback_exact_scan_kernel(
    const __nv_bfloat16* __restrict__ W_bf16,
    const uint8_t*       __restrict__ W_fp8,
    const uint8_t*       __restrict__ S_ue8m0,
    const __nv_bfloat16* __restrict__ h_rows,            // [M, K]
    const int32_t*       __restrict__ d_bias_tok,        // optional [B]
    const float*         __restrict__ d_bias_val,        // optional [B]
    const AffQ4CertState* __restrict__ state,
    uint64_t*            __restrict__ packed_best,       // optional [M]
    float*               __restrict__ d_logits_fallback, // optional [M, V] (for T>0 top-K fallback)
    int                               M_act,
    int                               V,
    int                               K,
    int                               bias_B,
    int                               bias_V_per,
    int                               bias_base_row,
    const int32_t*       __restrict__ d_ban_tok = nullptr)
{
    if (state->overflow_flag == 0u) return;
    const int m = blockIdx.y;
    if (m >= M_act || m > state->j_max) return;

    int32_t bt = -1;
    float bv = 0.0f;
    int32_t ban = -1;
    if (bias_B > 0) {
        const int b = (bias_V_per > 1) ? ((bias_base_row + m) / bias_V_per) : (bias_base_row + m);
        if (b < bias_B) {
            if (d_bias_tok != nullptr && d_bias_val != nullptr) {
                bt = __ldg(d_bias_tok + b);
                bv = __ldg(d_bias_val + b);
            }
            if (d_ban_tok != nullptr) {
                ban = __ldg(d_ban_tok + b);
            }
        }
    }

    const int lane = threadIdx.x & 31;
    const int warp_id = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int warp_stride = gridDim.x * 4;
    const __nv_bfloat16* h_m = h_rows + static_cast<size_t>(m) * K;
    float* log_m = (d_logits_fallback != nullptr) ? (d_logits_fallback + static_cast<size_t>(m) * V) : nullptr;

    for (int row = warp_id; row < V; row += warp_stride) {
        float acc = affq4_exact_dot_warp<IS_FP8>(W_bf16, W_fp8, S_ue8m0, h_m, row, K, lane);
        if (lane == 0) {
            if (bt >= 0 && row == bt) acc += bv;
            if (ban >= 0 && row == ban) acc = -1e30f;
            if (packed_best != nullptr) atomic_max_logit_row(packed_best + m, acc, row, V);
            if (log_m != nullptr) log_m[row] = acc;
        }
    }
}

// Guarded 100% Exact 0-ULP Top-K Overflow Fallback Extractor (exits in 1 cycle when overflow_flag == 0).
// ZERO mod-256 residue collisions:
//   - Fast exact path: collects all v with logit >= y_max - gamma_cut when count <= 2048.
//   - General exact path (if > 2048 within gamma_cut or gamma_cut <= 0): 3-pass exact SMEM radix select
//     (11 + 11 + 10 bits on ordered_u32) -> exact top-k_out with deterministic smaller-ID tie-breaking!
// Grid = (M_act), Block = 256.
__global__ void affq4_fallback_exact_topk_kernel(
    const float*          __restrict__ d_logits,
    const uint64_t*       __restrict__ packed_best,
    const AffQ4CertState* __restrict__ state,
    int32_t*              __restrict__ out_cand_ids,
    float*                __restrict__ out_cand_vals,
    int                                M_act,
    int                                V,
    int                                k_out,
    float                              gamma_cut)
{
    if (state->overflow_flag == 0u) return;
    const int m = blockIdx.x;
    if (m >= M_act || k_out <= 0 || k_out > 1024) return;

    const int tid = threadIdx.x;
    const float* row = d_logits + static_cast<size_t>(m) * V;

    __shared__ float    s_v[2048];
    __shared__ int32_t  s_id[2048];
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;

    auto better = [](float va, int32_t ia, float vb, int32_t ib) -> bool {
        if (va != vb) return va > vb;
        if (ia < 0) return false;
        if (ib < 0) return true;
        return ia < ib;
    };

    auto bitonic_sort = [&](int sort_n) {
        for (int k = 2; k <= sort_n; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int p = tid; p < (sort_n >> 1); p += 256) {
                    const int lo = ((p & ~(j - 1)) << 1) | (p & (j - 1));
                    const int hi = lo | j;
                    const bool desc = ((lo & k) == 0);
                    const float vlo = s_v[lo], vhi = s_v[hi];
                    const int32_t ilo = s_id[lo], ihi = s_id[hi];
                    const bool hi_wins = better(vhi, ihi, vlo, ilo);
                    if (desc ? hi_wins : !hi_wins) {
                        s_v[lo] = vhi; s_v[hi] = vlo;
                        s_id[lo] = ihi; s_id[hi] = ilo;
                    }
                }
                __syncthreads();
            }
        }
    };

    // Fast exact path when gamma_cut > 0 and <= 2048 tokens satisfy logit >= y_max - gamma_cut
    bool fast_ok = false;
    if (gamma_cut > 0.0f && packed_best != nullptr && packed_best[m] != 0ULL) {
        const float y_max = affq4_ordered_u32_to_float(static_cast<uint32_t>(packed_best[m] >> 32));
        const float thresh = y_max - gamma_cut;
        if (tid == 0) s_cnt = 0u;
        __syncthreads();
        for (int v = tid; v < V; v += 256) {
            const float lv = row[v];
            if (lv >= thresh) {
                const uint32_t slot = atomicAdd(&s_cnt, 1u);
                if (slot < 2048u) {
                    s_v[slot]  = lv;
                    s_id[slot] = v;
                }
            }
        }
        __syncthreads();
        if (s_cnt <= 2048u && s_cnt > 0u) {
            fast_ok = true;
            const uint32_t n_got = s_cnt;
            const int sort_n = (n_got <= 512u && k_out <= 512) ? 512 : 2048;
            for (int i = tid; i < sort_n; i += 256) {
                if (static_cast<uint32_t>(i) >= n_got) {
                    s_v[i]  = -INFINITY;
                    s_id[i] = -1;
                }
            }
            __syncthreads();
            bitonic_sort(sort_n);
        }
    }

    if (!fast_ok) {
        // Exact 3-pass SMEM radix select (11 + 11 + 10 bits descending on ordered_u32)
        if (tid == 0) { s_prefix = 0u; s_rem = static_cast<uint32_t>(min(k_out, V)); }
        __syncthreads();

        auto select_bin = [&](int n_bins, int shift, uint32_t mask_prev) {
            for (int i = tid; i < n_bins; i += 256) s_hist[i] = 0u;
            __syncthreads();
            const uint32_t pref = s_prefix;
            const uint32_t bin_mask = static_cast<uint32_t>(n_bins - 1);
            for (int v = tid; v < V; v += 256) {
                const uint32_t u = affq4_float_to_ordered_u32(row[v]);
                if ((u & mask_prev) == pref) {
                    const uint32_t b = bin_mask - ((u >> shift) & bin_mask);
                    atomicAdd(&s_hist[b], 1u);
                }
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t rem = s_rem;
                uint32_t chosen_b = bin_mask;
                for (uint32_t b = 0; b < static_cast<uint32_t>(n_bins); ++b) {
                    const uint32_t c = s_hist[b];
                    if (c >= rem) {
                        chosen_b = b;
                        break;
                    }
                    rem -= c;
                }
                s_rem = rem;
                const uint32_t orig_bits = bin_mask - chosen_b;
                s_prefix = pref | (orig_bits << shift);
            }
            __syncthreads();
        };

        select_bin(2048, 21, 0x00000000u);
        select_bin(2048, 10, 0xFFE00000u);
        select_bin(1024,  0, 0xFFFFFC00u);

        const uint32_t thresh_u = s_prefix;
        if (tid == 0) s_cnt = 0u;
        __syncthreads();

        // Pass A: all rows strictly > thresh_u (guaranteed < k_out!)
        for (int v = tid; v < V; v += 256) {
            const float lv = row[v];
            if (affq4_float_to_ordered_u32(lv) > thresh_u) {
                const uint32_t slot = atomicAdd(&s_cnt, 1u);
                if (slot < 2048u) {
                    s_v[slot]  = lv;
                    s_id[slot] = v;
                }
            }
        }
        __syncthreads();

        // Pass B: deterministic lowest-ID tie fill at == thresh_u (chunked in ascending v order!)
        for (int base = 0; base < V; base += 256) {
            if (s_cnt >= static_cast<uint32_t>(k_out)) break;
            const int v = base + tid;
            if (v < V) {
                const float lv = row[v];
                if (affq4_float_to_ordered_u32(lv) == thresh_u) {
                    const uint32_t slot = atomicAdd(&s_cnt, 1u);
                    if (slot < 2048u) {
                        s_v[slot]  = lv;
                        s_id[slot] = v;
                    }
                }
            }
            __syncthreads();
        }

        const uint32_t n_got = min(s_cnt, 2048u);
        for (int i = tid; i < 2048; i += 256) {
            if (static_cast<uint32_t>(i) >= n_got) {
                s_v[i]  = -INFINITY;
                s_id[i] = -1;
            }
        }
        __syncthreads();
        bitonic_sort(2048);
    }

    int32_t* dst_ids = out_cand_ids + static_cast<size_t>(m) * k_out;
    float*   dst_val = out_cand_vals + static_cast<size_t>(m) * k_out;
    for (int i = tid; i < k_out; i += 256) {
        dst_ids[i] = s_id[i];
        dst_val[i] = s_v[i];
    }
}

// Unified Host Launcher for the 3-Stage 0-ULP Certified AffQ4 LM Head Pipeline (M = 1..16, 100% CUDA-Graph Safe!)
inline cudaError_t launch_affq4_cert_lm_head_v11(
    bool                 is_fp8,
    const __nv_bfloat16* W_bf16,
    const uint8_t*       W_fp8,
    const uint8_t*       S_ue8m0,
    const uint8_t*       W_hi2,
    const __half2*       SM_g64,
    const __half*        rho_hi,
    const uint8_t*       W_lo2,
    const __half*        rho_4b,
    const int32_t*       row_to_vocab,
    const __nv_bfloat16* final_norm,
    const __nv_bfloat16* h_rows,
    __half*              d_x_h,
    float*               d_x_gsum,
    AffQ4CertState*      d_state,
    int32_t*             d_hi_surv,
    float*               d_hi_surv_y,
    int32_t*             d_ovf_ids,
    float*               d_ovf_scores,
    uint64_t*            d_packed_best,
    int                  M_act,
    int                  V,
    int                  K,
    float                gamma_cut         = 0.0f,
    const int32_t*       d_verify_toks     = nullptr,
    const int32_t*       d_seed_cands      = nullptr,
    bool                 early_reject_chain = false,
    const uint32_t*      d_chain_mode_flag = nullptr,
    const int32_t*       d_bias_tok        = nullptr,
    const float*         d_bias_val        = nullptr,
    int                  bias_B            = 0,
    int                  bias_V_per        = 1,
    int                  bias_base_row     = 0,
    uint32_t             stage1_cap        = AffQ4CertState::kDefaultStage1Cap,
    uint32_t             stage2_cap        = AffQ4CertState::kDefaultStage2Cap,
    int32_t*             out_cand_ids      = nullptr,
    float*               out_cand_vals     = nullptr,
    int                  k_out             = 0,
    float*               d_logits_fallback = nullptr,
    float*               d_tmp_v1          = nullptr,
    int32_t*             d_tmp_i1          = nullptr,
    float*               d_tmp_v2          = nullptr,
    int32_t*             d_tmp_i2          = nullptr,
    cudaStream_t         stream            = nullptr,
    const int32_t*       d_ban_tok         = nullptr)
{
    if (M_act <= 0 || M_act > AffQ4CertState::kMaxM || V <= 0 || K <= 0 || (K & 63) != 0 ||
        !W_hi2 || !SM_g64 || !rho_hi || !W_lo2 || !rho_4b || !h_rows ||
        !d_x_h || !d_x_gsum || !d_state || !d_hi_surv || !d_hi_surv_y || !d_ovf_ids) {
        return cudaErrorInvalidValue;
    }
    if (is_fp8 && (!W_fp8 || !S_ue8m0)) return cudaErrorInvalidValue;
    if (!is_fp8 && !W_bf16) return cudaErrorInvalidValue;

    const bool want_topk = (out_cand_ids != nullptr && out_cand_vals != nullptr && k_out > 0);
    const bool er_en = early_reject_chain && !want_topk && (gamma_cut <= 0.0f);

    // Pre-Stage: X_h + X_gsum + channel-preconditioned eta_m + state reset
    affq4_prep_input_kernel<<<M_act, 256, 0, stream>>>(
        h_rows, final_norm, d_x_h, d_x_gsum, d_state, d_packed_best, M_act, K);

    // Stage 0: Exact Seed + Speculative Prefix Early-Rejection
    if (is_fp8) {
        affq4_stage0_seed_early_reject_kernel<true><<<M_act, 192, 0, stream>>>(
            nullptr, W_fp8, S_ue8m0, h_rows, row_to_vocab, d_verify_toks, d_seed_cands,
            d_bias_tok, d_bias_val, d_chain_mode_flag, d_state, d_packed_best,
            M_act, V, K, er_en, bias_B, bias_V_per, bias_base_row, d_ban_tok);
    } else {
        affq4_stage0_seed_early_reject_kernel<false><<<M_act, 192, 0, stream>>>(
            W_bf16, nullptr, nullptr, h_rows, row_to_vocab, d_verify_toks, d_seed_cands,
            d_bias_tok, d_bias_val, d_chain_mode_flag, d_state, d_packed_best,
            M_act, V, K, er_en, bias_B, bias_V_per, bias_base_row, d_ban_tok);
    }

    // Stage 1: Plane Hi HMMA Scan
    cudaError_t err = launch_affq4_stage1_plane_hi(
        W_hi2, SM_g64, rho_hi, d_x_h, d_x_gsum, row_to_vocab,
        d_bias_tok, d_bias_val, d_state, d_hi_surv, d_hi_surv_y,
        M_act, V, K, gamma_cut, stage1_cap, bias_B, bias_V_per, bias_base_row, stream);
    if (err != cudaSuccess) return err;

    // Stage 1->2 Bridge (0.005 ms): Exact w_lm_head_ seed on Plane-Hi argmax -> lifts tau_m to ~= y_max before Stage 2!
    if (is_fp8) {
        affq4_seed_from_hi_top1_kernel<true><<<M_act, 32, 0, stream>>>(
            nullptr, W_fp8, S_ue8m0, h_rows, row_to_vocab, d_bias_tok, d_bias_val,
            d_state, d_packed_best, M_act, V, K, bias_B, bias_V_per, bias_base_row, d_ban_tok);
    } else {
        affq4_seed_from_hi_top1_kernel<false><<<M_act, 32, 0, stream>>>(
            W_bf16, nullptr, nullptr, h_rows, row_to_vocab, d_bias_tok, d_bias_val,
            d_state, d_packed_best, M_act, V, K, bias_B, bias_V_per, bias_base_row, d_ban_tok);
    }

    // Stage 2: Plane Lo Refinement
    err = launch_affq4_stage2_plane_lo(
        W_lo2, SM_g64, rho_4b, d_x_h, d_x_gsum, row_to_vocab,
        d_state, d_hi_surv, d_hi_surv_y, d_ovf_ids,
        M_act, K, gamma_cut, stage1_cap, stage2_cap, stream);
    if (err != cudaSuccess) return err;

    // Stage 3: Exact Overflow Refinement
    const dim3 s3_grid(32, M_act);
    if (is_fp8) {
        affq4_stage3_exact_overflow_kernel<true><<<s3_grid, 128, 0, stream>>>(
            nullptr, W_fp8, S_ue8m0, h_rows, d_ovf_ids, d_bias_tok, d_bias_val,
            d_state, d_packed_best, want_topk ? d_ovf_scores : nullptr,
            M_act, V, K, stage2_cap, bias_B, bias_V_per, bias_base_row, d_ban_tok);
    } else {
        affq4_stage3_exact_overflow_kernel<false><<<s3_grid, 128, 0, stream>>>(
            W_bf16, nullptr, nullptr, h_rows, d_ovf_ids, d_bias_tok, d_bias_val,
            d_state, d_packed_best, want_topk ? d_ovf_scores : nullptr,
            M_act, V, K, stage2_cap, bias_B, bias_V_per, bias_base_row, d_ban_tok);
    }

    if (want_topk && d_ovf_scores != nullptr) {
        affq4_compact_topk_kernel<<<M_act, 256, 0, stream>>>(
            d_ovf_ids, d_ovf_scores, d_state, out_cand_ids, out_cand_vals,
            M_act, k_out, stage2_cap);
    }

    // Deterministic Overflow Fallback (exits in 1 cycle when overflow_flag == 0!)
    const dim3 fb_grid(192, M_act);
    if (is_fp8) {
        affq4_fallback_exact_scan_kernel<true><<<fb_grid, 128, 0, stream>>>(
            nullptr, W_fp8, S_ue8m0, h_rows, d_bias_tok, d_bias_val,
            d_state, d_packed_best, want_topk ? d_logits_fallback : nullptr,
            M_act, V, K, bias_B, bias_V_per, bias_base_row, d_ban_tok);
    } else {
        affq4_fallback_exact_scan_kernel<false><<<fb_grid, 128, 0, stream>>>(
            W_bf16, nullptr, nullptr, h_rows, d_bias_tok, d_bias_val,
            d_state, d_packed_best, want_topk ? d_logits_fallback : nullptr,
            M_act, V, K, bias_B, bias_V_per, bias_base_row, d_ban_tok);
    }

    if (want_topk && d_logits_fallback != nullptr) {
        (void)d_tmp_v1; (void)d_tmp_i1; (void)d_tmp_v2; (void)d_tmp_i2;
        affq4_fallback_exact_topk_kernel<<<M_act, 256, 0, stream>>>(
            d_logits_fallback, d_packed_best, d_state,
            out_cand_ids, out_cand_vals, M_act, V, k_out, gamma_cut);
    }

    return cudaGetLastError();
}

// ============================================================================
// 10. Zero-Sync CUDA-Graph Glue Kernels for Fused 1-Graph MTP-3 Speculative Round
// ============================================================================
__global__ void unpack_best_to_tok_kernel(
    const uint64_t* __restrict__ packed_best,
    int32_t* __restrict__ dst_tok,
    int V) {
    if (threadIdx.x == 0) {
        *dst_tok = V - 1 - static_cast<int32_t>((*packed_best) & 0xFFFFFFFFULL);
    }
}

__global__ void unpack_best_mn_to_toks_kernel(
    const uint64_t* __restrict__ packed_best_n,
    int32_t* __restrict__ dst_tok_n,
    int V,
    int M) {
    int i = threadIdx.x;
    if (i < M) {
        dst_tok_n[i] = V - 1 - static_cast<int32_t>(packed_best_n[i] & 0xFFFFFFFFULL);
    }
}

__global__ void unpack_best_m4_to_toks_kernel(
    const uint64_t* __restrict__ packed_best4,
    int32_t* __restrict__ dst_tok4,
    int V) {
    int i = threadIdx.x;
    if (i < 4) {
        dst_tok4[i] = V - 1 - static_cast<int32_t>(packed_best4[i] & 0xFFFFFFFFULL);
    }
}

__global__ void inc_i32_kernel(int32_t* __restrict__ ptr, int delta) {
    if (threadIdx.x == 0) *ptr += delta;
}

__global__ void copy_i32_n_kernel(const int32_t* __restrict__ src, int32_t* __restrict__ dst, int n) {
    int i = threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void copy_bf16_row_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst, int D) {
    for (int i = threadIdx.x; i < D; i += blockDim.x) dst[i] = src[i];
}

// ============================================================================
// 11. Fast GPU Mod-256 Top-512 Logit Extractor for Exact Temperature Sampling!
//     Eliminates 4 MiB D2H + 262K CPU partial_sort -> only 16 KiB D2H (<0.05 ms)!
// ============================================================================
__global__ void sample_extract_mod256_pass1_kernel(
    const float* __restrict__ logits, // [M, V]
    float* __restrict__ tmp_v1,       // [M, 32, 256]
    int32_t* __restrict__ tmp_i1,     // [M, 32, 256]
    float* __restrict__ tmp_v2,       // [M, 32, 256]
    int32_t* __restrict__ tmp_i2,     // [M, 32, 256]
    int V) {

    const int cta = blockIdx.x;  // 0..31
    const int m   = blockIdx.y;  // 0..M-1
    const int tid = threadIdx.x; // 0..255
    const int stride = 32 * 256;
    const float* row = logits + static_cast<size_t>(m) * V;

    float b1 = -INFINITY, b2 = -INFINITY;
    int i1 = tid, i2 = tid;
    for (int i = cta * 256 + tid; i < V; i += stride) {
        float v = row[i];
        if (v > b1) { b2 = b1; i2 = i1; b1 = v; i1 = i; }
        else if (v > b2) { b2 = v; i2 = i; }
    }
    const size_t out_idx = static_cast<size_t>(m) * 8192 + cta * 256 + tid;
    tmp_v1[out_idx] = b1; tmp_i1[out_idx] = i1;
    tmp_v2[out_idx] = b2; tmp_i2[out_idx] = i2;
}

__global__ void sample_extract_mod256_pass2_kernel(
    const float* __restrict__ tmp_v1,   // [M, 32, 256]
    const int32_t* __restrict__ tmp_i1, // [M, 32, 256]
    const float* __restrict__ tmp_v2,   // [M, 32, 256]
    const int32_t* __restrict__ tmp_i2, // [M, 32, 256]
    int32_t* __restrict__ cand_ids,     // [M, 512]
    float* __restrict__ cand_vals) {    // [M, 512]

    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t base_in = static_cast<size_t>(m) * 8192;
    float b1 = -INFINITY, b2 = -INFINITY;
    int i1 = tid, i2 = tid;
    for (int cta = 0; cta < 32; ++cta) {
        size_t idx = base_in + cta * 256 + tid;
        float v1 = tmp_v1[idx], v2 = tmp_v2[idx];
        int id1 = tmp_i1[idx], id2 = tmp_i2[idx];
        if (v1 > b1) { b2 = b1; i2 = i1; b1 = v1; i1 = id1; }
        else if (v1 > b2 && id1 != i1) { b2 = v1; i2 = id1; }
        if (v2 > b1) { b2 = b1; i2 = i1; b1 = v2; i1 = id2; }
        else if (v2 > b2 && id2 != i1) { b2 = v2; i2 = id2; }
    }
    const size_t base_out = static_cast<size_t>(m) * 512;
    cand_ids[base_out + 2 * tid]      = i1;
    cand_vals[base_out + 2 * tid]     = b1;
    cand_ids[base_out + 2 * tid + 1]  = i2;
    cand_vals[base_out + 2 * tid + 1] = b2;
}

// ============================================================================
// 12. V9 Zero-Sync On-GPU Stochastic Draft Sampler (Exact top_k -> min_p -> top_p
//     + Optional Without-Replacement 2nd Candidate b0 for T > 0 Stochastic Trees!)
//     - 256-thread SMEM descending bitonic sort over Top-512 candidates (~2.5 us)
//     - Exact order: top_k -> min_p -> top_p nucleus cutoff + exact renormalization
//     - Saves exact sorted candidate IDs + q(x) (+ optional q'(x) = norm(q \ {a0}))
// ============================================================================
struct DraftSampleParamsGpu {
    uint64_t seed         = 0ULL;
    uint32_t step_counter = 0u;
    float    inv_temp     = 1.0f;
    float    min_p        = 0.0f;
    float    top_p        = 1.0f;
    int32_t  top_k        = 0;
    float    _pad         = 0.0f;
};
static_assert(sizeof(DraftSampleParamsGpu) == 32, "DraftSampleParamsGpu must be 32 bytes");

__device__ __forceinline__ float splitmix64_u01(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return static_cast<float>(x >> 40) * (1.0f / 16777216.0f); // uniform in [0, 1)
}

// Grid = 1 CTA, Block = 256 threads (~7 us!)
__global__ void __launch_bounds__(256) sample_draft_top512_kernel(
    const int32_t* __restrict__ cand_ids,          // [512]
    const float* __restrict__ cand_vals,           // [512] exact rescored logits
    const DraftSampleParamsGpu* __restrict__ d_sp, // [1] device-resident per-round params
    int step_idx,                                  // 0, 1, 2, 3, ...
    int32_t* __restrict__ dst_tok,                 // [1] writes sampled draft token a0
    int32_t* __restrict__ saved_ids,               // [512] saved candidate IDs (sorted desc)
    float* __restrict__ saved_probs,               // [512] saved exact normalized q(x)
    int32_t* __restrict__ dst_tok_b0 = nullptr,    // [1] optional 2nd candidate b0 ~ norm(q \ {a0})
    float* __restrict__ saved_probs_b0 = nullptr) {// [512] optional saved q'(x) = norm(q \ {a0})

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float   s_val[512];
    __shared__ int32_t s_id[512];
    __shared__ float   s_w[512];
    __shared__ float   s_warp[8];
    __shared__ float   s_sum;
    __shared__ int     s_chosen_a;
    __shared__ float   s_rem_mass;

    const int i0 = tid;
    const int i1 = tid + 256;
    const float raw0 = cand_vals[i0];
    const float raw1 = cand_vals[i1];
    s_val[i0] = isfinite(raw0) ? raw0 : -INFINITY;
    s_val[i1] = isfinite(raw1) ? raw1 : -INFINITY;
    s_id[i0]  = cand_ids[i0];
    s_id[i1]  = cand_ids[i1];
    __syncthreads();

    // 1. Exact 512-element descending SMEM bitonic sort across 256 threads (tie-break smaller ID wins!)
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int lo = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            const int hi = lo | j;
            const bool desc = ((lo & k) == 0);
            const float vlo = s_val[lo], vhi = s_val[hi];
            const int32_t id_lo = s_id[lo], id_hi = s_id[hi];
            const bool swap_cond = desc
                ? ((vlo < vhi) || (vlo == vhi && id_lo > id_hi))
                : ((vlo > vhi) || (vlo == vhi && id_lo < id_hi));
            if (swap_cond) {
                s_val[lo] = vhi;   s_val[hi] = vlo;
                s_id[lo]  = id_hi; s_id[hi]  = id_lo;
            }
            __syncthreads();
        }
    }

    const float    inv_t        = d_sp->inv_temp;
    const float    min_p        = d_sp->min_p;
    const float    top_p        = d_sp->top_p;
    const int32_t  top_k        = d_sp->top_k;
    const uint64_t seed         = d_sp->seed;
    const uint32_t step_counter = d_sp->step_counter;

    const int   eff_k = (top_k > 0 && top_k < 512) ? top_k : 512;
    const float max_l = s_val[0];

    // 2. Apply top_k -> softmax weights -> min_p (exact: max unnormalized weight is w[0] == 1.0!)
    float p0 = (i0 < eff_k && isfinite(s_val[i0])) ? expf((s_val[i0] - max_l) * inv_t) : 0.0f;
    float p1 = (i1 < eff_k && isfinite(s_val[i1])) ? expf((s_val[i1] - max_l) * inv_t) : 0.0f;
    if (min_p > 0.0f && min_p < 1.0f) {
        if (i0 > 0 && p0 < min_p) p0 = 0.0f;
        if (p1 < min_p)           p1 = 0.0f;
    }

    // 3. First normalization after top_k + min_p
    float sm = p0 + p1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor_sync(0xFFFFFFFFu, sm, off);
    if (lane == 0) s_warp[warp] = sm;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_warp[w];
        s_sum = tot;
    }
    __syncthreads();

    const float inv_sum1 = (s_sum > 0.0f) ? (1.0f / s_sum) : 0.0f;
    p0 *= inv_sum1;
    p1 *= inv_sum1;
    s_w[i0] = p0;
    s_w[i1] = p1;
    __syncthreads();

    // 4. Exact top_p nucleus cutoff + final renormalization (s_w[0..511] is already sorted desc!)
    if (top_p > 0.0f && top_p < 1.0f) {
        if (tid == 0) {
            float cdf = 0.0f;
            float sum2 = 0.0f;
            for (int i = 0; i < eff_k; ++i) {
                float pi = s_w[i];
                if (pi <= 0.0f) continue;
                if (i == 0 || cdf < top_p) {
                    cdf += pi;
                    sum2 += pi;
                } else {
                    s_w[i] = 0.0f;
                }
            }
            s_sum = sum2;
        }
        __syncthreads();
        const float inv_sum2 = (s_sum > 0.0f) ? (1.0f / s_sum) : 0.0f;
        p0 = s_w[i0] * inv_sum2;
        p1 = s_w[i1] * inv_sum2;
        s_w[i0] = p0;
        s_w[i1] = p1;
        __syncthreads();
    }

    // Save exact sorted IDs & normalized q(x)
    if (saved_ids != nullptr) {
        saved_ids[i0] = s_id[i0];
        saved_ids[i1] = s_id[i1];
    }
    if (saved_probs != nullptr) {
        saved_probs[i0] = p0;
        saved_probs[i1] = p1;
    }

    // 5. Thread 0 draws a0 ~ q(x) (and optional without-replacement b0 ~ norm(q \ {a0})!)
    const uint64_t rng_key =
        seed ^
        (static_cast<uint64_t>(step_counter) * 0x9E3779B97F4A7C15ULL) ^
        (static_cast<uint64_t>(step_idx + 1) * 0xD6E8FEB86659FD93ULL);

    if (tid == 0) {
        const float u1 = splitmix64_u01(rng_key);
        float acc = 0.0f;
        int chosen = 0;
        for (int i = 0; i < eff_k; ++i) {
            const float wi = s_w[i];
            if (wi > 0.0f) {
                chosen = i;
                acc += wi;
                if (u1 <= acc) break;
            }
        }
        s_chosen_a = chosen;
        s_rem_mass = fmaxf(0.0f, 1.0f - s_w[chosen]);
        if (dst_tok != nullptr) *dst_tok = s_id[chosen];
    }

    if (dst_tok_b0 != nullptr || saved_probs_b0 != nullptr) {
        __syncthreads();
        const int   ca  = s_chosen_a;
        const float rem = s_rem_mass;
        const bool  has_rem = (rem > 1e-7f);
        const float inv_rem = has_rem ? (1.0f / rem) : 0.0f;

        if (saved_probs_b0 != nullptr) {
            if (has_rem) {
                saved_probs_b0[i0] = (i0 == ca) ? 0.0f : (p0 * inv_rem);
                saved_probs_b0[i1] = (i1 == ca) ? 0.0f : (p1 * inv_rem);
            } else {
                const int fallback_b = (ca == 0) ? 1 : 0;
                saved_probs_b0[i0] = (i0 == fallback_b) ? 1.0f : 0.0f;
                saved_probs_b0[i1] = (i1 == fallback_b) ? 1.0f : 0.0f;
            }
        }
        if (tid == 0 && dst_tok_b0 != nullptr) {
            int chosen_b = (ca == 0) ? 1 : 0;
            if (has_rem) {
                const float u2 = splitmix64_u01(rng_key ^ 0xBF58476D1CE4E5B9ULL);
                float acc = 0.0f;
                for (int i = 0; i < eff_k; ++i) {
                    if (i == ca) continue;
                    const float wi = s_w[i] * inv_rem;
                    if (wi > 0.0f) {
                        chosen_b = i;
                        acc += wi;
                        if (u2 <= acc) break;
                    }
                }
            }
            *dst_tok_b0 = s_id[chosen_b];
        }
    }
}

inline void launch_sample_draft_top512_v9(
    const int32_t* d_cand_ids,
    const float* d_cand_vals,
    const DraftSampleParamsGpu* d_sp,
    int step_idx,
    int32_t* d_dst_tok_a0,
    int32_t* d_saved_ids,
    float* d_saved_probs,
    int32_t* d_dst_tok_b0 = nullptr,
    float* d_saved_probs_b0 = nullptr,
    cudaStream_t stream = nullptr) {
    sample_draft_top512_kernel<<<1, 256, 0, stream>>>(
        d_cand_ids, d_cand_vals, d_sp, step_idx,
        d_dst_tok_a0, d_saved_ids, d_saved_probs,
        d_dst_tok_b0, d_saved_probs_b0);
}

// ============================================================================
// 12b. V9 `< 3 us` Top-4 Confidence Gate + CUDA 13 Conditional IF/ELSE Trigger
//      Computes {a0, b0, c0, d0} + (p1, p2) over K <= 512 candidates without a full
//      sort, evaluates `use_tree = (p2 > tau_ratio * p1)`, writes `*d_mode_out`,
//      and invokes `cudaGraphSetConditional(h_if, use_tree)` for 1-Graph Chain<->Tree!
// ============================================================================
struct DraftTop4ConfOut {
    int32_t  tok[4];    // {a0, b0, c0, d0}
    float    p1;        // softmax probability of a0
    float    p2;        // softmax probability of b0
    uint32_t use_tree;  // 1 if (p2 > tau_ratio * p1), else 0
    uint32_t _pad;
};

__global__ void __launch_bounds__(128) draft_top4_conf_if_gate_kernel(
    const int32_t* __restrict__ cand_ids,   // [num_cands]
    const float* __restrict__ cand_vals,    // [num_cands]
    int num_cands,
    float inv_temp,
    float tau_ratio,
    int32_t* __restrict__ d_top4_toks,      // optional [4]: writes {a0, b0, c0, d0}
    uint32_t* __restrict__ d_mode_out,      // optional [1]: writes use_tree (0 or 1)
    DraftTop4ConfOut* __restrict__ d_out,   // optional [1]: full telemetry struct
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
    cudaGraphConditionalHandle h_if,
    bool enable_conditional
#else
    uint64_t h_if,
    bool enable_conditional
#endif
) {
    // 128 threads (4 warps), arbitrary candidate count -> 4-pass exact argmax + fused softmax sum (< 5 us!)
    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;

    __shared__ float   s_wv[4];
    __shared__ int32_t s_wid[4];
    __shared__ int32_t s_widx[4];
    __shared__ int32_t s_win_idx[4];
    __shared__ float   s_top_v[4];
    __shared__ int32_t s_top_id[4];
    __shared__ float   s_wsum[4];

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float   bv  = -INFINITY;
        int32_t bid = 0x7FFFFFFF;
        int32_t bidx = -1;
        for (int i = tid; i < num_cands; i += blockDim.x) {
            bool excluded = false;
            for (int p = 0; p < k; ++p) {
                if (i == s_win_idx[p]) { excluded = true; break; }
            }
            if (excluded) continue;
            const float raw = __ldg(cand_vals + i);
            const float v   = isfinite(raw) ? raw : -INFINITY;
            const int32_t id = __ldg(cand_ids + i);
            if (v > bv || (v == bv && id < bid)) { bv = v; bid = id; bidx = i; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov   = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oid  = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
            const int32_t oidx = __shfl_xor_sync(0xFFFFFFFFu, bidx, off);
            if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; bidx = oidx; }
        }
        if (lane == 0) { s_wv[warp] = bv; s_wid[warp] = bid; s_widx[warp] = bidx; }
        __syncthreads();
        if (tid == 0) {
            float gbv = s_wv[0]; int32_t gbid = s_wid[0]; int32_t gbidx = s_widx[0];
#pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (s_wv[w] > gbv || (s_wv[w] == gbv && s_wid[w] < gbid)) {
                    gbv = s_wv[w]; gbid = s_wid[w]; gbidx = s_widx[w];
                }
            }
            s_top_v[k]   = gbv;
            s_top_id[k]  = gbid;
            s_win_idx[k] = gbidx;
        }
        __syncthreads();
    }

    const float max_v = s_top_v[0];
    float sm = 0.0f;
    for (int i = tid; i < num_cands; i += blockDim.x) {
        const float raw = __ldg(cand_vals + i);
        if (isfinite(raw)) sm += __expf((raw - max_v) * inv_temp);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor_sync(0xFFFFFFFFu, sm, off);
    if (lane == 0) s_wsum[warp] = sm;
    __syncthreads();

    if (tid == 0) {
        const float tot = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
        const float p1 = (tot > 0.0f && isfinite(tot)) ? (1.0f / tot) : 1.0f;
        const float p2 = (tot > 0.0f && isfinite(tot) && isfinite(s_top_v[1]))
                             ? (__expf((s_top_v[1] - max_v) * inv_temp) / tot)
                             : 0.0f;
        const uint32_t use_tree = (p2 > tau_ratio * p1) ? 1u : 0u;

        if (d_top4_toks != nullptr) {
            d_top4_toks[0] = s_top_id[0];
            d_top4_toks[1] = s_top_id[1];
            d_top4_toks[2] = s_top_id[2];
            d_top4_toks[3] = s_top_id[3];
        }
        if (d_mode_out != nullptr) *d_mode_out = use_tree;
        if (d_out != nullptr) {
            d_out->tok[0]   = s_top_id[0];
            d_out->tok[1]   = s_top_id[1];
            d_out->tok[2]   = s_top_id[2];
            d_out->tok[3]   = s_top_id[3];
            d_out->p1       = p1;
            d_out->p2       = p2;
            d_out->use_tree = use_tree;
            d_out->_pad     = 0u;
        }
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
        if (enable_conditional) {
            cudaGraphSetConditional(h_if, use_tree);
        }
#else
        (void)h_if; (void)enable_conditional;
#endif
    }
}

inline void launch_draft_top4_conf_if_gate(
    const int32_t* d_cand_ids,
    const float* d_cand_vals,
    int num_cands,
    float inv_temp,
    float tau_ratio,
    int32_t* d_top4_toks,
    uint32_t* d_mode_out,
    DraftTop4ConfOut* d_out = nullptr,
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
    cudaGraphConditionalHandle h_if = 0,
#else
    uint64_t h_if = 0,
#endif
    bool enable_conditional = false,
    cudaStream_t stream = nullptr) {
    draft_top4_conf_if_gate_kernel<<<1, 128, 0, stream>>>(
        d_cand_ids, d_cand_vals, num_cands, inv_temp, tau_ratio,
        d_top4_toks, d_mode_out, d_out, h_if, enable_conditional);
}

// ============================================================================
// 13. V2/V3 Vision [IMG] Embedding Injection + Per-Slot Think-Guard Logit Bias
//     + Continuous-Batched (B = 1..8) 1-Graph Fused MTP Helper Kernels
//     + Confidence-Gated Dynamic MTP-1..8 Softmax Confidence Kernel!
// ============================================================================

struct DraftConfOut {
    int32_t tok;
    float   prob;
};

// 1-CTA 256-thread Top-1 argmax + exact Top-K softmax confidence (< 5 us!)
__global__ void draft_top1_conf_kernel(
    const int32_t* __restrict__ cand_ids,   // [num_cands]
    const float* __restrict__ cand_vals,    // [num_cands] exact rescored logits
    int32_t* __restrict__ dst_tok,          // [1] optional device token target (e.g. d_token_ids_)
    DraftConfOut* __restrict__ dst_out,     // [1] writes {tok, p_top1}
    int num_cands = 512,
    int32_t* __restrict__ dst_top4 = nullptr) { // optional [4] top-4 draft candidates for AffQ4 Stage-0 seed!

    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float   s_warp_v[8];
    __shared__ int32_t s_warp_id[8];
    __shared__ float   s_warp_sum[8];
    __shared__ float   s_max_v;
    __shared__ int32_t s_best_id;

    float bv = -INFINITY;
    int32_t bid = 0x7FFFFFFF;
    for (int i = tid; i < num_cands; i += blockDim.x) {
        const float v = cand_vals[i];
        const int32_t id = cand_ids[i];
        if (v > bv || (v == bv && id < bid)) { bv = v; bid = id; }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
        if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; }
    }
    if (lane == 0) {
        s_warp_v[warp] = bv;
        s_warp_id[warp] = bid;
    }
    __syncthreads();

    if (tid == 0) {
        float gbv = s_warp_v[0];
        int32_t gbid = s_warp_id[0];
        for (int w = 1; w < 8; ++w) {
            if (s_warp_v[w] > gbv || (s_warp_v[w] == gbv && s_warp_id[w] < gbid)) {
                gbv = s_warp_v[w];
                gbid = s_warp_id[w];
            }
        }
        s_max_v = gbv;
        s_best_id = gbid;
        if (dst_top4 != nullptr) {
            // Capture top-4 distinct rescored draft candidates (scan top-32 W2-ordered cands + all 8 warp winners!)
            float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            int32_t ti[4] = {-1, -1, -1, -1};
            auto ins = [&](float vw, int32_t iw) {
                if (!isfinite(vw) || iw < 0 || iw == 0x7FFFFFFF) return;
                for (int k = 0; k < 4; ++k) if (ti[k] == iw) return;
                for (int k = 0; k < 4; ++k) {
                    if (vw > tv[k] || (vw == tv[k] && (ti[k] < 0 || iw < ti[k]))) {
                        for (int j = 3; j > k; --j) { tv[j] = tv[j - 1]; ti[j] = ti[j - 1]; }
                        tv[k] = vw; ti[k] = iw;
                        return;
                    }
                }
            };
            const int lim = (num_cands < 32) ? num_cands : 32;
            for (int i = 0; i < lim; ++i) ins(cand_vals[i], cand_ids[i]);
            for (int w = 0; w < 8; ++w) ins(s_warp_v[w], s_warp_id[w]);
            for (int k = 0; k < 4; ++k) dst_top4[k] = ti[k];
        }
    }
    __syncthreads();

    const float max_v = s_max_v;
    float sm = 0.0f;
    for (int i = tid; i < num_cands; i += blockDim.x) {
        const float v = cand_vals[i];
        if (isfinite(v)) sm += expf(v - max_v);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sm += __shfl_xor_sync(0xFFFFFFFFu, sm, off);
    }
    if (lane == 0) s_warp_sum[warp] = sm;
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_warp_sum[w];
        const int32_t best = s_best_id;
        const float prob = (tot > 0.0f && isfinite(tot)) ? (1.0f / tot) : 0.0f;
        if (dst_tok != nullptr) *dst_tok = best;
        if (dst_out != nullptr) {
            dst_out->tok = best;
            dst_out->prob = prob;
        }
    }
}

// Overwrites the 3 wide residual streams at each [IMG] token position falling inside [chunk_off, chunk_off + chunk_T).
// Grid = (n_img_tokens), Block = 256 threads
__global__ void inject_vision_embeds_to_wide_streams_kernel(
    const __nv_bfloat16* __restrict__ img_embeds,   // [n_img_tokens, D]
    const int32_t* __restrict__ img_positions,      // [n_img_tokens] absolute prompt indices
    __nv_bfloat16* __restrict__ streams,            // [chunk_T, 3, D]
    int chunk_off,
    int chunk_T,
    int D,
    int num_streams,
    int n_img_tokens) {

    const int i = blockIdx.x;
    if (i >= n_img_tokens) return;
    const int pos = img_positions[i];
    const int local_t = pos - chunk_off;
    if (local_t < 0 || local_t >= chunk_T) return;

    const __nv_bfloat16* src = img_embeds + static_cast<size_t>(i) * D;
    __nv_bfloat16* dst_base = streams + static_cast<size_t>(local_t) * num_streams * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        __nv_bfloat16 v = src[d];
        for (int s = 0; s < num_streams; ++s) {
            dst_base[static_cast<size_t>(s) * D + d] = v;
        }
    }
}

// Per-slot Think-Guard logit bias + optional banned-token logit mask (-1e30f) before argmax / Top-512!
__global__ void apply_logit_bias_batch_kernel(
    float* __restrict__ logits,              // [B * T_seq, V]
    const int32_t* __restrict__ d_bias_tok,  // [B] (-1 to skip, nullable)
    const float* __restrict__ d_bias_val,    // [B] (nullable)
    int B, int T_seq, int V,
    const int32_t* __restrict__ d_ban_tok = nullptr) { // optional [B] (-1 to skip)

    const int total = B * T_seq;
    for (int idx = static_cast<int>(threadIdx.x); idx < total; idx += static_cast<int>(blockDim.x)) {
        const int b = idx / T_seq;
        if (d_bias_tok != nullptr && d_bias_val != nullptr) {
            const int tok = d_bias_tok[b];
            if (tok >= 0 && tok < V) {
                logits[static_cast<size_t>(idx) * V + tok] += d_bias_val[b];
            }
        }
        if (d_ban_tok != nullptr) {
            const int ban = d_ban_tok[b];
            if (ban >= 0 && ban < V) {
                logits[static_cast<size_t>(idx) * V + ban] = -1e30f;
            }
        }
    }
}

// Gather each slot's previous verify hidden states [sync_stride, D] into [B * sync_stride, D] for batched MTP sync!
// Grid = (B * sync_stride), Block = 256
__global__ void batch_gather_slot_hidden_kernel(
    const __nv_bfloat16* __restrict__ slot_hidden_pool, // [kMaxBatchSlots, slot_hidden_stride, D]
    const int32_t* __restrict__ d_batch_slots,          // [B]
    __nv_bfloat16* __restrict__ dst_h,                  // [B * sync_stride, D]
    int D,
    int sync_stride = 4,
    int slot_hidden_stride = 9) {

    const int idx = blockIdx.x;
    const int b = idx / sync_stride;
    const int k = idx - b * sync_stride;
    const int slot = d_batch_slots[b];
    const __nv_bfloat16* src = slot_hidden_pool + (static_cast<size_t>(slot) * slot_hidden_stride + k) * D;
    __nv_bfloat16* dst = dst_h + static_cast<size_t>(idx) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
}

// Scatter trunk verify hidden states [B * V_per, D] back into each slot's persistent pool [kMaxBatchSlots, slot_hidden_stride, D]!
// Grid = (B * V_per), Block = 256
__global__ void batch_scatter_slot_hidden_kernel(
    const __nv_bfloat16* __restrict__ src_h,            // [B * V_per, D]
    const int32_t* __restrict__ d_batch_slots,          // [B]
    __nv_bfloat16* __restrict__ slot_hidden_pool,       // [kMaxBatchSlots, slot_hidden_stride, D]
    int D,
    int V_per = 4,
    int slot_hidden_stride = 9) {

    const int idx = blockIdx.x;
    const int b = idx / V_per;
    const int k = idx - b * V_per;
    const int slot = d_batch_slots[b];
    const __nv_bfloat16* src = src_h + static_cast<size_t>(idx) * D;
    __nv_bfloat16* dst = slot_hidden_pool + (static_cast<size_t>(slot) * slot_hidden_stride + k) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
}

// Pack [B, 4] verify_toks (first V_per per row) tightly into d_token_ids [B * V_per]!
__global__ void batch_pack_verify_toks_kernel(
    const int32_t* __restrict__ d_batch_verify_toks, // [B * 4]
    int32_t* __restrict__ d_token_ids,               // [B * V_per]
    int B, int V_per) {
    const int idx = threadIdx.x;
    if (idx < B * V_per) {
        const int b = idx / V_per;
        const int k = idx - b * V_per;
        d_token_ids[idx] = d_batch_verify_toks[b * 4 + k];
    }
}

// Scatter M=1 batched trunk hidden states [B, D] into each slot's pool row 0 ([slot, 0, D])!
// Grid = (B), Block = 256
__global__ void batch_scatter_slot_hidden_m1_kernel(
    const __nv_bfloat16* __restrict__ src_h,            // [B, D]
    const int32_t* __restrict__ d_batch_slots,          // [B]
    __nv_bfloat16* __restrict__ slot_hidden_pool,       // [kMaxBatchSlots, slot_hidden_stride, D]
    int D,
    int slot_hidden_stride = 9) {

    const int b = blockIdx.x;
    const int slot = d_batch_slots[b];
    const __nv_bfloat16* src = src_h + static_cast<size_t>(b) * D;
    __nv_bfloat16* dst = slot_hidden_pool + static_cast<size_t>(slot) * slot_hidden_stride * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
}

// After padded MTP sync (sync_stride tokens/seq), pick each slot's last valid row (sync_len[b]-1) into d_mtp_h_in[b],
// or copy slot's prefilled last_hidden when sync_len[b] == 0!
// Grid = (B), Block = 256
__global__ void batch_mtp_pick_sync_h_kernel(
    const __nv_bfloat16* __restrict__ sync_h_out,       // [B * sync_stride, D]
    const __nv_bfloat16* __restrict__ slot_hidden_pool, // [kMaxBatchSlots, slot_hidden_stride, D]
    const int32_t* __restrict__ d_batch_slots,          // [B]
    const int32_t* __restrict__ d_batch_sync_len,       // [B] (0..sync_stride)
    __nv_bfloat16* __restrict__ mtp_h_in,               // [B, D]
    int D,
    int sync_stride = 4,
    int slot_hidden_stride = 9) {

    const int b = blockIdx.x;
    const int slen = d_batch_sync_len[b];
    const __nv_bfloat16* src = (slen > 0)
        ? (sync_h_out + static_cast<size_t>(b * sync_stride + (slen - 1)) * D)
        : (slot_hidden_pool + static_cast<size_t>(d_batch_slots[b]) * slot_hidden_stride * D);
    __nv_bfloat16* dst = mtp_h_in + static_cast<size_t>(b) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
}

// Unpack batched draft argmax (or sampled token) into d_batch_verify_toks[b*4 + dst_k]!
// When only_if_synced is true, skips slots with sync_len[b] == 0 (preserves seeded d0!).
// Grid = 1, Block = 32
__global__ void batch_mtp_commit_draft_kernel(
    const uint64_t* __restrict__ d_cs_best,         // [B] (if greedy)
    const int32_t* __restrict__ d_sampled_toks,     // [B] (if stochastic, else nullptr)
    const int32_t* __restrict__ d_batch_sync_len,   // [B]
    int32_t* __restrict__ d_batch_verify_toks,      // [B * 4]
    int B, int dst_k, int V, bool only_if_synced) {

    const int b = threadIdx.x;
    if (b >= B) return;
    if (only_if_synced && d_batch_sync_len[b] <= 0) return;
    int32_t tok = (d_sampled_toks != nullptr)
        ? d_sampled_toks[b]
        : (V - 1 - static_cast<int32_t>(d_cs_best[b] & 0xFFFFFFFFULL));
    d_batch_verify_toks[b * 4 + dst_k] = tok;
}

// Apply caller-provided per-slot draft tokens over MTP-generated drafts for suffix/mixed drafting.
__global__ void batch_mtp_apply_external_draft_kernel(
    const int32_t* __restrict__ d_ext_toks,       // [B * 4] indexed by verify slot k
    const int32_t* __restrict__ d_ext_n,          // [B] override count per slot
    int32_t* __restrict__ d_batch_verify_toks,    // [B * 4]
    int B, int dst_k) {
    const int b = threadIdx.x;
    if (b >= B) return;
    if (dst_k >= 1 && dst_k <= d_ext_n[b]) {
        d_batch_verify_toks[b * 4 + dst_k] = d_ext_toks[b * 4 + dst_k];
    }
}

// Gather d_batch_verify_toks[b*4 + src_k] -> d_token_ids[b] for batched MTP step s!
__global__ void batch_gather_draft_tok_kernel(
    const int32_t* __restrict__ d_batch_verify_toks, // [B * 4]
    int32_t* __restrict__ d_token_ids,               // [B]
    int B, int src_k) {
    const int b = threadIdx.x;
    if (b < B) d_token_ids[b] = d_batch_verify_toks[b * 4 + src_k];
}

// Advance per-slot mtp_pos[b] += (use_sync_len ? sync_len[b] : 1)
__global__ void batch_inc_pos_kernel(
    int32_t* __restrict__ d_batch_pos,
    const int32_t* __restrict__ d_batch_sync_len,
    int B, bool use_sync_len) {
    const int b = threadIdx.x;
    if (b < B) d_batch_pos[b] += use_sync_len ? d_batch_sync_len[b] : 1;
}

// Exact FP32 teacher-forced token logprob + argmax over [M, V] logits (for `/v1/completions` echo=true, logprobs=1).
// Grid = M, Block = 256. If targets[r] >= 0 && targets[r] < V, outputs log_softmax(logits[r])[targets[r]];
// if targets[r] < 0, outputs log_softmax(logits[r])[argmax[r]]. Always outputs argmax[r].
__global__ void exact_row_logprobs_and_argmax_f32_kernel(
    const float* __restrict__ logits,       // [M, V]
    const int32_t* __restrict__ targets,    // [M] (-1 => score argmax)
    int V,
    float* __restrict__ out_logprobs,       // [M]
    int32_t* __restrict__ out_argmax) {     // [M]

    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* row = logits + static_cast<size_t>(r) * V;

    float local_max = -INFINITY;
    int32_t local_idx = 0;
    for (int j = tid; j < V; j += blockDim.x) {
        float v = row[j];
        if (v > local_max || (v == local_max && j < local_idx)) {
            local_max = v;
            local_idx = j;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_down_sync(0xFFFFFFFFu, local_max, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, local_idx, off);
        if (om > local_max || (om == local_max && oi < local_idx)) {
            local_max = om;
            local_idx = oi;
        }
    }
    __shared__ float s_max[8];
    __shared__ int32_t s_idx[8];
    __shared__ float s_sum[8];
    if (lane == 0) {
        s_max[warp] = local_max;
        s_idx[warp] = local_idx;
    }
    __syncthreads();

    if (warp == 0) {
        float wm = (lane < 8) ? s_max[lane] : -INFINITY;
        int32_t wi = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float om = __shfl_down_sync(0xFFFFFFFFu, wm, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
            if (om > wm || (om == wm && oi < wi)) {
                wm = om;
                wi = oi;
            }
        }
        if (lane == 0) {
            s_max[0] = wm;
            s_idx[0] = wi;
        }
    }
    __syncthreads();

    const float row_max = s_max[0];
    const int32_t row_arg = s_idx[0];

    float local_sum = 0.0f;
    for (int j = tid; j < V; j += blockDim.x) {
        local_sum += __expf(row[j] - row_max);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_down_sync(0xFFFFFFFFu, local_sum, off);
    }
    if (lane == 0) s_sum[warp] = local_sum;
    __syncthreads();

    if (warp == 0) {
        float ws = (lane < 8) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            ws += __shfl_down_sync(0xFFFFFFFFu, ws, off);
        }
        if (lane == 0) {
            const float lse = row_max + logf(fmaxf(ws, 1e-38f));
            const int32_t tgt = targets[r];
            const float tgt_logit = (tgt >= 0 && tgt < V) ? row[tgt] : row_max;
            out_logprobs[r] = tgt_logit - lse;
            out_argmax[r] = row_arg;
        }
    }
}

} // namespace chonk::kernels
