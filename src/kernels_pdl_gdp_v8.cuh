#pragma once

// ============================================================================
// spark.cu v8 — Blackwell SM121a (GB10) PDL, 48-CTA Ping-Pong GDP Decode,
//               32-Layer Catchup Replay, 96-CTA 3.56 MiB L2-Ring WY Prefill,
//               and CUDA 13 Hardware Conditional WHILE Draft Controller.
//
// Target: NVIDIA DGX Spark (GB10, sm_121a, 48 SMs, 24 MiB L2, 273 GB/s LPDDR5X)
// Exact Mistral 5 Nano GDP invariants (matching kernels_gdp.cuh / SPEC.md §5.3):
//   - H_HEADS = 24, D_QK = 128, D_V = 64, P_HH = 3 Householder updates, conv_k = 4
//   - qkvz row stride = 18432 BF16: q[0..3072), k[3072..12288) head-major [24,3,128],
//                                   v[12288..16896) head-major [24,3,64], z[16896..18432)
//   - ab   row stride = 96 BF16:    a[0..24), b[24..96) head-major [24,3]
//   - S_state layout: [24, 64, 128] FP32 (row-major [head, d_v, d_qk])
//   - conv_q: [24, 3, 128] BF16, conv_k: [24, 3, 3, 128] BF16, conv_v: [24, 3, 3, 64] BF16
//   - Weights: q_conv_w [3072,4], k_conv_w [9216,4], v_conv_w [4608,4],
//              A_log [24], dt_bias [24], o_norm_w [1536] — ALL BF16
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
#include <mutex>
#include <utility>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define CHONK_V8_HAS_L2_CACHE_HINT 1
#else
#define CHONK_V8_HAS_L2_CACHE_HINT 0
#endif

namespace chonk::kernels {

// ============================================================================
// 1. SM121 Programmatic Dependent Launch (PDL) Primitives
//    CRITICAL SM121 INVARIANT:
//      After pdl_wait(), dependent activation/state reads MUST use coherent
//      ld.global (NEVER .nc / __ldg). Static immutable weights may be preloaded
//      BEFORE pdl_wait() to overlap with the predecessor kernel's tail.
// ============================================================================

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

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

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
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

// Host template launcher using cudaLaunchKernelEx with ProgrammaticStreamSerialization
// when enable_pdl == true, falling back to standard <<<>>> launch when false.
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

// Host template launcher for Cluster-2 (2,1,1) DSMEM kernels with optional SM121 PDL.
template <typename... Params, typename... Args>
inline cudaError_t launch_pdl_cluster2(
    bool enable_pdl,
    dim3 grid,
    dim3 block,
    size_t smem,
    cudaStream_t stream,
    void (*fn)(Params...),
    Args&&... args)
{
    cudaLaunchConfig_t cfg{};
    cfg.gridDim          = grid;
    cfg.blockDim         = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream           = stream;

    cudaLaunchAttribute attr[2]{};
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2u;
    attr[0].val.clusterDim.y = 1u;
    attr[0].val.clusterDim.z = 1u;
    if (enable_pdl) {
        attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[1].val.programmaticStreamSerializationAllowed = 1;
        cfg.numAttrs = 2;
    } else {
        cfg.numAttrs = 1;
    }
    cfg.attrs = attr;

    return cudaLaunchKernelEx(&cfg, fn, static_cast<Params>(std::forward<Args>(args))...);
}

// ============================================================================
// Internal SM121 Low-Level Helpers (TU-self-contained, zero collisions)
// ============================================================================

namespace detail_v8 {

__device__ __forceinline__ __half ld_coh_f16(const __half* ptr) {
    unsigned short raw;
    asm volatile("ld.global.u16 %0, [%1];" : "=h"(raw) : "l"(ptr));
    __half out;
    *reinterpret_cast<unsigned short*>(&out) = raw;
    return out;
}

__device__ __forceinline__ float4 unpack_fp8x4_scaled(uint32_t q4, float scale) {
    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(q4 & 0xFFFFu), __NV_E4M3);
    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(q4 >> 16), __NV_E4M3);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    return make_float4(f0.x * scale, f0.y * scale, f1.x * scale, f1.y * scale);
}

// Warp-collective (32 lanes x 4 cols = 128 QK cols) exact FP32 -> FP8 E4M3 + per-V-row FP16 scale.
// Rounds FP16 scale up by 1 ULP if needed so peak never clips past 448.0f (0 saturation loss!).
__device__ __forceinline__ uint32_t quant_row_f4_to_fp8x4_and_f16scale(
    const float4& v, __half& out_scale_h)
{
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    if (!(amax > 0.0f)) {
        out_scale_h = __ushort_as_half(0u);
        return 0u;
    }
    const float raw_s = amax * (1.0f / 448.0f);
    __half sh = __float2half_rn(raw_s);
    float sc = __half2float(sh);
    if (sc * 448.0f < amax) {
        unsigned short bits = __half_as_ushort(sh);
        if (bits < 0x7BFFu) {
            sh = __ushort_as_half(static_cast<unsigned short>(bits + 1u));
            sc = __half2float(sh);
        }
    }
    out_scale_h = sh;
    const float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const uint32_t b0 = static_cast<uint32_t>(__nv_cvt_float_to_fp8(v.x * inv_s, __NV_SATFINITE, __NV_E4M3));
    const uint32_t b1 = static_cast<uint32_t>(__nv_cvt_float_to_fp8(v.y * inv_s, __NV_SATFINITE, __NV_E4M3));
    const uint32_t b2 = static_cast<uint32_t>(__nv_cvt_float_to_fp8(v.z * inv_s, __NV_SATFINITE, __NV_E4M3));
    const uint32_t b3 = static_cast<uint32_t>(__nv_cvt_float_to_fp8(v.w * inv_s, __NV_SATFINITE, __NV_E4M3));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ void gdp_cluster_sync() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("barrier.cluster.arrive.aligned;\n\t"
                 "barrier.cluster.wait.aligned;\n\t" ::: "memory");
#endif
}

__device__ __forceinline__ float gdp_dsmem_ld_f32(const float* local_ptr, uint32_t peer_rank) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t local_saddr = static_cast<uint32_t>(__cvta_generic_to_shared(local_ptr));
    uint32_t peer_saddr;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                 : "=r"(peer_saddr) : "r"(local_saddr), "r"(peer_rank));
    float v;
    asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(peer_saddr));
    return v;
#else
    (void)local_ptr; (void)peer_rank;
    return 0.0f;
#endif
}

__device__ __forceinline__ uint32_t dev_build_tree_branch_lut(int T, uint32_t packed_parents) {
    uint32_t out_lut = 0xFFFFFFFFu;
    if (packed_parents == 0u || T <= 1) return out_lut;
    uint8_t needed = 0u;
    for (int t = 1; t < T && t < 8; ++t) {
        const uint32_t par = (packed_parents >> (t * 4)) & 0xFu;
        if (par != static_cast<uint32_t>(t - 1) && par != 0xFu && par < 8u) {
            needed |= static_cast<uint8_t>(1u << par);
        }
    }
    uint32_t n_branches = 0u;
    for (int p = 0; p < 8; ++p) {
        if ((needed >> p) & 1u) {
            out_lut &= ~(0xFu << (p * 4));
            out_lut |= (n_branches << (p * 4));
            ++n_branches;
        }
    }
    return out_lut;
}

static constexpr int   H_HEADS  = 24;
static constexpr int   D_QK     = 128;
static constexpr int   D_V      = 64;
static constexpr int   D_V_HALF = 32;
static constexpr int   P_HH     = 3;
static constexpr float Q_SCALE  = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)
static constexpr float L2_EPS   = 1e-6f;
static constexpr float NORM_EPS = 1e-5f;

// Coherent global loads (mandatory for PDL-dependent buffers after pdl_wait)
__device__ __forceinline__ __nv_bfloat16 ld_coh_bf16(const __nv_bfloat16* ptr) {
    unsigned short raw;
    asm volatile("ld.global.u16 %0, [%1];" : "=h"(raw) : "l"(ptr));
    __nv_bfloat16 out;
    *reinterpret_cast<unsigned short*>(&out) = raw;
    return out;
}

__device__ __forceinline__ int32_t ld_coh_i32(const int32_t* ptr) {
    int32_t v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_coh_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_coh_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_coh_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float ld_coh_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float2 ld_coh_f2(const void* ptr) {
    float2 v;
    asm volatile("ld.global.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 ld_coh_f4(const void* ptr) {
    float4 v;
    asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_cs_f4(void* ptr, float4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
    *reinterpret_cast<float4*>(ptr) = v;
#endif
}

__device__ __forceinline__ void st_cs_u4(void* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *reinterpret_cast<uint4*>(ptr) = v;
#endif
}

__device__ __forceinline__ void st_cs_u32(void* ptr, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
#else
    *reinterpret_cast<uint32_t*>(ptr) = v;
#endif
}

__device__ __forceinline__ float bf16x2_lo_f32(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bf16x2_hi_f32(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ float v8_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float v8_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float v8_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float v8_warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void v8_warp_sum4(float& a, float& b, float& c, float& d) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        a += __shfl_xor_sync(0xFFFFFFFFu, a, offset);
        b += __shfl_xor_sync(0xFFFFFFFFu, b, offset);
        c += __shfl_xor_sync(0xFFFFFFFFu, c, offset);
        d += __shfl_xor_sync(0xFFFFFFFFu, d, offset);
    }
}

__device__ __forceinline__ float v8_conv4_silu_w2(
    __nv_bfloat16 c0, __nv_bfloat16 c1, __nv_bfloat16 c2, __nv_bfloat16 x_cur,
    uint2 w2)
{
    const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w2.x));
    const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w2.y));
    const float u = __bfloat162float(c0)    * w01.x
                  + __bfloat162float(c1)    * w01.y
                  + __bfloat162float(c2)    * w23.x
                  + __bfloat162float(x_cur) * w23.y;
    return __bfloat162float(__float2bfloat16_rn(v8_silu(u)));
}

// SM121 Tensor Core & Ring-Buffer Helpers for 96-CTA WY Prefill
__device__ __forceinline__ uint32_t pack_bf16x2_rn(float a, float b) {
    const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void round_bf16x2_to_f32x2(float a, float b, float& oa, float& ob) {
    const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(a, b));
    const float2 f = __bfloat1622float2(h);
    oa = f.x;
    ob = f.y;
}

__device__ __forceinline__ uint32_t pack_f16x2_rn(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t pack_f16x2_clamped(float a, float b) {
    return pack_f16x2_rn(fminf(fmaxf(a, -65500.0f), 65500.0f),
                         fminf(fmaxf(b, -65500.0f), 65500.0f));
}

__device__ __forceinline__ uint16_t f32_to_f16_rn(float x) {
    const __half h = __float2half_rn(x);
    return *reinterpret_cast<const uint16_t*>(&h);
}

__device__ __forceinline__ uint16_t f32_to_f16_clamped(float x) {
    return f32_to_f16_rn(fminf(fmaxf(x, -65500.0f), 65500.0f));
}

__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ float fast_rcp_f32(float x) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    r = fmaf(fmaf(-x, r, 1.0f), r, r);
    return r;
}

__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    const float e = expf(-fabsf(x));
    const float r = fast_rcp_f32(1.0f + e);
    return (x >= 0.0f) ? r : (e * r);
}

__device__ __forceinline__ float fast_silu_bf16_round(float x) {
    const float h = 0.5f * x;
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(h));
    return __bfloat162float(__float2bfloat16_rn(fmaf(h, t, h)));
}

__device__ __forceinline__ float fast_silu_f32(float x) {
    const float h = 0.5f * x;
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(h));
    return fmaf(h, t, h);
}

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
    unsigned long long pol = 0ull;
#if CHONK_V8_HAS_L2_CACHE_HINT
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return static_cast<uint64_t>(pol);
}

__device__ __forceinline__ uint64_t l2_evict_last_policy() {
    unsigned long long pol = 0ull;
#if CHONK_V8_HAS_L2_CACHE_HINT
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
#endif
    return static_cast<uint64_t>(pol);
}

__device__ __forceinline__ void l2_discard_128b(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("discard.global.L2 [%0], 128;" :: "l"(ptr) : "memory");
#else
    (void)ptr;
#endif
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_dst, const void* gmem_src, int src_size) {
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_size) : "memory");
}

__device__ __forceinline__ void cp_async_cg_16_hint(void* smem_dst, const void* gmem_src, int src_size, uint64_t l2_pol) {
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    // Guard cp.async.*.L2::cache_hint on CUDA < 13.4: CUDA 13.0 ptxas on sm_121a can assign
    // an odd uniform register (e.g. `LDGSTS ... desc[UR1]`) to the 64-bit cache policy descriptor,
    // triggering CUDA_ERROR_ILLEGAL_INSTRUCTION (715) on Blackwell (observed in k_gdp_wy_rec_v8).
#if CHONK_V8_HAS_L2_CACHE_HINT && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_size), "l"(l2_pol) : "memory");
#else
    (void)l2_pol;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_size) : "memory");
#endif
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_group1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_group2() {
    asm volatile("cp.async.wait_group 2;\n" ::: "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr)
{
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* ptr)
{
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(s));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr)
{
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t swiz16_c8(uint32_t r, uint32_t c8) {
    return c8 ^ (r & 7u);
}

__device__ __forceinline__ uint32_t swiz16_c128(uint32_t r, uint32_t c) {
    return c ^ ((r & 7u) << 3);
}

__device__ __forceinline__ uint32_t swiz48_c8(uint32_t r, uint32_t c8) {
    return c8 ^ ((r >> 2) & 1u);
}

__device__ __forceinline__ uint32_t swiz48_c(uint32_t r, uint32_t c) {
    return c ^ (((r >> 2) & 1u) << 3);
}

__device__ __forceinline__ uint32_t ld_acq_gpu_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ld_rlx_gpu_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void st_rel_gpu_u32(uint32_t* ptr, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void atomic_add_rel_gpu_u32(uint32_t* ptr, uint32_t v) {
    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void wait_ge_rlx_then_acq(const uint32_t* ptr, uint32_t need) {
    if (ld_rlx_gpu_u32(ptr) < need) {
        while (ld_rlx_gpu_u32(ptr) < need) { __nanosleep(16); }
    }
    (void)ld_acq_gpu_u32(ptr);
}

__device__ __forceinline__ void st_na_u4_hint(void* ptr, const uint4& v, uint64_t pol) {
#if CHONK_V8_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint4*>(ptr) = v;
#endif
}

__device__ __forceinline__ void st_na_u32_hint(void* ptr, uint32_t v, uint64_t pol) {
#if CHONK_V8_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.u32 [%0], %1, %2;"
                 :: "l"(ptr), "r"(v), "l"(pol) : "memory");
#else
    (void)pol;
    st_cs_u32(ptr, v);
#endif
}

__device__ __forceinline__ void st_na_f2_hint(void* ptr, float2 v, uint64_t pol) {
#if CHONK_V8_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "l"(pol) : "memory");
#else
    (void)pol;
    *reinterpret_cast<float2*>(ptr) = v;
#endif
}

__device__ __forceinline__ void st_na_u16_hint(void* ptr, uint16_t v, uint64_t pol) {
#if CHONK_V8_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.u16 [%0], %1, %2;"
                 :: "l"(ptr), "h"(v), "l"(pol) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint16_t*>(ptr) = v;
#endif
}

__device__ __forceinline__ float2 ld_na_f2_hint(const void* ptr, uint64_t pol) {
    float2 v;
#if CHONK_V8_HAS_L2_CACHE_HINT
    asm volatile("ld.global.L1::evict_first.L2::cache_hint.v2.f32 {%0, %1}, [%2], %3;"
                 : "=f"(v.x), "=f"(v.y) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    v = ld_coh_f2(ptr);
#endif
    return v;
}

__device__ __forceinline__ uint4 ld_na_u4_hint(const void* ptr, uint64_t pol) {
    uint4 v;
#if CHONK_V8_HAS_L2_CACHE_HINT
    asm volatile("ld.global.L1::evict_first.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    v = ld_coh_u4(ptr);
#endif
    return v;
}

__device__ __forceinline__ uint2 ld_na_u2_hint(const void* ptr, uint64_t pol) {
    uint2 v;
#if CHONK_V8_HAS_L2_CACHE_HINT
    asm volatile("ld.global.L1::evict_first.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    v = ld_coh_u2(ptr);
#endif
    return v;
}

__device__ __forceinline__ uint16_t ld_na_u16_hint(const void* ptr, uint64_t pol) {
    uint16_t v;
#if CHONK_V8_HAS_L2_CACHE_HINT
    asm volatile("ld.global.L1::evict_first.L2::cache_hint.u16 %0, [%1], %2;"
                 : "=h"(v) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ uint8_t amax_to_ue8m0_div448_v8(float amax, float& inv_out) {
    const float    raw_s = amax * (1.0f / 448.0f);
    const uint32_t bits  = __float_as_uint(raw_s);
    const uint32_t exp   = (bits >> 23) & 0xFFu;
    const uint32_t man   = bits & 0x007FFFFFu;
    uint32_t e = (exp == 0u) ? 1u : (exp + ((man != 0u) ? 1u : 0u));
    if (e > 254u) e = 254u;
    inv_out = (e <= 253u) ? __uint_as_float((254u - e) << 23) : 5.877471754111438e-39f;
    return static_cast<uint8_t>(e);
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2_v8(float a, float b) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3x4_v8(float a, float b, float c, float d) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a), "f"(b));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c), "f"(d));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ void st_na_f32_hint(void* ptr, float v, uint64_t pol) {
#if CHONK_V8_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.f32 [%0], %1, %2;"
                 :: "l"(ptr), "f"(v), "l"(pol) : "memory");
#else
    (void)pol;
    *reinterpret_cast<float*>(ptr) = v;
#endif
}

// Per-branch-point SMEM snapshot for ZERO-S_ckpt tree verification (T <= 8 => <= 3 branch points).
// Size = 16,384 + 768 + 2,304 + 576 = 20,032 B (16B aligned).
struct alignas(16) TreeBranchSnapshot48 {
    float         S_half[D_V_HALF][D_QK];          // 16,384 B (32 V-rows x 128 K-cols)
    __nv_bfloat16 sc_q[3][D_QK];                   //    768 B
    __nv_bfloat16 sc_k[3][P_HH * D_QK];            //  2,304 B
    __nv_bfloat16 sc_v_half[3][P_HH * D_V_HALF];   //    576 B (32 V-rows x 3 HH)
};
static_assert(sizeof(TreeBranchSnapshot48) == 20032u, "TreeBranchSnapshot48 size check");

} // namespace detail_v8

// ============================================================================
// 2. 48-CTA (2 CTAs/head, 128t) Deferred-Commit Ping-Pong GDP Decode
//    + 32-Layer GDP-Only Catchup Replay (ZERO S_ckpt global writes!)
// ============================================================================

// Cached per-token delta inputs for ONE layer (45.5 KiB/tok without raw QKV, 78.5 KiB/tok with raw QKV).
// Across 32 layers x 8 tokens = 19.6 MiB total (vs 4.56 GiB S_ckpt = 230x VRAM reduction!).
#ifndef CHONK_GDP_DELTA_CACHE_DEFINED
#define CHONK_GDP_DELTA_CACHE_DEFINED
struct GdpDeltaCache {
    float*         k_post = nullptr; // [T_max, 24, 3, 128] FP32 (L2-normalized k_hat)
    __nv_bfloat16* v_post = nullptr; // [T_max, 24, 3, 64]  BF16 (post-conv+SiLU+BF16 v)
    float*         decay  = nullptr; // [T_max, 24]         FP32 (linear decay g)
    float*         beta   = nullptr; // [T_max, 24, 3]      FP32 (sigmoid beta)
    float*         q_post = nullptr; // optional [T_max, 24, 128] FP32 (L2-norm * Q_SCALE q_hat)
    __nv_bfloat16* raw_q  = nullptr; // optional [T_max, 24, 128] BF16 (for O(1) conv catchup)
    __nv_bfloat16* raw_k  = nullptr; // optional [T_max, 24, 3, 128] BF16
    __nv_bfloat16* raw_v  = nullptr; // optional [T_max, 24, 3, 64]  BF16
};
#endif

// Warp-only in-place Mamba-2 RMSNormGated(y_pre_norm, z_gate, o_norm_w) -> y_out.
// Grid = (24, ceil(T_total / 4)), Block = 128 (4 warps = 4 tokens x 64 V-channels, 0 SMEM).
// 0-ULP bit-exact with kernels_gdp.cuh (y_pre_norm already holds BF16-rounded o).
__global__ void __launch_bounds__(128, 4) k_gdp_rms_norm_gated_v8(
    __nv_bfloat16* __restrict__ inout_y,       // [T_total, 24 * 64] BF16 (in: pre-norm o, out: normed y)
    const __nv_bfloat16* __restrict__ qkvz,    // [T_total, qkvz_stride] BF16 (z_gate at offset 16896)
    const __nv_bfloat16* __restrict__ o_norm_w,// [24 * 64] BF16
    int T_total,
    int qkvz_stride,
    uint32_t pdl_mode)
{
    using namespace detail_v8;
    const int h    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t    = blockIdx.y * 4 + warp;

    // Preload static immutable o_norm_w BEFORE pdl_wait (overlaps with 48-CTA S_out writeback!)
    const float w0 = __bfloat162float(__ldg(o_norm_w + h * D_V + lane));
    const float w1 = __bfloat162float(__ldg(o_norm_w + h * D_V + lane + 32));

    pdl_wait_if(pdl_mode);
    if (t >= T_total) return;

    const size_t y_off = static_cast<size_t>(t) * (H_HEADS * D_V) + h * D_V;
    const size_t z_off = static_cast<size_t>(t) * static_cast<size_t>(qkvz_stride) + 16896 + h * D_V;

    const float o0 = __bfloat162float(ld_coh_bf16(inout_y + y_off + lane));
    const float o1 = __bfloat162float(ld_coh_bf16(inout_y + y_off + lane + 32));
    const float z0 = __bfloat162float(ld_coh_bf16(qkvz + z_off + lane));
    const float z1 = __bfloat162float(ld_coh_bf16(qkvz + z_off + lane + 32));

    const float u0 = o0 * v8_silu(z0);
    const float u1 = o1 * v8_silu(z1);
    const float sum_sq  = v8_warp_sum(u0 * u0 + u1 * u1);
    const float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(D_V)) + NORM_EPS);

    const __nv_bfloat16 y0 = __float2bfloat16_rn(u0 * inv_rms * w0);
    const __nv_bfloat16 y1 = __float2bfloat16_rn(u1 * inv_rms * w1);

    pdl_launch_dependents_if(pdl_mode);
    inout_y[y_off + lane]      = y0;
    inout_y[y_off + lane + 32] = y1;
}

// 48-CTA (2 CTAs/head, 128 threads = 4 warps) Deferred-Commit Ping-Pong GDP Decode / Verify Kernel.
//   - Grid = dim3(2, 24, 1) -> 48 CTAs = 100% SM saturation on GB10!
//   - v_half = blockIdx.x (0 -> V rows 0..31, 1 -> V rows 32..63)
//   - Each warp owns 8 V-rows; each lane owns 4 contiguous K-cols -> float4 S_reg[8] (32 regs).
//   - Supports BOTH chains (T=1..32, packed_parents == 0) AND arbitrary trees (T <= 8, packed_parents != 0)
//     with ZERO global S_ckpt writes (branch points cached inside dynamic SMEM!).
//   - Optionally records GdpDeltaCache (k_post, v_post, decay, beta, q_post, raw_q/k/v) for <0.5ms catchup!
template <bool TREE_MODE, bool SAVE_CACHE>
__global__ void __launch_bounds__(128, 3) k_gdp_decode_48cta_pingpong(
    const __nv_bfloat16* __restrict__ qkvz,       // [T, qkvz_stride] BF16
    const __nv_bfloat16* __restrict__ ab,         // [T, ab_stride] BF16
    const __nv_bfloat16* __restrict__ q_conv_w,   // [24 * 128, 4] BF16
    const __nv_bfloat16* __restrict__ k_conv_w,   // [24 * 3 * 128, 4] BF16
    const __nv_bfloat16* __restrict__ v_conv_w,   // [24 * 3 * 64, 4] BF16
    const __nv_bfloat16* __restrict__ A_log,      // [24] BF16
    const __nv_bfloat16* __restrict__ dt_bias,    // [24] BF16
    const float* __restrict__         S_in,       // [24, 64, 128] FP32 (read-only S_live)
    const __nv_bfloat16* __restrict__ conv_q_in,  // [24, 3, 128] BF16
    const __nv_bfloat16* __restrict__ conv_k_in,  // [24, 3, 3, 128] BF16
    const __nv_bfloat16* __restrict__ conv_v_in,  // [24, 3, 3, 64] BF16
    float* __restrict__               S_out,      // [24, 64, 128] FP32 (S_shadow, may alias S_in)
    __nv_bfloat16* __restrict__       conv_q_out, // [24, 3, 128] BF16 (may alias conv_q_in)
    __nv_bfloat16* __restrict__       conv_k_out, // [24, 3, 3, 128] BF16 (may alias conv_k_in)
    __nv_bfloat16* __restrict__       conv_v_out, // [24, 3, 3, 64] BF16 (may alias conv_v_in)
    __nv_bfloat16* __restrict__       y_pre_norm, // [T, 24 * 64] BF16 (pre-norm o)
    GdpDeltaCache                     cache,
    int                               T,
    uint32_t                          packed_parents,
    uint32_t                          branch_slot_lut,
    int                               qkvz_stride,
    int                               ab_stride,
    uint32_t                          pdl_mode)
{
    using namespace detail_v8;

    const int v_half = blockIdx.x;  // 0 or 1
    const int h      = blockIdx.y;  // 0..23
    const int tid    = threadIdx.x; // 0..127
    const int warp   = tid >> 5;    // 0..3
    const int lane   = tid & 31;    // 0..31
    const int v_base = v_half * D_V_HALF;

    extern __shared__ __align__(16) uint8_t dyn_smem[];
    TreeBranchSnapshot48* branch_snaps = reinterpret_cast<TreeBranchSnapshot48*>(dyn_smem);

    __shared__ alignas(16) float smem_q[D_QK];
    __shared__ alignas(16) float smem_k[P_HH][D_QK];
    __shared__ alignas(16) float smem_v[P_HH][D_V_HALF];
    __shared__ float smem_decay;
    __shared__ float smem_beta[P_HH];

    // Ring-buffered conv states (ONLY v_half's 32 V-rows in sc_v -> 576 B!)
    __shared__ alignas(16) __nv_bfloat16 sc_q[3][D_QK];
    __shared__ alignas(16) __nv_bfloat16 sc_k[3][P_HH * D_QK];
    __shared__ alignas(16) __nv_bfloat16 sc_v[3][P_HH * D_V_HALF];

    // 0. Pre-wait immutable weight preload (hidden behind predecessor GEMM tail under SM121 PDL!)
    const float neg_exp_A = -expf(__bfloat162float(__ldg(A_log + h)));
    const float dt_b      = __bfloat162float(__ldg(dt_bias + h));
    const int q_base_ch   = h * D_QK;
    const int k_base_ch   = h * P_HH * D_QK;
    const int v_base_ch   = h * P_HH * D_V;

    const uint2 wq_reg  = __ldg(reinterpret_cast<const uint2*>(q_conv_w + static_cast<size_t>(q_base_ch + tid) * 4));
    const uint2 wk0_reg = __ldg(reinterpret_cast<const uint2*>(k_conv_w + static_cast<size_t>(k_base_ch + 0 * D_QK + tid) * 4));
    const uint2 wk1_reg = __ldg(reinterpret_cast<const uint2*>(k_conv_w + static_cast<size_t>(k_base_ch + 1 * D_QK + tid) * 4));
    const uint2 wk2_reg = __ldg(reinterpret_cast<const uint2*>(k_conv_w + static_cast<size_t>(k_base_ch + 2 * D_QK + tid) * 4));
    uint2 wv_reg = make_uint2(0u, 0u);
    if (tid < P_HH * D_V_HALF) {
        const int hh = tid >> 5;
        const int lv = tid & 31;
        wv_reg = __ldg(reinterpret_cast<const uint2*>(
            v_conv_w + static_cast<size_t>(v_base_ch + hh * D_V + v_base + lv) * 4));
    }

    // Wait for predecessor kernel before touching dependent activations/states
    pdl_wait_if(pdl_mode);

    // 1. Load initial conv state into SMEM (coherent loads!)
    const size_t cq_head_off = static_cast<size_t>(h) * 3 * D_QK;
    const size_t ck_head_off = static_cast<size_t>(h) * 3 * P_HH * D_QK;
    const size_t cv_head_off = static_cast<size_t>(h) * 3 * P_HH * D_V;

    if (tid < 48) {
        reinterpret_cast<uint4*>(sc_q)[tid] = ld_coh_u4(reinterpret_cast<const uint4*>(conv_q_in + cq_head_off) + tid);
    }
    {
        // 144 uint4s = 128 + 16
        reinterpret_cast<uint4*>(sc_k)[tid] = ld_coh_u4(reinterpret_cast<const uint4*>(conv_k_in + ck_head_off) + tid);
        if (tid < 16) {
            reinterpret_cast<uint4*>(sc_k)[128 + tid] =
                ld_coh_u4(reinterpret_cast<const uint4*>(conv_k_in + ck_head_off) + 128 + tid);
        }
    }
    if (tid < 36) {
        // 3 slots x 3 hh x 32 BF16 = 36 uint4s (each (slot, hh) has 4 uint4s at offset v_base)
        const int slot_hh = tid >> 2;  // 0..8
        const int off4    = tid & 3;   // 0..3 (8 BF16 each -> 32 BF16)
        const __nv_bfloat16* src_v = conv_v_in + cv_head_off + static_cast<size_t>(slot_hh) * D_V + v_base;
        reinterpret_cast<uint4*>(sc_v)[tid] = ld_coh_u4(reinterpret_cast<const uint4*>(src_v) + off4);
    }

    // 2. Load 32 x 128 FP32 state S_in slice into registers (float4 S_reg[8], 100% coalesced!)
    float4 S_reg[8];
    const float4* S_in_f4 = reinterpret_cast<const float4*>(
        S_in + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        S_reg[r] = ld_coh_f4(S_in_f4 + (warp * 8 + r) * 32 + lane);
    }

    int ring = 0;
    __syncthreads();

    for (int t = 0; t < T; ++t) {
        // Tree branching: reload from SMEM branch snapshot (or S_in if root) when parent(t) != t - 1!
        if constexpr (TREE_MODE) {
            const uint32_t par = (packed_parents >> (t * 4)) & 0xFu;
            if (t > 0 && par != static_cast<uint32_t>(t - 1)) {
                if (par == 0xFu) {
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        S_reg[r] = ld_coh_f4(S_in_f4 + (warp * 8 + r) * 32 + lane);
                    }
                    if (tid < 48) {
                        reinterpret_cast<uint4*>(sc_q)[tid] =
                            ld_coh_u4(reinterpret_cast<const uint4*>(conv_q_in + cq_head_off) + tid);
                    }
                    reinterpret_cast<uint4*>(sc_k)[tid] =
                        ld_coh_u4(reinterpret_cast<const uint4*>(conv_k_in + ck_head_off) + tid);
                    if (tid < 16) {
                        reinterpret_cast<uint4*>(sc_k)[128 + tid] =
                            ld_coh_u4(reinterpret_cast<const uint4*>(conv_k_in + ck_head_off) + 128 + tid);
                    }
                    if (tid < 36) {
                        const int slot_hh = tid >> 2;
                        const int off4    = tid & 3;
                        const __nv_bfloat16* src_v = conv_v_in + cv_head_off + static_cast<size_t>(slot_hh) * D_V + v_base;
                        reinterpret_cast<uint4*>(sc_v)[tid] = ld_coh_u4(reinterpret_cast<const uint4*>(src_v) + off4);
                    }
                } else {
                    const uint32_t bslot = (branch_slot_lut >> (par * 4)) & 0xFu;
                    const TreeBranchSnapshot48& snap = branch_snaps[bslot];
                    const float4* snap_f4 = reinterpret_cast<const float4*>(&snap.S_half[0][0]);
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        S_reg[r] = snap_f4[(warp * 8 + r) * 32 + lane];
                    }
                    if (tid < 48) reinterpret_cast<uint4*>(sc_q)[tid] = reinterpret_cast<const uint4*>(snap.sc_q)[tid];
                    reinterpret_cast<uint4*>(sc_k)[tid] = reinterpret_cast<const uint4*>(snap.sc_k)[tid];
                    if (tid < 16) reinterpret_cast<uint4*>(sc_k)[128 + tid] = reinterpret_cast<const uint4*>(snap.sc_k)[128 + tid];
                    if (tid < 36) reinterpret_cast<uint4*>(sc_v)[tid] = reinterpret_cast<const uint4*>(snap.sc_v_half)[tid];
                }
                ring = 0;
                __syncthreads();
            }
        }

        const int s0 = ring;
        const int s1 = (ring == 2) ? 0 : (ring + 1);
        const int s2 = (ring == 0) ? 2 : (ring - 1);

        const size_t qkvz_row = static_cast<size_t>(t) * static_cast<size_t>(qkvz_stride);
        const size_t ab_row   = static_cast<size_t>(t) * static_cast<size_t>(ab_stride);
        const __nv_bfloat16* q_tok = qkvz + qkvz_row + 0     + q_base_ch;
        const __nv_bfloat16* k_tok = qkvz + qkvz_row + 3072  + k_base_ch;
        const __nv_bfloat16* v_tok = qkvz + qkvz_row + 12288 + v_base_ch;

        // Pass 1: Q conv1d (all 128 threads active!)
        {
            const __nv_bfloat16 xq = ld_coh_bf16(q_tok + tid);
            smem_q[tid] = v8_conv4_silu_w2(sc_q[s0][tid], sc_q[s1][tid], sc_q[s2][tid], xq, wq_reg);
            sc_q[s0][tid] = xq;
            if constexpr (SAVE_CACHE) {
                if (v_half == 0 && cache.raw_q != nullptr) {
                    cache.raw_q[(static_cast<size_t>(t) * H_HEADS + h) * D_QK + tid] = xq;
                }
            }
        }

        // Pass 2: K[0..2] conv1d (all 128 threads active x 3!)
        {
            const __nv_bfloat16 xk0 = ld_coh_bf16(k_tok + 0 * D_QK + tid);
            const __nv_bfloat16 xk1 = ld_coh_bf16(k_tok + 1 * D_QK + tid);
            const __nv_bfloat16 xk2 = ld_coh_bf16(k_tok + 2 * D_QK + tid);
            smem_k[0][tid] = v8_conv4_silu_w2(sc_k[s0][0 * D_QK + tid], sc_k[s1][0 * D_QK + tid], sc_k[s2][0 * D_QK + tid], xk0, wk0_reg);
            smem_k[1][tid] = v8_conv4_silu_w2(sc_k[s0][1 * D_QK + tid], sc_k[s1][1 * D_QK + tid], sc_k[s2][1 * D_QK + tid], xk1, wk1_reg);
            smem_k[2][tid] = v8_conv4_silu_w2(sc_k[s0][2 * D_QK + tid], sc_k[s1][2 * D_QK + tid], sc_k[s2][2 * D_QK + tid], xk2, wk2_reg);
            sc_k[s0][0 * D_QK + tid] = xk0;
            sc_k[s0][1 * D_QK + tid] = xk1;
            sc_k[s0][2 * D_QK + tid] = xk2;
            if constexpr (SAVE_CACHE) {
                if (v_half == 0 && cache.raw_k != nullptr) {
                    const size_t rk_base = (static_cast<size_t>(t) * H_HEADS + h) * P_HH * D_QK;
                    cache.raw_k[rk_base + 0 * D_QK + tid] = xk0;
                    cache.raw_k[rk_base + 1 * D_QK + tid] = xk1;
                    cache.raw_k[rk_base + 2 * D_QK + tid] = xk2;
                }
            }
        }

        // Pass 3: V[0..2] conv1d for v_half's 32 V-rows (Warps 0..2 = 96 threads) + decay/beta (Warp 3 lane 0)!
        if (tid < P_HH * D_V_HALF) {
            const int hh = tid >> 5;
            const int lv = tid & 31;
            const __nv_bfloat16 xv = ld_coh_bf16(v_tok + hh * D_V + v_base + lv);
            const float vp = v8_conv4_silu_w2(sc_v[s0][tid], sc_v[s1][tid], sc_v[s2][tid], xv, wv_reg);
            smem_v[hh][lv] = vp;
            sc_v[s0][tid] = xv;
            if constexpr (SAVE_CACHE) {
                const size_t rv_idx = (static_cast<size_t>(t) * H_HEADS + h) * P_HH * D_V + hh * D_V + v_base + lv;
                if (cache.v_post != nullptr) cache.v_post[rv_idx] = __float2bfloat16_rn(vp);
                if (cache.raw_v  != nullptr) cache.raw_v[rv_idx]  = xv;
            }
        } else if (tid == P_HH * D_V_HALF) {
            const float a_val = __bfloat162float(ld_coh_bf16(ab + ab_row + h));
            const float dec   = expf(neg_exp_A * v8_softplus(a_val + dt_b));
            smem_decay = dec;
            if constexpr (SAVE_CACHE) {
                if (v_half == 0 && cache.decay != nullptr) {
                    cache.decay[static_cast<size_t>(t) * H_HEADS + h] = dec;
                }
            }
            #pragma unroll
            for (int j = 0; j < P_HH; ++j) {
                const float bv = v8_sigmoid(__bfloat162float(ld_coh_bf16(ab + ab_row + H_HEADS + h * P_HH + j)));
                smem_beta[j] = bv;
                if constexpr (SAVE_CACHE) {
                    if (v_half == 0 && cache.beta != nullptr) {
                        cache.beta[(static_cast<size_t>(t) * H_HEADS + h) * P_HH + j] = bv;
                    }
                }
            }
        }
        ring = s1;
        __syncthreads();

        // Pass 4: Parallel L2-norm across all 4 warps (Warp 0 -> q, Warps 1..3 -> k[0..2])!
        {
            float* vec = (warp == 0) ? smem_q : smem_k[warp - 1];
            float4 v4 = reinterpret_cast<float4*>(vec)[lane];
            const float sq = v8_warp_sum(v4.x * v4.x + v4.y * v4.y + v4.z * v4.z + v4.w * v4.w);
            float inv_norm = rsqrtf(sq + L2_EPS);
            if (warp == 0) inv_norm *= Q_SCALE;
            v4.x *= inv_norm; v4.y *= inv_norm; v4.z *= inv_norm; v4.w *= inv_norm;
            reinterpret_cast<float4*>(vec)[lane] = v4;

            if constexpr (SAVE_CACHE) {
                if (v_half == 0) {
                    if (warp == 0 && cache.q_post != nullptr) {
                        float4* dst_q = reinterpret_cast<float4*>(
                            cache.q_post + (static_cast<size_t>(t) * H_HEADS + h) * D_QK);
                        st_cs_f4(dst_q + lane, v4);
                    } else if (warp > 0 && cache.k_post != nullptr) {
                        float4* dst_k = reinterpret_cast<float4*>(
                            cache.k_post + ((static_cast<size_t>(t) * H_HEADS + h) * P_HH + (warp - 1)) * D_QK);
                        st_cs_f4(dst_k + lane, v4);
                    }
                }
            }
        }
        __syncthreads();

        // Pass 5: Decay ONCE before Householder step j = 0
        const float decay_lin = smem_decay;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            S_reg[r].x *= decay_lin; S_reg[r].y *= decay_lin;
            S_reg[r].z *= decay_lin; S_reg[r].w *= decay_lin;
        }

        // Pass 6: 3-Householder delta updates with 4-way interleaved warp reduction ILP!
        #pragma unroll
        for (int j = 0; j < P_HH; ++j) {
            const float4 kh = reinterpret_cast<const float4*>(smem_k[j])[lane];
            const float beta_j = smem_beta[j];
            #pragma unroll
            for (int rb = 0; rb < 8; rb += 4) {
                float d0 = S_reg[rb + 0].x * kh.x + S_reg[rb + 0].y * kh.y + S_reg[rb + 0].z * kh.z + S_reg[rb + 0].w * kh.w;
                float d1 = S_reg[rb + 1].x * kh.x + S_reg[rb + 1].y * kh.y + S_reg[rb + 1].z * kh.z + S_reg[rb + 1].w * kh.w;
                float d2 = S_reg[rb + 2].x * kh.x + S_reg[rb + 2].y * kh.y + S_reg[rb + 2].z * kh.z + S_reg[rb + 2].w * kh.w;
                float d3 = S_reg[rb + 3].x * kh.x + S_reg[rb + 3].y * kh.y + S_reg[rb + 3].z * kh.z + S_reg[rb + 3].w * kh.w;
                v8_warp_sum4(d0, d1, d2, d3);
                const int lv = warp * 8 + rb;
                const float dl0 = beta_j * (smem_v[j][lv + 0] - d0);
                const float dl1 = beta_j * (smem_v[j][lv + 1] - d1);
                const float dl2 = beta_j * (smem_v[j][lv + 2] - d2);
                const float dl3 = beta_j * (smem_v[j][lv + 3] - d3);
                S_reg[rb + 0].x = fmaf(dl0, kh.x, S_reg[rb + 0].x); S_reg[rb + 0].y = fmaf(dl0, kh.y, S_reg[rb + 0].y);
                S_reg[rb + 0].z = fmaf(dl0, kh.z, S_reg[rb + 0].z); S_reg[rb + 0].w = fmaf(dl0, kh.w, S_reg[rb + 0].w);
                S_reg[rb + 1].x = fmaf(dl1, kh.x, S_reg[rb + 1].x); S_reg[rb + 1].y = fmaf(dl1, kh.y, S_reg[rb + 1].y);
                S_reg[rb + 1].z = fmaf(dl1, kh.z, S_reg[rb + 1].z); S_reg[rb + 1].w = fmaf(dl1, kh.w, S_reg[rb + 1].w);
                S_reg[rb + 2].x = fmaf(dl2, kh.x, S_reg[rb + 2].x); S_reg[rb + 2].y = fmaf(dl2, kh.y, S_reg[rb + 2].y);
                S_reg[rb + 2].z = fmaf(dl2, kh.z, S_reg[rb + 2].z); S_reg[rb + 2].w = fmaf(dl2, kh.w, S_reg[rb + 2].w);
                S_reg[rb + 3].x = fmaf(dl3, kh.x, S_reg[rb + 3].x); S_reg[rb + 3].y = fmaf(dl3, kh.y, S_reg[rb + 3].y);
                S_reg[rb + 3].z = fmaf(dl3, kh.z, S_reg[rb + 3].z); S_reg[rb + 3].w = fmaf(dl3, kh.w, S_reg[rb + 3].w);
            }
        }

        // Pass 7: Output readout o = cast_bf16(S_half @ q_hat) -> y_pre_norm[t, h, v_base..v_base+31]
        const float4 qh = reinterpret_cast<const float4*>(smem_q)[lane];
        const size_t y_base = static_cast<size_t>(t) * (H_HEADS * D_V) + h * D_V + v_base;
        #pragma unroll
        for (int rb = 0; rb < 8; rb += 4) {
            float o0 = S_reg[rb + 0].x * qh.x + S_reg[rb + 0].y * qh.y + S_reg[rb + 0].z * qh.z + S_reg[rb + 0].w * qh.w;
            float o1 = S_reg[rb + 1].x * qh.x + S_reg[rb + 1].y * qh.y + S_reg[rb + 1].z * qh.z + S_reg[rb + 1].w * qh.w;
            float o2 = S_reg[rb + 2].x * qh.x + S_reg[rb + 2].y * qh.y + S_reg[rb + 2].z * qh.z + S_reg[rb + 2].w * qh.w;
            float o3 = S_reg[rb + 3].x * qh.x + S_reg[rb + 3].y * qh.y + S_reg[rb + 3].z * qh.z + S_reg[rb + 3].w * qh.w;
            v8_warp_sum4(o0, o1, o2, o3);
            if (lane == 0) {
                const int lv = warp * 8 + rb;
                const uint2 pk4 = make_uint2(pack_bf16x2_rn(o0, o1), pack_bf16x2_rn(o2, o3));
                *reinterpret_cast<uint2*>(y_pre_norm + y_base + lv) = pk4;
            }
        }

        // Tree branch point snapshot in SMEM (ZERO global S_ckpt writes!)
        if constexpr (TREE_MODE) {
            const uint32_t my_bslot = (branch_slot_lut >> (t * 4)) & 0xFu;
            if (my_bslot != 0xFu) {
                TreeBranchSnapshot48& snap = branch_snaps[my_bslot];
                float4* snap_f4 = reinterpret_cast<float4*>(&snap.S_half[0][0]);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    snap_f4[(warp * 8 + r) * 32 + lane] = S_reg[r];
                }
                const int cs0 = ring;
                const int cs1 = (ring == 2) ? 0 : (ring + 1);
                const int cs2 = (ring == 0) ? 2 : (ring - 1);
                if (tid < 48) {
                    const int slot_out = tid >> 4;
                    const int off = tid & 15;
                    const int src_slot = (slot_out == 0) ? cs0 : ((slot_out == 1) ? cs1 : cs2);
                    reinterpret_cast<uint4*>(snap.sc_q)[tid] = reinterpret_cast<const uint4*>(sc_q[src_slot])[off];
                }
                {
                    // 144 uint4s for sc_k
                    auto copy_k = [&](int idx) {
                        const int slot_out = (idx < 48) ? 0 : ((idx < 96) ? 1 : 2);
                        const int off = idx - slot_out * 48;
                        const int src_slot = (slot_out == 0) ? cs0 : ((slot_out == 1) ? cs1 : cs2);
                        reinterpret_cast<uint4*>(snap.sc_k)[idx] = reinterpret_cast<const uint4*>(sc_k[src_slot])[off];
                    };
                    copy_k(tid);
                    if (tid < 16) copy_k(128 + tid);
                }
                if (tid < 36) {
                    const int slot_out = tid / 12;
                    const int off = tid - slot_out * 12;
                    const int src_slot = (slot_out == 0) ? cs0 : ((slot_out == 1) ? cs1 : cs2);
                    reinterpret_cast<uint4*>(snap.sc_v_half)[tid] = reinterpret_cast<const uint4*>(sc_v[src_slot])[off];
                }
            }
        }

        if (t + 1 < T) __syncthreads();
    }

    // Signal k_gdp_rms_norm_gated_v8 early so its prologue overlaps our final S_out / conv_out writeback!
    __syncthreads();
    pdl_launch_dependents_if(pdl_mode);

    // 3. Write final state ONCE to S_out (S_shadow) and conv_*_out!
    if (S_out != nullptr) {
        float4* S_out_f4 = reinterpret_cast<float4*>(
            S_out + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            S_out_f4[(warp * 8 + r) * 32 + lane] = S_reg[r];
        }
    }

    const int cs0 = ring;
    const int cs1 = (ring == 2) ? 0 : (ring + 1);
    const int cs2 = (ring == 0) ? 2 : (ring - 1);

    if (v_half == 0) {
        if (conv_q_out != nullptr && tid < 48) {
            const int slot_out = tid >> 4;
            const int off = tid & 15;
            const int src_slot = (slot_out == 0) ? cs0 : ((slot_out == 1) ? cs1 : cs2);
            reinterpret_cast<uint4*>(conv_q_out + cq_head_off)[tid] =
                reinterpret_cast<const uint4*>(sc_q[src_slot])[off];
        }
        if (conv_k_out != nullptr) {
            auto store_k = [&](int idx) {
                const int slot_out = (idx < 48) ? 0 : ((idx < 96) ? 1 : 2);
                const int off = idx - slot_out * 48;
                const int src_slot = (slot_out == 0) ? cs0 : ((slot_out == 1) ? cs1 : cs2);
                reinterpret_cast<uint4*>(conv_k_out + ck_head_off)[idx] =
                    reinterpret_cast<const uint4*>(sc_k[src_slot])[off];
            };
            store_k(tid);
            if (tid < 16) store_k(128 + tid);
        }
    }
    if (conv_v_out != nullptr && tid < 36) {
        const int slot_out = tid / 12;
        const int rem      = tid - slot_out * 12;
        const int hh       = rem >> 2;
        const int off4     = rem & 3;
        const int src_slot = (slot_out == 0) ? cs0 : ((slot_out == 1) ? cs1 : cs2);
        __nv_bfloat16* dst_v = conv_v_out + cv_head_off
                             + static_cast<size_t>(slot_out * P_HH + hh) * D_V + v_base;
        reinterpret_cast<uint4*>(dst_v)[off4] = reinterpret_cast<const uint4*>(sc_v[src_slot])[rem];
    }
}

// Batched 48-CTA*B Deferred-Commit Ping-Pong GDP Decode (B = 1..64, T_per_seq = 1..4+).
//   - Grid = dim3(2, 24, B), Block = 128 -> 48*B CTAs, 100% CUDA-Graph capture safe!
template <bool SAVE_CACHE>
__global__ void __launch_bounds__(128, 3) k_gdp_decode_48cta_pingpong_batch(
    const __nv_bfloat16* __restrict__ qkvz,           // [B * T_per_seq, qkvz_stride] BF16
    const __nv_bfloat16* __restrict__ ab,             // [B * T_per_seq, ab_stride] BF16
    const __nv_bfloat16* __restrict__ q_conv_w,
    const __nv_bfloat16* __restrict__ k_conv_w,
    const __nv_bfloat16* __restrict__ v_conv_w,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const int32_t* __restrict__       d_batch_slots,  // [B] or nullptr (slot = b)
    float* const* __restrict__        S_in_ptrs,
    __nv_bfloat16* const* __restrict__ cq_in_ptrs,
    __nv_bfloat16* const* __restrict__ ck_in_ptrs,
    __nv_bfloat16* const* __restrict__ cv_in_ptrs,
    float* const* __restrict__        S_out_ptrs,
    __nv_bfloat16* const* __restrict__ cq_out_ptrs,
    __nv_bfloat16* const* __restrict__ ck_out_ptrs,
    __nv_bfloat16* const* __restrict__ cv_out_ptrs,
    __nv_bfloat16* __restrict__       y_pre_norm,     // [B * T_per_seq, 24 * 64] BF16
    const GdpDeltaCache* __restrict__ d_slot_caches,  // [max_slots] or nullptr
    int                               T_per_seq,
    int                               qkvz_stride,
    int                               ab_stride,
    uint32_t                          pdl_mode)
{
    using namespace detail_v8;

    const int v_half = blockIdx.x;
    const int h      = blockIdx.y;
    const int b      = blockIdx.z;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int v_base = v_half * D_V_HALF;

    __shared__ alignas(16) float smem_q[D_QK];
    __shared__ alignas(16) float smem_k[P_HH][D_QK];
    __shared__ alignas(16) float smem_v[P_HH][D_V_HALF];
    __shared__ float smem_decay;
    __shared__ float smem_beta[P_HH];

    __shared__ alignas(16) __nv_bfloat16 sc_q[3][D_QK];
    __shared__ alignas(16) __nv_bfloat16 sc_k[3][P_HH * D_QK];
    __shared__ alignas(16) __nv_bfloat16 sc_v[3][P_HH * D_V_HALF];

    // Pre-wait immutable weight preload
    const float neg_exp_A = -expf(__bfloat162float(__ldg(A_log + h)));
    const float dt_b      = __bfloat162float(__ldg(dt_bias + h));
    const int q_base_ch   = h * D_QK;
    const int k_base_ch   = h * P_HH * D_QK;
    const int v_base_ch   = h * P_HH * D_V;

    const uint2 wq_reg  = __ldg(reinterpret_cast<const uint2*>(q_conv_w + static_cast<size_t>(q_base_ch + tid) * 4));
    const uint2 wk0_reg = __ldg(reinterpret_cast<const uint2*>(k_conv_w + static_cast<size_t>(k_base_ch + 0 * D_QK + tid) * 4));
    const uint2 wk1_reg = __ldg(reinterpret_cast<const uint2*>(k_conv_w + static_cast<size_t>(k_base_ch + 1 * D_QK + tid) * 4));
    const uint2 wk2_reg = __ldg(reinterpret_cast<const uint2*>(k_conv_w + static_cast<size_t>(k_base_ch + 2 * D_QK + tid) * 4));
    uint2 wv_reg = make_uint2(0u, 0u);
    if (tid < P_HH * D_V_HALF) {
        const int hh = tid >> 5;
        const int lv = tid & 31;
        wv_reg = __ldg(reinterpret_cast<const uint2*>(
            v_conv_w + static_cast<size_t>(v_base_ch + hh * D_V + v_base + lv) * 4));
    }

    pdl_wait_if(pdl_mode);

    const int slot = d_batch_slots ? ld_coh_i32(d_batch_slots + b) : b;
    const float* S_in             = S_in_ptrs[slot];
    const __nv_bfloat16* cq_in    = cq_in_ptrs[slot];
    const __nv_bfloat16* ck_in    = ck_in_ptrs[slot];
    const __nv_bfloat16* cv_in    = cv_in_ptrs[slot];
    float* S_out                  = S_out_ptrs ? S_out_ptrs[slot] : const_cast<float*>(S_in);
    __nv_bfloat16* cq_out         = cq_out_ptrs ? cq_out_ptrs[slot] : const_cast<__nv_bfloat16*>(cq_in);
    __nv_bfloat16* ck_out         = ck_out_ptrs ? ck_out_ptrs[slot] : const_cast<__nv_bfloat16*>(ck_in);
    __nv_bfloat16* cv_out         = cv_out_ptrs ? cv_out_ptrs[slot] : const_cast<__nv_bfloat16*>(cv_in);
    GdpDeltaCache cache{};
    if constexpr (SAVE_CACHE) {
        if (d_slot_caches != nullptr) cache = d_slot_caches[slot];
    }

    const size_t cq_head_off = static_cast<size_t>(h) * 3 * D_QK;
    const size_t ck_head_off = static_cast<size_t>(h) * 3 * P_HH * D_QK;
    const size_t cv_head_off = static_cast<size_t>(h) * 3 * P_HH * D_V;

    if (tid < 48) {
        reinterpret_cast<uint4*>(sc_q)[tid] = ld_coh_u4(reinterpret_cast<const uint4*>(cq_in + cq_head_off) + tid);
    }
    reinterpret_cast<uint4*>(sc_k)[tid] = ld_coh_u4(reinterpret_cast<const uint4*>(ck_in + ck_head_off) + tid);
    if (tid < 16) {
        reinterpret_cast<uint4*>(sc_k)[128 + tid] =
            ld_coh_u4(reinterpret_cast<const uint4*>(ck_in + ck_head_off) + 128 + tid);
    }
    if (tid < 36) {
        const int slot_hh = tid >> 2;
        const int off4    = tid & 3;
        const __nv_bfloat16* src_v = cv_in + cv_head_off + static_cast<size_t>(slot_hh) * D_V + v_base;
        reinterpret_cast<uint4*>(sc_v)[tid] = ld_coh_u4(reinterpret_cast<const uint4*>(src_v) + off4);
    }

    float4 S_reg[8];
    const float4* S_in_f4 = reinterpret_cast<const float4*>(
        S_in + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        S_reg[r] = ld_coh_f4(S_in_f4 + (warp * 8 + r) * 32 + lane);
    }

    const int tok_base = b * T_per_seq;
    int ring = 0;
    __syncthreads();

    for (int lt = 0; lt < T_per_seq; ++lt) {
        const size_t gt = static_cast<size_t>(tok_base + lt);
        const int s0 = ring;
        const int s1 = (ring == 2) ? 0 : (ring + 1);
        const int s2 = (ring == 0) ? 2 : (ring - 1);

        const size_t qkvz_row = gt * static_cast<size_t>(qkvz_stride);
        const size_t ab_row   = gt * static_cast<size_t>(ab_stride);
        const __nv_bfloat16* q_tok = qkvz + qkvz_row + 0     + q_base_ch;
        const __nv_bfloat16* k_tok = qkvz + qkvz_row + 3072  + k_base_ch;
        const __nv_bfloat16* v_tok = qkvz + qkvz_row + 12288 + v_base_ch;

        {
            const __nv_bfloat16 xq = ld_coh_bf16(q_tok + tid);
            smem_q[tid] = v8_conv4_silu_w2(sc_q[s0][tid], sc_q[s1][tid], sc_q[s2][tid], xq, wq_reg);
            sc_q[s0][tid] = xq;
            if constexpr (SAVE_CACHE) {
                if (v_half == 0 && cache.raw_q != nullptr) {
                    cache.raw_q[(static_cast<size_t>(lt) * H_HEADS + h) * D_QK + tid] = xq;
                }
            }
        }
        {
            const __nv_bfloat16 xk0 = ld_coh_bf16(k_tok + 0 * D_QK + tid);
            const __nv_bfloat16 xk1 = ld_coh_bf16(k_tok + 1 * D_QK + tid);
            const __nv_bfloat16 xk2 = ld_coh_bf16(k_tok + 2 * D_QK + tid);
            smem_k[0][tid] = v8_conv4_silu_w2(sc_k[s0][0 * D_QK + tid], sc_k[s1][0 * D_QK + tid], sc_k[s2][0 * D_QK + tid], xk0, wk0_reg);
            smem_k[1][tid] = v8_conv4_silu_w2(sc_k[s0][1 * D_QK + tid], sc_k[s1][1 * D_QK + tid], sc_k[s2][1 * D_QK + tid], xk1, wk1_reg);
            smem_k[2][tid] = v8_conv4_silu_w2(sc_k[s0][2 * D_QK + tid], sc_k[s1][2 * D_QK + tid], sc_k[s2][2 * D_QK + tid], xk2, wk2_reg);
            sc_k[s0][0 * D_QK + tid] = xk0;
            sc_k[s0][1 * D_QK + tid] = xk1;
            sc_k[s0][2 * D_QK + tid] = xk2;
            if constexpr (SAVE_CACHE) {
                if (v_half == 0 && cache.raw_k != nullptr) {
                    const size_t rk_base = (static_cast<size_t>(lt) * H_HEADS + h) * P_HH * D_QK;
                    cache.raw_k[rk_base + 0 * D_QK + tid] = xk0;
                    cache.raw_k[rk_base + 1 * D_QK + tid] = xk1;
                    cache.raw_k[rk_base + 2 * D_QK + tid] = xk2;
                }
            }
        }
        if (tid < P_HH * D_V_HALF) {
            const int hh = tid >> 5;
            const int lv = tid & 31;
            const __nv_bfloat16 xv = ld_coh_bf16(v_tok + hh * D_V + v_base + lv);
            const float vp = v8_conv4_silu_w2(sc_v[s0][tid], sc_v[s1][tid], sc_v[s2][tid], xv, wv_reg);
            smem_v[hh][lv] = vp;
            sc_v[s0][tid] = xv;
            if constexpr (SAVE_CACHE) {
                const size_t rv_idx = (static_cast<size_t>(lt) * H_HEADS + h) * P_HH * D_V + hh * D_V + v_base + lv;
                if (cache.v_post != nullptr) cache.v_post[rv_idx] = __float2bfloat16_rn(vp);
                if (cache.raw_v  != nullptr) cache.raw_v[rv_idx]  = xv;
            }
        } else if (tid == P_HH * D_V_HALF) {
            const float a_val = __bfloat162float(ld_coh_bf16(ab + ab_row + h));
            const float dec   = expf(neg_exp_A * v8_softplus(a_val + dt_b));
            smem_decay = dec;
            if constexpr (SAVE_CACHE) {
                if (v_half == 0 && cache.decay != nullptr) {
                    cache.decay[static_cast<size_t>(lt) * H_HEADS + h] = dec;
                }
            }
            #pragma unroll
            for (int j = 0; j < P_HH; ++j) {
                const float bv = v8_sigmoid(__bfloat162float(ld_coh_bf16(ab + ab_row + H_HEADS + h * P_HH + j)));
                smem_beta[j] = bv;
                if constexpr (SAVE_CACHE) {
                    if (v_half == 0 && cache.beta != nullptr) {
                        cache.beta[(static_cast<size_t>(lt) * H_HEADS + h) * P_HH + j] = bv;
                    }
                }
            }
        }
        ring = s1;
        __syncthreads();

        {
            float* vec = (warp == 0) ? smem_q : smem_k[warp - 1];
            float4 v4 = reinterpret_cast<float4*>(vec)[lane];
            const float sq = v8_warp_sum(v4.x * v4.x + v4.y * v4.y + v4.z * v4.z + v4.w * v4.w);
            float inv_norm = rsqrtf(sq + L2_EPS);
            if (warp == 0) inv_norm *= Q_SCALE;
            v4.x *= inv_norm; v4.y *= inv_norm; v4.z *= inv_norm; v4.w *= inv_norm;
            reinterpret_cast<float4*>(vec)[lane] = v4;
            if constexpr (SAVE_CACHE) {
                if (v_half == 0) {
                    if (warp == 0 && cache.q_post != nullptr) {
                        st_cs_f4(reinterpret_cast<float4*>(
                            cache.q_post + (static_cast<size_t>(lt) * H_HEADS + h) * D_QK) + lane, v4);
                    } else if (warp > 0 && cache.k_post != nullptr) {
                        st_cs_f4(reinterpret_cast<float4*>(
                            cache.k_post + ((static_cast<size_t>(lt) * H_HEADS + h) * P_HH + (warp - 1)) * D_QK) + lane, v4);
                    }
                }
            }
        }
        __syncthreads();

        const float decay_lin = smem_decay;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            S_reg[r].x *= decay_lin; S_reg[r].y *= decay_lin;
            S_reg[r].z *= decay_lin; S_reg[r].w *= decay_lin;
        }
        #pragma unroll
        for (int j = 0; j < P_HH; ++j) {
            const float4 kh = reinterpret_cast<const float4*>(smem_k[j])[lane];
            const float beta_j = smem_beta[j];
            #pragma unroll
            for (int rb = 0; rb < 8; rb += 4) {
                float d0 = S_reg[rb + 0].x * kh.x + S_reg[rb + 0].y * kh.y + S_reg[rb + 0].z * kh.z + S_reg[rb + 0].w * kh.w;
                float d1 = S_reg[rb + 1].x * kh.x + S_reg[rb + 1].y * kh.y + S_reg[rb + 1].z * kh.z + S_reg[rb + 1].w * kh.w;
                float d2 = S_reg[rb + 2].x * kh.x + S_reg[rb + 2].y * kh.y + S_reg[rb + 2].z * kh.z + S_reg[rb + 2].w * kh.w;
                float d3 = S_reg[rb + 3].x * kh.x + S_reg[rb + 3].y * kh.y + S_reg[rb + 3].z * kh.z + S_reg[rb + 3].w * kh.w;
                v8_warp_sum4(d0, d1, d2, d3);
                const int lv = warp * 8 + rb;
                const float dl0 = beta_j * (smem_v[j][lv + 0] - d0);
                const float dl1 = beta_j * (smem_v[j][lv + 1] - d1);
                const float dl2 = beta_j * (smem_v[j][lv + 2] - d2);
                const float dl3 = beta_j * (smem_v[j][lv + 3] - d3);
                S_reg[rb + 0].x = fmaf(dl0, kh.x, S_reg[rb + 0].x); S_reg[rb + 0].y = fmaf(dl0, kh.y, S_reg[rb + 0].y);
                S_reg[rb + 0].z = fmaf(dl0, kh.z, S_reg[rb + 0].z); S_reg[rb + 0].w = fmaf(dl0, kh.w, S_reg[rb + 0].w);
                S_reg[rb + 1].x = fmaf(dl1, kh.x, S_reg[rb + 1].x); S_reg[rb + 1].y = fmaf(dl1, kh.y, S_reg[rb + 1].y);
                S_reg[rb + 1].z = fmaf(dl1, kh.z, S_reg[rb + 1].z); S_reg[rb + 1].w = fmaf(dl1, kh.w, S_reg[rb + 1].w);
                S_reg[rb + 2].x = fmaf(dl2, kh.x, S_reg[rb + 2].x); S_reg[rb + 2].y = fmaf(dl2, kh.y, S_reg[rb + 2].y);
                S_reg[rb + 2].z = fmaf(dl2, kh.z, S_reg[rb + 2].z); S_reg[rb + 2].w = fmaf(dl2, kh.w, S_reg[rb + 2].w);
                S_reg[rb + 3].x = fmaf(dl3, kh.x, S_reg[rb + 3].x); S_reg[rb + 3].y = fmaf(dl3, kh.y, S_reg[rb + 3].y);
                S_reg[rb + 3].z = fmaf(dl3, kh.z, S_reg[rb + 3].z); S_reg[rb + 3].w = fmaf(dl3, kh.w, S_reg[rb + 3].w);
            }
        }

        const float4 qh = reinterpret_cast<const float4*>(smem_q)[lane];
        const size_t y_base = gt * (H_HEADS * D_V) + h * D_V + v_base;
        #pragma unroll
        for (int rb = 0; rb < 8; rb += 4) {
            float o0 = S_reg[rb + 0].x * qh.x + S_reg[rb + 0].y * qh.y + S_reg[rb + 0].z * qh.z + S_reg[rb + 0].w * qh.w;
            float o1 = S_reg[rb + 1].x * qh.x + S_reg[rb + 1].y * qh.y + S_reg[rb + 1].z * qh.z + S_reg[rb + 1].w * qh.w;
            float o2 = S_reg[rb + 2].x * qh.x + S_reg[rb + 2].y * qh.y + S_reg[rb + 2].z * qh.z + S_reg[rb + 2].w * qh.w;
            float o3 = S_reg[rb + 3].x * qh.x + S_reg[rb + 3].y * qh.y + S_reg[rb + 3].z * qh.z + S_reg[rb + 3].w * qh.w;
            v8_warp_sum4(o0, o1, o2, o3);
            if (lane == 0) {
                const int lv = warp * 8 + rb;
                *reinterpret_cast<uint2*>(y_pre_norm + y_base + lv) =
                    make_uint2(pack_bf16x2_rn(o0, o1), pack_bf16x2_rn(o2, o3));
            }
        }
        if (lt + 1 < T_per_seq) __syncthreads();
    }

    __syncthreads();
    pdl_launch_dependents_if(pdl_mode);

    float4* S_out_f4 = reinterpret_cast<float4*>(
        S_out + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        S_out_f4[(warp * 8 + r) * 32 + lane] = S_reg[r];
    }

    const int cs0 = ring;
    const int cs1 = (ring == 2) ? 0 : (ring + 1);
    const int cs2 = (ring == 0) ? 2 : (ring - 1);
    if (v_half == 0) {
        if (tid < 48) {
            const int slot_out = tid >> 4;
            const int off = tid & 15;
            const int src_slot = (slot_out == 0) ? cs0 : ((slot_out == 1) ? cs1 : cs2);
            reinterpret_cast<uint4*>(cq_out + cq_head_off)[tid] =
                reinterpret_cast<const uint4*>(sc_q[src_slot])[off];
        }
        {
            auto store_k = [&](int idx) {
                const int slot_out = (idx < 48) ? 0 : ((idx < 96) ? 1 : 2);
                const int off = idx - slot_out * 48;
                const int src_slot = (slot_out == 0) ? cs0 : ((slot_out == 1) ? cs1 : cs2);
                reinterpret_cast<uint4*>(ck_out + ck_head_off)[idx] =
                    reinterpret_cast<const uint4*>(sc_k[src_slot])[off];
            };
            store_k(tid);
            if (tid < 16) store_k(128 + tid);
        }
    }
    if (tid < 36) {
        const int slot_out = tid / 12;
        const int rem      = tid - slot_out * 12;
        const int hh       = rem >> 2;
        const int off4     = rem & 3;
        const int src_slot = (slot_out == 0) ? cs0 : ((slot_out == 1) ? cs1 : cs2);
        __nv_bfloat16* dst_v = cv_out + cv_head_off
                             + static_cast<size_t>(slot_out * P_HH + hh) * D_V + v_base;
        reinterpret_cast<uint4*>(dst_v)[off4] = reinterpret_cast<const uint4*>(sc_v[src_slot])[rem];
    }
}

// Host helper: compute branch-point LUT for arbitrary tree packed_parents (T <= 8 => <= 3 branches).
inline int build_tree_branch_lut(int T, uint32_t packed_parents, uint32_t& out_lut) {
    out_lut = 0xFFFFFFFFu;
    if (packed_parents == 0u || T <= 1) return 0;
    uint8_t needed = 0u;
    for (int t = 1; t < T && t < 8; ++t) {
        const uint32_t par = (packed_parents >> (t * 4)) & 0xFu;
        if (par != static_cast<uint32_t>(t - 1) && par != 0xFu && par < 8u) {
            needed |= static_cast<uint8_t>(1u << par);
        }
    }
    int n_branches = 0;
    for (int p = 0; p < 8; ++p) {
        if ((needed >> p) & 1u) {
            out_lut &= ~(0xFu << (p * 4));
            out_lut |= (static_cast<uint32_t>(n_branches) << (p * 4));
            ++n_branches;
        }
    }
    return n_branches;
}

// Host launcher: Single-slot 48-CTA Deferred-Commit Ping-Pong GDP Decode / Verify (Chain OR Tree).
inline cudaError_t launch_gdp_decode_48cta_pingpong(
    const __nv_bfloat16* qkvz,
    const __nv_bfloat16* ab,
    const __nv_bfloat16* q_conv_w,
    const __nv_bfloat16* k_conv_w,
    const __nv_bfloat16* v_conv_w,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    const __nv_bfloat16* o_norm_w,
    const float*         S_in,
    const __nv_bfloat16* conv_q_in,
    const __nv_bfloat16* conv_k_in,
    const __nv_bfloat16* conv_v_in,
    float*               S_out,
    __nv_bfloat16*       conv_q_out,
    __nv_bfloat16*       conv_k_out,
    __nv_bfloat16*       conv_v_out,
    __nv_bfloat16*       y_out,
    int                  T,
    uint32_t             packed_parents = 0u,
    const GdpDeltaCache* delta_cache = nullptr,
    bool                 enable_pdl = true,
    cudaStream_t         stream = nullptr,
    int                  qkvz_stride = 18432,
    int                  ab_stride = 96,
    bool                 skip_onorm_gated = false)
{
    if (T <= 0) return cudaSuccess;
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    const bool has_cache = (delta_cache != nullptr) &&
        (delta_cache->k_post != nullptr || delta_cache->v_post != nullptr ||
         delta_cache->decay != nullptr  || delta_cache->beta != nullptr   ||
         delta_cache->q_post != nullptr || delta_cache->raw_q != nullptr);
    GdpDeltaCache cache_val = has_cache ? *delta_cache : GdpDeltaCache{};

    uint32_t branch_lut = 0xFFFFFFFFu;
    const int n_branches = build_tree_branch_lut(T, packed_parents, branch_lut);
    const bool is_tree = (packed_parents != 0u) && (T > 1);
    const size_t dyn_smem = static_cast<size_t>(n_branches) * sizeof(detail_v8::TreeBranchSnapshot48);

    if (dyn_smem > 49152u) {
        static std::mutex s_mu;
        static bool s_set = false;
        std::lock_guard<std::mutex> lk(s_mu);
        if (!s_set) {
            cudaFuncSetAttribute(k_gdp_decode_48cta_pingpong<true, false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
            cudaFuncSetAttribute(k_gdp_decode_48cta_pingpong<true, true>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
            s_set = true;
        }
    }

    const dim3 grid(2u, detail_v8::H_HEADS, 1u);
    const dim3 block(128u);
    cudaError_t err = cudaSuccess;
    if (!is_tree && !has_cache) {
        err = launch_pdl(enable_pdl, grid, block, 0u, stream,
            k_gdp_decode_48cta_pingpong<false, false>,
            qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias,
            S_in, conv_q_in, conv_k_in, conv_v_in,
            S_out, conv_q_out, conv_k_out, conv_v_out,
            y_out, cache_val, T, packed_parents, branch_lut, qkvz_stride, ab_stride, pdl_mode);
    } else if (!is_tree && has_cache) {
        err = launch_pdl(enable_pdl, grid, block, 0u, stream,
            k_gdp_decode_48cta_pingpong<false, true>,
            qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias,
            S_in, conv_q_in, conv_k_in, conv_v_in,
            S_out, conv_q_out, conv_k_out, conv_v_out,
            y_out, cache_val, T, packed_parents, branch_lut, qkvz_stride, ab_stride, pdl_mode);
    } else if (is_tree && !has_cache) {
        err = launch_pdl(enable_pdl, grid, block, dyn_smem, stream,
            k_gdp_decode_48cta_pingpong<true, false>,
            qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias,
            S_in, conv_q_in, conv_k_in, conv_v_in,
            S_out, conv_q_out, conv_k_out, conv_v_out,
            y_out, cache_val, T, packed_parents, branch_lut, qkvz_stride, ab_stride, pdl_mode);
    } else {
        err = launch_pdl(enable_pdl, grid, block, dyn_smem, stream,
            k_gdp_decode_48cta_pingpong<true, true>,
            qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias,
            S_in, conv_q_in, conv_k_in, conv_v_in,
            S_out, conv_q_out, conv_k_out, conv_v_out,
            y_out, cache_val, T, packed_parents, branch_lut, qkvz_stride, ab_stride, pdl_mode);
    }
    if (err != cudaSuccess) return err;
    if (skip_onorm_gated) return cudaSuccess;

    return launch_pdl(enable_pdl,
        dim3(detail_v8::H_HEADS, static_cast<unsigned int>((T + 3) >> 2)),
        dim3(128u), 0u, stream,
        k_gdp_rms_norm_gated_v8,
        y_out, qkvz, o_norm_w, T, qkvz_stride, pdl_mode);
}

// Host launcher: Batched 48-CTA*B Deferred-Commit Ping-Pong GDP Decode (B = 1..64, T_per_seq = 1..4+).
inline cudaError_t launch_gdp_decode_48cta_pingpong_batch(
    const __nv_bfloat16*        qkvz,
    const __nv_bfloat16*        ab,
    const __nv_bfloat16*        q_conv_w,
    const __nv_bfloat16*        k_conv_w,
    const __nv_bfloat16*        v_conv_w,
    const __nv_bfloat16*        A_log,
    const __nv_bfloat16*        dt_bias,
    const __nv_bfloat16*        o_norm_w,
    const int32_t*              d_batch_slots,
    float* const*               S_in_ptrs,
    __nv_bfloat16* const*       cq_in_ptrs,
    __nv_bfloat16* const*       ck_in_ptrs,
    __nv_bfloat16* const*       cv_in_ptrs,
    float* const*               S_out_ptrs,
    __nv_bfloat16* const*       cq_out_ptrs,
    __nv_bfloat16* const*       ck_out_ptrs,
    __nv_bfloat16* const*       cv_out_ptrs,
    __nv_bfloat16*              y_out,
    int                         B,
    int                         T_per_seq,
    const GdpDeltaCache*        d_slot_caches = nullptr,
    bool                        enable_pdl = true,
    cudaStream_t                stream = nullptr,
    int                         qkvz_stride = 18432,
    int                         ab_stride = 96,
    bool                        skip_onorm_gated = false)
{
    if (B <= 0 || T_per_seq <= 0) return cudaSuccess;
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    const dim3 grid(2u, detail_v8::H_HEADS, static_cast<unsigned int>(B));
    const dim3 block(128u);
    cudaError_t err = cudaSuccess;
    if (d_slot_caches != nullptr) {
        err = launch_pdl(enable_pdl, grid, block, 0u, stream,
            k_gdp_decode_48cta_pingpong_batch<true>,
            qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias,
            d_batch_slots, S_in_ptrs, cq_in_ptrs, ck_in_ptrs, cv_in_ptrs,
            S_out_ptrs, cq_out_ptrs, ck_out_ptrs, cv_out_ptrs,
            y_out, d_slot_caches, T_per_seq, qkvz_stride, ab_stride, pdl_mode);
    } else {
        err = launch_pdl(enable_pdl, grid, block, 0u, stream,
            k_gdp_decode_48cta_pingpong_batch<false>,
            qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias,
            d_batch_slots, S_in_ptrs, cq_in_ptrs, ck_in_ptrs, cv_in_ptrs,
            S_out_ptrs, cq_out_ptrs, ck_out_ptrs, cv_out_ptrs,
            y_out, d_slot_caches, T_per_seq, qkvz_stride, ab_stride, pdl_mode);
    }
    if (err != cudaSuccess) return err;
    if (skip_onorm_gated) return cudaSuccess;

    const int T_total = B * T_per_seq;
    return launch_pdl(enable_pdl,
        dim3(detail_v8::H_HEADS, static_cast<unsigned int>((T_total + 3) >> 2)),
        dim3(128u), 0u, stream,
        k_gdp_rms_norm_gated_v8,
        y_out, qkvz, o_norm_w, T_total, qkvz_stride, pdl_mode);
}

// ============================================================================
// 2b. Ultra-Fast 48-CTA GDP-Only Catchup Replay (< 0.45 ms across 32 layers!)
//     Replays ONLY the n_steps accepted steps (chain 0..k OR tree packed_path)
//     from S_in -> S_out and conv_*_in -> conv_*_out using cached GdpDeltaCache.
//     ZERO trunk weights read! Works for K=1..7 spec verify AND K=16/32 Big-Jump!
// ============================================================================

__device__ __forceinline__ void dev_gdp_catchup_replay_one_layer(
    const float* __restrict__         S_in,
    float* __restrict__               S_out,
    const __nv_bfloat16* __restrict__ conv_q_in,
    const __nv_bfloat16* __restrict__ conv_k_in,
    const __nv_bfloat16* __restrict__ conv_v_in,
    __nv_bfloat16* __restrict__       conv_q_out,
    __nv_bfloat16* __restrict__       conv_k_out,
    __nv_bfloat16* __restrict__       conv_v_out,
    const GdpDeltaCache&              cache,
    int                               n_steps,
    uint32_t                          packed_path, // 0 => sequential 0..n_steps-1; else 4 bits/step
    int                               v_half,
    int                               h)
{
    using namespace detail_v8;
    const int tid    = threadIdx.x; // 0..127
    const int warp   = tid >> 5;    // 0..3
    const int lane   = tid & 31;    // 0..31
    const int v_base = v_half * D_V_HALF;

    __shared__ alignas(16) float smem_k[P_HH][D_QK];
    __shared__ alignas(16) float smem_v[P_HH][D_V_HALF];
    __shared__ float smem_decay;
    __shared__ float smem_beta[P_HH];

    // 1. Load S_in half-head slice ONCE into registers (32 FP32 regs/thread)
    float4 S_reg[8];
    const float4* S_in_f4 = reinterpret_cast<const float4*>(
        S_in + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        S_reg[r] = ld_coh_f4(S_in_f4 + (warp * 8 + r) * 32 + lane);
    }

    // 2. Replay n_steps accepted delta updates purely in registers!
    for (int step = 0; step < n_steps; ++step) {
        const int tok = (packed_path == 0u)
            ? step
            : static_cast<int>((packed_path >> (step * 4)) & 0xFu);

        // Load k_post[tok, h, 0..2, 0..127] (3 warps x float4 = 96 lanes -> 3 x 32 float4)
        if (warp < 3) {
            const float4* src_k = reinterpret_cast<const float4*>(
                cache.k_post + ((static_cast<size_t>(tok) * H_HEADS + h) * P_HH + warp) * D_QK);
            reinterpret_cast<float4*>(smem_k[warp])[lane] = ld_coh_f4(src_k + lane);
        } else {
            // Warp 3 loads v_post (3 x 32 BF16) + decay + beta[0..2]
            const size_t v_tok_base = (static_cast<size_t>(tok) * H_HEADS + h) * P_HH * D_V + v_base;
            #pragma unroll
            for (int j = 0; j < P_HH; ++j) {
                smem_v[j][lane] = __bfloat162float(ld_coh_bf16(cache.v_post + v_tok_base + j * D_V + lane));
            }
            if (lane == 0) {
                smem_decay = ld_coh_f32(cache.decay + static_cast<size_t>(tok) * H_HEADS + h);
                #pragma unroll
                for (int j = 0; j < P_HH; ++j) {
                    smem_beta[j] = ld_coh_f32(cache.beta + (static_cast<size_t>(tok) * H_HEADS + h) * P_HH + j);
                }
            }
        }
        __syncthreads();

        const float decay_lin = smem_decay;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            S_reg[r].x *= decay_lin; S_reg[r].y *= decay_lin;
            S_reg[r].z *= decay_lin; S_reg[r].w *= decay_lin;
        }

        #pragma unroll
        for (int j = 0; j < P_HH; ++j) {
            const float4 kh = reinterpret_cast<const float4*>(smem_k[j])[lane];
            const float beta_j = smem_beta[j];
            #pragma unroll
            for (int rb = 0; rb < 8; rb += 4) {
                float d0 = S_reg[rb + 0].x * kh.x + S_reg[rb + 0].y * kh.y + S_reg[rb + 0].z * kh.z + S_reg[rb + 0].w * kh.w;
                float d1 = S_reg[rb + 1].x * kh.x + S_reg[rb + 1].y * kh.y + S_reg[rb + 1].z * kh.z + S_reg[rb + 1].w * kh.w;
                float d2 = S_reg[rb + 2].x * kh.x + S_reg[rb + 2].y * kh.y + S_reg[rb + 2].z * kh.z + S_reg[rb + 2].w * kh.w;
                float d3 = S_reg[rb + 3].x * kh.x + S_reg[rb + 3].y * kh.y + S_reg[rb + 3].z * kh.z + S_reg[rb + 3].w * kh.w;
                v8_warp_sum4(d0, d1, d2, d3);
                const int lv = warp * 8 + rb;
                const float dl0 = beta_j * (smem_v[j][lv + 0] - d0);
                const float dl1 = beta_j * (smem_v[j][lv + 1] - d1);
                const float dl2 = beta_j * (smem_v[j][lv + 2] - d2);
                const float dl3 = beta_j * (smem_v[j][lv + 3] - d3);
                S_reg[rb + 0].x = fmaf(dl0, kh.x, S_reg[rb + 0].x); S_reg[rb + 0].y = fmaf(dl0, kh.y, S_reg[rb + 0].y);
                S_reg[rb + 0].z = fmaf(dl0, kh.z, S_reg[rb + 0].z); S_reg[rb + 0].w = fmaf(dl0, kh.w, S_reg[rb + 0].w);
                S_reg[rb + 1].x = fmaf(dl1, kh.x, S_reg[rb + 1].x); S_reg[rb + 1].y = fmaf(dl1, kh.y, S_reg[rb + 1].y);
                S_reg[rb + 1].z = fmaf(dl1, kh.z, S_reg[rb + 1].z); S_reg[rb + 1].w = fmaf(dl1, kh.w, S_reg[rb + 1].w);
                S_reg[rb + 2].x = fmaf(dl2, kh.x, S_reg[rb + 2].x); S_reg[rb + 2].y = fmaf(dl2, kh.y, S_reg[rb + 2].y);
                S_reg[rb + 2].z = fmaf(dl2, kh.z, S_reg[rb + 2].z); S_reg[rb + 2].w = fmaf(dl2, kh.w, S_reg[rb + 2].w);
                S_reg[rb + 3].x = fmaf(dl3, kh.x, S_reg[rb + 3].x); S_reg[rb + 3].y = fmaf(dl3, kh.y, S_reg[rb + 3].y);
                S_reg[rb + 3].z = fmaf(dl3, kh.z, S_reg[rb + 3].z); S_reg[rb + 3].w = fmaf(dl3, kh.w, S_reg[rb + 3].w);
            }
        }
        if (step + 1 < n_steps) __syncthreads();
    }

    // 3. Write S_out ONCE (100% coalesced 128-bit float4!)
    float4* S_out_f4 = reinterpret_cast<float4*>(
        S_out + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        S_out_f4[(warp * 8 + r) * 32 + lane] = S_reg[r];
    }

    // 4. O(1) Conv state commit from conv_*_in + last min(3, n_steps) raw_q/k/v tokens!
    //    Safe even when conv_*_out aliases conv_*_in (loads all 3 slots into registers before storing!).
    auto path_tok = [&](int step_i) -> int {
        return (packed_path == 0u) ? step_i : static_cast<int>((packed_path >> (step_i * 4)) & 0xFu);
    };

    const size_t cq_head_off = static_cast<size_t>(h) * 3 * D_QK;
    const size_t ck_head_off = static_cast<size_t>(h) * 3 * P_HH * D_QK;
    const size_t cv_head_off = static_cast<size_t>(h) * 3 * P_HH * D_V;

    if (v_half == 0 && conv_q_out != nullptr && conv_q_in != nullptr && cache.raw_q != nullptr) {
        if (tid < 16) { // 16 uint4s = 128 BF16 per slot
            uint4 qv[3];
            #pragma unroll
            for (int slot_out = 0; slot_out < 3; ++slot_out) {
                const int rel = n_steps - 3 + slot_out;
                if (rel < 0) {
                    const int src_slot = 3 + rel; // in 0..2
                    qv[slot_out] = ld_coh_u4(reinterpret_cast<const uint4*>(conv_q_in + cq_head_off + src_slot * D_QK) + tid);
                } else {
                    const int tok = path_tok(rel);
                    qv[slot_out] = ld_coh_u4(reinterpret_cast<const uint4*>(cache.raw_q + (static_cast<size_t>(tok) * H_HEADS + h) * D_QK) + tid);
                }
            }
            #pragma unroll
            for (int slot_out = 0; slot_out < 3; ++slot_out) {
                reinterpret_cast<uint4*>(conv_q_out + cq_head_off + slot_out * D_QK)[tid] = qv[slot_out];
            }
        }
    }
    if (v_half == 0 && conv_k_out != nullptr && conv_k_in != nullptr && cache.raw_k != nullptr) {
        if (tid < 48) { // 48 uint4s = 384 BF16 per slot
            uint4 kv[3];
            #pragma unroll
            for (int slot_out = 0; slot_out < 3; ++slot_out) {
                const int rel = n_steps - 3 + slot_out;
                if (rel < 0) {
                    const int src_slot = 3 + rel;
                    kv[slot_out] = ld_coh_u4(reinterpret_cast<const uint4*>(conv_k_in + ck_head_off + src_slot * P_HH * D_QK) + tid);
                } else {
                    const int tok = path_tok(rel);
                    kv[slot_out] = ld_coh_u4(reinterpret_cast<const uint4*>(cache.raw_k + (static_cast<size_t>(tok) * H_HEADS + h) * P_HH * D_QK) + tid);
                }
            }
            #pragma unroll
            for (int slot_out = 0; slot_out < 3; ++slot_out) {
                reinterpret_cast<uint4*>(conv_k_out + ck_head_off + slot_out * P_HH * D_QK)[tid] = kv[slot_out];
            }
        }
    }
    if (conv_v_out != nullptr && conv_v_in != nullptr && cache.raw_v != nullptr) {
        if (tid < 12) { // 3 hh x 4 uint4s = 96 BF16 per slot (for this v_half)
            const int hh   = tid >> 2;
            const int off4 = tid & 3;
            uint4 vv[3];
            #pragma unroll
            for (int slot_out = 0; slot_out < 3; ++slot_out) {
                const int rel = n_steps - 3 + slot_out;
                if (rel < 0) {
                    const int src_slot = 3 + rel;
                    const __nv_bfloat16* src_p = conv_v_in + cv_head_off + static_cast<size_t>(src_slot * P_HH + hh) * D_V + v_base;
                    vv[slot_out] = ld_coh_u4(reinterpret_cast<const uint4*>(src_p) + off4);
                } else {
                    const int tok = path_tok(rel);
                    const __nv_bfloat16* src_p = cache.raw_v + ((static_cast<size_t>(tok) * H_HEADS + h) * P_HH + hh) * D_V + v_base;
                    vv[slot_out] = ld_coh_u4(reinterpret_cast<const uint4*>(src_p) + off4);
                }
            }
            #pragma unroll
            for (int slot_out = 0; slot_out < 3; ++slot_out) {
                __nv_bfloat16* dst_p = conv_v_out + cv_head_off + static_cast<size_t>(slot_out * P_HH + hh) * D_V + v_base;
                reinterpret_cast<uint4*>(dst_p)[off4] = vv[slot_out];
            }
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_gdp_catchup_replay_single_48cta(
    const float* __restrict__         S_in,
    float* __restrict__               S_out,
    const __nv_bfloat16* __restrict__ conv_q_in,
    const __nv_bfloat16* __restrict__ conv_k_in,
    const __nv_bfloat16* __restrict__ conv_v_in,
    __nv_bfloat16* __restrict__       conv_q_out,
    __nv_bfloat16* __restrict__       conv_k_out,
    __nv_bfloat16* __restrict__       conv_v_out,
    GdpDeltaCache                     cache,
    int                               n_steps,
    uint32_t                          packed_path,
    uint32_t                          pdl_mode)
{
    pdl_wait_if(pdl_mode);
    dev_gdp_catchup_replay_one_layer(
        S_in, S_out, conv_q_in, conv_k_in, conv_v_in,
        conv_q_out, conv_k_out, conv_v_out,
        cache, n_steps, packed_path, blockIdx.x, blockIdx.y);
    pdl_launch_dependents_if(pdl_mode);
}

// Single-launch fused 32-layer Catchup Replay: Grid = dim3(2, 24, num_layers), Block = 128!
// Supports optional device pointers d_n_steps / d_packed_path for 100% CUDA-Graph capture safety!
__global__ void __launch_bounds__(128, 4) k_gdp_catchup_replay_multilayer_48cta(
    const float* const* __restrict__         S_in_layers,
    float* const* __restrict__               S_out_layers,
    const __nv_bfloat16* const* __restrict__ cq_in_layers,
    const __nv_bfloat16* const* __restrict__ ck_in_layers,
    const __nv_bfloat16* const* __restrict__ cv_in_layers,
    __nv_bfloat16* const* __restrict__       cq_out_layers,
    __nv_bfloat16* const* __restrict__       ck_out_layers,
    __nv_bfloat16* const* __restrict__       cv_out_layers,
    const GdpDeltaCache* __restrict__        d_layer_caches,
    int                                      n_steps_host,
    uint32_t                                 packed_path_host,
    const int32_t* __restrict__              d_n_steps_opt,
    const uint32_t* __restrict__             d_packed_path_opt,
    uint32_t                                 pdl_mode)
{
    using namespace detail_v8;
    pdl_wait_if(pdl_mode);
    const int layer = blockIdx.z;
    const int n_steps = d_n_steps_opt ? ld_coh_i32(d_n_steps_opt) : n_steps_host;
    const uint32_t packed_path = d_packed_path_opt ? ld_coh_u32(d_packed_path_opt) : packed_path_host;
    if (n_steps <= 0) {
        pdl_launch_dependents_if(pdl_mode);
        return;
    }
    dev_gdp_catchup_replay_one_layer(
        S_in_layers[layer],
        S_out_layers[layer],
        cq_in_layers  ? cq_in_layers[layer]  : nullptr,
        ck_in_layers  ? ck_in_layers[layer]  : nullptr,
        cv_in_layers  ? cv_in_layers[layer]  : nullptr,
        cq_out_layers ? cq_out_layers[layer] : nullptr,
        ck_out_layers ? ck_out_layers[layer] : nullptr,
        cv_out_layers ? cv_out_layers[layer] : nullptr,
        d_layer_caches[layer],
        n_steps, packed_path, blockIdx.x, blockIdx.y);
    pdl_launch_dependents_if(pdl_mode);
}

// Host launcher: Single-layer 48-CTA GDP Catchup Replay (chain 0..n_steps-1 OR tree packed_path).
inline cudaError_t launch_gdp_catchup_replay_48cta(
    const float*         S_in,
    float*               S_out,
    const __nv_bfloat16* conv_q_in,
    const __nv_bfloat16* conv_k_in,
    const __nv_bfloat16* conv_v_in,
    __nv_bfloat16*       conv_q_out,
    __nv_bfloat16*       conv_k_out,
    __nv_bfloat16*       conv_v_out,
    const GdpDeltaCache& cache,
    int                  n_steps,
    uint32_t             packed_path = 0u,
    bool                 enable_pdl = true,
    cudaStream_t         stream = nullptr)
{
    if (n_steps <= 0) return cudaSuccess;
    return launch_pdl(enable_pdl,
        dim3(2u, detail_v8::H_HEADS, 1u), dim3(128u), 0u, stream,
        k_gdp_catchup_replay_single_48cta,
        S_in, S_out, conv_q_in, conv_k_in, conv_v_in,
        conv_q_out, conv_k_out, conv_v_out,
        cache, n_steps, packed_path, enable_pdl ? 1u : 0u);
}

// Host launcher: Fused Multi-Layer (e.g. 32 layers in ONE launch!) 48-CTA GDP Catchup Replay.
inline cudaError_t launch_gdp_catchup_replay_48cta(
    const float* const*         S_in_layers,
    float* const*               S_out_layers,
    const __nv_bfloat16* const* cq_in_layers,
    const __nv_bfloat16* const* ck_in_layers,
    const __nv_bfloat16* const* cv_in_layers,
    __nv_bfloat16* const*       cq_out_layers,
    __nv_bfloat16* const*       ck_out_layers,
    __nv_bfloat16* const*       cv_out_layers,
    const GdpDeltaCache*        d_layer_caches,
    int                         num_layers,
    int                         n_steps,
    uint32_t                    packed_path = 0u,
    const int32_t*              d_n_steps_opt = nullptr,
    const uint32_t*             d_packed_path_opt = nullptr,
    bool                        enable_pdl = true,
    cudaStream_t                stream = nullptr)
{
    if (num_layers <= 0 || (n_steps <= 0 && d_n_steps_opt == nullptr)) return cudaSuccess;
    return launch_pdl(enable_pdl,
        dim3(2u, detail_v8::H_HEADS, static_cast<unsigned int>(num_layers)),
        dim3(128u), 0u, stream,
        k_gdp_catchup_replay_multilayer_48cta,
        S_in_layers, S_out_layers,
        cq_in_layers, ck_in_layers, cv_in_layers,
        cq_out_layers, ck_out_layers, cv_out_layers,
        d_layer_caches, n_steps, packed_path,
        d_n_steps_opt, d_packed_path_opt, enable_pdl ? 1u : 0u);
}

// ============================================================================
// 3. 96-CTA 3.56 MiB L2-Ring WY GDP Prefill (launch_gdp_prefill_96cta_wy)
//    - Grid = dim3(4, 24) = 96 CTAs (4 CTAs/head: 2 Prep + 2 Rec interleaved
//      across GB10's 48 SMs -> 2 CTAs/SM, 100% SM saturation!).
//    - Native SM121 FP16 HMMA.16816 Tensor Cores + XOR-swizzled SMEM + exact
//      FP32 diagonal triangular inversion + FP32 recurrent state S registers.
//    - 4-slot L2-resident ring buffer = 3.56 MiB total (fits easily in GB10's
//      24 MiB L2 cache with ZERO DRAM round-trips for WY intermediates!).
//    - Exact Mistral 5 Nano head-major qkvz/ab & [24,64,128] S layout!
// ============================================================================

namespace detail_wy_v8 {

static constexpr uint32_t CHUNK_T = 16u;
static constexpr uint32_t CHUNK_L = 48u; // 3 * 16 Householder steps
static constexpr uint32_t L_PAD   = 56u; // 56 FP16 = 112 B = 7x16B -> 0 bank conflicts
static constexpr uint32_t DK      = 128u;
static constexpr uint32_t DV      = 64u;
static constexpr uint32_t V_TILE  = 32u;
static constexpr uint32_t V_TILES = 2u;

struct alignas(16) PrepGdpSmemV8 {
    union {
        alignas(16) __nv_bfloat16 bf16_kq[4][CHUNK_T][DK];                // 16,384 B
        struct {
            alignas(16) uint16_t TW[CHUNK_L][CHUNK_L];                    //  4,608 B
            alignas(16) uint16_t TU[CHUNK_L][CHUNK_L];                    //  4,608 B
            alignas(16) uint16_t VT[DV][CHUNK_L];                         //  6,144 B
        } p34;                                                            // 15,360 B
    } b0;                                                                 // 16,384 B

    alignas(16) uint16_t K[CHUNK_L][DK];                                  // 12,288 B

    union {
        struct {
            union {
                struct {
                    union {
                        alignas(16) uint16_t Q[CHUNK_T][DK];              //  4,096 B
                        struct {
                            alignas(16) uint16_t inv_t[3][16][24];        //  2,304 B
                            alignas(16) uint16_t inv_t21[16][24];         //    768 B
                        };
                    };
                    alignas(16) uint16_t inv_a[3][16][24];                //  2,304 B
                    union {
                        struct {
                            alignas(16) uint16_t M_out[CHUNK_T][L_PAD];   //  1,792 B
                            alignas(16) float    A_diag[3][16][17];       //  3,264 B
                        };
                        alignas(16) uint16_t inv_p[3][16][24];            //  2,304 B
                    };
                };
                uint8_t pad_2a[12288];
            };
            struct {
                alignas(16) __nv_bfloat16 bf16_v[3][CHUNK_T][DV];         //  6,144 B
                alignas(16) float         s_decay[CHUNK_T][CHUNK_T];      //  1,024 B
            };
        } s2_early;                                                       // 19,456 B
        struct {
            alignas(16) uint16_t W_out[CHUNK_L][DK];                      // 12,288 B
            alignas(16) uint16_t U0_f16[V_TILES][V_TILE][L_PAD];          //  7,168 B
        } s2_out;                                                         // 19,456 B
    } b2;                                                                 // 19,456 B

    alignas(16) float s_G[CHUNK_T];                                       //     64 B
    alignas(16) float s_beta[CHUNK_L];                                    //    192 B
    alignas(16) float s_beta_expG[CHUNK_L];                               //    192 B
};
static_assert(sizeof(PrepGdpSmemV8) <= 49152u, "PrepGdpSmemV8 must fit 2 CTAs/SM on SM121");

struct alignas(16) RecGdpSmemV8 {
    union {
        alignas(16) uint16_t      W[CHUNK_L][DK];                         // 12,288 B
        alignas(16) __nv_bfloat16 gate_buf[CHUNK_T][V_TILE];              //  1,024 B
    };
    alignas(16) uint16_t K[CHUNK_L][DK];                                  // 12,288 B
    alignas(16) uint16_t Q[CHUNK_T][DK];                                  //  4,096 B
    alignas(16) uint16_t M[CHUNK_T][L_PAD];                               //  1,792 B
    alignas(16) uint16_t S_f16[V_TILE][DK];                               //  8,192 B
    alignas(16) uint16_t U_f16[V_TILE][L_PAD];                            //  3,584 B
    union {
        alignas(16) float2 part_u[CHUNK_L][V_TILE / 2u];                  //  6,144 B
        struct {
            alignas(16) float2 part_o[2][CHUNK_T][V_TILE / 2u];           //  4,096 B
            alignas(16) float2 z_buf[CHUNK_T][V_TILE / 2u];               //  2,048 B
        } oz;
    } u;
    float    G[CHUNK_T];                                                  //     64 B
    uint32_t s_dec_last_h2[CHUNK_L / 2u];                                 //     96 B
    float    s_expG[CHUNK_T];                                             //     64 B
    float    ssq_warp[4][CHUNK_T];                                        //    256 B
    uint32_t s_next_ready;
};
static_assert(sizeof(RecGdpSmemV8) <= 49152u, "RecGdpSmemV8 must fit 2 CTAs/SM on SM121");

static constexpr size_t RING_SMEM_BYTES =
    (sizeof(PrepGdpSmemV8) > sizeof(RecGdpSmemV8)) ? sizeof(PrepGdpSmemV8) : sizeof(RecGdpSmemV8);

// Compile-time 4-slot L2-resident ring buffer layout (3.74 MiB total, fits 6.4x inside GB10's 24 MiB L2!).
// Passing ONE `d_ring_base` pointer to `k_gdp_wy_ring_96cta_v8` cuts 12 pointer params -> saves ~22 live regs!
static constexpr size_t align256_c(size_t n) {
    return (n + 255u) & ~size_t(255u);
}
static constexpr uint32_t RING_SLOTS         = 4u;
static constexpr size_t   RING_CH_H          = static_cast<size_t>(RING_SLOTS) * detail_v8::H_HEADS;
static constexpr uint32_t RING_N_FLAGS       = detail_v8::H_HEADS * 10u; // 4*ready + 4*done + 2*ssq_ready
static constexpr size_t   RING_SZ_FLAGS      = 4096u;
static constexpr size_t   RING_SZ_K          = align256_c(RING_CH_H * CHUNK_L * DK * sizeof(uint16_t));
static constexpr size_t   RING_SZ_Q          = align256_c(RING_CH_H * CHUNK_T * DK * sizeof(uint16_t));
static constexpr size_t   RING_SZ_W          = align256_c(RING_CH_H * CHUNK_L * DK * sizeof(uint16_t));
static constexpr size_t   RING_SZ_U0         = align256_c(RING_CH_H * DV * L_PAD * sizeof(uint16_t));
static constexpr size_t   RING_SZ_M_QK       = align256_c(RING_CH_H * CHUNK_T * L_PAD * sizeof(uint16_t));
static constexpr size_t   RING_SZ_G          = align256_c(RING_CH_H * CHUNK_T * sizeof(float));
static constexpr size_t   RING_SZ_ZGATE      = align256_c(RING_CH_H * CHUNK_T * DV * sizeof(__nv_bfloat16)); // 192 KiB
static constexpr size_t   RING_SLOT_BYTES    = RING_SZ_K + RING_SZ_Q + RING_SZ_W + RING_SZ_U0 + RING_SZ_M_QK + RING_SZ_G + RING_SZ_ZGATE;
static constexpr size_t   RING_SZ_Z          = align256_c(static_cast<size_t>(CHUNK_T) * detail_v8::H_HEADS * DV * sizeof(float));
static constexpr size_t   RING_SZ_SSQ        = align256_c(static_cast<size_t>(CHUNK_T) * detail_v8::H_HEADS * 2u * sizeof(float));

static constexpr size_t   RING_OFF_READY     = 0u;
static constexpr size_t   RING_OFF_DONE      = static_cast<size_t>(detail_v8::H_HEADS) * 4u * sizeof(uint32_t);
static constexpr size_t   RING_OFF_SSQ_READY = static_cast<size_t>(detail_v8::H_HEADS) * 8u * sizeof(uint32_t);
static constexpr size_t   RING_OFF_K         = RING_SZ_FLAGS;
static constexpr size_t   RING_OFF_Q         = RING_OFF_K     + RING_SZ_K;
static constexpr size_t   RING_OFF_W         = RING_OFF_Q     + RING_SZ_Q;
static constexpr size_t   RING_OFF_U0        = RING_OFF_W     + RING_SZ_W;
static constexpr size_t   RING_OFF_M_QK      = RING_OFF_U0    + RING_SZ_U0;
static constexpr size_t   RING_OFF_G         = RING_OFF_M_QK  + RING_SZ_M_QK;
static constexpr size_t   RING_OFF_ZGATE     = RING_OFF_G     + RING_SZ_G;
static constexpr size_t   RING_OFF_Z         = RING_OFF_ZGATE + RING_SZ_ZGATE;
static constexpr size_t   RING_OFF_SSQ0      = RING_OFF_Z     + RING_SZ_Z;
static constexpr size_t   RING_OFF_SSQ1      = RING_OFF_SSQ0  + RING_SZ_SSQ;
static constexpr size_t   RING_TOTAL_BYTES   = RING_OFF_SSQ1  + RING_SZ_SSQ;

__device__ __forceinline__ uint32_t qkvz_col_kq(uint32_t s, uint32_t h) {
    // s=0,1,2 -> K0,K1,K2 (head-major at 3072 + h*384 + s*128); s=3 -> Q (0 + h*128)
    return (s < 3u) ? (3072u + h * 384u + s * 128u) : (h * 128u);
}

__device__ __forceinline__ uint32_t qkvz_col_v(uint32_t vu, uint32_t h) {
    // head-major V at 12288 + h*192 + vu*64
    return 12288u + h * 192u + vu * 64u;
}

__device__ __forceinline__ void dev_gdp_wy_prep_v8(
    uint32_t bx,
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ ab,
    const __nv_bfloat16* __restrict__ q_conv_w,
    const __nv_bfloat16* __restrict__ k_conv_w,
    const __nv_bfloat16* __restrict__ v_conv_w,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ conv_q_in,
    const __nv_bfloat16* __restrict__ conv_k_in,
    const __nv_bfloat16* __restrict__ conv_v_in,
    uint16_t* __restrict__ d_K,
    uint16_t* __restrict__ d_Q,
    uint16_t* __restrict__ d_W,
    uint16_t* __restrict__ d_U0,
    uint16_t* __restrict__ d_M_QK,
    float* __restrict__    d_G,
    uint32_t T,
    uint32_t sub_t0,
    uint32_t n_chunks_sub,
    uint32_t chunks_per_cta,
    uint32_t qkvz_stride,
    uint32_t ab_stride,
    uint32_t* __restrict__       d_ready,
    const uint32_t* __restrict__ d_done,
    uint32_t c_stride,
    uint32_t ring_mask,
    __nv_bfloat16* __restrict__  d_Zgate = nullptr)
{
    using namespace detail_v8;
    extern __shared__ __align__(16) uint8_t smem_raw[];
    PrepGdpSmemV8& sm = *reinterpret_cast<PrepGdpSmemV8*>(smem_raw);

    const uint32_t c_begin = (d_ready != nullptr) ? bx : (bx * chunks_per_cta);
    if (c_begin >= n_chunks_sub) return;
    const uint32_t c_end = (d_ready != nullptr) ? n_chunks_sub : min(c_begin + chunks_per_cta, n_chunks_sub);
    const uint32_t h     = blockIdx.y;
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t gid   = lane >> 2;
    const uint32_t tid4  = lane & 3u;

    const uint64_t l2_ef = l2_evict_first_policy();
    const uint64_t l2_el = l2_evict_last_policy();

    auto issue_prep_kq = [&](uint32_t t0_arg, uint32_t v_arg) {
        const uint32_t cp_r  = tid >> 4;
        const uint32_t cp_c8 = tid & 15u;
        const bool     cp_v  = (cp_r < v_arg);
        const uint64_t cp_pol = (cp_r >= 13u) ? l2_el : l2_ef;
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t pcol = qkvz_col_kq(s, h) + cp_c8 * 8u;
            cp_async_cg_16_hint(&sm.b0.bf16_kq[s][cp_r][cp_c8 * 8u],
                                cp_v ? (qkvz + static_cast<uint64_t>(t0_arg + cp_r) * qkvz_stride + pcol) : qkvz,
                                cp_v ? 16 : 0, cp_pol);
        }
        cp_async_commit();
    };
    auto issue_prep_v = [&](uint32_t t0_arg, uint32_t v_arg) {
        const uint32_t vu  = tid >> 7;
        const uint32_t vr  = (tid >> 3) & 15u;
        const uint32_t vc8 = tid & 7u;
        const bool     vv  = (vr < v_arg);
        cp_async_cg_16_hint(&sm.b2.s2_early.bf16_v[vu][vr][vc8 * 8u],
                            vv ? (qkvz + static_cast<uint64_t>(t0_arg + vr) * qkvz_stride + qkvz_col_v(vu, h) + vc8 * 8u) : qkvz,
                            vv ? 16 : 0, (vr >= 13u) ? l2_el : l2_ef);
        if (tid < 128u) {
            const uint32_t vr2  = tid >> 3;
            const uint32_t vc82 = tid & 7u;
            const bool     vv2  = (vr2 < v_arg);
            cp_async_cg_16_hint(&sm.b2.s2_early.bf16_v[2u][vr2][vc82 * 8u],
                                vv2 ? (qkvz + static_cast<uint64_t>(t0_arg + vr2) * qkvz_stride + qkvz_col_v(2u, h) + vc82 * 8u) : qkvz,
                                vv2 ? 16 : 0, (vr2 >= 13u) ? l2_el : l2_ef);
        }
        cp_async_commit();
    };

    // Issue chunk c_begin K0..K2, Q (Group 0) AND V0..V2 (Group 1) immediately for max DRAM MLP!
    {
        const uint32_t t0_0 = sub_t0 + c_begin * CHUNK_T;
        const uint32_t v_0  = min(CHUNK_T, T - t0_0);
        issue_prep_kq(t0_0, v_0);
        issue_prep_v(t0_0, v_0);
    }

    const float a_amp = (warp == 0u) ? expf(__bfloat162float(__ldg(A_log + h))) : 0.0f;
    const float dt_b  = (warp == 0u) ? __bfloat162float(__ldg(dt_bias + h))     : 0.0f;

    const uint32_t uq     = warp >> 1;  // 0=K0, 1=K1, 2=K2, 3=Q
    const uint32_t t_half = warp & 1u;  // 0 -> lt=0..7, 1 -> lt=8..15
    const uint32_t k0     = lane * 4u;  // 0, 4, ..., 124

    // Preload 4-channel conv4 weights for uq
    const __nv_bfloat16* kw_base = (uq < 3u)
        ? (k_conv_w + static_cast<uint64_t>(h * 384u + uq * 128u + k0) * 4ull)
        : (q_conv_w + static_cast<uint64_t>(h * 128u + k0) * 4ull);
    const uint4 kw_ab = *reinterpret_cast<const uint4*>(kw_base);
    const uint4 kw_cd = *reinterpret_cast<const uint4*>(kw_base + 8u);

    uint2 vw_1 = make_uint2(0u, 0u);
    if (warp >= 2u) {
        const uint32_t vu = (warp - 2u) >> 1;
        const uint32_t vc = ((warp - 2u) & 1u) * 32u + lane;
        vw_1 = *reinterpret_cast<const uint2*>(
            v_conv_w + static_cast<uint64_t>(h * 192u + vu * 64u + vc) * 4ull);
    }

    const uint32_t ldm_a_row  = lane & 15u;
    const uint32_t ldm_a_c8   = lane >> 4;
    const uint32_t ldm_b_row  = lane & 7u;
    const uint32_t ldm_b_c8   = (lane >> 3) & 1u;
    const uint32_t ldm_b2_row = ((lane >> 4) << 3) | (lane & 7u);
    const uint32_t ldm_b2_c8  = (lane >> 3) & 1u;

    for (uint32_t c = c_begin; c < c_end; c += c_stride) {
        const uint32_t t0     = sub_t0 + c * CHUNK_T;
        const uint32_t valid  = min(CHUNK_T, T - t0);
        const uint32_t valid3 = valid * 3u;
        const uint32_t slot   = c & ring_mask;
        const uint64_t ch_idx = static_cast<uint64_t>(slot) * H_HEADS + h;

        // Phase 1a: Cumulative G & beta + 3-tap conv history preload
        if (warp == 0u) {
            float a_val = 0.0f, b0_raw = 0.0f, b1_raw = 0.0f, b2_raw = 0.0f;
            if (lane < valid) {
                const uint64_t ab_off = static_cast<uint64_t>(t0 + lane) * ab_stride;
                a_val  = __bfloat162float(ld_coh_bf16(ab + ab_off + h));
                b0_raw = __bfloat162float(ld_coh_bf16(ab + ab_off + H_HEADS + h * 3u + 0u));
                b1_raw = __bfloat162float(ld_coh_bf16(ab + ab_off + H_HEADS + h * 3u + 1u));
                b2_raw = __bfloat162float(ld_coh_bf16(ab + ab_off + H_HEADS + h * 3u + 2u));
            }
            float cg = 0.0f;
            if (lane < valid) {
                float log_g = -a_amp * v8_softplus(a_val + dt_b);
                if (log_g < -1.0e6f) log_g = -1.0e6f;
                cg = log_g;
            }
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const float prev = __shfl_up_sync(0xffffffffu, cg, off);
                if (lane >= static_cast<uint32_t>(off) && lane < 16u) cg += prev;
            }
            if (lane < CHUNK_T) {
                sm.s_G[lane] = cg;
                const float eg  = expf(cg);
                const float bu0 = (lane < valid) ? fast_sigmoid_f32(b0_raw) : 0.0f;
                const float bu1 = (lane < valid) ? fast_sigmoid_f32(b1_raw) : 0.0f;
                const float bu2 = (lane < valid) ? fast_sigmoid_f32(b2_raw) : 0.0f;
                sm.s_beta[lane * 3u + 0u]      = bu0;
                sm.s_beta[lane * 3u + 1u]      = bu1;
                sm.s_beta[lane * 3u + 2u]      = bu2;
                sm.s_beta_expG[lane * 3u + 0u] = bu0 * eg;
                sm.s_beta_expG[lane * 3u + 1u] = bu1 * eg;
                sm.s_beta_expG[lane * 3u + 2u] = bu2 * eg;
            }
        }

        // Preload 3-tap K/Q history (slot-major in spark.cu => direct uint2 loads!)
        uint2 kh_u0 = make_uint2(0u, 0u), kh_u1 = make_uint2(0u, 0u), kh_u2 = make_uint2(0u, 0u);
        if (t_half == 0u) {
            if (t0 == 0u) {
                if (uq < 3u) {
                    const size_t base = static_cast<size_t>(h) * 3u * 384u;
                    kh_u0 = ld_coh_u2(conv_k_in + base + 0u * 384u + uq * 128u + k0);
                    kh_u1 = ld_coh_u2(conv_k_in + base + 1u * 384u + uq * 128u + k0);
                    kh_u2 = ld_coh_u2(conv_k_in + base + 2u * 384u + uq * 128u + k0);
                } else {
                    const size_t base = static_cast<size_t>(h) * 3u * 128u;
                    kh_u0 = ld_coh_u2(conv_q_in + base + 0u * 128u + k0);
                    kh_u1 = ld_coh_u2(conv_q_in + base + 1u * 128u + k0);
                    kh_u2 = ld_coh_u2(conv_q_in + base + 2u * 128u + k0);
                }
            } else {
                const uint32_t p0 = qkvz_col_kq(uq, h) + k0;
                kh_u0 = ld_na_u2_hint(qkvz + static_cast<uint64_t>(t0 - 3u) * qkvz_stride + p0, l2_ef);
                kh_u1 = ld_na_u2_hint(qkvz + static_cast<uint64_t>(t0 - 2u) * qkvz_stride + p0, l2_ef);
                kh_u2 = ld_na_u2_hint(qkvz + static_cast<uint64_t>(t0 - 1u) * qkvz_stride + p0, l2_ef);
            }
        }
        uint32_t vh01 = 0u, vh2 = 0u;
        if (warp >= 2u) {
            const uint32_t vu = (warp - 2u) >> 1;
            const uint32_t vc = ((warp - 2u) & 1u) * 32u + lane;
            if (t0 == 0u) {
                const size_t base = static_cast<size_t>(h) * 3u * 192u;
                const uint16_t b0 = *reinterpret_cast<const uint16_t*>(conv_v_in + base + 0u * 192u + vu * 64u + vc);
                const uint16_t b1 = *reinterpret_cast<const uint16_t*>(conv_v_in + base + 1u * 192u + vu * 64u + vc);
                const uint16_t b2 = *reinterpret_cast<const uint16_t*>(conv_v_in + base + 2u * 192u + vu * 64u + vc);
                vh01 = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
                vh2  = static_cast<uint32_t>(b2);
            } else {
                const uint32_t vp = qkvz_col_v(vu, h) + vc;
                const uint16_t b0 = ld_na_u16_hint(qkvz + static_cast<uint64_t>(t0 - 3u) * qkvz_stride + vp, l2_ef);
                const uint16_t b1 = ld_na_u16_hint(qkvz + static_cast<uint64_t>(t0 - 2u) * qkvz_stride + vp, l2_ef);
                const uint16_t b2 = ld_na_u16_hint(qkvz + static_cast<uint64_t>(t0 - 1u) * qkvz_stride + vp, l2_ef);
                vh01 = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
                vh2  = static_cast<uint32_t>(b2);
            }
        }

        // Wait ONLY for Group 0 (KQ); Group 1 (V) keeps streaming across Phase 1b + Phase 2!
        cp_async_wait_group1();
        __syncthreads(); // BARRIER 1

        // 16x16 decay table
        {
            const uint32_t dr = tid >> 4;
            const uint32_t dc = tid & 15u;
            sm.b2.s2_early.s_decay[dr][dc] = (dc <= dr) ? expf(sm.s_G[dr] - sm.s_G[dc]) : 0.0f;
        }

        // Phase 1b: Single-warp-per-token conv4 + SiLU + BF16 round + warp-only L2-norm
        {
            if (t_half == 1u) {
                kh_u0 = *reinterpret_cast<const uint2*>(&sm.b0.bf16_kq[uq][5u][k0]);
                kh_u1 = *reinterpret_cast<const uint2*>(&sm.b0.bf16_kq[uq][6u][k0]);
                kh_u2 = *reinterpret_cast<const uint2*>(&sm.b0.bf16_kq[uq][7u][k0]);
            }
            float x0_0 = bf16x2_lo_f32(kh_u0.x), x0_1 = bf16x2_hi_f32(kh_u0.x),
                  x0_2 = bf16x2_lo_f32(kh_u0.y), x0_3 = bf16x2_hi_f32(kh_u0.y);
            float x1_0 = bf16x2_lo_f32(kh_u1.x), x1_1 = bf16x2_hi_f32(kh_u1.x),
                  x1_2 = bf16x2_lo_f32(kh_u1.y), x1_3 = bf16x2_hi_f32(kh_u1.y);
            float x2_0 = bf16x2_lo_f32(kh_u2.x), x2_1 = bf16x2_hi_f32(kh_u2.x),
                  x2_2 = bf16x2_lo_f32(kh_u2.y), x2_3 = bf16x2_hi_f32(kh_u2.y);

            const float w0_0 = bf16x2_lo_f32(kw_ab.x), w1_0 = bf16x2_hi_f32(kw_ab.x),
                        w2_0 = bf16x2_lo_f32(kw_ab.y), w3_0 = bf16x2_hi_f32(kw_ab.y);
            const float w0_1 = bf16x2_lo_f32(kw_ab.z), w1_1 = bf16x2_hi_f32(kw_ab.z),
                        w2_1 = bf16x2_lo_f32(kw_ab.w), w3_1 = bf16x2_hi_f32(kw_ab.w);
            const float w0_2 = bf16x2_lo_f32(kw_cd.x), w1_2 = bf16x2_hi_f32(kw_cd.x),
                        w2_2 = bf16x2_lo_f32(kw_cd.y), w3_2 = bf16x2_hi_f32(kw_cd.y);
            const float w0_3 = bf16x2_lo_f32(kw_cd.z), w1_3 = bf16x2_hi_f32(kw_cd.z),
                        w2_3 = bf16x2_lo_f32(kw_cd.w), w3_3 = bf16x2_hi_f32(kw_cd.w);

            const uint32_t lt_base = t_half * 8u;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t lt = lt_base + j;
                const uint2 p3 = *reinterpret_cast<const uint2*>(&sm.b0.bf16_kq[uq][lt][k0]);
                const float x3_0 = bf16x2_lo_f32(p3.x), x3_1 = bf16x2_hi_f32(p3.x);
                const float x3_2 = bf16x2_lo_f32(p3.y), x3_3 = bf16x2_hi_f32(p3.y);

                const float a0 = fmaf(x3_0, w3_0, fmaf(x2_0, w2_0, fmaf(x1_0, w1_0, x0_0 * w0_0)));
                const float a1 = fmaf(x3_1, w3_1, fmaf(x2_1, w2_1, fmaf(x1_1, w1_1, x0_1 * w0_1)));
                const float a2 = fmaf(x3_2, w3_2, fmaf(x2_2, w2_2, fmaf(x1_2, w1_2, x0_2 * w0_2)));
                const float a3 = fmaf(x3_3, w3_3, fmaf(x2_3, w2_3, fmaf(x1_3, w1_3, x0_3 * w0_3)));
                x0_0 = x1_0; x1_0 = x2_0; x2_0 = x3_0;
                x0_1 = x1_1; x1_1 = x2_1; x2_1 = x3_1;
                x0_2 = x1_2; x1_2 = x2_2; x2_2 = x3_2;
                x0_3 = x1_3; x1_3 = x2_3; x2_3 = x3_3;

                const bool vl = (lt < valid);
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                if (vl) {
                    round_bf16x2_to_f32x2(fast_silu_f32(a0), fast_silu_f32(a1), c0, c1);
                    round_bf16x2_to_f32x2(fast_silu_f32(a2), fast_silu_f32(a3), c2, c3);
                }

                float sq = fmaf(c0, c0, fmaf(c1, c1, fmaf(c2, c2, c3 * c3)));
                sq = v8_warp_sum(sq);
                float inv = vl ? rsqrtf(sq + L2_EPS) : 0.0f;
                if (uq == 3u) inv *= Q_SCALE;

                const uint2 pk = make_uint2(pack_f16x2_rn(c0 * inv, c1 * inv),
                                            pack_f16x2_rn(c2 * inv, c3 * inv));
                if (uq < 3u) {
                    const uint32_t st = lt * 3u + uq;
                    *reinterpret_cast<uint2*>(&sm.K[st][swiz16_c128(st, k0)]) = pk;
                } else {
                    *reinterpret_cast<uint2*>(&sm.b2.s2_early.Q[lt][swiz16_c128(lt, k0)]) = pk;
                }
            }
        }
        __syncthreads(); // BARRIER 2

        // Pre-issue coalesced z_gate DRAM load (128 threads = 16 rows x 128B cache lines)
        // Overlaps with d_done wait + d_K/d_Q dump + Phase 2 HMMAs -> Rec reads 100% L2-hot d_Zgate!
        uint4 zg_v = make_uint4(0u, 0u, 0u, 0u);
        if (d_Zgate != nullptr && tid < 128u) {
            const uint32_t gr  = tid >> 3;  // 0..15
            const uint32_t gc8 = tid & 7u;  // 0..7 (0..3 -> v_tile 0, 4..7 -> v_tile 1)
            if (gr < valid) {
                zg_v = ld_na_u4_hint(
                    qkvz + static_cast<uint64_t>(t0 + gr) * qkvz_stride + 16896u + static_cast<uint64_t>(h) * DV + gc8 * 8u,
                    l2_ef);
            }
        }

        // In ring mode, wait until both Rec CTAs finished reading this slot
        if (d_done != nullptr && c >= 4u) {
            const uint32_t need = (c >> 2) * 2u;
            if (tid == 0u) wait_ge_rlx_then_acq(d_done + static_cast<uint64_t>(h) * 4ull + slot, need);
            __syncthreads();
        }
        if (tid < CHUNK_T) {
            st_na_f32_hint(d_G + ch_idx * CHUNK_T + tid, sm.s_G[tid], l2_el);
        }
        {
            uint4* dst_k = reinterpret_cast<uint4*>(d_K + ch_idx * (CHUNK_L * DK));
            const uint4* src_k = reinterpret_cast<const uint4*>(&sm.K[0][0]);
            #pragma unroll
            for (uint32_t i = 0u; i < 3u; ++i) st_na_u4_hint(dst_k + i * 256u + tid, src_k[i * 256u + tid], l2_el);
            uint4* dst_q = reinterpret_cast<uint4*>(d_Q + ch_idx * (CHUNK_T * DK));
            const uint4* src_q = reinterpret_cast<const uint4*>(&sm.b2.s2_early.Q[0][0]);
            st_na_u4_hint(dst_q + tid, src_q[tid], l2_el);
        }

        // Phase 2: K@K^T (Warps 0..5) + Q@K^T (Warps 6..7) via SM121 FP16 HMMA.16816
        if (warp < 6u) {
            uint32_t tm, tn0;
            if      (warp == 0u) { tm = 0u; tn0 = 0u; }
            else if (warp == 1u) { tm = 1u; tn0 = 0u; }
            else if (warp == 2u) { tm = 1u; tn0 = 2u; }
            else if (warp == 3u) { tm = 2u; tn0 = 0u; }
            else if (warp == 4u) { tm = 2u; tn0 = 2u; }
            else                 { tm = 2u; tn0 = 4u; }

            const uint32_t r0 = tm * 16u + gid;
            const uint32_t r1 = r0 + 8u;
            const uint32_t ra = tm * 16u + ldm_a_row;
            const uint32_t rb = tn0 * 8u + ldm_b2_row;

            float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f;
            float d0b = 0.0f, d1b = 0.0f, d2b = 0.0f, d3b = 0.0f;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t a0, a1, a2, a3, b0a, b1a, b0b, b1b;
                ldmatrix_x4(a0, a1, a2, a3, &sm.K[ra][swiz16_c8(ra, ks * 2u + ldm_a_c8) << 3]);
                ldmatrix_x4(b0a, b1a, b0b, b1b, &sm.K[rb][swiz16_c8(rb, ks * 2u + ldm_b2_c8) << 3]);
                mma_m16n8k16_f16_f32(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0a, b1a);
                mma_m16n8k16_f16_f32(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b0b, b1b);
            }

            const uint32_t tr0 = ((r0 * 43u) >> 7), tr1 = ((r1 * 43u) >> 7);
            const float    br0 = (r0 < valid3) ? sm.s_beta[r0] : 0.0f;
            const float    br1 = (r1 < valid3) ? sm.s_beta[r1] : 0.0f;
            const uint32_t c0a = tn0 * 8u + tid4 * 2u, c1a = c0a + 1u;
            const uint32_t c0b = c0a + 8u,             c1b = c1a + 8u;
            const uint32_t tc0a = ((c0a * 43u) >> 7), tc1a = ((c1a * 43u) >> 7);
            const uint32_t tc0b = ((c0b * 43u) >> 7), tc1b = ((c1b * 43u) >> 7);

            if (tn0 == tm * 2u) {
                const uint32_t lc0a = tid4 * 2u, lc1a = lc0a + 1u;
                const uint32_t lc0b = lc0a + 8u, lc1b = lc1a + 8u;
                const uint32_t lr0  = gid,       lr1  = gid + 8u;
                if (lc0a < lr0) sm.b2.s2_early.A_diag[tm][lr0][lc0a] = br0 * sm.b2.s2_early.s_decay[tr0][tc0a] * d0a;
                if (lc1a < lr0) sm.b2.s2_early.A_diag[tm][lr0][lc1a] = br0 * sm.b2.s2_early.s_decay[tr0][tc1a] * d1a;
                if (lc0a < lr1) sm.b2.s2_early.A_diag[tm][lr1][lc0a] = br1 * sm.b2.s2_early.s_decay[tr1][tc0a] * d2a;
                if (lc1a < lr1) sm.b2.s2_early.A_diag[tm][lr1][lc1a] = br1 * sm.b2.s2_early.s_decay[tr1][tc1a] * d3a;
                if (lc0b < lr0) sm.b2.s2_early.A_diag[tm][lr0][lc0b] = br0 * sm.b2.s2_early.s_decay[tr0][tc0b] * d0b;
                if (lc1b < lr0) sm.b2.s2_early.A_diag[tm][lr0][lc1b] = br0 * sm.b2.s2_early.s_decay[tr0][tc1b] * d1b;
                if (lc0b < lr1) sm.b2.s2_early.A_diag[tm][lr1][lc0b] = br1 * sm.b2.s2_early.s_decay[tr1][tc0b] * d2b;
                if (lc1b < lr1) sm.b2.s2_early.A_diag[tm][lr1][lc1b] = br1 * sm.b2.s2_early.s_decay[tr1][tc1b] * d3b;
            } else {
                const uint32_t oidx = (warp == 1u) ? 0u : ((warp == 4u) ? 1u : 2u);
                const uint32_t lc0a = tid4 * 2u;
                const uint32_t lr0  = gid, lr1 = gid + 8u;
                *reinterpret_cast<uint32_t*>(&sm.b2.s2_early.inv_a[oidx][lr0][lc0a]) = pack_f16x2_clamped(
                    br0 * sm.b2.s2_early.s_decay[tr0][tc0a] * d0a,
                    br0 * sm.b2.s2_early.s_decay[tr0][tc1a] * d1a);
                *reinterpret_cast<uint32_t*>(&sm.b2.s2_early.inv_a[oidx][lr1][lc0a]) = pack_f16x2_clamped(
                    br1 * sm.b2.s2_early.s_decay[tr1][tc0a] * d2a,
                    br1 * sm.b2.s2_early.s_decay[tr1][tc1a] * d3a);
                *reinterpret_cast<uint32_t*>(&sm.b2.s2_early.inv_a[oidx][lr0][lc0a + 8u]) = pack_f16x2_clamped(
                    br0 * sm.b2.s2_early.s_decay[tr0][tc0b] * d0b,
                    br0 * sm.b2.s2_early.s_decay[tr0][tc1b] * d1b);
                *reinterpret_cast<uint32_t*>(&sm.b2.s2_early.inv_a[oidx][lr1][lc0a + 8u]) = pack_f16x2_clamped(
                    br1 * sm.b2.s2_early.s_decay[tr1][tc0b] * d2b,
                    br1 * sm.b2.s2_early.s_decay[tr1][tc1b] * d3b);
            }
        } else {
            const uint32_t wq  = warp - 6u;
            const uint32_t tn0 = wq * 2u;
            const uint32_t r0  = gid, r1 = gid + 8u;
            const uint32_t rb  = tn0 * 8u + ldm_b2_row;
            const uint32_t rb3 = (4u + wq) * 8u + ldm_b_row;

            float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f;
            float d0b = 0.0f, d1b = 0.0f, d2b = 0.0f, d3b = 0.0f;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t a0, a1, a2, a3, b0a, b1a, b0b, b1b;
                ldmatrix_x4(a0, a1, a2, a3, &sm.b2.s2_early.Q[ldm_a_row][swiz16_c8(ldm_a_row, ks * 2u + ldm_a_c8) << 3]);
                ldmatrix_x4(b0a, b1a, b0b, b1b, &sm.K[rb][swiz16_c8(rb, ks * 2u + ldm_b2_c8) << 3]);
                mma_m16n8k16_f16_f32(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0a, b1a);
                mma_m16n8k16_f16_f32(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b0b, b1b);
            }
            const uint32_t c0a = tn0 * 8u + tid4 * 2u, c1a = c0a + 1u;
            *reinterpret_cast<uint32_t*>(&sm.b2.s2_early.M_out[r0][c0a]) = pack_f16x2_rn(
                (r0 < valid && c0a <= r0 * 3u + 2u) ? (d0a * sm.b2.s2_early.s_decay[r0][((c0a * 43u) >> 7)]) : 0.0f,
                (r0 < valid && c1a <= r0 * 3u + 2u) ? (d1a * sm.b2.s2_early.s_decay[r0][((c1a * 43u) >> 7)]) : 0.0f);
            *reinterpret_cast<uint32_t*>(&sm.b2.s2_early.M_out[r1][c0a]) = pack_f16x2_rn(
                (r1 < valid && c0a <= r1 * 3u + 2u) ? (d2a * sm.b2.s2_early.s_decay[r1][((c0a * 43u) >> 7)]) : 0.0f,
                (r1 < valid && c1a <= r1 * 3u + 2u) ? (d3a * sm.b2.s2_early.s_decay[r1][((c1a * 43u) >> 7)]) : 0.0f);
            const uint32_t c0b = c0a + 8u, c1b = c1a + 8u;
            *reinterpret_cast<uint32_t*>(&sm.b2.s2_early.M_out[r0][c0b]) = pack_f16x2_rn(
                (r0 < valid && c0b <= r0 * 3u + 2u) ? (d0b * sm.b2.s2_early.s_decay[r0][((c0b * 43u) >> 7)]) : 0.0f,
                (r0 < valid && c1b <= r0 * 3u + 2u) ? (d1b * sm.b2.s2_early.s_decay[r0][((c1b * 43u) >> 7)]) : 0.0f);
            *reinterpret_cast<uint32_t*>(&sm.b2.s2_early.M_out[r1][c0b]) = pack_f16x2_rn(
                (r1 < valid && c0b <= r1 * 3u + 2u) ? (d2b * sm.b2.s2_early.s_decay[r1][((c0b * 43u) >> 7)]) : 0.0f,
                (r1 < valid && c1b <= r1 * 3u + 2u) ? (d3b * sm.b2.s2_early.s_decay[r1][((c1b * 43u) >> 7)]) : 0.0f);
            float d0c = 0.0f, d1c = 0.0f, d2c = 0.0f, d3c = 0.0f;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t a0, a1, a2, a3, b0c, b1c;
                ldmatrix_x4(a0, a1, a2, a3, &sm.b2.s2_early.Q[ldm_a_row][swiz16_c8(ldm_a_row, ks * 2u + ldm_a_c8) << 3]);
                ldmatrix_x2(b0c, b1c, &sm.K[rb3][swiz16_c8(rb3, ks * 2u + ldm_b_c8) << 3]);
                mma_m16n8k16_f16_f32(d0c, d1c, d2c, d3c, a0, a1, a2, a3, b0c, b1c);
            }
            const uint32_t c0c = (4u + wq) * 8u + tid4 * 2u, c1c = c0c + 1u;
            *reinterpret_cast<uint32_t*>(&sm.b2.s2_early.M_out[r0][c0c]) = pack_f16x2_rn(
                (r0 < valid && c0c <= r0 * 3u + 2u) ? (d0c * sm.b2.s2_early.s_decay[r0][((c0c * 43u) >> 7)]) : 0.0f,
                (r0 < valid && c1c <= r0 * 3u + 2u) ? (d1c * sm.b2.s2_early.s_decay[r0][((c1c * 43u) >> 7)]) : 0.0f);
            *reinterpret_cast<uint32_t*>(&sm.b2.s2_early.M_out[r1][c0c]) = pack_f16x2_rn(
                (r1 < valid && c0c <= r1 * 3u + 2u) ? (d2c * sm.b2.s2_early.s_decay[r1][((c0c * 43u) >> 7)]) : 0.0f,
                (r1 < valid && c1c <= r1 * 3u + 2u) ? (d3c * sm.b2.s2_early.s_decay[r1][((c1c * 43u) >> 7)]) : 0.0f);
        }
        if (tid < 16u) {
            *reinterpret_cast<uint4*>(&sm.b2.s2_early.M_out[tid][48u]) = make_uint4(0u, 0u, 0u, 0u);
        }
        cp_async_wait_all();
        __syncthreads(); // BARRIER 3

        // Phase 3a: M_out + d_Zgate dump + FP32 16x16 diagonal inversions + V conv4+SiLU
        if (tid < 112u) {
            uint4* dst_m = reinterpret_cast<uint4*>(d_M_QK + ch_idx * (CHUNK_T * L_PAD));
            const uint4* src_m = reinterpret_cast<const uint4*>(&sm.b2.s2_early.M_out[0][0]);
            st_na_u4_hint(dst_m + tid, src_m[tid], l2_el);
        }
        if (d_Zgate != nullptr && tid < 128u) {
            const uint32_t gr     = tid >> 3; // 0..15
            const uint32_t gc8    = tid & 7u; // 0..7
            const uint32_t v_tile = gc8 >> 2; // 0 or 1
            const uint32_t vc4    = gc8 & 3u; // 0..3
            uint4* dst_zg = reinterpret_cast<uint4*>(d_Zgate) + (ch_idx * 2ull + v_tile) * 64ull;
            st_na_u4_hint(dst_zg + gr * 4u + vc4, zg_v, l2_el);
        }
        if (warp < 2u) {
            auto invert_diag_step23 = [&](uint32_t b) {
                const uint32_t b0 = b * 16u;
                float (*Ad)[17] = sm.b2.s2_early.A_diag[b];
                #pragma unroll
                for (uint32_t k = 0u; k < 2u; ++k) {
                    const uint32_t e  = lane + k * 32u;
                    const uint32_t lr = e >> 3;
                    const uint32_t lc = 8u + (e & 7u);
                    sm.b2.s2_early.inv_t[b][lr][lc] = 0u;
                    const uint32_t gr = b0 + lr;
                    const uint32_t sc = swiz48_c(gr, b0 + lc);
                    sm.b0.p34.TW[gr][sc] = 0u;
                    sm.b0.p34.TU[gr][sc] = 0u;
                }
                #pragma unroll
                for (uint32_t k = 0u; k < 2u; ++k) {
                    const uint32_t e = lane + k * 32u;
                    const uint32_t r = e >> 3;
                    const uint32_t col_m = e & 7u;
                    float acc = 0.0f;
                    #pragma unroll
                    for (uint32_t m = 0u; m < 8u; ++m) acc = fmaf(Ad[8u + r][m], Ad[m][col_m], acc);
                    Ad[r][8u + col_m] = acc;
                }
                __syncwarp();
                #pragma unroll
                for (uint32_t k = 0u; k < 2u; ++k) {
                    const uint32_t e = lane + k * 32u;
                    const uint32_t r = e >> 3;
                    const uint32_t col_m = e & 7u;
                    float acc = 0.0f;
                    #pragma unroll
                    for (uint32_t m = 0u; m < 8u; ++m) acc = fmaf(Ad[8u + r][8u + m], Ad[m][8u + col_m], acc);
                    const float val = -acc;
                    sm.b2.s2_early.inv_t[b][8u + r][col_m] = f32_to_f16_clamped(val);
                    const uint32_t gr = b0 + 8u + r;
                    const uint32_t gc = b0 + col_m;
                    const uint32_t sc = swiz48_c(gr, gc);
                    const bool vi = (gr < valid3);
                    sm.b0.p34.TW[gr][sc] = f32_to_f16_rn(vi ? (val * sm.s_beta_expG[gc]) : 0.0f);
                    sm.b0.p34.TU[gr][sc] = f32_to_f16_rn(vi ? (val * sm.s_beta[gc])      : 0.0f);
                }
            };

            const bool active_s1 = (warp == 0u) || (lane < 16u);
            const uint32_t b_s1  = (warp == 0u) ? (lane >> 4) : 2u;
            const uint32_t l16   = lane & 15u;
            const uint32_t sub   = l16 >> 3;
            const uint32_t col0  = l16 & 7u;
            const uint32_t base  = sub * 8u;
            const uint32_t col   = base + col0;
            float t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;
            if (active_s1) {
                float (*Ad)[17] = sm.b2.s2_early.A_diag[b_s1];
                if (col0 + 1u < 8u) t1 = -Ad[col + 1u][col];
                if (col0 + 2u < 8u) t2 = -fmaf(Ad[col + 2u][col + 1u], t1, Ad[col + 2u][col]);
                if (col0 + 3u < 8u) {
                    const uint32_t r = col + 3u;
                    t3 = -fmaf(Ad[r][col + 2u], t2, fmaf(Ad[r][col + 1u], t1, Ad[r][col]));
                }
                if (col0 + 4u < 8u) {
                    const uint32_t r = col + 4u;
                    float s = fmaf(Ad[r][col + 1u], t1, Ad[r][col]);
                    s = fmaf(Ad[r][col + 2u], t2, s);
                    t4 = -fmaf(Ad[r][col + 3u], t3, s);
                }
                if (col0 + 5u < 8u) {
                    const uint32_t r = col + 5u;
                    float s = fmaf(Ad[r][col + 1u], t1, Ad[r][col]);
                    s = fmaf(Ad[r][col + 2u], t2, s);
                    s = fmaf(Ad[r][col + 3u], t3, s);
                    t5 = -fmaf(Ad[r][col + 4u], t4, s);
                }
                if (col0 + 6u < 8u) {
                    const uint32_t r = col + 6u;
                    float s = fmaf(Ad[r][col + 1u], t1, Ad[r][col]);
                    s = fmaf(Ad[r][col + 2u], t2, s);
                    s = fmaf(Ad[r][col + 3u], t3, s);
                    s = fmaf(Ad[r][col + 4u], t4, s);
                    t6 = -fmaf(Ad[r][col + 5u], t5, s);
                }
                if (col0 == 0u) {
                    const uint32_t r = col + 7u;
                    float s = fmaf(Ad[r][col + 1u], t1, Ad[r][col]);
                    s = fmaf(Ad[r][col + 2u], t2, s);
                    s = fmaf(Ad[r][col + 3u], t3, s);
                    s = fmaf(Ad[r][col + 4u], t4, s);
                    s = fmaf(Ad[r][col + 5u], t5, s);
                    t7 = -fmaf(Ad[r][col + 6u], t6, s);
                }
            }
            __syncwarp();
            if (active_s1) {
                float (*Ad)[17] = sm.b2.s2_early.A_diag[b_s1];
                const uint32_t b0 = b_s1 * 16u;
                const uint32_t gc = b0 + col;
                const float be = sm.s_beta_expG[gc];
                const float bt = sm.s_beta[gc];
                auto emit_diag = [&](uint32_t lr, float val) {
                    Ad[lr][col] = val;
                    sm.b2.s2_early.inv_t[b_s1][lr][col] = f32_to_f16_clamped(val);
                    const uint32_t gr = b0 + lr;
                    const uint32_t sc = swiz48_c(gr, gc);
                    const bool vi = (gr < valid3);
                    sm.b0.p34.TW[gr][sc] = f32_to_f16_rn(vi ? (val * be) : 0.0f);
                    sm.b0.p34.TU[gr][sc] = f32_to_f16_rn(vi ? (val * bt) : 0.0f);
                };
                for (uint32_t r = 0u; r < col0; ++r) emit_diag(base + r, 0.0f);
                emit_diag(col, 1.0f);
                if (col0 + 1u < 8u) emit_diag(col + 1u, t1);
                if (col0 + 2u < 8u) emit_diag(col + 2u, t2);
                if (col0 + 3u < 8u) emit_diag(col + 3u, t3);
                if (col0 + 4u < 8u) emit_diag(col + 4u, t4);
                if (col0 + 5u < 8u) emit_diag(col + 5u, t5);
                if (col0 + 6u < 8u) emit_diag(col + 6u, t6);
                if (col0 == 0u)     emit_diag(col + 7u, t7);
            }
            __syncwarp();
            if (warp == 0u) {
                invert_diag_step23(0u);
                invert_diag_step23(1u);
            } else {
                invert_diag_step23(2u);
            }
        } else {
            const uint32_t vu = (warp - 2u) >> 1;
            const uint32_t vc = ((warp - 2u) & 1u) * 32u + lane;
            float vx0 = bf16x2_lo_f32(vh01), vx1 = bf16x2_hi_f32(vh01), vx2 = bf16x2_lo_f32(vh2);
            const float w0 = bf16x2_lo_f32(vw_1.x), w1 = bf16x2_hi_f32(vw_1.x);
            const float w2 = bf16x2_lo_f32(vw_1.y), w3 = bf16x2_hi_f32(vw_1.y);
            #pragma unroll
            for (uint32_t lt = 0u; lt < CHUNK_T; ++lt) {
                const float vx3 = __bfloat162float(sm.b2.s2_early.bf16_v[vu][lt][vc]);
                const float acc = fmaf(vx3, w3, fmaf(vx2, w2, fmaf(vx1, w1, vx0 * w0)));
                vx0 = vx1; vx1 = vx2; vx2 = vx3;
                const uint32_t st = lt * 3u + vu;
                sm.b0.p34.VT[vc][swiz48_c(vc, st)] = (lt < valid) ? f32_to_f16_clamped(fast_silu_bf16_round(acc)) : 0u;
            }
        }
        __syncthreads(); // BARRIER 4

        // Phase 3b: Off-diag inversion (Warps 0..2) + U0 tm=0 (Warps 3..6) + U0 pad zero (Warp 7)
        float x20_0a = 0.0f, x20_1a = 0.0f, x20_2a = 0.0f, x20_3a = 0.0f;
        float x20_0b = 0.0f, x20_1b = 0.0f, x20_2b = 0.0f, x20_3b = 0.0f;
        if (warp < 3u) {
            const uint16_t* a_ptr = &sm.b2.s2_early.inv_a[warp][ldm_a_row][ldm_a_c8 << 3];
            const uint16_t* b_ptr = (warp == 1u) ? &sm.b2.s2_early.inv_t[1][ldm_a_row][ldm_a_c8 << 3]
                                                 : &sm.b2.s2_early.inv_t[0][ldm_a_row][ldm_a_c8 << 3];
            uint32_t a0, a1, a2, a3, b0a, b1a, b0b, b1b;
            ldmatrix_x4(a0, a1, a2, a3, a_ptr);
            ldmatrix_x4_trans(b0a, b1a, b0b, b1b, b_ptr);
            float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f;
            float d0b = 0.0f, d1b = 0.0f, d2b = 0.0f, d3b = 0.0f;
            mma_m16n8k16_f16_f32(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0a, b1a);
            mma_m16n8k16_f16_f32(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b0b, b1b);
            uint16_t (*pdst)[24] = sm.b2.s2_early.inv_p[warp];
            const uint32_t c0 = tid4 * 2u;
            *reinterpret_cast<uint32_t*>(&pdst[gid][c0])           = pack_f16x2_clamped(d0a, d1a);
            *reinterpret_cast<uint32_t*>(&pdst[gid + 8u][c0])      = pack_f16x2_clamped(d2a, d3a);
            *reinterpret_cast<uint32_t*>(&pdst[gid][c0 + 8u])      = pack_f16x2_clamped(d0b, d1b);
            *reinterpret_cast<uint32_t*>(&pdst[gid + 8u][c0 + 8u]) = pack_f16x2_clamped(d2b, d3b);
            __syncwarp();

            const uint16_t* t_ptr = (warp == 0u) ? &sm.b2.s2_early.inv_t[1][ldm_a_row][ldm_a_c8 << 3]
                                                 : &sm.b2.s2_early.inv_t[2][ldm_a_row][ldm_a_c8 << 3];
            ldmatrix_x4(a0, a1, a2, a3, t_ptr);
            ldmatrix_x4_trans(b0a, b1a, b0b, b1b, &pdst[ldm_a_row][ldm_a_c8 << 3]);
            d0a = 0.0f; d1a = 0.0f; d2a = 0.0f; d3a = 0.0f;
            d0b = 0.0f; d1b = 0.0f; d2b = 0.0f; d3b = 0.0f;
            mma_m16n8k16_f16_f32(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0a, b1a);
            mma_m16n8k16_f16_f32(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b0b, b1b);

            if (warp < 2u) {
                const uint32_t rb = (warp == 0u) ? 16u : 32u;
                const uint32_t cb = (warp == 1u) ? 16u : 0u;
                const uint32_t r0 = rb + gid, r1 = r0 + 8u;
                const bool v0 = (r0 < valid3), v1 = (r1 < valid3);
                const uint32_t gc0 = cb + c0, gc1 = gc0 + 1u, gc8 = gc0 + 8u, gc9 = gc0 + 9u;
                const float be0 = sm.s_beta_expG[gc0], be1 = sm.s_beta_expG[gc1],
                            be8 = sm.s_beta_expG[gc8], be9 = sm.s_beta_expG[gc9];
                const float bt0 = sm.s_beta[gc0],      bt1 = sm.s_beta[gc1],
                            bt8 = sm.s_beta[gc8],      bt9 = sm.s_beta[gc9];
                *reinterpret_cast<uint32_t*>(&sm.b0.p34.TW[r0][swiz48_c(r0, gc0)]) =
                    pack_f16x2_rn(v0 ? (-d0a * be0) : 0.0f, v0 ? (-d1a * be1) : 0.0f);
                *reinterpret_cast<uint32_t*>(&sm.b0.p34.TW[r1][swiz48_c(r1, gc0)]) =
                    pack_f16x2_rn(v1 ? (-d2a * be0) : 0.0f, v1 ? (-d3a * be1) : 0.0f);
                *reinterpret_cast<uint32_t*>(&sm.b0.p34.TW[r0][swiz48_c(r0, gc8)]) =
                    pack_f16x2_rn(v0 ? (-d0b * be8) : 0.0f, v0 ? (-d1b * be9) : 0.0f);
                *reinterpret_cast<uint32_t*>(&sm.b0.p34.TW[r1][swiz48_c(r1, gc8)]) =
                    pack_f16x2_rn(v1 ? (-d2b * be8) : 0.0f, v1 ? (-d3b * be9) : 0.0f);

                *reinterpret_cast<uint32_t*>(&sm.b0.p34.TU[r0][swiz48_c(r0, gc0)]) =
                    pack_f16x2_rn(v0 ? (-d0a * bt0) : 0.0f, v0 ? (-d1a * bt1) : 0.0f);
                *reinterpret_cast<uint32_t*>(&sm.b0.p34.TU[r1][swiz48_c(r1, gc0)]) =
                    pack_f16x2_rn(v1 ? (-d2a * bt0) : 0.0f, v1 ? (-d3a * bt1) : 0.0f);
                *reinterpret_cast<uint32_t*>(&sm.b0.p34.TU[r0][swiz48_c(r0, gc8)]) =
                    pack_f16x2_rn(v0 ? (-d0b * bt8) : 0.0f, v0 ? (-d1b * bt9) : 0.0f);
                *reinterpret_cast<uint32_t*>(&sm.b0.p34.TU[r1][swiz48_c(r1, gc8)]) =
                    pack_f16x2_rn(v1 ? (-d2b * bt8) : 0.0f, v1 ? (-d3b * bt9) : 0.0f);

                if (warp == 1u) {
                    *reinterpret_cast<uint32_t*>(&sm.b2.s2_early.inv_t21[gid][c0])           = pack_f16x2_clamped(-d0a, -d1a);
                    *reinterpret_cast<uint32_t*>(&sm.b2.s2_early.inv_t21[gid + 8u][c0])      = pack_f16x2_clamped(-d2a, -d3a);
                    *reinterpret_cast<uint32_t*>(&sm.b2.s2_early.inv_t21[gid][c0 + 8u])      = pack_f16x2_clamped(-d0b, -d1b);
                    *reinterpret_cast<uint32_t*>(&sm.b2.s2_early.inv_t21[gid + 8u][c0 + 8u]) = pack_f16x2_clamped(-d2b, -d3b);
                }
            } else {
                x20_0a = -d0a; x20_1a = -d1a; x20_2a = -d2a; x20_3a = -d3a;
                x20_0b = -d0b; x20_1b = -d1b; x20_2b = -d2b; x20_3b = -d3b;
            }
        } else if (warp < 7u) {
            const uint32_t v_tile = warp - 3u;
            const uint32_t r0     = gid, r1 = gid + 8u;
            const uint32_t ra     = ldm_a_row;
            const uint32_t rb     = v_tile * 16u + ldm_b2_row;
            uint32_t a0, a1, a2, a3, b0a, b1a, b0b, b1b;
            ldmatrix_x4(a0, a1, a2, a3, &sm.b0.p34.TU[ra][swiz48_c8(ra, ldm_a_c8) << 3]);
            ldmatrix_x4(b0a, b1a, b0b, b1b, &sm.b0.p34.VT[rb][swiz48_c8(rb, ldm_b2_c8) << 3]);
            float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f;
            float d0b = 0.0f, d1b = 0.0f, d2b = 0.0f, d3b = 0.0f;
            mma_m16n8k16_f16_f32(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0a, b1a);
            mma_m16n8k16_f16_f32(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b0b, b1b);
            const uint32_t v_half = v_tile >> 1;
            const uint32_t lv0    = (v_tile & 1u) * 16u + tid4 * 2u;
            sm.b2.s2_out.U0_f16[v_half][lv0 + 0u][r0] = f32_to_f16_clamped(d0a);
            sm.b2.s2_out.U0_f16[v_half][lv0 + 1u][r0] = f32_to_f16_clamped(d1a);
            sm.b2.s2_out.U0_f16[v_half][lv0 + 0u][r1] = f32_to_f16_clamped(d2a);
            sm.b2.s2_out.U0_f16[v_half][lv0 + 1u][r1] = f32_to_f16_clamped(d3a);
            sm.b2.s2_out.U0_f16[v_half][lv0 + 8u][r0] = f32_to_f16_clamped(d0b);
            sm.b2.s2_out.U0_f16[v_half][lv0 + 9u][r0] = f32_to_f16_clamped(d1b);
            sm.b2.s2_out.U0_f16[v_half][lv0 + 8u][r1] = f32_to_f16_clamped(d2b);
            sm.b2.s2_out.U0_f16[v_half][lv0 + 9u][r1] = f32_to_f16_clamped(d3b);
        } else {
            *reinterpret_cast<uint4*>(&sm.b2.s2_out.U0_f16[0][lane][48u]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm.b2.s2_out.U0_f16[1][lane][48u]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads(); // BARRIER 5

        // Phase 3c: Warp 2 finishes T20 while Warps 0,1,3,4 run U0 tm=1
        if (warp == 2u) {
            uint32_t a0, a1, a2, a3, b0a, b1a, b0b, b1b;
            ldmatrix_x4(a0, a1, a2, a3, &sm.b2.s2_early.inv_t21[ldm_a_row][ldm_a_c8 << 3]);
            ldmatrix_x4_trans(b0a, b1a, b0b, b1b, &sm.b2.s2_early.inv_p[0][ldm_a_row][ldm_a_c8 << 3]);
            float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f;
            float d0b = 0.0f, d1b = 0.0f, d2b = 0.0f, d3b = 0.0f;
            mma_m16n8k16_f16_f32(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0a, b1a);
            mma_m16n8k16_f16_f32(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b0b, b1b);
            const float t0a = x20_0a - d0a, t1a = x20_1a - d1a, t2a = x20_2a - d2a, t3a = x20_3a - d3a;
            const float t0b = x20_0b - d0b, t1b = x20_1b - d1b, t2b = x20_2b - d2b, t3b = x20_3b - d3b;
            const uint32_t r0 = 32u + gid, r1 = r0 + 8u;
            const bool v0 = (r0 < valid3), v1 = (r1 < valid3);
            const uint32_t gc0 = tid4 * 2u, gc1 = gc0 + 1u, gc8 = gc0 + 8u, gc9 = gc0 + 9u;
            const float be0 = sm.s_beta_expG[gc0], be1 = sm.s_beta_expG[gc1],
                        be8 = sm.s_beta_expG[gc8], be9 = sm.s_beta_expG[gc9];
            const float bt0 = sm.s_beta[gc0],      bt1 = sm.s_beta[gc1],
                        bt8 = sm.s_beta[gc8],      bt9 = sm.s_beta[gc9];
            *reinterpret_cast<uint32_t*>(&sm.b0.p34.TW[r0][swiz48_c(r0, gc0)]) =
                pack_f16x2_rn(v0 ? (t0a * be0) : 0.0f, v0 ? (t1a * be1) : 0.0f);
            *reinterpret_cast<uint32_t*>(&sm.b0.p34.TW[r1][swiz48_c(r1, gc0)]) =
                pack_f16x2_rn(v1 ? (t2a * be0) : 0.0f, v1 ? (t3a * be1) : 0.0f);
            *reinterpret_cast<uint32_t*>(&sm.b0.p34.TW[r0][swiz48_c(r0, gc8)]) =
                pack_f16x2_rn(v0 ? (t0b * be8) : 0.0f, v0 ? (t1b * be9) : 0.0f);
            *reinterpret_cast<uint32_t*>(&sm.b0.p34.TW[r1][swiz48_c(r1, gc8)]) =
                pack_f16x2_rn(v1 ? (t2b * be8) : 0.0f, v1 ? (t3b * be9) : 0.0f);

            *reinterpret_cast<uint32_t*>(&sm.b0.p34.TU[r0][swiz48_c(r0, gc0)]) =
                pack_f16x2_rn(v0 ? (t0a * bt0) : 0.0f, v0 ? (t1a * bt1) : 0.0f);
            *reinterpret_cast<uint32_t*>(&sm.b0.p34.TU[r1][swiz48_c(r1, gc0)]) =
                pack_f16x2_rn(v1 ? (t2a * bt0) : 0.0f, v1 ? (t3a * bt1) : 0.0f);
            *reinterpret_cast<uint32_t*>(&sm.b0.p34.TU[r0][swiz48_c(r0, gc8)]) =
                pack_f16x2_rn(v0 ? (t0b * bt8) : 0.0f, v0 ? (t1b * bt9) : 0.0f);
            *reinterpret_cast<uint32_t*>(&sm.b0.p34.TU[r1][swiz48_c(r1, gc8)]) =
                pack_f16x2_rn(v1 ? (t2b * bt8) : 0.0f, v1 ? (t3b * bt9) : 0.0f);
        } else if (warp == 0u || warp == 1u || warp == 3u || warp == 4u) {
            const uint32_t v_tile = (warp < 2u) ? warp : (warp - 1u);
            const uint32_t r0     = 16u + gid, r1 = r0 + 8u;
            const uint32_t ra     = 16u + ldm_a_row;
            const uint32_t rb     = v_tile * 16u + ldm_b2_row;
            float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f;
            float d0b = 0.0f, d1b = 0.0f, d2b = 0.0f, d3b = 0.0f;
            #pragma unroll
            for (uint32_t kt = 0u; kt < 2u; ++kt) {
                uint32_t a0, a1, a2, a3, b0a, b1a, b0b, b1b;
                ldmatrix_x4(a0, a1, a2, a3, &sm.b0.p34.TU[ra][swiz48_c8(ra, kt * 2u + ldm_a_c8) << 3]);
                ldmatrix_x4(b0a, b1a, b0b, b1b, &sm.b0.p34.VT[rb][swiz48_c8(rb, kt * 2u + ldm_b2_c8) << 3]);
                mma_m16n8k16_f16_f32(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0a, b1a);
                mma_m16n8k16_f16_f32(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b0b, b1b);
            }
            const uint32_t v_half = v_tile >> 1;
            const uint32_t lv0    = (v_tile & 1u) * 16u + tid4 * 2u;
            sm.b2.s2_out.U0_f16[v_half][lv0 + 0u][r0] = f32_to_f16_clamped(d0a);
            sm.b2.s2_out.U0_f16[v_half][lv0 + 1u][r0] = f32_to_f16_clamped(d1a);
            sm.b2.s2_out.U0_f16[v_half][lv0 + 0u][r1] = f32_to_f16_clamped(d2a);
            sm.b2.s2_out.U0_f16[v_half][lv0 + 1u][r1] = f32_to_f16_clamped(d3a);
            sm.b2.s2_out.U0_f16[v_half][lv0 + 8u][r0] = f32_to_f16_clamped(d0b);
            sm.b2.s2_out.U0_f16[v_half][lv0 + 9u][r0] = f32_to_f16_clamped(d1b);
            sm.b2.s2_out.U0_f16[v_half][lv0 + 8u][r1] = f32_to_f16_clamped(d2b);
            sm.b2.s2_out.U0_f16[v_half][lv0 + 9u][r1] = f32_to_f16_clamped(d3b);
        }
        __syncthreads(); // BARRIER 6

        // Phase 4: All 8 warps compute W[48][128] = TW @ K + U0 tm=2
        {
            const uint32_t d_base = warp * 16u;
            const uint32_t d_c8   = d_base >> 3;
            const uint32_t c0     = d_base + tid4 * 2u;
            #pragma unroll
            for (uint32_t tm = 0u; tm < 3u; ++tm) {
                const uint32_t ra     = tm * 16u + ldm_a_row;
                const uint32_t kt_max = tm + 1u;
                float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f;
                float d0b = 0.0f, d1b = 0.0f, d2b = 0.0f, d3b = 0.0f;
                for (uint32_t kt = 0u; kt < kt_max; ++kt) {
                    uint32_t a0, a1, a2, a3, b0a, b1a, b0b, b1b;
                    ldmatrix_x4(a0, a1, a2, a3, &sm.b0.p34.TW[ra][swiz48_c8(ra, kt * 2u + ldm_a_c8) << 3]);
                    const uint32_t rk = kt * 16u + ldm_a_row;
                    ldmatrix_x4_trans(b0a, b1a, b0b, b1b,
                                      &sm.K[rk][swiz16_c8(rk, d_c8 + ldm_a_c8) << 3]);
                    mma_m16n8k16_f16_f32(d0a, d1a, d2a, d3a, a0, a1, a2, a3, b0a, b1a);
                    mma_m16n8k16_f16_f32(d0b, d1b, d2b, d3b, a0, a1, a2, a3, b0b, b1b);
                }
                const uint32_t r0 = tm * 16u + gid, r1 = r0 + 8u;
                *reinterpret_cast<uint32_t*>(&sm.b2.s2_out.W_out[r0][swiz16_c128(r0, c0)])      = pack_f16x2_rn(d0a, d1a);
                *reinterpret_cast<uint32_t*>(&sm.b2.s2_out.W_out[r1][swiz16_c128(r1, c0)])      = pack_f16x2_rn(d2a, d3a);
                *reinterpret_cast<uint32_t*>(&sm.b2.s2_out.W_out[r0][swiz16_c128(r0, c0 + 8u)]) = pack_f16x2_rn(d0b, d1b);
                *reinterpret_cast<uint32_t*>(&sm.b2.s2_out.W_out[r1][swiz16_c128(r1, c0 + 8u)]) = pack_f16x2_rn(d2b, d3b);
            }

            const uint32_t ra = 32u + ldm_a_row;
            const uint32_t rb = warp * 8u + ldm_b_row;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            #pragma unroll
            for (uint32_t kt = 0u; kt < 3u; ++kt) {
                uint32_t a0, a1, a2, a3, b0, b1;
                ldmatrix_x4(a0, a1, a2, a3, &sm.b0.p34.TU[ra][swiz48_c8(ra, kt * 2u + ldm_a_c8) << 3]);
                ldmatrix_x2(b0, b1, &sm.b0.p34.VT[rb][swiz48_c8(rb, kt * 2u + ldm_b_c8) << 3]);
                mma_m16n8k16_f16_f32(u0, u1, u2, u3, a0, a1, a2, a3, b0, b1);
            }
            const uint32_t v_half = warp >> 2;
            const uint32_t lv0    = (warp & 3u) * 8u + tid4 * 2u;
            const uint32_t r0     = 32u + gid, r1 = r0 + 8u;
            sm.b2.s2_out.U0_f16[v_half][lv0 + 0u][r0] = f32_to_f16_clamped(u0);
            sm.b2.s2_out.U0_f16[v_half][lv0 + 1u][r0] = f32_to_f16_clamped(u1);
            sm.b2.s2_out.U0_f16[v_half][lv0 + 0u][r1] = f32_to_f16_clamped(u2);
            sm.b2.s2_out.U0_f16[v_half][lv0 + 1u][r1] = f32_to_f16_clamped(u3);
        }
        __syncthreads(); // BARRIER 7

        // Prefetch next chunk's K/Q (Group 0) while dumping W_out & U0_f16,
        // then prefetch next chunk's V (Group 1) right after W_out/U0_f16 dump finishes!
        const bool has_next_prep = (c + c_stride < c_end);
        const uint32_t t0_n = has_next_prep ? (sub_t0 + (c + c_stride) * CHUNK_T) : 0u;
        const uint32_t v_n  = has_next_prep ? min(CHUNK_T, T - t0_n) : 0u;
        if (has_next_prep) {
            issue_prep_kq(t0_n, v_n);
        }

        {
            uint4* dst_w = reinterpret_cast<uint4*>(d_W + ch_idx * (CHUNK_L * DK));
            const uint4* src_w = reinterpret_cast<const uint4*>(&sm.b2.s2_out.W_out[0][0]);
            #pragma unroll
            for (uint32_t i = 0u; i < 3u; ++i) st_na_u4_hint(dst_w + i * 256u + tid, src_w[i * 256u + tid], l2_el);

            uint4* dst_u0 = reinterpret_cast<uint4*>(d_U0 + ch_idx * (DV * L_PAD));
            const uint4* src_u0 = reinterpret_cast<const uint4*>(&sm.b2.s2_out.U0_f16[0][0][0]);
            st_na_u4_hint(dst_u0 + tid, src_u0[tid], l2_el);
            if (tid < 192u) st_na_u4_hint(dst_u0 + 256u + tid, src_u0[256u + tid], l2_el);
        }

        if (d_ready != nullptr || has_next_prep) {
            __syncthreads();
        }
        if (d_ready != nullptr && tid == 0u) {
            st_rel_gpu_u32(d_ready + static_cast<uint64_t>(h) * 4ull + slot, (c >> 2) + 1u);
        }
        if (has_next_prep) {
            issue_prep_v(t0_n, v_n);
        }
    }
}

__device__ __forceinline__ void dev_gdp_wy_rec_v8(
    uint32_t bx,
    const uint16_t* __restrict__      d_K,
    const uint16_t* __restrict__      d_Q,
    const uint16_t* __restrict__      d_W,
    const uint16_t* __restrict__      d_U0,
    const uint16_t* __restrict__      d_M_QK,
    const float* __restrict__         d_G,
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ o_norm_w,
    float* __restrict__               d_Z,
    const float* __restrict__         d_ssq_prev,
    float* __restrict__               d_ssq_cur,
    float* __restrict__               S_state,   // [24, 64, 128] FP32 row-major [h, dv, dk]
    __nv_bfloat16* __restrict__       y_out,     // [T, 24 * 64] BF16
    uint32_t T,
    uint32_t sub_t0,
    uint32_t n_chunks_sub,
    uint32_t prev_sub_t0,
    uint32_t prev_sub_T,
    uint32_t qkvz_stride,
    uint32_t pdl_launch_dep,
    const uint32_t* __restrict__ d_ready,
    uint32_t* __restrict__       d_done,
    uint32_t* __restrict__       d_ssq_ready,
    float* __restrict__          d_ssq_buf0,
    float* __restrict__          d_ssq_buf1,
    uint32_t ring_mask,
    uint32_t snap_at_tok = 0u,
    __half* __restrict__         d_S_snap_out = nullptr,
    __half* __restrict__         S_state_fp16 = nullptr,
    uint8_t* __restrict__        y_e4m3_out = nullptr,
    uint32_t* __restrict__       y_sf_T_out = nullptr,
    uint32_t                     y_sf_T_stride = 0u,
    const __nv_bfloat16* __restrict__ d_Zgate = nullptr,
    bool                         y_sf_swiz = false)
{
    using namespace detail_v8;
    extern __shared__ __align__(16) uint8_t smem_raw[];
    RecGdpSmemV8& sm = *reinterpret_cast<RecGdpSmemV8*>(smem_raw);

    const uint32_t v_tile = bx;
    const uint32_t v0     = v_tile * V_TILE;
    const uint32_t h      = blockIdx.y;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t gid    = lane >> 2;
    const uint32_t tid4   = lane & 3u;
    const uint32_t wk     = warp >> 2;
    const uint32_t wv     = warp & 3u;

    const uint32_t c2       = wv * 4u + tid4;
    const uint32_t lv_a     = c2 * 2u;
    const uint32_t lv_b     = lv_a + 1u;
    const uint32_t dv_a     = v0 + lv_a;
    const uint32_t dv_b     = v0 + lv_b;
    const uint32_t k_base_w = wk * 64u;
    const uint32_t ks_off   = wk * 4u;
    const uint32_t swiz_c2  = c2 ^ ((gid & 3u) << 2);

    const uint32_t ep_row  = tid >> 4;
    const uint32_t ep_c2   = tid & 15u;
    const uint32_t ep_swiz = ep_c2 ^ ((ep_row & 3u) << 2);
    const uint32_t V_dim   = H_HEADS * DV;
    const uint64_t l2_ef   = l2_evict_first_policy();
    const uint64_t l2_el   = l2_evict_last_policy();

    const uint32_t ldm_a_row  = lane & 15u;
    const uint32_t ldm_a_c8   = lane >> 4;
    const uint32_t ldm_b_row  = lane & 7u;
    const uint32_t ldm_b_c8   = (lane >> 3) & 1u;
    const uint32_t ldm_b2_row = ((lane >> 4) << 3) | (lane & 7u);
    const uint32_t ldm_b2_c8  = (lane >> 3) & 1u;
    const uint32_t sb_row     = wv * 8u + ldm_b_row;

    auto issue_WQMG = [&](uint32_t c_slot) {
        const uint64_t ch = static_cast<uint64_t>(c_slot) * H_HEADS + h;
        const uint4* src_w = reinterpret_cast<const uint4*>(d_W + ch * (CHUNK_L * DK));
        uint4* dst_w = reinterpret_cast<uint4*>(&sm.W[0][0]);
        #pragma unroll
        for (uint32_t i = 0u; i < 3u; ++i) cp_async_cg_16_hint(dst_w + i * 256u + tid, src_w + i * 256u + tid, 16, l2_el);
        const uint4* src_q = reinterpret_cast<const uint4*>(d_Q + ch * (CHUNK_T * DK));
        cp_async_cg_16_hint(reinterpret_cast<uint4*>(&sm.Q[0][0]) + tid, src_q + tid, 16, l2_el);
        if (tid < 112u) {
            const uint4* src_m = reinterpret_cast<const uint4*>(d_M_QK + ch * (CHUNK_T * L_PAD));
            cp_async_cg_16_hint(reinterpret_cast<uint4*>(&sm.M[0][0]) + tid, src_m + tid, 16, l2_el);
        }
        if (tid < 4u) {
            const uint4* src_g = reinterpret_cast<const uint4*>(d_G + ch * CHUNK_T);
            cp_async_cg_16_hint(reinterpret_cast<uint4*>(&sm.G[0]) + tid, src_g + tid, 16, l2_el);
        }
    };
    auto issue_U0 = [&](uint32_t c_slot) {
        if (tid < 224u) {
            const uint64_t ch = static_cast<uint64_t>(c_slot) * H_HEADS + h;
            const uint4* src_u = reinterpret_cast<const uint4*>(
                d_U0 + (ch * V_TILES + v_tile) * (V_TILE * L_PAD));
            cp_async_cg_16_hint(reinterpret_cast<uint4*>(&sm.U_f16[0][0]) + tid, src_u + tid, 16, l2_ef);
        }
    };
    auto issue_K = [&](uint32_t c_slot) {
        const uint64_t ch = static_cast<uint64_t>(c_slot) * H_HEADS + h;
        const uint4* src = reinterpret_cast<const uint4*>(d_K + ch * (CHUNK_L * DK));
        uint4* dst = reinterpret_cast<uint4*>(&sm.K[0][0]);
        #pragma unroll
        for (uint32_t i = 0u; i < 3u; ++i) cp_async_cg_16_hint(dst + i * 256u + tid, src + i * 256u + tid, 16, l2_el);
    };

    const uint32_t nw_u32 = *reinterpret_cast<const uint32_t*>(o_norm_w + static_cast<uint64_t>(h) * DV + v0 + ep_c2 * 2u);
    const float nw_a = bf16x2_lo_f32(nw_u32);
    const float nw_b = bf16x2_hi_f32(nw_u32);

    const bool ring_mode = (d_ready != nullptr);
    if (!ring_mode && n_chunks_sub > 0u) {
        issue_WQMG(0u);
        cp_async_commit();
        issue_U0(0u);
        cp_async_commit();
        issue_K(0u);
        cp_async_commit();
    }

    const uint32_t sf_k128  = h >> 1;
    const uint32_t sf_sub32 = ((h & 1u) << 1) | v_tile;

    if (!ring_mode && prev_sub_T > 0u) {
        const uint32_t prev_sub_T_pad = (prev_sub_T + 15u) & ~15u;
        #pragma unroll 1
        for (uint32_t r = ep_row; r < prev_sub_T_pad; r += 16u) {
            float ya = 0.0f, yb = 0.0f;
            const bool active = (r < prev_sub_T);
            const uint32_t tok = prev_sub_t0 + r;
            const uint64_t o_off = static_cast<uint64_t>(tok) * V_dim + static_cast<uint64_t>(h) * DV + v0 + ep_c2 * 2u;
            if (active) {
                const uint64_t rh  = static_cast<uint64_t>(r) * H_HEADS + h;
                const float2   ss2 = ld_coh_f2(d_ssq_prev + rh * 2ull);
                const float    inv = rsqrtf((ss2.x + ss2.y) * (1.0f / static_cast<float>(DV)) + NORM_EPS);
                const float2   zv  = ld_coh_f2(d_Z + rh * DV + v0 + ep_c2 * 2u);
                ya = zv.x * inv * nw_a;
                yb = zv.y * inv * nw_b;
                if (y_out != nullptr) {
                    st_cs_u32(y_out + o_off, pack_bf16x2_rn(ya, yb));
                }
            }
            if (y_e4m3_out != nullptr) {
                float amax = active ? fmaxf(fabsf(ya), fabsf(yb)) : 0.0f;
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                if (active) {
                    uint8_t sf = 0u;
                    float inv_s = 0.0f;
                    if (amax > 0.0f) sf = amax_to_ue8m0_div448_v8(amax, inv_s);
                    st_na_u16_hint(y_e4m3_out + o_off, f32x2_to_e4m3x2_v8(ya * inv_s, yb * inv_s), l2_ef);
                    if (ep_c2 == 0u && y_sf_T_out != nullptr) {
                        if (y_sf_swiz) {
                            const uint64_t tile_idx = (static_cast<uint64_t>(tok) >> 7) * 12ull + static_cast<uint64_t>(sf_k128);
                            const uint64_t swiz_off = (tile_idx << 9) + ((tok & 31u) << 4) + (((tok & 127u) >> 5) << 2) + sf_sub32;
                            reinterpret_cast<uint8_t*>(y_sf_T_out)[swiz_off] = sf;
                        } else {
                            reinterpret_cast<uint8_t*>(y_sf_T_out + static_cast<uint64_t>(sf_k128) * y_sf_T_stride + tok)[sf_sub32] = sf;
                        }
                    }
                }
            }
        }
    }

    // Load initial state S[h, dv, dk] (direct FP16 RNE when S_state_fp16 != nullptr, else FP32 S_state)
    float* s_head = (S_state != nullptr) ? (S_state + static_cast<uint64_t>(h) * (DV * DK)) : nullptr;
    float s0[4], s1[4], s2[4], s3[4];
    if (S_state_fp16 != nullptr) {
        const __half* s16_head = S_state_fp16 + static_cast<uint64_t>(h) * (DV * DK);
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t kr0 = k_base_w + ks * 16u + gid;
            const uint32_t kr1 = kr0 + 8u;
            const __half h0 = ld_coh_f16(s16_head + static_cast<uint64_t>(dv_a) * DK + kr0);
            const __half h1 = ld_coh_f16(s16_head + static_cast<uint64_t>(dv_b) * DK + kr0);
            const __half h2 = ld_coh_f16(s16_head + static_cast<uint64_t>(dv_a) * DK + kr1);
            const __half h3 = ld_coh_f16(s16_head + static_cast<uint64_t>(dv_b) * DK + kr1);
            s0[ks] = __half2float(h0);
            s1[ks] = __half2float(h1);
            s2[ks] = __half2float(h2);
            s3[ks] = __half2float(h3);
            sm.S_f16[lv_a][swiz16_c128(lv_a, kr0)] = __half_as_ushort(h0);
            sm.S_f16[lv_b][swiz16_c128(lv_b, kr0)] = __half_as_ushort(h1);
            sm.S_f16[lv_a][swiz16_c128(lv_a, kr1)] = __half_as_ushort(h2);
            sm.S_f16[lv_b][swiz16_c128(lv_b, kr1)] = __half_as_ushort(h3);
        }
    } else {
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t kr0 = k_base_w + ks * 16u + gid;
            const uint32_t kr1 = kr0 + 8u;
            s0[ks] = ld_coh_f32(s_head + static_cast<uint64_t>(dv_a) * DK + kr0);
            s1[ks] = ld_coh_f32(s_head + static_cast<uint64_t>(dv_b) * DK + kr0);
            s2[ks] = ld_coh_f32(s_head + static_cast<uint64_t>(dv_a) * DK + kr1);
            s3[ks] = ld_coh_f32(s_head + static_cast<uint64_t>(dv_b) * DK + kr1);
            sm.S_f16[lv_a][swiz16_c128(lv_a, kr0)] = f32_to_f16_clamped(s0[ks]);
            sm.S_f16[lv_b][swiz16_c128(lv_b, kr0)] = f32_to_f16_clamped(s1[ks]);
            sm.S_f16[lv_a][swiz16_c128(lv_a, kr1)] = f32_to_f16_clamped(s2[ks]);
            sm.S_f16[lv_b][swiz16_c128(lv_b, kr1)] = f32_to_f16_clamped(s3[ks]);
        }
    }

    if (ring_mode && n_chunks_sub > 0u) {
        if (tid == 0u) wait_ge_rlx_then_acq(d_ready + static_cast<uint64_t>(h) * 4ull + 0u, 1u);
        __syncthreads();
        issue_WQMG(0u);
        cp_async_commit();
        issue_U0(0u);
        cp_async_commit();
        issue_K(0u);
        cp_async_commit();
    }

    if (n_chunks_sub > 0u) {
        // Wait ONLY for Group 0 (WQMG); U0 (Group 1) & K (Group 2) overlap with Step 2a!
        cp_async_wait_group2();
        __syncthreads();
    }

    // Ring mode: keep previous chunk's z_buf pair in 2 registers (zero d_Z L2 round-trip on 255/256 chunks!)
    float2 zv_prev = make_float2(0.0f, 0.0f);

    for (uint32_t c = 0u; c < n_chunks_sub; ++c) {
        const uint32_t t0       = sub_t0 + c * CHUNK_T;
        const uint32_t valid    = min(CHUNK_T, T - t0);
        const uint32_t valid3   = valid * 3u;
        const bool     has_next = (c + 1u < n_chunks_sub);

        // Step 2a: Split-K W @ S (reads only sm.S_f16 & sm.W; overlaps with issue_U0 + issue_K!)
        float p0[3] = {0.0f, 0.0f, 0.0f};
        float p1[3] = {0.0f, 0.0f, 0.0f};
        float p2[3] = {0.0f, 0.0f, 0.0f};
        float p3[3] = {0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t k_c8 = (ks_off + ks) * 2u;
            uint32_t b0, b1;
            ldmatrix_x2(b0, b1, &sm.S_f16[sb_row][swiz16_c8(sb_row, k_c8 + ldm_b_c8) << 3]);
            #pragma unroll
            for (uint32_t tm = 0u; tm < 3u; ++tm) {
                const uint32_t ra = tm * 16u + ldm_a_row;
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, &sm.W[ra][swiz16_c8(ra, k_c8 + ldm_a_c8) << 3]);
                mma_m16n8k16_f16_f32(p0[tm], p1[tm], p2[tm], p3[tm], a0, a1, a2, a3, b0, b1);
            }
        }
        if (wk == 1u) {
            #pragma unroll
            for (uint32_t tm = 0u; tm < 3u; ++tm) {
                const uint32_t r0 = tm * 16u + gid, r1 = r0 + 8u;
                sm.u.part_u[r0][swiz_c2] = make_float2(p0[tm], p1[tm]);
                sm.u.part_u[r1][swiz_c2] = make_float2(p2[tm], p3[tm]);
            }
        }
        // Wait for Group 1 (U0) while Group 2 (K) stays in flight!
        cp_async_wait_group1();
        __syncthreads(); // Barrier 1: sm.W dead, sm.U_f16 ready

        // Prefetch z_gate into dead sm.W (100% L2-hot d_Zgate in ring mode -> ZERO DRAM stalls in Rec!)
        if (tid < 64u) {
            const uint32_t gr  = tid >> 2;
            const uint32_t gc8 = tid & 3u;
            if (d_Zgate != nullptr) {
                const uint64_t ch = static_cast<uint64_t>(c & ring_mask) * H_HEADS + h;
                const uint4* src_zg = reinterpret_cast<const uint4*>(d_Zgate) + (ch * 2ull + v_tile) * 64ull;
                cp_async_cg_16_hint(&sm.gate_buf[gr][gc8 * 8u], src_zg + gr * 4u + gc8, 16, l2_ef);
            } else {
                const bool gv = (gr < valid);
                cp_async_cg_16_hint(&sm.gate_buf[gr][gc8 * 8u],
                                    gv ? (qkvz + static_cast<uint64_t>(t0 + gr) * qkvz_stride + 16896u + static_cast<uint64_t>(h) * DV + v0 + gc8 * 8u) : qkvz,
                                    gv ? 16 : 0, l2_ef);
            }
        }
        cp_async_commit();

        // Step 2b: U = U0 - W@S + s_dec_last + s_expG
        if (wk == 0u) {
            #pragma unroll
            for (uint32_t tm = 0u; tm < 3u; ++tm) {
                const uint32_t r0 = tm * 16u + gid, r1 = r0 + 8u;
                float u00 = 0.0f, u01 = 0.0f, u10 = 0.0f, u11 = 0.0f;
                if (r0 < valid3) {
                    const float2 pu0 = sm.u.part_u[r0][swiz_c2];
                    u00 = f16_to_f32(sm.U_f16[lv_a][r0]) - (p0[tm] + pu0.x);
                    u01 = f16_to_f32(sm.U_f16[lv_b][r0]) - (p1[tm] + pu0.y);
                }
                if (r1 < valid3) {
                    const float2 pu1 = sm.u.part_u[r1][swiz_c2];
                    u10 = f16_to_f32(sm.U_f16[lv_a][r1]) - (p2[tm] + pu1.x);
                    u11 = f16_to_f32(sm.U_f16[lv_b][r1]) - (p3[tm] + pu1.y);
                }
                sm.U_f16[lv_a][r0] = f32_to_f16_clamped(u00);
                sm.U_f16[lv_b][r0] = f32_to_f16_clamped(u01);
                sm.U_f16[lv_a][r1] = f32_to_f16_clamped(u10);
                sm.U_f16[lv_b][r1] = f32_to_f16_clamped(u11);
            }
        }
        if (warp == 4u) {
            // 16 expf calls + warp shuffle instead of 48 expf calls (0-ULP bit-exact!)
            const uint32_t last_tr = valid - 1u;
            const float g_last = sm.G[last_tr];
            const float ed_t = (lane < valid) ? expf(g_last - sm.G[lane]) : 0.0f;
            const uint32_t j0 = lane * 2u, j1 = j0 + 1u;
            const uint32_t tr0 = (j0 * 43u) >> 7, tr1 = (j1 * 43u) >> 7;
            const float ed0 = __shfl_sync(0xffffffffu, ed_t, tr0);
            const float ed1 = __shfl_sync(0xffffffffu, ed_t, tr1);
            if (lane < 24u) {
                sm.s_dec_last_h2[lane] = pack_f16x2_rn((j0 < valid3) ? ed0 : 0.0f,
                                                       (j1 < valid3) ? ed1 : 0.0f);
            }
        }
        if (warp == 5u && lane < CHUNK_T) {
            sm.s_expG[lane] = expf(sm.G[lane]);
        }
        if (ring_mode && c > 0u && warp == 6u && lane == 0u) {
            wait_ge_rlx_then_acq(d_ssq_ready + static_cast<uint64_t>(h) * 2ull + (1u - v_tile), c);
        }
        __syncthreads(); // Barrier 2

        if (ring_mode && c > 0u) {
            const float* ssq_p = ((c - 1u) & 1u) ? d_ssq_buf1 : d_ssq_buf0;
            const uint64_t rh  = static_cast<uint64_t>(ep_row) * H_HEADS + h;
            const float2   ss2 = ld_na_f2_hint(ssq_p + rh * 2ull, l2_el);
            const float    inv = rsqrtf((ss2.x + ss2.y) * (1.0f / static_cast<float>(DV)) + NORM_EPS);
            const float2   zv  = zv_prev;
            const float    ya  = zv.x * inv * nw_a;
            const float    yb  = zv.y * inv * nw_b;
            const uint32_t tok = (c - 1u) * CHUNK_T + ep_row;
            const uint64_t o_off = static_cast<uint64_t>(tok) * V_dim + static_cast<uint64_t>(h) * DV + v0 + ep_c2 * 2u;
            if (y_out != nullptr) {
                st_na_u32_hint(y_out + o_off, pack_bf16x2_rn(ya, yb), l2_ef);
            }
            if (y_e4m3_out != nullptr) {
                // 16 lanes (ep_c2 = 0..15) x 2 elems = 32 elems = 1 exact MXFP8 scale block!
                float amax = fmaxf(fabsf(ya), fabsf(yb));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                uint8_t sf = 0u;
                float inv_s = 0.0f;
                if (amax > 0.0f) sf = amax_to_ue8m0_div448_v8(amax, inv_s);
                st_na_u16_hint(y_e4m3_out + o_off, f32x2_to_e4m3x2_v8(ya * inv_s, yb * inv_s), l2_ef);
                if (ep_c2 == 0u && y_sf_T_out != nullptr) {
                    if (y_sf_swiz) {
                        const uint64_t tile_idx = (static_cast<uint64_t>(tok) >> 7) * 12ull + static_cast<uint64_t>(sf_k128);
                        const uint64_t swiz_off = (tile_idx << 9) + ((tok & 31u) << 4) + (((tok & 127u) >> 5) << 2) + sf_sub32;
                        reinterpret_cast<uint8_t*>(y_sf_T_out)[swiz_off] = sf;
                    } else {
                        reinterpret_cast<uint8_t*>(y_sf_T_out + static_cast<uint64_t>(sf_k128) * y_sf_T_stride + tok)[sf_sub32] = sf;
                    }
                }
            }
        }

        // Step 3a: Split-K Q @ S + Split-K M @ U
        float inter0 = 0.0f, inter1 = 0.0f, inter2 = 0.0f, inter3 = 0.0f;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t k_c8 = (ks_off + ks) * 2u;
            uint32_t a0, a1, a2, a3, b0, b1;
            ldmatrix_x4(a0, a1, a2, a3, &sm.Q[ldm_a_row][swiz16_c8(ldm_a_row, k_c8 + ldm_a_c8) << 3]);
            ldmatrix_x2(b0, b1, &sm.S_f16[sb_row][swiz16_c8(sb_row, k_c8 + ldm_b_c8) << 3]);
            mma_m16n8k16_f16_f32(inter0, inter1, inter2, inter3, a0, a1, a2, a3, b0, b1);
        }

        float intra0 = 0.0f, intra1 = 0.0f, intra2 = 0.0f, intra3 = 0.0f;
        if (wk == 0u) {
            #pragma unroll
            for (uint32_t kt = 0u; kt < 2u; ++kt) {
                uint32_t a0, a1, a2, a3, b0, b1;
                ldmatrix_x4(a0, a1, a2, a3, &sm.M[ldm_a_row][(kt * 2u + ldm_a_c8) << 3]);
                ldmatrix_x2(b0, b1, &sm.U_f16[sb_row][(kt * 2u + ldm_b_c8) << 3]);
                mma_m16n8k16_f16_f32(intra0, intra1, intra2, intra3, a0, a1, a2, a3, b0, b1);
            }
        } else {
            uint32_t a0, a1, a2, a3, b0, b1;
            ldmatrix_x4(a0, a1, a2, a3, &sm.M[ldm_a_row][(4u + ldm_a_c8) << 3]);
            ldmatrix_x2(b0, b1, &sm.U_f16[sb_row][(4u + ldm_b_c8) << 3]);
            mma_m16n8k16_f16_f32(intra0, intra1, intra2, intra3, a0, a1, a2, a3, b0, b1);
        }
        if (wk == 1u) {
            const uint32_t r0 = gid, r1 = gid + 8u;
            sm.u.oz.part_o[0][r0][swiz_c2] = make_float2(inter0, inter1);
            sm.u.oz.part_o[0][r1][swiz_c2] = make_float2(inter2, inter3);
            sm.u.oz.part_o[1][r0][swiz_c2] = make_float2(intra0, intra1);
            sm.u.oz.part_o[1][r1][swiz_c2] = make_float2(intra2, intra3);
        }
        cp_async_wait_all();
        __syncthreads(); // Barrier 3
        if (ring_mode && tid == 0u) {
            atomic_add_rel_gpu_u32(d_done + static_cast<uint64_t>(h) * 4ull + (c & ring_mask), 1u);
        }

        // Step 3b: Fused z = bf16(o) * silu(gate) + partial ssq_warp + scale S & U_f16
        if (wk == 0u) {
            const uint32_t r0  = gid, r1 = gid + 8u;
            const float    eg0 = sm.s_expG[r0];
            const float    eg1 = sm.s_expG[r1];
            const float2   pi0 = sm.u.oz.part_o[0][r0][swiz_c2];
            const float2   pi1 = sm.u.oz.part_o[0][r1][swiz_c2];
            const float2   pa0 = sm.u.oz.part_o[1][r0][swiz_c2];
            const float2   pa1 = sm.u.oz.part_o[1][r1][swiz_c2];
            const float o0 = (inter0 + pi0.x) * eg0 + (intra0 + pa0.x);
            const float o1 = (inter1 + pi0.y) * eg0 + (intra1 + pa0.y);
            const float o2 = (inter2 + pi1.x) * eg1 + (intra2 + pa1.x);
            const float o3 = (inter3 + pi1.y) * eg1 + (intra3 + pa1.y);
            float ob0, ob1, ob2, ob3;
            round_bf16x2_to_f32x2(o0, o1, ob0, ob1);
            round_bf16x2_to_f32x2(o2, o3, ob2, ob3);

            const uint32_t g01 = *reinterpret_cast<const uint32_t*>(&sm.gate_buf[r0][lv_a]);
            const uint32_t g23 = *reinterpret_cast<const uint32_t*>(&sm.gate_buf[r1][lv_a]);
            const float z0 = ob0 * fast_silu_f32(bf16x2_lo_f32(g01));
            const float z1 = ob1 * fast_silu_f32(bf16x2_hi_f32(g01));
            const float z2 = ob2 * fast_silu_f32(bf16x2_lo_f32(g23));
            const float z3 = ob3 * fast_silu_f32(bf16x2_hi_f32(g23));

            sm.u.oz.z_buf[r0][swiz_c2] = make_float2(z0, z1);
            sm.u.oz.z_buf[r1][swiz_c2] = make_float2(z2, z3);

            float sq0 = fmaf(z0, z0, z1 * z1);
            float sq1 = fmaf(z2, z2, z3 * z3);
            sq0 += __shfl_xor_sync(0xffffffffu, sq0, 1);
            sq0 += __shfl_xor_sync(0xffffffffu, sq0, 2);
            sq1 += __shfl_xor_sync(0xffffffffu, sq1, 1);
            sq1 += __shfl_xor_sync(0xffffffffu, sq1, 2);
            if (tid4 == 0u) {
                sm.ssq_warp[wv][r0] = sq0;
                sm.ssq_warp[wv][r1] = sq1;
            }
        }

        const float c_dec = sm.s_expG[valid - 1u];
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            s0[ks] *= c_dec; s1[ks] *= c_dec; s2[ks] *= c_dec; s3[ks] *= c_dec;
        }

        {
            const uint32_t lv_p = tid >> 3;
            const uint32_t p_lo = tid & 7u;
            const uint32_t j2   = p_lo * 2u;
            #pragma unroll
            for (uint32_t blk = 0u; blk < 3u; ++blk) {
                const uint32_t j = blk * 16u + j2;
                const __half2 u2 = *reinterpret_cast<const __half2*>(&sm.U_f16[lv_p][j]);
                const __half2 d2 = *reinterpret_cast<const __half2*>(&sm.s_dec_last_h2[blk * 8u + p_lo]);
                *reinterpret_cast<__half2*>(&sm.U_f16[lv_p][j]) = __hmul2(u2, d2);
            }
        }
        if (ring_mode && has_next && tid == 0u) {
            const uint32_t ns  = (c + 1u) & ring_mask;
            const uint32_t nr  = ((c + 1u) >> 2) + 1u;
            const uint32_t rdy = (ld_rlx_gpu_u32(d_ready + static_cast<uint64_t>(h) * 4ull + ns) >= nr) ? 1u : 0u;
            if (rdy) (void)ld_acq_gpu_u32(d_ready + static_cast<uint64_t>(h) * 4ull + ns);
            sm.s_next_ready = rdy;
        }
        __syncthreads(); // Barrier 4

        {
            const uint32_t z_row_base = ring_mode ? 0u : (c * CHUNK_T);
            float* ssq_w = ring_mode ? ((c & 1u) ? d_ssq_buf1 : d_ssq_buf0) : d_ssq_cur;
            if (ring_mode && has_next) {
                zv_prev = sm.u.oz.z_buf[ep_row][ep_swiz];
            } else if (ep_row < valid) {
                const uint64_t rh = static_cast<uint64_t>(z_row_base + ep_row) * H_HEADS + h;
                st_na_f2_hint(d_Z + rh * DV + v0 + ep_c2 * 2u, sm.u.oz.z_buf[ep_row][ep_swiz], l2_el);
            }
            if (tid < valid) {
                const uint64_t rh = static_cast<uint64_t>(z_row_base + tid) * H_HEADS + h;
                const float sv = sm.ssq_warp[0][tid] + sm.ssq_warp[1][tid]
                               + sm.ssq_warp[2][tid] + sm.ssq_warp[3][tid];
                st_na_f32_hint(ssq_w + rh * 2ull + v_tile, sv, l2_el);
            }
            if (ring_mode && warp == 0u) {
                __syncwarp();
                if (lane == 0u) st_rel_gpu_u32(d_ssq_ready + static_cast<uint64_t>(h) * 2ull + v_tile, c + 1u);
            }
        }

        const bool early_wqmg = has_next && (!ring_mode || (sm.s_next_ready != 0u));
        if (early_wqmg) {
            issue_WQMG((c + 1u) & ring_mask);
            cp_async_commit();
        }

        // Step 4: S += K_c^T @ U_dec (12 HMMA/warp)
        #pragma unroll
        for (uint32_t kt = 0u; kt < 3u; ++kt) {
            uint32_t b0, b1;
            ldmatrix_x2(b0, b1, &sm.U_f16[sb_row][(kt * 2u + ldm_b_c8) << 3]);
            const uint32_t rk = kt * 16u + ldm_b2_row;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t k_c8 = (ks_off + ks) * 2u;
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4_trans(a0, a1, a2, a3, &sm.K[rk][swiz16_c8(rk, k_c8 + ldm_b2_c8) << 3]);
                mma_m16n8k16_f16_f32(s0[ks], s1[ks], s2[ks], s3[ks], a0, a1, a2, a3, b0, b1);
            }
        }

        // Wave 5C: In-Flight Mid-Chunk FP16 RNE State Snapshot (0.05 ms overhead, ZERO trunk split!)
        if (d_S_snap_out != nullptr && (t0 + valid) == snap_at_tok) {
            __half* s_snap_head = d_S_snap_out + static_cast<uint64_t>(h) * (DV * DK);
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t kr0 = k_base_w + ks * 16u + gid;
                const uint32_t kr1 = kr0 + 8u;
                s_snap_head[static_cast<uint64_t>(dv_a) * DK + kr0] = __float2half_rn(fminf(fmaxf(s0[ks], -65504.0f), 65504.0f));
                s_snap_head[static_cast<uint64_t>(dv_b) * DK + kr0] = __float2half_rn(fminf(fmaxf(s1[ks], -65504.0f), 65504.0f));
                s_snap_head[static_cast<uint64_t>(dv_a) * DK + kr1] = __float2half_rn(fminf(fmaxf(s2[ks], -65504.0f), 65504.0f));
                s_snap_head[static_cast<uint64_t>(dv_b) * DK + kr1] = __float2half_rn(fminf(fmaxf(s3[ks], -65504.0f), 65504.0f));
            }
        }

        if (has_next) {
            __syncthreads();
            const uint32_t ns = (c + 1u) & ring_mask;
            if (!early_wqmg) {
                if (tid == 0u) {
                    const uint32_t nr = ((c + 1u) >> 2) + 1u;
                    wait_ge_rlx_then_acq(d_ready + static_cast<uint64_t>(h) * 4ull + ns, nr);
                }
                __syncthreads();
                issue_WQMG(ns);
                cp_async_commit();
                issue_U0(ns);
                cp_async_commit();
            } else {
                issue_U0(ns);
                cp_async_commit();
            }
            issue_K(ns);
            cp_async_commit();
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t kr0 = k_base_w + ks * 16u + gid;
                const uint32_t kr1 = kr0 + 8u;
                sm.S_f16[lv_a][swiz16_c128(lv_a, kr0)] = f32_to_f16_clamped(s0[ks]);
                sm.S_f16[lv_b][swiz16_c128(lv_b, kr0)] = f32_to_f16_clamped(s1[ks]);
                sm.S_f16[lv_a][swiz16_c128(lv_a, kr1)] = f32_to_f16_clamped(s2[ks]);
                sm.S_f16[lv_b][swiz16_c128(lv_b, kr1)] = f32_to_f16_clamped(s3[ks]);
            }
            // Wait ONLY for Group 0 (WQMG); U0 (Group 1) & K (Group 2) overlap with next Step 2a!
            cp_async_wait_group2();
            __syncthreads();
        }
    }

    // Ensure all d_Z / d_ssq stores are complete before releasing k_gdp_wy_finish_v8 via PDL!
    __syncthreads();
    pdl_launch_dependents_if(pdl_launch_dep);

    // Store final state S[h, dv, dk] slice ONCE (direct FP16 RNE when S_state_fp16 != nullptr, else FP32 S_state)
    if (S_state_fp16 != nullptr) {
        __half* s16_head = S_state_fp16 + static_cast<uint64_t>(h) * (DV * DK);
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t kr0 = k_base_w + ks * 16u + gid;
            const uint32_t kr1 = kr0 + 8u;
            s16_head[static_cast<uint64_t>(dv_a) * DK + kr0] = __float2half_rn(fminf(fmaxf(s0[ks], -65504.0f), 65504.0f));
            s16_head[static_cast<uint64_t>(dv_b) * DK + kr0] = __float2half_rn(fminf(fmaxf(s1[ks], -65504.0f), 65504.0f));
            s16_head[static_cast<uint64_t>(dv_a) * DK + kr1] = __float2half_rn(fminf(fmaxf(s2[ks], -65504.0f), 65504.0f));
            s16_head[static_cast<uint64_t>(dv_b) * DK + kr1] = __float2half_rn(fminf(fmaxf(s3[ks], -65504.0f), 65504.0f));
        }
    } else if (s_head != nullptr) {
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t kr0 = k_base_w + ks * 16u + gid;
            const uint32_t kr1 = kr0 + 8u;
            s_head[static_cast<uint64_t>(dv_a) * DK + kr0] = s0[ks];
            s_head[static_cast<uint64_t>(dv_b) * DK + kr0] = s1[ks];
            s_head[static_cast<uint64_t>(dv_a) * DK + kr1] = s2[ks];
            s_head[static_cast<uint64_t>(dv_b) * DK + kr1] = s3[ks];
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_gdp_wy_prep_v8(
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ ab,
    const __nv_bfloat16* __restrict__ q_conv_w,
    const __nv_bfloat16* __restrict__ k_conv_w,
    const __nv_bfloat16* __restrict__ v_conv_w,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ conv_q_in,
    const __nv_bfloat16* __restrict__ conv_k_in,
    const __nv_bfloat16* __restrict__ conv_v_in,
    uint16_t* __restrict__ d_K,
    uint16_t* __restrict__ d_Q,
    uint16_t* __restrict__ d_W,
    uint16_t* __restrict__ d_U0,
    uint16_t* __restrict__ d_M_QK,
    float* __restrict__    d_G,
    uint32_t T,
    uint32_t sub_t0,
    uint32_t n_chunks_sub,
    uint32_t chunks_per_cta,
    uint32_t qkvz_stride,
    uint32_t ab_stride,
    uint32_t pdl_mode)
{
    pdl_wait_if(pdl_mode);
    dev_gdp_wy_prep_v8(blockIdx.x, qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias,
                       conv_q_in, conv_k_in, conv_v_in,
                       d_K, d_Q, d_W, d_U0, d_M_QK, d_G,
                       T, sub_t0, n_chunks_sub, chunks_per_cta, qkvz_stride, ab_stride,
                       nullptr, nullptr, 1u, 0xffffffffu);
    pdl_launch_dependents_if(pdl_mode);
}

__global__ void __launch_bounds__(256, 2) k_gdp_wy_rec_v8(
    const uint16_t* __restrict__      d_K,
    const uint16_t* __restrict__      d_Q,
    const uint16_t* __restrict__      d_W,
    const uint16_t* __restrict__      d_U0,
    const uint16_t* __restrict__      d_M_QK,
    const float* __restrict__         d_G,
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ o_norm_w,
    float* __restrict__               d_Z,
    const float* __restrict__         d_ssq_prev,
    float* __restrict__               d_ssq_cur,
    float* __restrict__               S_state,
    __nv_bfloat16* __restrict__       y_out,
    uint32_t T,
    uint32_t sub_t0,
    uint32_t n_chunks_sub,
    uint32_t prev_sub_t0,
    uint32_t prev_sub_T,
    uint32_t qkvz_stride,
    uint32_t pdl_mode,
    uint32_t snap_at_tok = 0u,
    __half* __restrict__ d_S_snap_out = nullptr,
    __half* __restrict__ S_state_fp16 = nullptr,
    uint8_t* __restrict__ y_e4m3_out = nullptr,
    uint32_t* __restrict__ y_sf_T_out = nullptr,
    uint32_t y_sf_T_stride = 0u,
    bool y_sf_swiz = false)
{
    pdl_wait_if(pdl_mode);
    dev_gdp_wy_rec_v8(blockIdx.x, d_K, d_Q, d_W, d_U0, d_M_QK, d_G,
                      qkvz, o_norm_w, d_Z, d_ssq_prev, d_ssq_cur, S_state, y_out,
                      T, sub_t0, n_chunks_sub, prev_sub_t0, prev_sub_T, qkvz_stride, pdl_mode,
                      nullptr, nullptr, nullptr, nullptr, nullptr, 0xffffffffu,
                      snap_at_tok, d_S_snap_out, S_state_fp16, y_e4m3_out, y_sf_T_out, y_sf_T_stride,
                      nullptr, y_sf_swiz);
}

// 96-CTA (dim3(4, 24), 256t) Single-Kernel Persistent L2-Ring WY GDP Prefill!
//   Interleaves bx = 0, 2 (Prep) and bx = 1, 3 (Rec) so every GB10 SM runs 1 Prep + 1 Rec CTA!
//   Single `d_ring_base` pointer derives all 13 L2-ring sub-buffers via compile-time offsets (~22 regs saved!).
__global__ void __launch_bounds__(256, 2) k_gdp_wy_ring_96cta_v8(
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ ab,
    const __nv_bfloat16* __restrict__ q_conv_w,
    const __nv_bfloat16* __restrict__ k_conv_w,
    const __nv_bfloat16* __restrict__ v_conv_w,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ conv_q_in,
    const __nv_bfloat16* __restrict__ conv_k_in,
    const __nv_bfloat16* __restrict__ conv_v_in,
    const __nv_bfloat16* __restrict__ o_norm_w,
    uint8_t* __restrict__             d_ring_base,
    float* __restrict__               S_state,
    __nv_bfloat16* __restrict__       y_out,
    uint32_t T,
    uint32_t total_chunks,
    uint32_t qkvz_stride,
    uint32_t ab_stride,
    uint32_t pdl_mode,
    uint32_t snap_at_tok = 0u,
    __half* __restrict__ d_S_snap_out = nullptr,
    __half* __restrict__ S_state_fp16 = nullptr,
    uint8_t* __restrict__ y_e4m3_out = nullptr,
    uint32_t* __restrict__ y_sf_T_out = nullptr,
    uint32_t y_sf_T_stride = 0u,
    bool y_sf_swiz = false)
{
    uint32_t*      d_ready     = reinterpret_cast<uint32_t*>(d_ring_base + RING_OFF_READY);
    uint32_t*      d_done      = reinterpret_cast<uint32_t*>(d_ring_base + RING_OFF_DONE);
    uint32_t*      d_ssq_ready = reinterpret_cast<uint32_t*>(d_ring_base + RING_OFF_SSQ_READY);
    uint16_t*      d_K         = reinterpret_cast<uint16_t*>(d_ring_base + RING_OFF_K);
    uint16_t*      d_Q         = reinterpret_cast<uint16_t*>(d_ring_base + RING_OFF_Q);
    uint16_t*      d_W         = reinterpret_cast<uint16_t*>(d_ring_base + RING_OFF_W);
    uint16_t*      d_U0        = reinterpret_cast<uint16_t*>(d_ring_base + RING_OFF_U0);
    uint16_t*      d_M_QK      = reinterpret_cast<uint16_t*>(d_ring_base + RING_OFF_M_QK);
    float*         d_G         = reinterpret_cast<float*>(d_ring_base + RING_OFF_G);
    __nv_bfloat16* d_Zgate     = reinterpret_cast<__nv_bfloat16*>(d_ring_base + RING_OFF_ZGATE);
    float*         d_Z         = reinterpret_cast<float*>(d_ring_base + RING_OFF_Z);
    float*         d_ssq_buf0  = reinterpret_cast<float*>(d_ring_base + RING_OFF_SSQ0);
    float*         d_ssq_buf1  = reinterpret_cast<float*>(d_ring_base + RING_OFF_SSQ1);

    pdl_wait_if(pdl_mode);
    if ((blockIdx.x & 1u) == 0u) {
        dev_gdp_wy_prep_v8(blockIdx.x >> 1,
            qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias,
            conv_q_in, conv_k_in, conv_v_in,
            d_K, d_Q, d_W, d_U0, d_M_QK, d_G,
            T, 0u, total_chunks, 1u, qkvz_stride, ab_stride,
            d_ready, d_done, 2u, 3u, d_Zgate);
        __syncthreads();
        pdl_launch_dependents_if(pdl_mode);
    } else {
        dev_gdp_wy_rec_v8(blockIdx.x >> 1,
            d_K, d_Q, d_W, d_U0, d_M_QK, d_G,
            qkvz, o_norm_w, d_Z, d_ssq_buf0, d_ssq_buf0, S_state, y_out,
            T, 0u, total_chunks, 0u, 0u, qkvz_stride, pdl_mode,
            d_ready, d_done, d_ssq_ready, d_ssq_buf0, d_ssq_buf1, 3u,
            snap_at_tok, d_S_snap_out, S_state_fp16, y_e4m3_out, y_sf_T_out, y_sf_T_stride,
            d_Zgate, y_sf_swiz);
    }
}

// Fused epilogue kernel: updates spark.cu conv_q/k/v states (last 3 tokens of qkvz),
// flushes final chunk's L2-hot d_Z + d_ssq -> y_out (and/or fused MXFP8 y_e4m3_out + y_sf_T_out),
// resets ring d_flags, and issues discard.global.L2 on dead ring scratch!
__global__ void __launch_bounds__(256) k_gdp_wy_finish_v8(
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ o_norm_w,
    const float* __restrict__         d_Z,
    const float* __restrict__         d_ssq_last,
    __nv_bfloat16* __restrict__       conv_q_out, // [24, 3, 128]
    __nv_bfloat16* __restrict__       conv_k_out, // [24, 3, 3, 128]
    __nv_bfloat16* __restrict__       conv_v_out, // [24, 3, 3, 64]
    __nv_bfloat16* __restrict__       y_out,      // [T, 24 * 64] (nullable when y_e4m3_out != nullptr)
    uint32_t T,
    uint32_t last_sub_t0,
    uint32_t last_sub_T,
    uint32_t qkvz_stride,
    uint32_t conv_blocks,
    uint32_t pdl_mode,
    uint32_t* __restrict__ d_flags,
    uint32_t n_flags,
    const uint8_t* __restrict__ discard_ptr,
    size_t discard_lines,
    uint32_t snap_at_tok = 0u,
    __nv_bfloat16* __restrict__ conv_q_snap = nullptr,
    __nv_bfloat16* __restrict__ conv_k_snap = nullptr,
    __nv_bfloat16* __restrict__ conv_v_snap = nullptr,
    uint8_t* __restrict__ y_e4m3_out = nullptr,
    uint32_t* __restrict__ y_sf_T_out = nullptr,
    uint32_t y_sf_T_stride = 0u,
    bool y_sf_swiz = false)
{
    using namespace detail_v8;
    constexpr uint32_t V_dim = H_HEADS * DV; // 1536
    const uint64_t l2_ef = l2_evict_first_policy();

    if (blockIdx.x < conv_blocks) {
        pdl_wait_if(pdl_mode);
        if (d_flags != nullptr && blockIdx.x == 0u) {
            for (uint32_t i = threadIdx.x; i < n_flags; i += blockDim.x) d_flags[i] = 0u;
        }
        // Zero any trailing scale padding rows [T .. eff_end) across all 12 k128 blocks
        if (blockIdx.x == 0u && y_sf_T_out != nullptr) {
            const uint32_t pad_end = y_sf_swiz ? ((y_sf_T_stride + 127u) & ~127u) : y_sf_T_stride;
            if (pad_end > T) {
                const uint32_t pad_cols  = pad_end - T;
                const uint32_t total_pad = (V_dim >> 7) * pad_cols;
                for (uint32_t idx = threadIdx.x; idx < total_pad; idx += blockDim.x) {
                    const uint32_t k128 = idx / pad_cols;
                    const uint32_t row  = T + (idx - k128 * pad_cols);
                    if (y_sf_swiz) {
                        const uint64_t tile_idx = (static_cast<uint64_t>(row) >> 7) * 12ull + static_cast<uint64_t>(k128);
                        const uint64_t swiz_off = (tile_idx << 9) + ((row & 31u) << 4) + (((row & 127u) >> 5) << 2);
                        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(y_sf_T_out) + swiz_off) = 0u;
                    } else {
                        y_sf_T_out[static_cast<uint64_t>(k128) * y_sf_T_stride + row] = 0u;
                    }
                }
            }
        }
        // Total channels = 3072 (Q) + 9216 (K) + 4608 (V) = 16896 BF16 = 2112 uint4s (8 BF16 each)
        const uint32_t idx4 = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx4 < 2112u) {
            auto copy_conv_at = [&](uint32_t end_tok,
                                    __nv_bfloat16* cq,
                                    __nv_bfloat16* ck,
                                    __nv_bfloat16* cv) {
                #pragma unroll
                for (uint32_t s = 0u; s < 3u; ++s) {
                    const uint64_t row_off = static_cast<uint64_t>(end_tok - 3u + s) * qkvz_stride;
                    if (idx4 < 384u) {
                        if (cq != nullptr) {
                            const uint32_t h    = idx4 >> 4;
                            const uint32_t off4 = idx4 & 15u;
                            const uint4 v = ld_coh_u4(reinterpret_cast<const uint4*>(qkvz + row_off + h * 128u) + off4);
                            reinterpret_cast<uint4*>(cq + (h * 3u + s) * 128u)[off4] = v;
                        }
                    } else if (idx4 < 1536u) {
                        if (ck != nullptr) {
                            const uint32_t k4   = idx4 - 384u;
                            const uint32_t h    = k4 / 48u;
                            const uint32_t off4 = k4 - h * 48u;
                            const uint4 v = ld_coh_u4(reinterpret_cast<const uint4*>(qkvz + row_off + 3072u + h * 384u) + off4);
                            reinterpret_cast<uint4*>(ck + (h * 3u + s) * 384u)[off4] = v;
                        }
                    } else {
                        if (cv != nullptr) {
                            const uint32_t v4   = idx4 - 1536u;
                            const uint32_t h    = v4 / 24u;
                            const uint32_t off4 = v4 - h * 24u;
                            const uint4 v = ld_coh_u4(reinterpret_cast<const uint4*>(qkvz + row_off + 12288u + h * 192u) + off4);
                            reinterpret_cast<uint4*>(cv + (h * 3u + s) * 192u)[off4] = v;
                        }
                    }
                }
            };

            copy_conv_at(T, conv_q_out, conv_k_out, conv_v_out);

            // Wave 5C: In-Flight Mid-Chunk Conv State Snapshot at exact `snap_at_tok` (0 extra launches!)
            if (snap_at_tok >= 3u && snap_at_tok <= T &&
                (conv_q_snap != nullptr || conv_k_snap != nullptr || conv_v_snap != nullptr)) {
                copy_conv_at(snap_at_tok, conv_q_snap, conv_k_snap, conv_v_snap);
            }
        }
    } else {
        // 16 (row, head) pairs per 256-thread block -> 16 threads/head -> 4 channels/thread
        // Lanes 0..7 = v_tile 0 (32 elems = 1 MXFP8 block), lanes 8..15 = v_tile 1 (32 elems = 1 MXFP8 block)
        const uint32_t row_id = (blockIdx.x - conv_blocks) * 16u + (threadIdx.x >> 4);
        const uint32_t lane16 = threadIdx.x & 15u;
        const uint32_t total  = last_sub_T * H_HEADS;
        const bool     active = (row_id < total);
        uint2 nw4 = make_uint2(0u, 0u);
        uint32_t r = 0u, h = 0u, c4 = 0u;
        if (active) {
            r  = row_id / H_HEADS;
            h  = row_id - r * H_HEADS;
            c4 = lane16 * 4u;
            nw4 = __ldg(reinterpret_cast<const uint2*>(o_norm_w + static_cast<uint64_t>(h) * DV + c4));
        }
        pdl_wait_if(pdl_mode);
        float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
        uint32_t tok = 0u;
        uint64_t o_off = 0ull;
        if (active) {
            const float2 ss2 = ld_coh_f2(d_ssq_last + static_cast<uint64_t>(row_id) * 2ull);
            const float  inv = rsqrtf((ss2.x + ss2.y) * (1.0f / static_cast<float>(DV)) + NORM_EPS);
            const float4 z4  = ld_coh_f4(d_Z + static_cast<uint64_t>(row_id) * DV + c4);
            y0 = z4.x * inv * bf16x2_lo_f32(nw4.x);
            y1 = z4.y * inv * bf16x2_hi_f32(nw4.x);
            y2 = z4.z * inv * bf16x2_lo_f32(nw4.y);
            y3 = z4.w * inv * bf16x2_hi_f32(nw4.y);
            tok   = last_sub_t0 + r;
            o_off = static_cast<uint64_t>(tok) * V_dim + static_cast<uint64_t>(h) * DV + c4;
            if (y_out != nullptr) {
                const uint2 out4 = make_uint2(pack_bf16x2_rn(y0, y1), pack_bf16x2_rn(y2, y3));
                *reinterpret_cast<uint2*>(y_out + o_off) = out4;
            }
        }
        if (y_e4m3_out != nullptr) {
            // Convergent 8-lane butterfly reduction across each 32-elem v_tile block
            float amax = active ? fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))) : 0.0f;
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            if (active) {
                uint8_t sf = 0u;
                float inv_s = 0.0f;
                if (amax > 0.0f) sf = amax_to_ue8m0_div448_v8(amax, inv_s);
                st_na_u32_hint(y_e4m3_out + o_off, f32x4_to_e4m3x4_v8(y0 * inv_s, y1 * inv_s, y2 * inv_s, y3 * inv_s), l2_ef);
                if ((lane16 & 7u) == 0u && y_sf_T_out != nullptr) {
                    const uint32_t v_tile = lane16 >> 3;
                    const uint32_t k128   = h >> 1;
                    const uint32_t sub32  = ((h & 1u) << 1) | v_tile;
                    if (y_sf_swiz) {
                        const uint64_t tile_idx = (static_cast<uint64_t>(tok) >> 7) * 12ull + static_cast<uint64_t>(k128);
                        const uint64_t swiz_off = (tile_idx << 9) + ((tok & 31u) << 4) + (((tok & 127u) >> 5) << 2) + sub32;
                        reinterpret_cast<uint8_t*>(y_sf_T_out)[swiz_off] = sf;
                    } else {
                        reinterpret_cast<uint8_t*>(y_sf_T_out + static_cast<uint64_t>(k128) * y_sf_T_stride + tok)[sub32] = sf;
                    }
                }
            }
        }
    }

    const size_t gtid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t gstr = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = gtid; idx < discard_lines; idx += gstr) {
        l2_discard_128b(discard_ptr + (idx << 7));
    }
    pdl_launch_dependents_if(pdl_mode);
}

// RAII process-global 3.56 MiB L2-Ring scratch buffer (zero leaks on exit!)
struct GdpWyRingScratchV8 {
    std::mutex mu;
    uint8_t*   d_buf     = nullptr;
    size_t     cap_bytes = 0u;
    int        attr_dev  = -1;
    bool       attr_ok   = false;
    int        num_sms   = 0;
    int        occ_r     = 0;

    ~GdpWyRingScratchV8() {
        release();
    }

    static size_t align256(size_t n) {
        return (n + 255u) & ~size_t(255u);
    }

    void release() {
        std::lock_guard<std::mutex> lk(mu);
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaErrorCudartUnloading) {
            d_buf = nullptr;
            cap_bytes = 0u;
            return;
        }
        if (d_buf != nullptr) {
            cudaDeviceSynchronize();
            cudaFree(d_buf);
            d_buf = nullptr;
            cap_bytes = 0u;
        }
    }

    bool ensure_attrs_locked(int dev) {
        if (attr_dev == dev) return attr_ok;
        bool ok = true;
        cudaFuncSetAttribute(k_gdp_wy_prep_v8, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(k_gdp_wy_rec_v8,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(k_gdp_wy_ring_96cta_v8, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        ok = ok && (cudaFuncSetAttribute(k_gdp_wy_prep_v8, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(PrepGdpSmemV8))) == cudaSuccess);
        ok = ok && (cudaFuncSetAttribute(k_gdp_wy_rec_v8,  cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(RecGdpSmemV8))) == cudaSuccess);
        ok = ok && (cudaFuncSetAttribute(k_gdp_wy_ring_96cta_v8, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(RING_SMEM_BYTES)) == cudaSuccess);
        num_sms = 0;
        occ_r   = 0;
        cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_r, k_gdp_wy_ring_96cta_v8, 256, RING_SMEM_BYTES);
        if (std::getenv("SPARK_GDP_RING_DEBUG") != nullptr) {
            std::fprintf(stderr,
                "[gdp_wy_v8] num_sms=%d occ_r=%d ring_smem=%zu prep_smem=%zu rec_smem=%zu ring_bytes=%zu attr_ok=%d\n",
                num_sms, occ_r, RING_SMEM_BYTES, sizeof(PrepGdpSmemV8), sizeof(RecGdpSmemV8), RING_TOTAL_BYTES, ok ? 1 : 0);
        }
        attr_ok  = ok;
        attr_dev = dev;
        return ok;
    }

    bool ensure_buf_locked(size_t need_bytes, cudaStream_t stream) {
        if (d_buf != nullptr && cap_bytes >= need_bytes) return true;
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
            return false;
        }
        if (d_buf != nullptr) {
            cudaStreamSynchronize(stream);
            cudaFree(d_buf);
            d_buf = nullptr;
            cap_bytes = 0u;
        }
        if (cudaMalloc(&d_buf, need_bytes) != cudaSuccess) {
            d_buf = nullptr;
            cap_bytes = 0u;
            return false;
        }
        cudaMemset(d_buf, 0, need_bytes);
        cap_bytes = need_bytes;
        return true;
    }
};

inline GdpWyRingScratchV8& get_wy_ring_scratch_v8() {
    static GdpWyRingScratchV8 s_scratch;
    return s_scratch;
}

} // namespace detail_wy_v8

// Host launcher: 96-CTA 3.56 MiB L2-Ring WY GDP Prefill (exact Mistral 5 Nano math!).
//   - T >= 64: Single-kernel 96-CTA persistent L2-ring (dim3(4, 24), 256t, 3.56 MiB scratch)
//              + fused epilogue (conv update + final chunk RMSNormGated + L2 discard).
//   - 16 <= T < 64: 2-stage Prep + Rec + fused epilogue.
//   - 1 <= T < 16:  48-CTA decode fallback.
inline cudaError_t launch_gdp_prefill_96cta_wy(
    const __nv_bfloat16* qkvz,
    const __nv_bfloat16* ab,
    const __nv_bfloat16* q_conv_w,
    const __nv_bfloat16* k_conv_w,
    const __nv_bfloat16* v_conv_w,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    const __nv_bfloat16* o_norm_w,
    float*               S_state,
    __nv_bfloat16*       conv_q,
    __nv_bfloat16*       conv_k,
    __nv_bfloat16*       conv_v,
    __nv_bfloat16*       y_out,
    int                  T,
    bool                 enable_pdl = true,
    cudaStream_t         stream = nullptr,
    int                  qkvz_stride = 18432,
    int                  ab_stride = 96,
    int                  snap_at_tok = -1,
    __half*              d_S_snap_out = nullptr,
    __nv_bfloat16*       d_conv_q_snap = nullptr,
    __nv_bfloat16*       d_conv_k_snap = nullptr,
    __nv_bfloat16*       d_conv_v_snap = nullptr,
    bool                 allow_ring = true,
    __half*              S_state_fp16 = nullptr,
    uint8_t*             y_e4m3_out = nullptr,
    uint32_t*            y_sf_T_out = nullptr,
    int                  y_sf_T_stride = 0,
    bool                 y_sf_swiz = false)
{
    using namespace detail_v8;
    using namespace detail_wy_v8;

    if (T <= 0) return cudaSuccess;
    const bool direct_ext = (S_state_fp16 != nullptr) || (y_e4m3_out != nullptr);
    const bool use_decode_fallback =
        (T < 3) ||
        (!direct_ext && T < static_cast<int>(CHUNK_T)) ||
        (qkvz_stride & 7) != 0 ||
        ((reinterpret_cast<uintptr_t>(qkvz) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(q_conv_w) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(k_conv_w) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(v_conv_w) & 15u) != 0u);
    if (use_decode_fallback) {
        return launch_gdp_decode_48cta_pingpong(
            qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias, o_norm_w,
            S_state, conv_q, conv_k, conv_v,
            S_state, conv_q, conv_k, conv_v,
            y_out, T, 0u, nullptr, enable_pdl, stream, qkvz_stride, ab_stride);
    }

    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return err;

    GdpWyRingScratchV8& scratch = get_wy_ring_scratch_v8();
    std::lock_guard<std::mutex> lk(scratch.mu);
    if (!scratch.ensure_attrs_locked(dev)) {
        return launch_gdp_decode_48cta_pingpong(
            qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias, o_norm_w,
            S_state, conv_q, conv_k, conv_v,
            S_state, conv_q, conv_k, conv_v,
            y_out, T, 0u, nullptr, enable_pdl, stream, qkvz_stride, ab_stride);
    }

    const uint32_t uT              = static_cast<uint32_t>(T);
    const uint32_t total_chunks    = (uT + CHUNK_T - 1u) >> 4;
    const int      num_sms         = scratch.num_sms;
    const int      occ_r           = scratch.occ_r;
    const uint32_t eff_y_sf_stride = static_cast<uint32_t>((y_sf_T_stride >= T) ? y_sf_T_stride : T);

    // Deadlock-free guarantee: ALL 96 CTAs (4 * 24) MUST be co-resident on the GPU!
    // When running under dual-stream overlap (allow_ring == false), use non-persistent 2-stage prep+rec (48 CTAs, zero spin-wait)!
    const bool use_ring = allow_ring && (total_chunks >= 4u) && (occ_r >= 2) &&
                          (static_cast<uint32_t>(num_sms) * static_cast<uint32_t>(occ_r) >= 4u * H_HEADS);

    const uint32_t max_sub_chunks = RING_SLOTS;
    const uint32_t sub_T_max      = max_sub_chunks * CHUNK_T; // 64
    const size_t   z_rows         = use_ring ? CHUNK_T : sub_T_max;
    const size_t   sz_Z           = GdpWyRingScratchV8::align256(z_rows * H_HEADS * DV * sizeof(float));
    const size_t   sz_ssq         = GdpWyRingScratchV8::align256(z_rows * H_HEADS * 2u * sizeof(float));
    const size_t   slot_bytes     = RING_SLOT_BYTES;
    const size_t   total_bytes    = use_ring ? RING_TOTAL_BYTES
                                             : (RING_SZ_FLAGS + slot_bytes + sz_Z + 2u * sz_ssq);

    if (!scratch.ensure_buf_locked(total_bytes, stream)) return cudaErrorMemoryAllocation;

    uint32_t* d_flags    = reinterpret_cast<uint32_t*>(scratch.d_buf);
    uint8_t*  slots_base = scratch.d_buf + RING_OFF_K;
    float*    d_Z        = reinterpret_cast<float*>(scratch.d_buf + RING_OFF_Z);
    float*    d_ssq[2]   = {
        reinterpret_cast<float*>(scratch.d_buf + RING_OFF_Z + sz_Z),
        reinterpret_cast<float*>(scratch.d_buf + RING_OFF_Z + sz_Z + sz_ssq)
    };

    uint16_t* d_K    = reinterpret_cast<uint16_t*>(scratch.d_buf + RING_OFF_K);
    uint16_t* d_Q    = reinterpret_cast<uint16_t*>(scratch.d_buf + RING_OFF_Q);
    uint16_t* d_W    = reinterpret_cast<uint16_t*>(scratch.d_buf + RING_OFF_W);
    uint16_t* d_U0   = reinterpret_cast<uint16_t*>(scratch.d_buf + RING_OFF_U0);
    uint16_t* d_M_QK = reinterpret_cast<uint16_t*>(scratch.d_buf + RING_OFF_M_QK);
    float*    d_G    = reinterpret_cast<float*>(scratch.d_buf + RING_OFF_G);

    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    const uint32_t u_snap_tok = (snap_at_tok > 0 && snap_at_tok <= T) ? static_cast<uint32_t>(snap_at_tok) : 0u;
    __half* const  eff_S_snap = (u_snap_tok > 0u) ? d_S_snap_out : nullptr;
    uint32_t last_sub_t0 = 0u;
    uint32_t last_sub_T  = 0u;
    const float* d_ssq_last = d_ssq[0];

    if (use_ring) {
        err = launch_pdl(enable_pdl,
            dim3(4u, H_HEADS), dim3(256u), RING_SMEM_BYTES, stream,
            k_gdp_wy_ring_96cta_v8,
            qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias,
            conv_q, conv_k, conv_v, o_norm_w,
            scratch.d_buf, S_state, y_out,
            uT, total_chunks,
            static_cast<uint32_t>(qkvz_stride), static_cast<uint32_t>(ab_stride),
            pdl_mode, u_snap_tok, eff_S_snap,
            S_state_fp16, y_e4m3_out, y_sf_T_out, eff_y_sf_stride, y_sf_swiz);
        if (err != cudaSuccess) return err;

        last_sub_t0 = (total_chunks - 1u) * CHUNK_T;
        last_sub_T  = uT - last_sub_t0;
        d_ssq_last  = d_ssq[(total_chunks - 1u) & 1u];
    } else {
        const uint32_t n_sub = (uT + sub_T_max - 1u) / sub_T_max;
        uint32_t prev_t0 = 0u, prev_T = 0u;
        for (uint32_t sb = 0u; sb < n_sub; ++sb) {
            const uint32_t sub_t0       = sb * sub_T_max;
            const uint32_t sub_T        = std::min(sub_T_max, uT - sub_t0);
            const uint32_t n_chunks_sub = (sub_T + CHUNK_T - 1u) >> 4;
            const uint32_t chunks_per_cta = 2u;
            const uint32_t prep_gx      = (n_chunks_sub + chunks_per_cta - 1u) / chunks_per_cta;

            err = launch_pdl(enable_pdl,
                dim3(prep_gx, H_HEADS), dim3(256u), sizeof(PrepGdpSmemV8), stream,
                k_gdp_wy_prep_v8,
                qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias,
                conv_q, conv_k, conv_v,
                d_K, d_Q, d_W, d_U0, d_M_QK, d_G,
                uT, sub_t0, n_chunks_sub, chunks_per_cta,
                static_cast<uint32_t>(qkvz_stride), static_cast<uint32_t>(ab_stride),
                pdl_mode);
            if (err != cudaSuccess) return err;

            const float* d_ssq_prev = d_ssq[(sb ^ 1u) & 1u];
            float*       d_ssq_cur  = d_ssq[sb & 1u];
            err = launch_pdl(enable_pdl,
                dim3(V_TILES, H_HEADS), dim3(256u), sizeof(RecGdpSmemV8), stream,
                k_gdp_wy_rec_v8,
                d_K, d_Q, d_W, d_U0, d_M_QK, d_G,
                qkvz, o_norm_w, d_Z, d_ssq_prev, d_ssq_cur, S_state, y_out,
                uT, sub_t0, n_chunks_sub, prev_t0, prev_T,
                static_cast<uint32_t>(qkvz_stride), pdl_mode,
                u_snap_tok, eff_S_snap,
                S_state_fp16, y_e4m3_out, y_sf_T_out, eff_y_sf_stride, y_sf_swiz);
            if (err != cudaSuccess) return err;

            prev_t0 = sub_t0;
            prev_T  = sub_T;
        }
        last_sub_t0 = prev_t0;
        last_sub_T  = prev_T;
        d_ssq_last  = d_ssq[(n_sub - 1u) & 1u];
    }

    // 2112 uint4s for conv_q/k/v => 9 blocks of 256 threads
    const uint32_t conv_blocks = (2112u + 255u) / 256u;
    const uint32_t norm_blocks = (last_sub_T * H_HEADS + 15u) >> 4;
    const size_t   n_lines     = slot_bytes >> 7;
    return launch_pdl(enable_pdl,
        dim3(conv_blocks + norm_blocks), dim3(256u), 0u, stream,
        k_gdp_wy_finish_v8,
        qkvz, o_norm_w, d_Z, d_ssq_last,
        conv_q, conv_k, conv_v, y_out,
        uT, last_sub_t0, last_sub_T,
        static_cast<uint32_t>(qkvz_stride), conv_blocks, pdl_mode,
        use_ring ? d_flags : nullptr, RING_N_FLAGS, slots_base, n_lines,
        u_snap_tok, d_conv_q_snap, d_conv_k_snap, d_conv_v_snap,
        y_e4m3_out, y_sf_T_out, eff_y_sf_stride, y_sf_swiz);
}

// ============================================================================
// 4. CUDA 13 Hardware Conditional WHILE Confidence-Gated Draft Controller
//    Verified on Spark GB10 CUDA 13.0:
//      - cudaGraphConditionalHandleCreate(&h, g, 1, cudaGraphCondAssignDefault)
//      - cudaGraphAddNode(&condNode, g, deps, nullptr, numDeps, &np) (6-arg!)
//      - Zero-host-sync dynamic K = 1..7 drafting inside ONE CUDA Graph!
// ============================================================================

struct WhileDraftState {
    int32_t step_idx;     // In/out step counter (reset to 0 before WHILE starts)
    int32_t actual_k;     // Out: total draft tokens generated in this round (1..max_k_draft)
    int32_t mtp_pos_cur;  // In/out: current MTP/KV sequence position (incremented each step)
    int32_t max_k_draft;  // Max draft steps (1..7)
    float   conf_thresh;  // Confidence threshold (continue while p_top1 >= conf_thresh && next < max_k)
    float   last_p_top1;  // Diagnostic: last observed Top-1 draft confidence
};

// Optional pre-loop 1-warp initializer kernel (runs before the WHILE node inside root_graph)
__global__ void k_while_draft_init(
    cudaGraphConditionalHandle handle,
    int32_t* __restrict__ d_step_idx,
    int32_t* __restrict__ d_actual_k,
    int32_t* __restrict__ d_mtp_pos_cur,
    const int32_t* __restrict__ d_start_pos_opt, // if non-null, initializes *d_mtp_pos_cur = *d_start_pos_opt
    int32_t max_k_draft)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (d_step_idx != nullptr) *d_step_idx = 0;
        if (d_actual_k != nullptr) *d_actual_k = 0;
        if (d_mtp_pos_cur != nullptr && d_start_pos_opt != nullptr) {
            *d_mtp_pos_cur = *d_start_pos_opt;
        }
        cudaGraphSetConditional(handle, (max_k_draft > 0) ? 1u : 0u);
    }
}

// 1-warp device-side WHILE loop confidence gate kernel (runs at the tail of each draft step inside body_graph).
//   - Tracks step_idx (0 -> 1 -> ... -> max_k_draft)
//   - Checks Top-1 draft confidence p_top1 >= conf_thresh and next_step < max_k_draft
//   - Records d_actual_k = next_step
//   - Updates d_mtp_pos_cur += 1
//   - Calls cudaGraphSetConditional(handle, keep_going ? 1u : 0u)
__global__ void k_while_draft_gate(
    cudaGraphConditionalHandle handle,
    const float* __restrict__  d_p_top1,      // Top-1 prob (scalar d_p_top1[0], or d_p_top1[cur_step] if indexed_prob)
    int32_t* __restrict__      d_step_idx,    // In/out: current step index (0-based)
    int32_t* __restrict__      d_actual_k,    // Out: completed draft steps (1..max_k_draft)
    int32_t* __restrict__      d_mtp_pos_cur, // In/out: current MTP position (incremented by 1)
    int32_t                    max_k_draft,   // Upper bound (e.g. 1..7)
    float                      conf_thresh,   // Continue drafting while p_top1 >= conf_thresh
    bool                       indexed_prob = false)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const int32_t cur_step  = *d_step_idx;
        const float   p_top1    = indexed_prob ? d_p_top1[cur_step] : d_p_top1[0];
        const int32_t next_step = cur_step + 1;
        *d_step_idx = next_step;
        if (d_actual_k != nullptr)    *d_actual_k = next_step;
        if (d_mtp_pos_cur != nullptr) *d_mtp_pos_cur = (*d_mtp_pos_cur) + 1;

        const bool keep_going = (next_step < max_k_draft) && (p_top1 >= conf_thresh);
        cudaGraphSetConditional(handle, keep_going ? 1u : 0u);
    }
}

// Dynamic-parameter overload reading max_k_draft and conf_thresh from device WhileDraftState
// (allows changing K or threshold between launches with ZERO graph re-capture!).
__global__ void k_while_draft_gate_state(
    cudaGraphConditionalHandle handle,
    const float* __restrict__  d_p_top1,
    WhileDraftState* __restrict__ d_state,
    bool indexed_prob = false)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const int32_t cur_step  = d_state->step_idx;
        const float   p_top1    = indexed_prob ? d_p_top1[cur_step] : d_p_top1[0];
        const int32_t next_step = cur_step + 1;
        d_state->step_idx    = next_step;
        d_state->actual_k    = next_step;
        d_state->mtp_pos_cur = d_state->mtp_pos_cur + 1;
        d_state->last_p_top1 = p_top1;

        const bool keep_going = (next_step < d_state->max_k_draft) && (p_top1 >= d_state->conf_thresh);
        cudaGraphSetConditional(handle, keep_going ? 1u : 0u);
    }
}

// RAII CUDA 13 Hardware Conditional WHILE Graph Controller
class Cuda13WhileController {
public:
    Cuda13WhileController() = default;
    ~Cuda13WhileController() { destroy(); }

    Cuda13WhileController(const Cuda13WhileController&) = delete;
    Cuda13WhileController& operator=(const Cuda13WhileController&) = delete;

    Cuda13WhileController(Cuda13WhileController&& other) noexcept {
        move_from(std::move(other));
    }
    Cuda13WhileController& operator=(Cuda13WhileController&& other) noexcept {
        if (this != &other) {
            destroy();
            move_from(std::move(other));
        }
        return *this;
    }

    // Create root graph + conditional WHILE handle + WHILE node (CUDA 13.0 6-arg cudaGraphAddNode).
    // Optionally attaches pre-loop dependency nodes via pre_node (if added earlier).
    cudaError_t create(unsigned int default_launch_value = 1u) {
        destroy();
        cudaError_t err = cudaGraphCreate(&root_graph_, 0);
        if (err != cudaSuccess) return err;

        err = cudaGraphConditionalHandleCreate(
            &handle_, root_graph_, default_launch_value, cudaGraphCondAssignDefault);
        if (err != cudaSuccess) {
            destroy();
            return err;
        }

        cudaGraphNodeParams np{};
        np.type               = cudaGraphNodeTypeConditional;
        np.conditional.handle = handle_;
        np.conditional.type   = cudaGraphCondTypeWhile;
        np.conditional.size   = 1;

        err = cudaGraphAddNode(&cond_node_, root_graph_, nullptr, nullptr, 0, &np);
        if (err != cudaSuccess) {
            destroy();
            return err;
        }
        body_graph_ = np.conditional.phGraph_out[0];
        return cudaSuccess;
    }

    // Create root graph with an automatic pre-loop reset kernel node before the WHILE node,
    // so every launch(stream) cleanly resets step_idx=0, actual_k=0, mtp_pos_cur=*d_start_pos_opt!
    cudaError_t create_with_init(
        int32_t* d_step_idx,
        int32_t* d_actual_k,
        int32_t* d_mtp_pos_cur,
        const int32_t* d_start_pos_opt,
        int32_t max_k_draft)
    {
        destroy();
        cudaError_t err = cudaGraphCreate(&root_graph_, 0);
        if (err != cudaSuccess) return err;

        err = cudaGraphConditionalHandleCreate(
            &handle_, root_graph_, 1u, cudaGraphCondAssignDefault);
        if (err != cudaSuccess) {
            destroy();
            return err;
        }

        void* init_args[] = {
            &handle_, &d_step_idx, &d_actual_k, &d_mtp_pos_cur, &d_start_pos_opt, &max_k_draft
        };
        cudaKernelNodeParams kp{};
        kp.func           = reinterpret_cast<void*>(k_while_draft_init);
        kp.gridDim        = dim3(1u);
        kp.blockDim       = dim3(32u);
        kp.sharedMemBytes = 0u;
        kp.kernelParams   = init_args;
        kp.extra          = nullptr;

        cudaGraphNode_t init_node = nullptr;
        err = cudaGraphAddKernelNode(&init_node, root_graph_, nullptr, 0, &kp);
        if (err != cudaSuccess) {
            destroy();
            return err;
        }

        cudaGraphNodeParams np{};
        np.type               = cudaGraphNodeTypeConditional;
        np.conditional.handle = handle_;
        np.conditional.type   = cudaGraphCondTypeWhile;
        np.conditional.size   = 1;

        err = cudaGraphAddNode(&cond_node_, root_graph_, &init_node, nullptr, 1, &np);
        if (err != cudaSuccess) {
            destroy();
            return err;
        }
        body_graph_ = np.conditional.phGraph_out[0];
        return cudaSuccess;
    }

    // Stream-capture kernels directly into body_graph_ (call k_while_draft_gate as the final kernel!).
    cudaError_t begin_body_capture(cudaStream_t stream) {
        if (!body_graph_) return cudaErrorInvalidValue;
        return cudaStreamBeginCaptureToGraph(
            stream, body_graph_, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal);
    }

    cudaError_t end_body_capture(cudaStream_t stream) {
        cudaGraph_t out_g = nullptr;
        cudaError_t err = cudaStreamEndCapture(stream, &out_g);
        if (err == cudaSuccess && out_g != nullptr) {
            body_graph_ = out_g;
        }
        return err;
    }

    cudaError_t instantiate() {
        if (!root_graph_) return cudaErrorInvalidValue;
        if (graph_exec_) {
            cudaGraphExecDestroy(graph_exec_);
            graph_exec_ = nullptr;
        }
        return cudaGraphInstantiate(&graph_exec_, root_graph_, 0);
    }

    cudaError_t launch(cudaStream_t stream) const {
        if (!graph_exec_) return cudaErrorInvalidValue;
        return cudaGraphLaunch(graph_exec_, stream);
    }

    void destroy() {
        if (graph_exec_) {
            cudaGraphExecDestroy(graph_exec_);
            graph_exec_ = nullptr;
        }
        if (root_graph_) {
            cudaGraphDestroy(root_graph_);
            root_graph_ = nullptr;
        }
        body_graph_ = nullptr;
        cond_node_  = nullptr;
        handle_     = 0;
    }

    cudaGraph_t                root_graph() const { return root_graph_; }
    cudaGraph_t                body_graph() const { return body_graph_; }
    cudaGraphNode_t            cond_node()  const { return cond_node_; }
    cudaGraphConditionalHandle handle()     const { return handle_; }
    cudaGraphExec_t            graph_exec() const { return graph_exec_; }
    bool                       valid()      const { return graph_exec_ != nullptr; }

private:
    void move_from(Cuda13WhileController&& other) noexcept {
        root_graph_ = other.root_graph_; other.root_graph_ = nullptr;
        body_graph_ = other.body_graph_; other.body_graph_ = nullptr;
        cond_node_  = other.cond_node_;  other.cond_node_  = nullptr;
        handle_     = other.handle_;     other.handle_     = 0;
        graph_exec_ = other.graph_exec_; other.graph_exec_ = nullptr;
    }

    cudaGraph_t                root_graph_ = nullptr;
    cudaGraph_t                body_graph_ = nullptr;
    cudaGraphNode_t            cond_node_  = nullptr;
    cudaGraphConditionalHandle handle_     = 0;
    cudaGraphExec_t            graph_exec_ = nullptr;
};

// ============================================================================
// 5. V9 Wave A2: Cumulative-Product Hardware WHILE Gate (`k_while_draft_gate_cumprod`)
//    Tracks p_cum *= p_step, increments actual_k & d_mtp_pos_cur, and sets
//    cudaGraphSetConditional(h, next_step < max_k && p_cum >= tau_k).
// ============================================================================

__global__ void k_while_draft_init_cumprod(
    cudaGraphConditionalHandle handle,
    float* __restrict__        d_p_cum,
    int32_t* __restrict__      d_step_idx,
    int32_t* __restrict__      d_actual_k,
    int32_t* __restrict__      d_mtp_pos_cur,
    const int32_t* __restrict__ d_start_pos_opt,
    int32_t                    max_k)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (d_p_cum != nullptr)    *d_p_cum    = 1.0f;
        if (d_step_idx != nullptr) *d_step_idx = 0;
        if (d_actual_k != nullptr) *d_actual_k = 0;
        if (d_mtp_pos_cur != nullptr && d_start_pos_opt != nullptr) {
            *d_mtp_pos_cur = *d_start_pos_opt;
        }
        cudaGraphSetConditional(handle, (max_k > 0) ? 1u : 0u);
    }
}

__global__ void k_while_draft_gate_cumprod(
    cudaGraphConditionalHandle handle,
    const float* __restrict__  d_p_step,      // scalar d_p_step[0] or d_p_step[cur_step] if indexed_prob
    float* __restrict__        d_p_cum,       // In/out: running cumulative product (init to 1.0f)
    int32_t* __restrict__      d_step_idx,    // In/out: current 0-based step index
    int32_t* __restrict__      d_actual_k,    // Out: completed draft steps (1..max_k)
    int32_t* __restrict__      d_mtp_pos_cur, // In/out: current MTP position (incremented by 1)
    int32_t                    max_k,         // Upper bound (1..7)
    float                      tau_k,         // Continue while next_step < max_k && p_cum >= tau_k
    const float* __restrict__  d_tau_k_arr = nullptr, // optional per-step threshold table [max_k]
    bool                       indexed_prob = false)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const int32_t cur_step  = *d_step_idx;
        const float   p_step    = indexed_prob ? d_p_step[cur_step] : d_p_step[0];
        const float   p_cum_new = (*d_p_cum) * p_step;
        *d_p_cum = p_cum_new;

        const int32_t next_step = cur_step + 1;
        *d_step_idx = next_step;
        if (d_actual_k != nullptr)    *d_actual_k    = next_step;
        if (d_mtp_pos_cur != nullptr) *d_mtp_pos_cur = (*d_mtp_pos_cur) + 1;

        const float thresh = (d_tau_k_arr != nullptr) ? d_tau_k_arr[cur_step] : tau_k;
        const bool keep_going = (next_step < max_k) && (p_cum_new >= thresh);
        cudaGraphSetConditional(handle, keep_going ? 1u : 0u);
    }
}

// Convenience helper to initialize a Cuda13WhileController with the cumprod pre-loop reset node.
inline cudaError_t while_controller_create_cumprod(
    Cuda13WhileController& ctrl,
    float* d_p_cum,
    int32_t* d_step_idx,
    int32_t* d_actual_k,
    int32_t* d_mtp_pos_cur,
    const int32_t* d_start_pos_opt,
    int32_t max_k)
{
    // Build graph with pre-loop cumprod reset node feeding a conditional WHILE node!
    cudaError_t err = ctrl.create(1u);
    if (err != cudaSuccess) return err;

    cudaGraphConditionalHandle h = ctrl.handle();
    void* init_args[] = {
        &h, &d_p_cum, &d_step_idx, &d_actual_k, &d_mtp_pos_cur, &d_start_pos_opt, &max_k
    };
    cudaKernelNodeParams kp{};
    kp.func           = reinterpret_cast<void*>(k_while_draft_init_cumprod);
    kp.gridDim        = dim3(1u);
    kp.blockDim       = dim3(32u);
    kp.sharedMemBytes = 0u;
    kp.kernelParams   = init_args;
    kp.extra          = nullptr;

    cudaGraphNode_t init_node = nullptr;
    err = cudaGraphAddKernelNode(&init_node, ctrl.root_graph(), nullptr, 0, &kp);
    if (err != cudaSuccess) { ctrl.destroy(); return err; }

    cudaGraphNode_t cond_n = ctrl.cond_node();
    err = cudaGraphAddDependencies(ctrl.root_graph(), &init_node, &cond_n, nullptr, 1);
    if (err != cudaSuccess) { ctrl.destroy(); return err; }
    return cudaSuccess;
}

// ============================================================================
// 6. V9 Wave A2: Contiguous FP8 E4M3 + Per-V-Row FP16 Scale GDP S-State Slab,
//    Cluster-2 Fused o_norm_gated Epilogue, Device-Pointer Tree Masks,
//    1-Launch Batched Commit (`launch_commit_gdp_batch`), and
//    1-Launch Snapshot Restore (`launch_copy_gdp_snapshot`)!
// ============================================================================

// Contiguous 6.094 MiB/slot FP8 E4M3 + Per-V-Row FP16 Scale GDP S_state slab:
//   - s_fp8  : [num_layers, 24, 64, 128] FP8 E4M3 = 6,291,456 B (6.000 MiB for 32L)
//   - s_scale: [num_layers, 24, 64]      FP16     =    98,304 B (0.094 MiB for 32L)
//   - Total  : 6,389,760 B = 6.09375 MiB (3.94x smaller than 24.0 MiB scattered FP32!)
#ifndef CHONK_GDP_STATE_FP8_SLAB_DEFINED
#define CHONK_GDP_STATE_FP8_SLAB_DEFINED
struct GdpStateFp8Slab {
    uint8_t* s_fp8      = nullptr;
    __half*  s_scale    = nullptr;
    int      num_layers = 32;

    static constexpr size_t layer_fp8_bytes()   { return 24ULL * 64ULL * 128ULL; }             // 196,608 B
    static constexpr size_t layer_scale_elems() { return 24ULL * 64ULL; }                      //   1,536 halfs
    static constexpr size_t layer_scale_bytes() { return layer_scale_elems() * sizeof(__half); } //   3,072 B
    static constexpr size_t total_bytes(int L = 32) {
        return static_cast<size_t>(L) * (layer_fp8_bytes() + layer_scale_bytes());
    }

    __host__ __device__ __forceinline__ uint8_t* layer_fp8(int l) const {
        return s_fp8 + static_cast<size_t>(l) * layer_fp8_bytes();
    }
    __host__ __device__ __forceinline__ __half* layer_scale(int l) const {
        return s_scale + static_cast<size_t>(l) * layer_scale_elems();
    }
};
#endif

inline cudaError_t alloc_gdp_state_fp8_slab(GdpStateFp8Slab& slab, int num_layers = 32) {
    slab = GdpStateFp8Slab{};
    if (num_layers <= 0) return cudaErrorInvalidValue;
    const size_t fp8_bytes   = static_cast<size_t>(num_layers) * GdpStateFp8Slab::layer_fp8_bytes();
    const size_t scale_bytes = static_cast<size_t>(num_layers) * GdpStateFp8Slab::layer_scale_bytes();
    uint8_t* base = nullptr;
    cudaError_t err = cudaMalloc(&base, fp8_bytes + scale_bytes);
    if (err != cudaSuccess) return err;
    err = cudaMemset(base, 0, fp8_bytes + scale_bytes);
    if (err != cudaSuccess) { cudaFree(base); return err; }
    slab.s_fp8      = base;
    slab.s_scale    = reinterpret_cast<__half*>(base + fp8_bytes);
    slab.num_layers = num_layers;
    return cudaSuccess;
}

inline void free_gdp_state_fp8_slab(GdpStateFp8Slab& slab) {
    if (slab.s_fp8 != nullptr) cudaFree(slab.s_fp8);
    slab = GdpStateFp8Slab{};
}

// Convert FP32 S_state [24, 64, 128] <-> FP8 E4M3 [24, 64, 128] + FP16 scale [24, 64]
__global__ void __launch_bounds__(128, 4) k_gdp_s_fp32_to_fp8(
    const float* __restrict__ S_fp32,
    uint8_t* __restrict__     S_fp8,
    __half* __restrict__      S_scale)
{
    using namespace detail_v8;
    const int v_half = blockIdx.x;
    const int h      = blockIdx.y;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int v_base = v_half * D_V_HALF;

    const float4* src_f4 = reinterpret_cast<const float4*>(
        S_fp32 + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(
        S_fp8 + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
    __half* dst_sc = S_scale + static_cast<size_t>(h) * D_V + v_base;

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int lv = warp * 8 + r;
        const float4 v = ld_coh_f4(src_f4 + lv * 32 + lane);
        __half sh;
        const uint32_t q4 = quant_row_f4_to_fp8x4_and_f16scale(v, sh);
        dst_u32[lv * 32 + lane] = q4;
        if (lane == 0) dst_sc[lv] = sh;
    }
}

__global__ void __launch_bounds__(128, 4) k_gdp_s_fp8_to_fp32(
    const uint8_t* __restrict__ S_fp8,
    const __half* __restrict__  S_scale,
    float* __restrict__         S_fp32)
{
    using namespace detail_v8;
    const int v_half = blockIdx.x;
    const int h      = blockIdx.y;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int v_base = v_half * D_V_HALF;

    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(
        S_fp8 + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
    const __half* src_sc = S_scale + static_cast<size_t>(h) * D_V + v_base;
    float4* dst_f4 = reinterpret_cast<float4*>(
        S_fp32 + (static_cast<size_t>(h) * D_V + v_base) * D_QK);

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int lv = warp * 8 + r;
        const float sc = __half2float(ld_coh_f16(src_sc + lv));
        const uint32_t q4 = ld_coh_u32(src_u32 + lv * 32 + lane);
        dst_f4[lv * 32 + lane] = unpack_fp8x4_scaled(q4, sc);
    }
}

inline cudaError_t launch_convert_gdp_state_fp32_to_fp8(
    const float* S_fp32, uint8_t* S_fp8, __half* S_scale, cudaStream_t stream = nullptr) {
    k_gdp_s_fp32_to_fp8<<<dim3(2u, detail_v8::H_HEADS), 128u, 0, stream>>>(S_fp32, S_fp8, S_scale);
    return cudaGetLastError();
}

inline cudaError_t launch_convert_gdp_state_fp8_to_fp32(
    const uint8_t* S_fp8, const __half* S_scale, float* S_fp32, cudaStream_t stream = nullptr) {
    k_gdp_s_fp8_to_fp32<<<dim3(2u, detail_v8::H_HEADS), 128u, 0, stream>>>(S_fp8, S_scale, S_fp32);
    return cudaGetLastError();
}

// Unified V9 48-CTA GDP Decode/Verify Kernel:
//   - FP8_S        : true => loads FP8 E4M3 + FP16 scale -> FP32 S_reg[8], does ALL math in exact FP32,
//                            quantizes back to FP8 + FP16 ONCE on writeback! false => exact FP32 S!
//   - TREE_MODE    : true => supports arbitrary T<=8 tree via SMEM branch snapshots (0 global S_ckpt!)
//   - DEVMASK_TREE : true => reads packed_parents from device pointer `d_packed_parents` (0u => chain!)
//   - SAVE_CACHE   : true => records GdpDeltaCache for <0.5ms catchup replay
//   - FUSE_NORM    : true => Cluster-2 DSMEM fused o_norm_gated epilogue (0-ULP exact, kills 32x 24-CTA launches!)
template <bool FP8_S, bool TREE_MODE, bool DEVMASK_TREE, bool SAVE_CACHE, bool FUSE_NORM>
__global__ void __launch_bounds__(128, (FUSE_NORM ? 2 : 3)) k_gdp_decode_48cta_v9(
    const __nv_bfloat16* __restrict__ qkvz,       // [T, qkvz_stride] BF16
    const __nv_bfloat16* __restrict__ ab,         // [T, ab_stride] BF16
    const __nv_bfloat16* __restrict__ q_conv_w,   // [24 * 128, 4] BF16
    const __nv_bfloat16* __restrict__ k_conv_w,   // [24 * 3 * 128, 4] BF16
    const __nv_bfloat16* __restrict__ v_conv_w,   // [24 * 3 * 64, 4] BF16
    const __nv_bfloat16* __restrict__ A_log,      // [24] BF16
    const __nv_bfloat16* __restrict__ dt_bias,    // [24] BF16
    const __nv_bfloat16* __restrict__ o_norm_w,   // [24 * 64] BF16 (used when FUSE_NORM)
    const float* __restrict__         S_f32_in,   // [24, 64, 128] FP32 (when !FP8_S)
    const uint8_t* __restrict__       S_fp8_in,   // [24, 64, 128] FP8  (when FP8_S)
    const __half* __restrict__        S_sc_in,    // [24, 64]      FP16 (when FP8_S)
    const __nv_bfloat16* __restrict__ conv_q_in,
    const __nv_bfloat16* __restrict__ conv_k_in,
    const __nv_bfloat16* __restrict__ conv_v_in,
    float* __restrict__               S_f32_out,  // [24, 64, 128] FP32 (when !FP8_S, nullable)
    uint8_t* __restrict__             S_fp8_out,  // [24, 64, 128] FP8  (when FP8_S, nullable)
    __half* __restrict__              S_sc_out,   // [24, 64]      FP16 (when FP8_S, nullable)
    __nv_bfloat16* __restrict__       conv_q_out,
    __nv_bfloat16* __restrict__       conv_k_out,
    __nv_bfloat16* __restrict__       conv_v_out,
    __nv_bfloat16* __restrict__       y_out,      // [T, 24 * 64] BF16 (pre-norm if !FUSE_NORM, normed if FUSE_NORM)
    GdpDeltaCache                     cache,
    int                               T,
    uint32_t                          packed_parents_imm,
    uint32_t                          branch_slot_lut_imm,
    const uint32_t* __restrict__      d_packed_parents,
    int                               qkvz_stride,
    int                               ab_stride,
    uint32_t                          pdl_mode)
{
    using namespace detail_v8;

    const int v_half = blockIdx.x;  // 0 or 1 (Cluster-2 rank!)
    const int h      = blockIdx.y;  // 0..23
    const int tid    = threadIdx.x; // 0..127
    const int warp   = tid >> 5;    // 0..3
    const int lane   = tid & 31;    // 0..31
    const int v_base = v_half * D_V_HALF;

    extern __shared__ __align__(16) uint8_t dyn_smem[];
    TreeBranchSnapshot48* branch_snaps = reinterpret_cast<TreeBranchSnapshot48*>(dyn_smem);

    __shared__ alignas(16) float smem_q[D_QK];
    __shared__ alignas(16) float smem_k[P_HH][D_QK];
    __shared__ alignas(16) float smem_v[P_HH][D_V_HALF];
    __shared__ float smem_decay;
    __shared__ float smem_beta[P_HH];
    __shared__ alignas(16) float smem_o[D_V_HALF];
    __shared__ float smem_half_ssq;
    __shared__ uint32_t smem_packed_parents;
    __shared__ uint32_t smem_branch_lut;

    __shared__ alignas(16) __nv_bfloat16 sc_q[3][D_QK];
    __shared__ alignas(16) __nv_bfloat16 sc_k[3][P_HH * D_QK];
    __shared__ alignas(16) __nv_bfloat16 sc_v[3][P_HH * D_V_HALF];

    // 0. Pre-wait immutable weight preload (hidden behind predecessor GEMM tail under SM121 PDL!)
    const float neg_exp_A = -expf(__bfloat162float(__ldg(A_log + h)));
    const float dt_b      = __bfloat162float(__ldg(dt_bias + h));
    const int q_base_ch   = h * D_QK;
    const int k_base_ch   = h * P_HH * D_QK;
    const int v_base_ch   = h * P_HH * D_V;

    const uint2 wq_reg  = __ldg(reinterpret_cast<const uint2*>(q_conv_w + static_cast<size_t>(q_base_ch + tid) * 4));
    const uint2 wk0_reg = __ldg(reinterpret_cast<const uint2*>(k_conv_w + static_cast<size_t>(k_base_ch + 0 * D_QK + tid) * 4));
    const uint2 wk1_reg = __ldg(reinterpret_cast<const uint2*>(k_conv_w + static_cast<size_t>(k_base_ch + 1 * D_QK + tid) * 4));
    const uint2 wk2_reg = __ldg(reinterpret_cast<const uint2*>(k_conv_w + static_cast<size_t>(k_base_ch + 2 * D_QK + tid) * 4));
    uint2 wv_reg = make_uint2(0u, 0u);
    if (tid < P_HH * D_V_HALF) {
        const int hh = tid >> 5;
        const int lv = tid & 31;
        wv_reg = __ldg(reinterpret_cast<const uint2*>(
            v_conv_w + static_cast<size_t>(v_base_ch + hh * D_V + v_base + lv) * 4));
    }
    float o_norm_w_reg = 0.0f;
    if constexpr (FUSE_NORM) {
        if (tid < D_V_HALF) {
            o_norm_w_reg = __bfloat162float(__ldg(o_norm_w + h * D_V + v_base + tid));
        }
    }

    pdl_wait_if(pdl_mode);

    // Resolve tree mask (immediate or device-pointer!)
    if constexpr (DEVMASK_TREE) {
        if (tid == 0) {
            const uint32_t pp = (d_packed_parents != nullptr) ? ld_coh_u32(d_packed_parents) : 0u;
            smem_packed_parents = pp;
            smem_branch_lut     = dev_build_tree_branch_lut(T, pp);
        }
    }

    // 1. Load initial conv state into SMEM
    const size_t cq_head_off = static_cast<size_t>(h) * 3 * D_QK;
    const size_t ck_head_off = static_cast<size_t>(h) * 3 * P_HH * D_QK;
    const size_t cv_head_off = static_cast<size_t>(h) * 3 * P_HH * D_V;

    auto reload_conv_from_gmem = [&]() {
        if (tid < 48) {
            reinterpret_cast<uint4*>(sc_q)[tid] = ld_coh_u4(reinterpret_cast<const uint4*>(conv_q_in + cq_head_off) + tid);
        }
        reinterpret_cast<uint4*>(sc_k)[tid] = ld_coh_u4(reinterpret_cast<const uint4*>(conv_k_in + ck_head_off) + tid);
        if (tid < 16) {
            reinterpret_cast<uint4*>(sc_k)[128 + tid] =
                ld_coh_u4(reinterpret_cast<const uint4*>(conv_k_in + ck_head_off) + 128 + tid);
        }
        if (tid < 36) {
            const int slot_hh = tid >> 2;
            const int off4    = tid & 3;
            const __nv_bfloat16* src_v = conv_v_in + cv_head_off + static_cast<size_t>(slot_hh) * D_V + v_base;
            reinterpret_cast<uint4*>(sc_v)[tid] = ld_coh_u4(reinterpret_cast<const uint4*>(src_v) + off4);
        }
    };
    reload_conv_from_gmem();

    // 2. Load 32 x 128 S_in into FP32 registers S_reg[8] (either FP32 or FP8 E4M3 + FP16 scale!)
    float4 S_reg[8];
    auto reload_S_from_gmem = [&]() {
        if constexpr (FP8_S) {
            const uint32_t* s8_u32 = reinterpret_cast<const uint32_t*>(
                S_fp8_in + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
            const __half* s8_sc = S_sc_in + static_cast<size_t>(h) * D_V + v_base;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int lv = warp * 8 + r;
                const float sc = __half2float(ld_coh_f16(s8_sc + lv));
                const uint32_t q4 = ld_coh_u32(s8_u32 + lv * 32 + lane);
                S_reg[r] = unpack_fp8x4_scaled(q4, sc);
            }
        } else {
            const float4* S_in_f4 = reinterpret_cast<const float4*>(
                S_f32_in + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                S_reg[r] = ld_coh_f4(S_in_f4 + (warp * 8 + r) * 32 + lane);
            }
        }
    };
    reload_S_from_gmem();

    int ring = 0;
    __syncthreads();

    const uint32_t packed_parents  = DEVMASK_TREE ? smem_packed_parents : packed_parents_imm;
    const uint32_t branch_slot_lut = DEVMASK_TREE ? smem_branch_lut     : branch_slot_lut_imm;
    const bool     tree_active     = (TREE_MODE || DEVMASK_TREE) && (packed_parents != 0u) && (T > 1);

    for (int t = 0; t < T; ++t) {
        if constexpr (TREE_MODE || DEVMASK_TREE) {
            if (tree_active) {
                const uint32_t par = (packed_parents >> (t * 4)) & 0xFu;
                if (t > 0 && par != static_cast<uint32_t>(t - 1)) {
                    if (par == 0xFu) {
                        reload_S_from_gmem();
                        reload_conv_from_gmem();
                    } else {
                        const uint32_t bslot = (branch_slot_lut >> (par * 4)) & 0xFu;
                        const TreeBranchSnapshot48& snap = branch_snaps[bslot];
                        const float4* snap_f4 = reinterpret_cast<const float4*>(&snap.S_half[0][0]);
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            S_reg[r] = snap_f4[(warp * 8 + r) * 32 + lane];
                        }
                        if (tid < 48) reinterpret_cast<uint4*>(sc_q)[tid] = reinterpret_cast<const uint4*>(snap.sc_q)[tid];
                        reinterpret_cast<uint4*>(sc_k)[tid] = reinterpret_cast<const uint4*>(snap.sc_k)[tid];
                        if (tid < 16) reinterpret_cast<uint4*>(sc_k)[128 + tid] = reinterpret_cast<const uint4*>(snap.sc_k)[128 + tid];
                        if (tid < 36) reinterpret_cast<uint4*>(sc_v)[tid] = reinterpret_cast<const uint4*>(snap.sc_v_half)[tid];
                    }
                    ring = 0;
                    __syncthreads();
                }
            }
        }

        const int s0 = ring;
        const int s1 = (ring == 2) ? 0 : (ring + 1);
        const int s2 = (ring == 0) ? 2 : (ring - 1);

        const size_t qkvz_row = static_cast<size_t>(t) * static_cast<size_t>(qkvz_stride);
        const size_t ab_row   = static_cast<size_t>(t) * static_cast<size_t>(ab_stride);
        const __nv_bfloat16* q_tok = qkvz + qkvz_row + 0     + q_base_ch;
        const __nv_bfloat16* k_tok = qkvz + qkvz_row + 3072  + k_base_ch;
        const __nv_bfloat16* v_tok = qkvz + qkvz_row + 12288 + v_base_ch;

        // Pass 1: Q conv1d
        {
            const __nv_bfloat16 xq = ld_coh_bf16(q_tok + tid);
            smem_q[tid] = v8_conv4_silu_w2(sc_q[s0][tid], sc_q[s1][tid], sc_q[s2][tid], xq, wq_reg);
            sc_q[s0][tid] = xq;
            if constexpr (SAVE_CACHE) {
                if (v_half == 0 && cache.raw_q != nullptr) {
                    cache.raw_q[(static_cast<size_t>(t) * H_HEADS + h) * D_QK + tid] = xq;
                }
            }
        }

        // Pass 2: K[0..2] conv1d
        {
            const __nv_bfloat16 xk0 = ld_coh_bf16(k_tok + 0 * D_QK + tid);
            const __nv_bfloat16 xk1 = ld_coh_bf16(k_tok + 1 * D_QK + tid);
            const __nv_bfloat16 xk2 = ld_coh_bf16(k_tok + 2 * D_QK + tid);
            smem_k[0][tid] = v8_conv4_silu_w2(sc_k[s0][0 * D_QK + tid], sc_k[s1][0 * D_QK + tid], sc_k[s2][0 * D_QK + tid], xk0, wk0_reg);
            smem_k[1][tid] = v8_conv4_silu_w2(sc_k[s0][1 * D_QK + tid], sc_k[s1][1 * D_QK + tid], sc_k[s2][1 * D_QK + tid], xk1, wk1_reg);
            smem_k[2][tid] = v8_conv4_silu_w2(sc_k[s0][2 * D_QK + tid], sc_k[s1][2 * D_QK + tid], sc_k[s2][2 * D_QK + tid], xk2, wk2_reg);
            sc_k[s0][0 * D_QK + tid] = xk0;
            sc_k[s0][1 * D_QK + tid] = xk1;
            sc_k[s0][2 * D_QK + tid] = xk2;
            if constexpr (SAVE_CACHE) {
                if (v_half == 0 && cache.raw_k != nullptr) {
                    const size_t rk_base = (static_cast<size_t>(t) * H_HEADS + h) * P_HH * D_QK;
                    cache.raw_k[rk_base + 0 * D_QK + tid] = xk0;
                    cache.raw_k[rk_base + 1 * D_QK + tid] = xk1;
                    cache.raw_k[rk_base + 2 * D_QK + tid] = xk2;
                }
            }
        }

        // Pass 3: V[0..2] conv1d + decay/beta
        if (tid < P_HH * D_V_HALF) {
            const int hh = tid >> 5;
            const int lv = tid & 31;
            const __nv_bfloat16 xv = ld_coh_bf16(v_tok + hh * D_V + v_base + lv);
            const float vp = v8_conv4_silu_w2(sc_v[s0][tid], sc_v[s1][tid], sc_v[s2][tid], xv, wv_reg);
            smem_v[hh][lv] = vp;
            sc_v[s0][tid] = xv;
            if constexpr (SAVE_CACHE) {
                const size_t rv_idx = (static_cast<size_t>(t) * H_HEADS + h) * P_HH * D_V + hh * D_V + v_base + lv;
                if (cache.v_post != nullptr) cache.v_post[rv_idx] = __float2bfloat16_rn(vp);
                if (cache.raw_v  != nullptr) cache.raw_v[rv_idx]  = xv;
            }
        } else if (tid == P_HH * D_V_HALF) {
            const float a_val = __bfloat162float(ld_coh_bf16(ab + ab_row + h));
            const float dec   = expf(neg_exp_A * v8_softplus(a_val + dt_b));
            smem_decay = dec;
            if constexpr (SAVE_CACHE) {
                if (v_half == 0 && cache.decay != nullptr) {
                    cache.decay[static_cast<size_t>(t) * H_HEADS + h] = dec;
                }
            }
            #pragma unroll
            for (int j = 0; j < P_HH; ++j) {
                const float bv = v8_sigmoid(__bfloat162float(ld_coh_bf16(ab + ab_row + H_HEADS + h * P_HH + j)));
                smem_beta[j] = bv;
                if constexpr (SAVE_CACHE) {
                    if (v_half == 0 && cache.beta != nullptr) {
                        cache.beta[(static_cast<size_t>(t) * H_HEADS + h) * P_HH + j] = bv;
                    }
                }
            }
        }
        ring = s1;
        __syncthreads();

        // Pass 4: Parallel L2-norm
        {
            float* vec = (warp == 0) ? smem_q : smem_k[warp - 1];
            float4 v4 = reinterpret_cast<float4*>(vec)[lane];
            const float sq = v8_warp_sum(v4.x * v4.x + v4.y * v4.y + v4.z * v4.z + v4.w * v4.w);
            float inv_norm = rsqrtf(sq + L2_EPS);
            if (warp == 0) inv_norm *= Q_SCALE;
            v4.x *= inv_norm; v4.y *= inv_norm; v4.z *= inv_norm; v4.w *= inv_norm;
            reinterpret_cast<float4*>(vec)[lane] = v4;
            if constexpr (SAVE_CACHE) {
                if (v_half == 0) {
                    if (warp == 0 && cache.q_post != nullptr) {
                        st_cs_f4(reinterpret_cast<float4*>(
                            cache.q_post + (static_cast<size_t>(t) * H_HEADS + h) * D_QK) + lane, v4);
                    } else if (warp > 0 && cache.k_post != nullptr) {
                        st_cs_f4(reinterpret_cast<float4*>(
                            cache.k_post + ((static_cast<size_t>(t) * H_HEADS + h) * P_HH + (warp - 1)) * D_QK) + lane, v4);
                    }
                }
            }
        }
        __syncthreads();

        // Pass 5: Exact FP32 decay ONCE before Householder step 0
        const float decay_lin = smem_decay;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            S_reg[r].x *= decay_lin; S_reg[r].y *= decay_lin;
            S_reg[r].z *= decay_lin; S_reg[r].w *= decay_lin;
        }

        // Pass 6: Exact FP32 P=3 Householder delta updates
        #pragma unroll
        for (int j = 0; j < P_HH; ++j) {
            const float4 kh = reinterpret_cast<const float4*>(smem_k[j])[lane];
            const float beta_j = smem_beta[j];
            #pragma unroll
            for (int rb = 0; rb < 8; rb += 4) {
                float d0 = S_reg[rb + 0].x * kh.x + S_reg[rb + 0].y * kh.y + S_reg[rb + 0].z * kh.z + S_reg[rb + 0].w * kh.w;
                float d1 = S_reg[rb + 1].x * kh.x + S_reg[rb + 1].y * kh.y + S_reg[rb + 1].z * kh.z + S_reg[rb + 1].w * kh.w;
                float d2 = S_reg[rb + 2].x * kh.x + S_reg[rb + 2].y * kh.y + S_reg[rb + 2].z * kh.z + S_reg[rb + 2].w * kh.w;
                float d3 = S_reg[rb + 3].x * kh.x + S_reg[rb + 3].y * kh.y + S_reg[rb + 3].z * kh.z + S_reg[rb + 3].w * kh.w;
                v8_warp_sum4(d0, d1, d2, d3);
                const int lv = warp * 8 + rb;
                const float dl0 = beta_j * (smem_v[j][lv + 0] - d0);
                const float dl1 = beta_j * (smem_v[j][lv + 1] - d1);
                const float dl2 = beta_j * (smem_v[j][lv + 2] - d2);
                const float dl3 = beta_j * (smem_v[j][lv + 3] - d3);
                S_reg[rb + 0].x = fmaf(dl0, kh.x, S_reg[rb + 0].x); S_reg[rb + 0].y = fmaf(dl0, kh.y, S_reg[rb + 0].y);
                S_reg[rb + 0].z = fmaf(dl0, kh.z, S_reg[rb + 0].z); S_reg[rb + 0].w = fmaf(dl0, kh.w, S_reg[rb + 0].w);
                S_reg[rb + 1].x = fmaf(dl1, kh.x, S_reg[rb + 1].x); S_reg[rb + 1].y = fmaf(dl1, kh.y, S_reg[rb + 1].y);
                S_reg[rb + 1].z = fmaf(dl1, kh.z, S_reg[rb + 1].z); S_reg[rb + 1].w = fmaf(dl1, kh.w, S_reg[rb + 1].w);
                S_reg[rb + 2].x = fmaf(dl2, kh.x, S_reg[rb + 2].x); S_reg[rb + 2].y = fmaf(dl2, kh.y, S_reg[rb + 2].y);
                S_reg[rb + 2].z = fmaf(dl2, kh.z, S_reg[rb + 2].z); S_reg[rb + 2].w = fmaf(dl2, kh.w, S_reg[rb + 2].w);
                S_reg[rb + 3].x = fmaf(dl3, kh.x, S_reg[rb + 3].x); S_reg[rb + 3].y = fmaf(dl3, kh.y, S_reg[rb + 3].y);
                S_reg[rb + 3].z = fmaf(dl3, kh.z, S_reg[rb + 3].z); S_reg[rb + 3].w = fmaf(dl3, kh.w, S_reg[rb + 3].w);
            }
        }

        // Pass 7: Output readout (+ optional Cluster-2 DSMEM fused o_norm_gated epilogue!)
        const float4 qh = reinterpret_cast<const float4*>(smem_q)[lane];
        const size_t y_base = static_cast<size_t>(t) * (H_HEADS * D_V) + h * D_V + v_base;
        #pragma unroll
        for (int rb = 0; rb < 8; rb += 4) {
            float o0 = S_reg[rb + 0].x * qh.x + S_reg[rb + 0].y * qh.y + S_reg[rb + 0].z * qh.z + S_reg[rb + 0].w * qh.w;
            float o1 = S_reg[rb + 1].x * qh.x + S_reg[rb + 1].y * qh.y + S_reg[rb + 1].z * qh.z + S_reg[rb + 1].w * qh.w;
            float o2 = S_reg[rb + 2].x * qh.x + S_reg[rb + 2].y * qh.y + S_reg[rb + 2].z * qh.z + S_reg[rb + 2].w * qh.w;
            float o3 = S_reg[rb + 3].x * qh.x + S_reg[rb + 3].y * qh.y + S_reg[rb + 3].z * qh.z + S_reg[rb + 3].w * qh.w;
            v8_warp_sum4(o0, o1, o2, o3);
            if (lane == 0) {
                const int lv = warp * 8 + rb;
                if constexpr (FUSE_NORM) {
                    smem_o[lv + 0] = __bfloat162float(__float2bfloat16_rn(o0));
                    smem_o[lv + 1] = __bfloat162float(__float2bfloat16_rn(o1));
                    smem_o[lv + 2] = __bfloat162float(__float2bfloat16_rn(o2));
                    smem_o[lv + 3] = __bfloat162float(__float2bfloat16_rn(o3));
                } else {
                    *reinterpret_cast<uint2*>(y_out + y_base + lv) =
                        make_uint2(pack_bf16x2_rn(o0, o1), pack_bf16x2_rn(o2, o3));
                }
            }
        }

        if constexpr (FUSE_NORM) {
            __syncthreads();
            float u_val = 0.0f;
            if (tid < D_V_HALF) {
                const float z_val = __bfloat162float(ld_coh_bf16(qkvz + qkvz_row + 16896 + h * D_V + v_base + tid));
                u_val = smem_o[tid] * v8_silu(z_val);
                const float half_ssq = v8_warp_sum(u_val * u_val);
                if (tid == 0) smem_half_ssq = half_ssq;
            }
            __syncthreads();
            gdp_cluster_sync();
            float peer_ssq = 0.0f;
            if (tid < D_V_HALF) {
                peer_ssq = gdp_dsmem_ld_f32(&smem_half_ssq, static_cast<uint32_t>(v_half ^ 1));
            }
            gdp_cluster_sync();
            if (tid < D_V_HALF) {
                const float inv_rms = rsqrtf((smem_half_ssq + peer_ssq) * (1.0f / static_cast<float>(D_V)) + NORM_EPS);
                y_out[y_base + tid] = __float2bfloat16_rn(u_val * inv_rms * o_norm_w_reg);
            }
        }

        // Tree branch-point snapshot in SMEM (FP32 exact!)
        if constexpr (TREE_MODE || DEVMASK_TREE) {
            if (tree_active) {
                const uint32_t my_bslot = (branch_slot_lut >> (t * 4)) & 0xFu;
                if (my_bslot != 0xFu) {
                    TreeBranchSnapshot48& snap = branch_snaps[my_bslot];
                    float4* snap_f4 = reinterpret_cast<float4*>(&snap.S_half[0][0]);
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        snap_f4[(warp * 8 + r) * 32 + lane] = S_reg[r];
                    }
                    const int cs0 = ring;
                    const int cs1 = (ring == 2) ? 0 : (ring + 1);
                    const int cs2 = (ring == 0) ? 2 : (ring - 1);
                    if (tid < 48) {
                        const int slot_out = tid >> 4;
                        const int off = tid & 15;
                        const int src_slot = (slot_out == 0) ? cs0 : ((slot_out == 1) ? cs1 : cs2);
                        reinterpret_cast<uint4*>(snap.sc_q)[tid] = reinterpret_cast<const uint4*>(sc_q[src_slot])[off];
                    }
                    {
                        auto copy_k = [&](int idx) {
                            const int slot_out = (idx < 48) ? 0 : ((idx < 96) ? 1 : 2);
                            const int off = idx - slot_out * 48;
                            const int src_slot = (slot_out == 0) ? cs0 : ((slot_out == 1) ? cs1 : cs2);
                            reinterpret_cast<uint4*>(snap.sc_k)[idx] = reinterpret_cast<const uint4*>(sc_k[src_slot])[off];
                        };
                        copy_k(tid);
                        if (tid < 16) copy_k(128 + tid);
                    }
                    if (tid < 36) {
                        const int slot_out = tid / 12;
                        const int off = tid - slot_out * 12;
                        const int src_slot = (slot_out == 0) ? cs0 : ((slot_out == 1) ? cs1 : cs2);
                        reinterpret_cast<uint4*>(snap.sc_v_half)[tid] = reinterpret_cast<const uint4*>(sc_v[src_slot])[off];
                    }
                }
            }
        }

        if (t + 1 < T) __syncthreads();
    }

    __syncthreads();
    pdl_launch_dependents_if(pdl_mode);

    // 3. Write final state ONCE (FP8+FP16 quantize ONCE when FP8_S, else FP32!)
    if constexpr (FP8_S) {
        if (S_fp8_out != nullptr && S_sc_out != nullptr) {
            uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(
                S_fp8_out + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
            __half* dst_sc = S_sc_out + static_cast<size_t>(h) * D_V + v_base;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int lv = warp * 8 + r;
                __half sh;
                const uint32_t q4 = quant_row_f4_to_fp8x4_and_f16scale(S_reg[r], sh);
                dst_u32[lv * 32 + lane] = q4;
                if (lane == 0) dst_sc[lv] = sh;
            }
        }
    } else {
        if (S_f32_out != nullptr) {
            float4* S_out_f4 = reinterpret_cast<float4*>(
                S_f32_out + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                S_out_f4[(warp * 8 + r) * 32 + lane] = S_reg[r];
            }
        }
    }

    const int cs0 = ring;
    const int cs1 = (ring == 2) ? 0 : (ring + 1);
    const int cs2 = (ring == 0) ? 2 : (ring - 1);
    if (v_half == 0) {
        if (conv_q_out != nullptr && tid < 48) {
            const int slot_out = tid >> 4;
            const int off = tid & 15;
            const int src_slot = (slot_out == 0) ? cs0 : ((slot_out == 1) ? cs1 : cs2);
            reinterpret_cast<uint4*>(conv_q_out + cq_head_off)[tid] =
                reinterpret_cast<const uint4*>(sc_q[src_slot])[off];
        }
        if (conv_k_out != nullptr) {
            auto store_k = [&](int idx) {
                const int slot_out = (idx < 48) ? 0 : ((idx < 96) ? 1 : 2);
                const int off = idx - slot_out * 48;
                const int src_slot = (slot_out == 0) ? cs0 : ((slot_out == 1) ? cs1 : cs2);
                reinterpret_cast<uint4*>(conv_k_out + ck_head_off)[idx] =
                    reinterpret_cast<const uint4*>(sc_k[src_slot])[off];
            };
            store_k(tid);
            if (tid < 16) store_k(128 + tid);
        }
    }
    if (conv_v_out != nullptr && tid < 36) {
        const int slot_out = tid / 12;
        const int rem      = tid - slot_out * 12;
        const int hh       = rem >> 2;
        const int off4     = rem & 3;
        const int src_slot = (slot_out == 0) ? cs0 : ((slot_out == 1) ? cs1 : cs2);
        __nv_bfloat16* dst_v = conv_v_out + cv_head_off
                             + static_cast<size_t>(slot_out * P_HH + hh) * D_V + v_base;
        reinterpret_cast<uint4*>(dst_v)[off4] = reinterpret_cast<const uint4*>(sc_v[src_slot])[rem];
    }
}

namespace detail_v9_gdp {

inline bool check_cluster2_supported() {
    static int s_ok = -1;
    if (s_ok < 0) {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            major >= 9) {
            s_ok = 1;
        } else {
            s_ok = 0;
        }
    }
    return s_ok == 1;
}

template <bool FP8_S, bool TREE_MODE, bool DEVMASK_TREE, bool SAVE_CACHE, bool FUSE_NORM>
inline void ensure_tree_smem_attr() {
    static std::mutex s_mu;
    static bool s_set = false;
    if (!s_set) {
        std::lock_guard<std::mutex> lk(s_mu);
        if (!s_set) {
            cudaFuncSetAttribute(
                k_gdp_decode_48cta_v9<FP8_S, TREE_MODE, DEVMASK_TREE, SAVE_CACHE, FUSE_NORM>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
            s_set = true;
        }
    }
}

} // namespace detail_v9_gdp

// 6a. Host launcher: FP8 E4M3 + FP16-scale 48-CTA GDP Decode / Verify (Chain or Tree, optional fused o_norm_gated!)
inline cudaError_t launch_gdp_decode_48cta_pingpong_fp8s(
    const __nv_bfloat16* qkvz,
    const __nv_bfloat16* ab,
    const __nv_bfloat16* q_conv_w,
    const __nv_bfloat16* k_conv_w,
    const __nv_bfloat16* v_conv_w,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    const __nv_bfloat16* o_norm_w,
    const uint8_t*       S_fp8_in,
    const __half*        S_sc_in,
    const __nv_bfloat16* conv_q_in,
    const __nv_bfloat16* conv_k_in,
    const __nv_bfloat16* conv_v_in,
    uint8_t*             S_fp8_out,
    __half*              S_sc_out,
    __nv_bfloat16*       conv_q_out,
    __nv_bfloat16*       conv_k_out,
    __nv_bfloat16*       conv_v_out,
    __nv_bfloat16*       y_out,
    int                  T,
    uint32_t             packed_parents = 0u,
    const GdpDeltaCache* delta_cache = nullptr,
    bool                 enable_pdl = true,
    cudaStream_t         stream = nullptr,
    int                  qkvz_stride = 18432,
    int                  ab_stride = 96,
    bool                 fuse_onorm_gated = false,
    bool                 skip_onorm_gated = false)
{
    if (T <= 0) return cudaSuccess;
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    const bool has_cache = (delta_cache != nullptr) &&
        (delta_cache->k_post != nullptr || delta_cache->v_post != nullptr ||
         delta_cache->decay != nullptr  || delta_cache->beta != nullptr   ||
         delta_cache->q_post != nullptr || delta_cache->raw_q != nullptr);
    GdpDeltaCache cache_val = has_cache ? *delta_cache : GdpDeltaCache{};

    uint32_t branch_lut = 0xFFFFFFFFu;
    const int n_branches = build_tree_branch_lut(T, packed_parents, branch_lut);
    const bool is_tree = (packed_parents != 0u) && (T > 1);
    const size_t dyn_smem = static_cast<size_t>(n_branches) * sizeof(detail_v8::TreeBranchSnapshot48);
    const bool do_fuse = fuse_onorm_gated && detail_v9_gdp::check_cluster2_supported();

    const dim3 grid(2u, detail_v8::H_HEADS, 1u);
    const dim3 block(128u);

    auto dispatch = [&](auto tree_tag, auto cache_tag, auto fuse_tag) -> cudaError_t {
        constexpr bool TM = decltype(tree_tag)::value;
        constexpr bool SC = decltype(cache_tag)::value;
        constexpr bool FN = decltype(fuse_tag)::value;
        if constexpr (TM) {
            if (dyn_smem > 49152u) detail_v9_gdp::ensure_tree_smem_attr<true, true, false, SC, FN>();
        }
        if constexpr (FN) {
            return launch_pdl_cluster2(enable_pdl, grid, block, TM ? dyn_smem : 0u, stream,
                k_gdp_decode_48cta_v9<true, TM, false, SC, true>,
                qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias, o_norm_w,
                nullptr, S_fp8_in, S_sc_in, conv_q_in, conv_k_in, conv_v_in,
                nullptr, S_fp8_out, S_sc_out, conv_q_out, conv_k_out, conv_v_out,
                y_out, cache_val, T, packed_parents, branch_lut, nullptr,
                qkvz_stride, ab_stride, pdl_mode);
        } else {
            return launch_pdl(enable_pdl, grid, block, TM ? dyn_smem : 0u, stream,
                k_gdp_decode_48cta_v9<true, TM, false, SC, false>,
                qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias, o_norm_w,
                nullptr, S_fp8_in, S_sc_in, conv_q_in, conv_k_in, conv_v_in,
                nullptr, S_fp8_out, S_sc_out, conv_q_out, conv_k_out, conv_v_out,
                y_out, cache_val, T, packed_parents, branch_lut, nullptr,
                qkvz_stride, ab_stride, pdl_mode);
        }
    };

    cudaError_t err = cudaSuccess;
    if (do_fuse) {
        if      (!is_tree && !has_cache) err = dispatch(std::false_type{}, std::false_type{}, std::true_type{});
        else if (!is_tree &&  has_cache) err = dispatch(std::false_type{}, std::true_type{},  std::true_type{});
        else if ( is_tree && !has_cache) err = dispatch(std::true_type{},  std::false_type{}, std::true_type{});
        else                             err = dispatch(std::true_type{},  std::true_type{},  std::true_type{});
        return err;
    }

    if      (!is_tree && !has_cache) err = dispatch(std::false_type{}, std::false_type{}, std::false_type{});
    else if (!is_tree &&  has_cache) err = dispatch(std::false_type{}, std::true_type{},  std::false_type{});
    else if ( is_tree && !has_cache) err = dispatch(std::true_type{},  std::false_type{}, std::false_type{});
    else                             err = dispatch(std::true_type{},  std::true_type{},  std::false_type{});
    if (err != cudaSuccess) return err;
    if (skip_onorm_gated) return cudaSuccess;

    return launch_pdl(enable_pdl,
        dim3(detail_v8::H_HEADS, static_cast<unsigned int>((T + 3) >> 2)),
        dim3(128u), 0u, stream,
        k_gdp_rms_norm_gated_v8,
        y_out, qkvz, o_norm_w, T, qkvz_stride, pdl_mode);
}

// 6b. Host launcher: FP32 S 48-CTA GDP Decode with Fused Cluster-2 DSMEM o_norm_gated Epilogue!
inline cudaError_t launch_gdp_decode_48cta_pingpong_fused_norm(
    const __nv_bfloat16* qkvz,
    const __nv_bfloat16* ab,
    const __nv_bfloat16* q_conv_w,
    const __nv_bfloat16* k_conv_w,
    const __nv_bfloat16* v_conv_w,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    const __nv_bfloat16* o_norm_w,
    const float*         S_in,
    const __nv_bfloat16* conv_q_in,
    const __nv_bfloat16* conv_k_in,
    const __nv_bfloat16* conv_v_in,
    float*               S_out,
    __nv_bfloat16*       conv_q_out,
    __nv_bfloat16*       conv_k_out,
    __nv_bfloat16*       conv_v_out,
    __nv_bfloat16*       y_out,
    int                  T,
    uint32_t             packed_parents = 0u,
    const GdpDeltaCache* delta_cache = nullptr,
    bool                 enable_pdl = true,
    cudaStream_t         stream = nullptr,
    int                  qkvz_stride = 18432,
    int                  ab_stride = 96)
{
    if (T <= 0) return cudaSuccess;
    if (!detail_v9_gdp::check_cluster2_supported()) {
        return launch_gdp_decode_48cta_pingpong(
            qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias, o_norm_w,
            S_in, conv_q_in, conv_k_in, conv_v_in,
            S_out, conv_q_out, conv_k_out, conv_v_out,
            y_out, T, packed_parents, delta_cache, enable_pdl, stream, qkvz_stride, ab_stride);
    }

    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    const bool has_cache = (delta_cache != nullptr) &&
        (delta_cache->k_post != nullptr || delta_cache->v_post != nullptr ||
         delta_cache->decay != nullptr  || delta_cache->beta != nullptr   ||
         delta_cache->q_post != nullptr || delta_cache->raw_q != nullptr);
    GdpDeltaCache cache_val = has_cache ? *delta_cache : GdpDeltaCache{};

    uint32_t branch_lut = 0xFFFFFFFFu;
    const int n_branches = build_tree_branch_lut(T, packed_parents, branch_lut);
    const bool is_tree = (packed_parents != 0u) && (T > 1);
    const size_t dyn_smem = static_cast<size_t>(n_branches) * sizeof(detail_v8::TreeBranchSnapshot48);
    const dim3 grid(2u, detail_v8::H_HEADS, 1u);
    const dim3 block(128u);

    auto run = [&](auto tree_tag, auto cache_tag) -> cudaError_t {
        constexpr bool TM = decltype(tree_tag)::value;
        constexpr bool SC = decltype(cache_tag)::value;
        if constexpr (TM) {
            if (dyn_smem > 49152u) detail_v9_gdp::ensure_tree_smem_attr<false, true, false, SC, true>();
        }
        return launch_pdl_cluster2(enable_pdl, grid, block, TM ? dyn_smem : 0u, stream,
            k_gdp_decode_48cta_v9<false, TM, false, SC, true>,
            qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias, o_norm_w,
            S_in, nullptr, nullptr, conv_q_in, conv_k_in, conv_v_in,
            S_out, nullptr, nullptr, conv_q_out, conv_k_out, conv_v_out,
            y_out, cache_val, T, packed_parents, branch_lut, nullptr,
            qkvz_stride, ab_stride, pdl_mode);
    };

    if      (!is_tree && !has_cache) return run(std::false_type{}, std::false_type{});
    else if (!is_tree &&  has_cache) return run(std::false_type{}, std::true_type{});
    else if ( is_tree && !has_cache) return run(std::true_type{},  std::false_type{});
    else                             return run(std::true_type{},  std::true_type{});
}

// 6c. Host launcher: Device-Pointer Tree-Mask 48-CTA GDP Decode (FP32 S & FP8 S)
//     Reads `const uint32_t* d_packed_parents` from device memory (0u => Chain, !=0u => Tree)
//     for 1-Graph CUDA 13 IF/ELSE Chain<->Tree with ZERO trunk duplication!
inline cudaError_t launch_gdp_decode_48cta_tree_devmask(
    const __nv_bfloat16* qkvz,
    const __nv_bfloat16* ab,
    const __nv_bfloat16* q_conv_w,
    const __nv_bfloat16* k_conv_w,
    const __nv_bfloat16* v_conv_w,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    const __nv_bfloat16* o_norm_w,
    const float*         S_in,
    const __nv_bfloat16* conv_q_in,
    const __nv_bfloat16* conv_k_in,
    const __nv_bfloat16* conv_v_in,
    float*               S_out,
    __nv_bfloat16*       conv_q_out,
    __nv_bfloat16*       conv_k_out,
    __nv_bfloat16*       conv_v_out,
    __nv_bfloat16*       y_out,
    int                  T,
    const uint32_t*      d_packed_parents,
    const uint64_t*      d_packed_anc_masks = nullptr, // accepted for symmetry with DSA devmask
    const GdpDeltaCache* delta_cache = nullptr,
    bool                 enable_pdl = true,
    cudaStream_t         stream = nullptr,
    int                  qkvz_stride = 18432,
    int                  ab_stride = 96,
    bool                 fuse_onorm_gated = false,
    bool                 skip_onorm_gated = false)
{
    (void)d_packed_anc_masks;
    if (T <= 0) return cudaSuccess;
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    const bool has_cache = (delta_cache != nullptr) &&
        (delta_cache->k_post != nullptr || delta_cache->v_post != nullptr ||
         delta_cache->decay != nullptr  || delta_cache->beta != nullptr   ||
         delta_cache->q_post != nullptr || delta_cache->raw_q != nullptr);
    GdpDeltaCache cache_val = has_cache ? *delta_cache : GdpDeltaCache{};

    // T <= 8 has at most 3 branch points => 3 * 20,032 B = 60,096 B dynamic SMEM
    const size_t max_branches = (T > 1) ? 3u : 0u;
    const size_t dyn_smem = max_branches * sizeof(detail_v8::TreeBranchSnapshot48);
    const bool do_fuse = fuse_onorm_gated && detail_v9_gdp::check_cluster2_supported();
    const dim3 grid(2u, detail_v8::H_HEADS, 1u);
    const dim3 block(128u);

    auto run = [&](auto cache_tag, auto fuse_tag) -> cudaError_t {
        constexpr bool SC = decltype(cache_tag)::value;
        constexpr bool FN = decltype(fuse_tag)::value;
        if (dyn_smem > 49152u) detail_v9_gdp::ensure_tree_smem_attr<false, true, true, SC, FN>();
        if constexpr (FN) {
            return launch_pdl_cluster2(enable_pdl, grid, block, dyn_smem, stream,
                k_gdp_decode_48cta_v9<false, true, true, SC, true>,
                qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias, o_norm_w,
                S_in, nullptr, nullptr, conv_q_in, conv_k_in, conv_v_in,
                S_out, nullptr, nullptr, conv_q_out, conv_k_out, conv_v_out,
                y_out, cache_val, T, 0u, 0xFFFFFFFFu, d_packed_parents,
                qkvz_stride, ab_stride, pdl_mode);
        } else {
            return launch_pdl(enable_pdl, grid, block, dyn_smem, stream,
                k_gdp_decode_48cta_v9<false, true, true, SC, false>,
                qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias, o_norm_w,
                S_in, nullptr, nullptr, conv_q_in, conv_k_in, conv_v_in,
                S_out, nullptr, nullptr, conv_q_out, conv_k_out, conv_v_out,
                y_out, cache_val, T, 0u, 0xFFFFFFFFu, d_packed_parents,
                qkvz_stride, ab_stride, pdl_mode);
        }
    };

    if (do_fuse) {
        return has_cache ? run(std::true_type{}, std::true_type{}) : run(std::false_type{}, std::true_type{});
    }
    cudaError_t err = has_cache ? run(std::true_type{}, std::false_type{}) : run(std::false_type{}, std::false_type{});
    if (err != cudaSuccess) return err;
    if (skip_onorm_gated) return cudaSuccess;
    return launch_pdl(enable_pdl,
        dim3(detail_v8::H_HEADS, static_cast<unsigned int>((T + 3) >> 2)),
        dim3(128u), 0u, stream,
        k_gdp_rms_norm_gated_v8,
        y_out, qkvz, o_norm_w, T, qkvz_stride, pdl_mode);
}

inline cudaError_t launch_gdp_decode_48cta_tree_devmask_fp8s(
    const __nv_bfloat16* qkvz,
    const __nv_bfloat16* ab,
    const __nv_bfloat16* q_conv_w,
    const __nv_bfloat16* k_conv_w,
    const __nv_bfloat16* v_conv_w,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    const __nv_bfloat16* o_norm_w,
    const uint8_t*       S_fp8_in,
    const __half*        S_sc_in,
    const __nv_bfloat16* conv_q_in,
    const __nv_bfloat16* conv_k_in,
    const __nv_bfloat16* conv_v_in,
    uint8_t*             S_fp8_out,
    __half*              S_sc_out,
    __nv_bfloat16*       conv_q_out,
    __nv_bfloat16*       conv_k_out,
    __nv_bfloat16*       conv_v_out,
    __nv_bfloat16*       y_out,
    int                  T,
    const uint32_t*      d_packed_parents,
    const uint64_t*      d_packed_anc_masks = nullptr,
    const GdpDeltaCache* delta_cache = nullptr,
    bool                 enable_pdl = true,
    cudaStream_t         stream = nullptr,
    int                  qkvz_stride = 18432,
    int                  ab_stride = 96,
    bool                 fuse_onorm_gated = false,
    bool                 skip_onorm_gated = false)
{
    (void)d_packed_anc_masks;
    if (T <= 0) return cudaSuccess;
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    const bool has_cache = (delta_cache != nullptr) &&
        (delta_cache->k_post != nullptr || delta_cache->v_post != nullptr ||
         delta_cache->decay != nullptr  || delta_cache->beta != nullptr   ||
         delta_cache->q_post != nullptr || delta_cache->raw_q != nullptr);
    GdpDeltaCache cache_val = has_cache ? *delta_cache : GdpDeltaCache{};

    const size_t max_branches = (T > 1) ? 3u : 0u;
    const size_t dyn_smem = max_branches * sizeof(detail_v8::TreeBranchSnapshot48);
    const bool do_fuse = fuse_onorm_gated && detail_v9_gdp::check_cluster2_supported();
    const dim3 grid(2u, detail_v8::H_HEADS, 1u);
    const dim3 block(128u);

    auto run = [&](auto cache_tag, auto fuse_tag) -> cudaError_t {
        constexpr bool SC = decltype(cache_tag)::value;
        constexpr bool FN = decltype(fuse_tag)::value;
        if (dyn_smem > 49152u) detail_v9_gdp::ensure_tree_smem_attr<true, true, true, SC, FN>();
        if constexpr (FN) {
            return launch_pdl_cluster2(enable_pdl, grid, block, dyn_smem, stream,
                k_gdp_decode_48cta_v9<true, true, true, SC, true>,
                qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias, o_norm_w,
                nullptr, S_fp8_in, S_sc_in, conv_q_in, conv_k_in, conv_v_in,
                nullptr, S_fp8_out, S_sc_out, conv_q_out, conv_k_out, conv_v_out,
                y_out, cache_val, T, 0u, 0xFFFFFFFFu, d_packed_parents,
                qkvz_stride, ab_stride, pdl_mode);
        } else {
            return launch_pdl(enable_pdl, grid, block, dyn_smem, stream,
                k_gdp_decode_48cta_v9<true, true, true, SC, false>,
                qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias, o_norm_w,
                nullptr, S_fp8_in, S_sc_in, conv_q_in, conv_k_in, conv_v_in,
                nullptr, S_fp8_out, S_sc_out, conv_q_out, conv_k_out, conv_v_out,
                y_out, cache_val, T, 0u, 0xFFFFFFFFu, d_packed_parents,
                qkvz_stride, ab_stride, pdl_mode);
        }
    };

    if (do_fuse) {
        return has_cache ? run(std::true_type{}, std::true_type{}) : run(std::false_type{}, std::true_type{});
    }
    cudaError_t err = has_cache ? run(std::true_type{}, std::false_type{}) : run(std::false_type{}, std::false_type{});
    if (err != cudaSuccess) return err;
    if (skip_onorm_gated) return cudaSuccess;
    return launch_pdl(enable_pdl,
        dim3(detail_v8::H_HEADS, static_cast<unsigned int>((T + 3) >> 2)),
        dim3(128u), 0u, stream,
        k_gdp_rms_norm_gated_v8,
        y_out, qkvz, o_norm_w, T, qkvz_stride, pdl_mode);
}

// 6d. FP8 S-State 32-Layer Catchup Replay (`launch_gdp_catchup_32l_fp8s`)
//     Unpacks FP8 -> FP32 S_reg[8], replays ALL n_steps in exact FP32, quantizes back ONCE!
__device__ __forceinline__ void dev_gdp_catchup_replay_one_layer_fp8s(
    const uint8_t* __restrict__       S_fp8_in,
    const __half* __restrict__        S_sc_in,
    uint8_t* __restrict__             S_fp8_out,
    __half* __restrict__              S_sc_out,
    const __nv_bfloat16* __restrict__ conv_q_in,
    const __nv_bfloat16* __restrict__ conv_k_in,
    const __nv_bfloat16* __restrict__ conv_v_in,
    __nv_bfloat16* __restrict__       conv_q_out,
    __nv_bfloat16* __restrict__       conv_k_out,
    __nv_bfloat16* __restrict__       conv_v_out,
    const GdpDeltaCache&              cache,
    int                               n_steps,
    uint32_t                          packed_path,
    int                               v_half,
    int                               h)
{
    using namespace detail_v8;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int v_base = v_half * D_V_HALF;

    __shared__ alignas(16) float smem_k[P_HH][D_QK];
    __shared__ alignas(16) float smem_v[P_HH][D_V_HALF];
    __shared__ float smem_decay;
    __shared__ float smem_beta[P_HH];

    // 1. Unpack FP8 E4M3 + FP16 per-V-row scale -> exact FP32 S_reg[8]
    float4 S_reg[8];
    const uint32_t* s8_u32 = reinterpret_cast<const uint32_t*>(
        S_fp8_in + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
    const __half* s8_sc = S_sc_in + static_cast<size_t>(h) * D_V + v_base;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int lv = warp * 8 + r;
        const float sc = __half2float(ld_coh_f16(s8_sc + lv));
        const uint32_t q4 = ld_coh_u32(s8_u32 + lv * 32 + lane);
        S_reg[r] = unpack_fp8x4_scaled(q4, sc);
    }

    // 2. Replay n_steps purely in exact FP32 registers!
    for (int step = 0; step < n_steps; ++step) {
        const int tok = (packed_path == 0u)
            ? step
            : static_cast<int>((packed_path >> (step * 4)) & 0xFu);

        if (warp < 3) {
            const float4* src_k = reinterpret_cast<const float4*>(
                cache.k_post + ((static_cast<size_t>(tok) * H_HEADS + h) * P_HH + warp) * D_QK);
            reinterpret_cast<float4*>(smem_k[warp])[lane] = ld_coh_f4(src_k + lane);
        } else {
            const size_t v_tok_base = (static_cast<size_t>(tok) * H_HEADS + h) * P_HH * D_V + v_base;
            #pragma unroll
            for (int j = 0; j < P_HH; ++j) {
                smem_v[j][lane] = __bfloat162float(ld_coh_bf16(cache.v_post + v_tok_base + j * D_V + lane));
            }
            if (lane == 0) {
                smem_decay = ld_coh_f32(cache.decay + static_cast<size_t>(tok) * H_HEADS + h);
                #pragma unroll
                for (int j = 0; j < P_HH; ++j) {
                    smem_beta[j] = ld_coh_f32(cache.beta + (static_cast<size_t>(tok) * H_HEADS + h) * P_HH + j);
                }
            }
        }
        __syncthreads();

        const float decay_lin = smem_decay;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            S_reg[r].x *= decay_lin; S_reg[r].y *= decay_lin;
            S_reg[r].z *= decay_lin; S_reg[r].w *= decay_lin;
        }

        #pragma unroll
        for (int j = 0; j < P_HH; ++j) {
            const float4 kh = reinterpret_cast<const float4*>(smem_k[j])[lane];
            const float beta_j = smem_beta[j];
            #pragma unroll
            for (int rb = 0; rb < 8; rb += 4) {
                float d0 = S_reg[rb + 0].x * kh.x + S_reg[rb + 0].y * kh.y + S_reg[rb + 0].z * kh.z + S_reg[rb + 0].w * kh.w;
                float d1 = S_reg[rb + 1].x * kh.x + S_reg[rb + 1].y * kh.y + S_reg[rb + 1].z * kh.z + S_reg[rb + 1].w * kh.w;
                float d2 = S_reg[rb + 2].x * kh.x + S_reg[rb + 2].y * kh.y + S_reg[rb + 2].z * kh.z + S_reg[rb + 2].w * kh.w;
                float d3 = S_reg[rb + 3].x * kh.x + S_reg[rb + 3].y * kh.y + S_reg[rb + 3].z * kh.z + S_reg[rb + 3].w * kh.w;
                v8_warp_sum4(d0, d1, d2, d3);
                const int lv = warp * 8 + rb;
                const float dl0 = beta_j * (smem_v[j][lv + 0] - d0);
                const float dl1 = beta_j * (smem_v[j][lv + 1] - d1);
                const float dl2 = beta_j * (smem_v[j][lv + 2] - d2);
                const float dl3 = beta_j * (smem_v[j][lv + 3] - d3);
                S_reg[rb + 0].x = fmaf(dl0, kh.x, S_reg[rb + 0].x); S_reg[rb + 0].y = fmaf(dl0, kh.y, S_reg[rb + 0].y);
                S_reg[rb + 0].z = fmaf(dl0, kh.z, S_reg[rb + 0].z); S_reg[rb + 0].w = fmaf(dl0, kh.w, S_reg[rb + 0].w);
                S_reg[rb + 1].x = fmaf(dl1, kh.x, S_reg[rb + 1].x); S_reg[rb + 1].y = fmaf(dl1, kh.y, S_reg[rb + 1].y);
                S_reg[rb + 1].z = fmaf(dl1, kh.z, S_reg[rb + 1].z); S_reg[rb + 1].w = fmaf(dl1, kh.w, S_reg[rb + 1].w);
                S_reg[rb + 2].x = fmaf(dl2, kh.x, S_reg[rb + 2].x); S_reg[rb + 2].y = fmaf(dl2, kh.y, S_reg[rb + 2].y);
                S_reg[rb + 2].z = fmaf(dl2, kh.z, S_reg[rb + 2].z); S_reg[rb + 2].w = fmaf(dl2, kh.w, S_reg[rb + 2].w);
                S_reg[rb + 3].x = fmaf(dl3, kh.x, S_reg[rb + 3].x); S_reg[rb + 3].y = fmaf(dl3, kh.y, S_reg[rb + 3].y);
                S_reg[rb + 3].z = fmaf(dl3, kh.z, S_reg[rb + 3].z); S_reg[rb + 3].w = fmaf(dl3, kh.w, S_reg[rb + 3].w);
            }
        }
        if (step + 1 < n_steps) __syncthreads();
    }

    // 3. Quantize ONCE on global write-back to FP8 E4M3 + FP16 scale!
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(
        S_fp8_out + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
    __half* dst_sc = S_sc_out + static_cast<size_t>(h) * D_V + v_base;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int lv = warp * 8 + r;
        __half sh;
        const uint32_t q4 = quant_row_f4_to_fp8x4_and_f16scale(S_reg[r], sh);
        dst_u32[lv * 32 + lane] = q4;
        if (lane == 0) dst_sc[lv] = sh;
    }

    // 4. O(1) Conv state commit
    auto path_tok = [&](int step_i) -> int {
        return (packed_path == 0u) ? step_i : static_cast<int>((packed_path >> (step_i * 4)) & 0xFu);
    };
    const size_t cq_head_off = static_cast<size_t>(h) * 3 * D_QK;
    const size_t ck_head_off = static_cast<size_t>(h) * 3 * P_HH * D_QK;
    const size_t cv_head_off = static_cast<size_t>(h) * 3 * P_HH * D_V;

    if (v_half == 0 && conv_q_out != nullptr && conv_q_in != nullptr && cache.raw_q != nullptr) {
        if (tid < 16) {
            uint4 qv[3];
            #pragma unroll
            for (int slot_out = 0; slot_out < 3; ++slot_out) {
                const int rel = n_steps - 3 + slot_out;
                if (rel < 0) {
                    qv[slot_out] = ld_coh_u4(reinterpret_cast<const uint4*>(conv_q_in + cq_head_off + (3 + rel) * D_QK) + tid);
                } else {
                    qv[slot_out] = ld_coh_u4(reinterpret_cast<const uint4*>(cache.raw_q + (static_cast<size_t>(path_tok(rel)) * H_HEADS + h) * D_QK) + tid);
                }
            }
            #pragma unroll
            for (int slot_out = 0; slot_out < 3; ++slot_out) {
                reinterpret_cast<uint4*>(conv_q_out + cq_head_off + slot_out * D_QK)[tid] = qv[slot_out];
            }
        }
    }
    if (v_half == 0 && conv_k_out != nullptr && conv_k_in != nullptr && cache.raw_k != nullptr) {
        if (tid < 48) {
            uint4 kv[3];
            #pragma unroll
            for (int slot_out = 0; slot_out < 3; ++slot_out) {
                const int rel = n_steps - 3 + slot_out;
                if (rel < 0) {
                    kv[slot_out] = ld_coh_u4(reinterpret_cast<const uint4*>(conv_k_in + ck_head_off + (3 + rel) * P_HH * D_QK) + tid);
                } else {
                    kv[slot_out] = ld_coh_u4(reinterpret_cast<const uint4*>(cache.raw_k + (static_cast<size_t>(path_tok(rel)) * H_HEADS + h) * P_HH * D_QK) + tid);
                }
            }
            #pragma unroll
            for (int slot_out = 0; slot_out < 3; ++slot_out) {
                reinterpret_cast<uint4*>(conv_k_out + ck_head_off + slot_out * P_HH * D_QK)[tid] = kv[slot_out];
            }
        }
    }
    if (conv_v_out != nullptr && conv_v_in != nullptr && cache.raw_v != nullptr) {
        if (tid < 12) {
            const int hh   = tid >> 2;
            const int off4 = tid & 3;
            uint4 vv[3];
            #pragma unroll
            for (int slot_out = 0; slot_out < 3; ++slot_out) {
                const int rel = n_steps - 3 + slot_out;
                if (rel < 0) {
                    const __nv_bfloat16* src_p = conv_v_in + cv_head_off + static_cast<size_t>((3 + rel) * P_HH + hh) * D_V + v_base;
                    vv[slot_out] = ld_coh_u4(reinterpret_cast<const uint4*>(src_p) + off4);
                } else {
                    const __nv_bfloat16* src_p = cache.raw_v + ((static_cast<size_t>(path_tok(rel)) * H_HEADS + h) * P_HH + hh) * D_V + v_base;
                    vv[slot_out] = ld_coh_u4(reinterpret_cast<const uint4*>(src_p) + off4);
                }
            }
            #pragma unroll
            for (int slot_out = 0; slot_out < 3; ++slot_out) {
                __nv_bfloat16* dst_p = conv_v_out + cv_head_off + static_cast<size_t>(slot_out * P_HH + hh) * D_V + v_base;
                reinterpret_cast<uint4*>(dst_p)[off4] = vv[slot_out];
            }
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_gdp_catchup_32l_fp8s_slab(
    GdpStateFp8Slab                          slab_in,
    GdpStateFp8Slab                          slab_out,
    const __nv_bfloat16* const* __restrict__ cq_in_layers,
    const __nv_bfloat16* const* __restrict__ ck_in_layers,
    const __nv_bfloat16* const* __restrict__ cv_in_layers,
    __nv_bfloat16* const* __restrict__       cq_out_layers,
    __nv_bfloat16* const* __restrict__       ck_out_layers,
    __nv_bfloat16* const* __restrict__       cv_out_layers,
    const GdpDeltaCache* __restrict__        d_layer_caches,
    int                                      n_steps_host,
    uint32_t                                 packed_path_host,
    const int32_t* __restrict__              d_n_steps_opt,
    const uint32_t* __restrict__             d_packed_path_opt,
    uint32_t                                 pdl_mode)
{
    using namespace detail_v8;
    pdl_wait_if(pdl_mode);
    const int layer = blockIdx.z;
    const int n_steps = d_n_steps_opt ? ld_coh_i32(d_n_steps_opt) : n_steps_host;
    const uint32_t packed_path = d_packed_path_opt ? ld_coh_u32(d_packed_path_opt) : packed_path_host;
    if (n_steps <= 0) {
        pdl_launch_dependents_if(pdl_mode);
        return;
    }
    dev_gdp_catchup_replay_one_layer_fp8s(
        slab_in.layer_fp8(layer), slab_in.layer_scale(layer),
        slab_out.layer_fp8(layer), slab_out.layer_scale(layer),
        cq_in_layers  ? cq_in_layers[layer]  : nullptr,
        ck_in_layers  ? ck_in_layers[layer]  : nullptr,
        cv_in_layers  ? cv_in_layers[layer]  : nullptr,
        cq_out_layers ? cq_out_layers[layer] : nullptr,
        ck_out_layers ? ck_out_layers[layer] : nullptr,
        cv_out_layers ? cv_out_layers[layer] : nullptr,
        d_layer_caches[layer], n_steps, packed_path, blockIdx.x, blockIdx.y);
    pdl_launch_dependents_if(pdl_mode);
}

inline cudaError_t launch_gdp_catchup_32l_fp8s(
    const GdpStateFp8Slab&      slab_in,
    const GdpStateFp8Slab&      slab_out,
    const __nv_bfloat16* const* cq_in_layers,
    const __nv_bfloat16* const* ck_in_layers,
    const __nv_bfloat16* const* cv_in_layers,
    __nv_bfloat16* const*       cq_out_layers,
    __nv_bfloat16* const*       ck_out_layers,
    __nv_bfloat16* const*       cv_out_layers,
    const GdpDeltaCache*        d_layer_caches,
    int                         n_steps,
    uint32_t                    packed_path = 0u,
    const int32_t*              d_n_steps_opt = nullptr,
    const uint32_t*             d_packed_path_opt = nullptr,
    bool                        enable_pdl = true,
    cudaStream_t                stream = nullptr)
{
    const int num_layers = slab_in.num_layers;
    if (num_layers <= 0 || (n_steps <= 0 && d_n_steps_opt == nullptr)) return cudaSuccess;
    return launch_pdl(enable_pdl,
        dim3(2u, detail_v8::H_HEADS, static_cast<unsigned int>(num_layers)),
        dim3(128u), 0u, stream,
        k_gdp_catchup_32l_fp8s_slab,
        slab_in, slab_out,
        cq_in_layers, ck_in_layers, cv_in_layers,
        cq_out_layers, ck_out_layers, cv_out_layers,
        d_layer_caches, n_steps, packed_path,
        d_n_steps_opt, d_packed_path_opt, enable_pdl ? 1u : 0u);
}

// 6e. 1-Launch Batched GDP Commit: `launch_commit_gdp_batch` (grid=(2, 24, num_layers*B), block=128)
//     Replaces the `for (b) commit_gdp_slot` host loop (-0.41ms @ C4, -1.18ms @ C8, -5.42ms @ C32!)
//     Supports BOTH full-accept shadow->live copy AND partial-accept catchup replay for FP32 & FP8 S!
template <bool FP8_S>
__global__ void __launch_bounds__(128, 4) k_commit_gdp_batch(
    float* const* __restrict__               d_S_f32_dst,      // [B * num_layers] (when !FP8_S)
    const float* const* __restrict__         d_S_f32_src,      // [B * num_layers] (when !FP8_S)
    uint8_t* const* __restrict__             d_S_fp8_dst,      // [B * num_layers] (when FP8_S)
    __half* const* __restrict__              d_S_sc_dst,       // [B * num_layers] (when FP8_S)
    const uint8_t* const* __restrict__       d_S_fp8_src,      // [B * num_layers] (when FP8_S)
    const __half* const* __restrict__        d_S_sc_src,       // [B * num_layers] (when FP8_S)
    __nv_bfloat16* const* __restrict__       d_cq_dst,         // optional [B * num_layers]
    __nv_bfloat16* const* __restrict__       d_ck_dst,         // optional [B * num_layers]
    __nv_bfloat16* const* __restrict__       d_cv_dst,         // optional [B * num_layers]
    const __nv_bfloat16* const* __restrict__ d_cq_src,         // optional [B * num_layers]
    const __nv_bfloat16* const* __restrict__ d_ck_src,         // optional [B * num_layers]
    const __nv_bfloat16* const* __restrict__ d_cv_src,         // optional [B * num_layers]
    const GdpDeltaCache* __restrict__        d_caches,         // optional [B * num_layers] for partial catchup
    const int32_t* __restrict__              d_n_steps,        // optional [B] (<0 or null => copy shadow->live; 0 => skip; >0 => catchup)
    const uint32_t* __restrict__             d_packed_paths,   // optional [B]
    const uint8_t* __restrict__              d_copy_shadow,    // optional [B] (1 => copy shadow->live, 0 => use d_n_steps)
    int                                      B,
    int                                      num_layers)
{
    using namespace detail_v8;
    const int v_half = blockIdx.x; // 0 or 1
    const int h      = blockIdx.y; // 0..23
    const int lb     = blockIdx.z; // 0 .. B * num_layers - 1
    const int b      = lb / num_layers;
    if (b >= B) return;

    const int tid    = threadIdx.x;
    const int v_base = v_half * D_V_HALF;

    const bool force_copy = (d_copy_shadow != nullptr) ? (d_copy_shadow[b] != 0u) : (d_n_steps == nullptr);
    const int  n_steps    = (d_n_steps != nullptr) ? d_n_steps[b] : -1;

    if (force_copy || n_steps < 0) {
        // Fast full-accept shadow -> live copy for this (v_half, h) slice!
        if constexpr (FP8_S) {
            uint4* dst_u4 = reinterpret_cast<uint4*>(
                d_S_fp8_dst[lb] + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
            const uint4* src_u4 = reinterpret_cast<const uint4*>(
                d_S_fp8_src[lb] + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
            // 32 * 128 B = 4096 B = 256 uint4s -> 2 uint4s/thread!
            dst_u4[tid]       = src_u4[tid];
            dst_u4[tid + 128] = src_u4[tid + 128];
            if (tid < D_V_HALF) {
                d_S_sc_dst[lb][static_cast<size_t>(h) * D_V + v_base + tid] =
                    d_S_sc_src[lb][static_cast<size_t>(h) * D_V + v_base + tid];
            }
        } else {
            float4* dst_f4 = reinterpret_cast<float4*>(
                d_S_f32_dst[lb] + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
            const float4* src_f4 = reinterpret_cast<const float4*>(
                d_S_f32_src[lb] + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
            // 32 * 128 floats = 4096 floats = 1024 float4s -> 8 float4s/thread!
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                dst_f4[r * 128 + tid] = src_f4[r * 128 + tid];
            }
        }

        // Copy conv states (when provided)
        const size_t cq_off = static_cast<size_t>(h) * 3 * D_QK;
        const size_t ck_off = static_cast<size_t>(h) * 3 * P_HH * D_QK;
        const size_t cv_off = static_cast<size_t>(h) * 3 * P_HH * D_V;
        if (v_half == 0) {
            if (d_cq_dst && d_cq_src && d_cq_dst[lb] && d_cq_src[lb] && tid < 48) {
                reinterpret_cast<uint4*>(d_cq_dst[lb] + cq_off)[tid] =
                    reinterpret_cast<const uint4*>(d_cq_src[lb] + cq_off)[tid];
            }
            if (d_ck_dst && d_ck_src && d_ck_dst[lb] && d_ck_src[lb]) {
                reinterpret_cast<uint4*>(d_ck_dst[lb] + ck_off)[tid] =
                    reinterpret_cast<const uint4*>(d_ck_src[lb] + ck_off)[tid];
                if (tid < 16) {
                    reinterpret_cast<uint4*>(d_ck_dst[lb] + ck_off)[128 + tid] =
                        reinterpret_cast<const uint4*>(d_ck_src[lb] + ck_off)[128 + tid];
                }
            }
        }
        if (d_cv_dst && d_cv_src && d_cv_dst[lb] && d_cv_src[lb] && tid < 36) {
            const int slot_hh = tid >> 2;
            const int off4    = tid & 3;
            const size_t vo   = cv_off + static_cast<size_t>(slot_hh) * D_V + v_base;
            reinterpret_cast<uint4*>(d_cv_dst[lb] + vo)[off4] =
                reinterpret_cast<const uint4*>(d_cv_src[lb] + vo)[off4];
        }
        return;
    }

    if (n_steps == 0 || d_caches == nullptr) return;

    // Partial-accept catchup replay directly into live state (dst) using cached deltas!
    const uint32_t packed_path = (d_packed_paths != nullptr) ? d_packed_paths[b] : 0u;
    if constexpr (FP8_S) {
        dev_gdp_catchup_replay_one_layer_fp8s(
            d_S_fp8_dst[lb], d_S_sc_dst[lb],
            d_S_fp8_dst[lb], d_S_sc_dst[lb],
            d_cq_dst ? d_cq_dst[lb] : nullptr,
            d_ck_dst ? d_ck_dst[lb] : nullptr,
            d_cv_dst ? d_cv_dst[lb] : nullptr,
            d_cq_dst ? d_cq_dst[lb] : nullptr,
            d_ck_dst ? d_ck_dst[lb] : nullptr,
            d_cv_dst ? d_cv_dst[lb] : nullptr,
            d_caches[lb], n_steps, packed_path, v_half, h);
    } else {
        dev_gdp_catchup_replay_one_layer(
            d_S_f32_dst[lb], d_S_f32_dst[lb],
            d_cq_dst ? d_cq_dst[lb] : nullptr,
            d_ck_dst ? d_ck_dst[lb] : nullptr,
            d_cv_dst ? d_cv_dst[lb] : nullptr,
            d_cq_dst ? d_cq_dst[lb] : nullptr,
            d_ck_dst ? d_ck_dst[lb] : nullptr,
            d_cv_dst ? d_cv_dst[lb] : nullptr,
            d_caches[lb], n_steps, packed_path, v_half, h);
    }
}

inline cudaError_t launch_commit_gdp_batch(
    float* const*               d_S_dst,           // [B * num_layers] live S_state ptrs
    const float* const*         d_S_src,           // [B * num_layers] shadow S_state ptrs
    int                         B,
    int                         num_layers = 32,
    __nv_bfloat16* const*       d_cq_dst = nullptr,
    __nv_bfloat16* const*       d_ck_dst = nullptr,
    __nv_bfloat16* const*       d_cv_dst = nullptr,
    const __nv_bfloat16* const* d_cq_src = nullptr,
    const __nv_bfloat16* const* d_ck_src = nullptr,
    const __nv_bfloat16* const* d_cv_src = nullptr,
    const GdpDeltaCache*        d_caches = nullptr,
    const int32_t*              d_n_steps = nullptr,
    const uint32_t*             d_packed_paths = nullptr,
    const uint8_t*              d_copy_shadow = nullptr,
    cudaStream_t                stream = nullptr)
{
    if (B <= 0 || num_layers <= 0) return cudaSuccess;
    const dim3 grid(2u, detail_v8::H_HEADS, static_cast<unsigned int>(num_layers * B));
    k_commit_gdp_batch<false><<<grid, 128u, 0, stream>>>(
        d_S_dst, d_S_src, nullptr, nullptr, nullptr, nullptr,
        d_cq_dst, d_ck_dst, d_cv_dst, d_cq_src, d_ck_src, d_cv_src,
        d_caches, d_n_steps, d_packed_paths, d_copy_shadow, B, num_layers);
    return cudaGetLastError();
}

inline cudaError_t launch_commit_gdp_batch_fp8s(
    uint8_t* const*             d_S_fp8_dst,       // [B * num_layers] live FP8 S ptrs
    __half* const*              d_S_sc_dst,        // [B * num_layers] live FP16 scale ptrs
    const uint8_t* const*       d_S_fp8_src,       // [B * num_layers] shadow FP8 S ptrs
    const __half* const*        d_S_sc_src,        // [B * num_layers] shadow FP16 scale ptrs
    int                         B,
    int                         num_layers = 32,
    __nv_bfloat16* const*       d_cq_dst = nullptr,
    __nv_bfloat16* const*       d_ck_dst = nullptr,
    __nv_bfloat16* const*       d_cv_dst = nullptr,
    const __nv_bfloat16* const* d_cq_src = nullptr,
    const __nv_bfloat16* const* d_ck_src = nullptr,
    const __nv_bfloat16* const* d_cv_src = nullptr,
    const GdpDeltaCache*        d_caches = nullptr,
    const int32_t*              d_n_steps = nullptr,
    const uint32_t*             d_packed_paths = nullptr,
    const uint8_t*              d_copy_shadow = nullptr,
    cudaStream_t                stream = nullptr)
{
    if (B <= 0 || num_layers <= 0) return cudaSuccess;
    const dim3 grid(2u, detail_v8::H_HEADS, static_cast<unsigned int>(num_layers * B));
    k_commit_gdp_batch<true><<<grid, 128u, 0, stream>>>(
        nullptr, nullptr, d_S_fp8_dst, d_S_sc_dst, d_S_fp8_src, d_S_sc_src,
        d_cq_dst, d_ck_dst, d_cv_dst, d_cq_src, d_ck_src, d_cv_src,
        d_caches, d_n_steps, d_packed_paths, d_copy_shadow, B, num_layers);
    return cudaGetLastError();
}

// 6f. 1-Launch Prefix Snapshot Restore (`launch_copy_gdp_snapshot`, grid=32, block=256)
//     Replaces 128x cudaMemcpyAsync (32L x {S, conv_q, conv_k, conv_v}) -> 0.536ms -> 0.212ms!
//     Supports BOTH FP32 S and FP8 S!
template <bool FP8_S>
__global__ void __launch_bounds__(256, 4) k_copy_gdp_snapshot(
    float* const* __restrict__               d_S_f32_dst,
    const float* const* __restrict__         d_S_f32_src,
    uint8_t* const* __restrict__             d_S_fp8_dst,
    __half* const* __restrict__              d_S_sc_dst,
    const uint8_t* const* __restrict__       d_S_fp8_src,
    const __half* const* __restrict__        d_S_sc_src,
    __nv_bfloat16* const* __restrict__       d_cq_dst,
    __nv_bfloat16* const* __restrict__       d_ck_dst,
    __nv_bfloat16* const* __restrict__       d_cv_dst,
    const __nv_bfloat16* const* __restrict__ d_cq_src,
    const __nv_bfloat16* const* __restrict__ d_ck_src,
    const __nv_bfloat16* const* __restrict__ d_cv_src,
    int                                      num_layers)
{
    const int layer = blockIdx.x;
    if (layer >= num_layers) return;
    const int tid = threadIdx.x;

    if constexpr (FP8_S) {
        // 196,608 B = 12,288 uint4s
        uint4* dst4 = reinterpret_cast<uint4*>(d_S_fp8_dst[layer]);
        const uint4* src4 = reinterpret_cast<const uint4*>(d_S_fp8_src[layer]);
        for (int i = tid; i < 12288; i += 256) dst4[i] = src4[i];
        // 3,072 B = 192 uint4s
        if (tid < 192) {
            reinterpret_cast<uint4*>(d_S_sc_dst[layer])[tid] =
                reinterpret_cast<const uint4*>(d_S_sc_src[layer])[tid];
        }
    } else {
        // 786,432 B = 49,152 float4s
        float4* dst4 = reinterpret_cast<float4*>(d_S_f32_dst[layer]);
        const float4* src4 = reinterpret_cast<const float4*>(d_S_f32_src[layer]);
        for (int i = tid; i < 49152; i += 256) dst4[i] = src4[i];
    }

    // conv_q: 24 * 3 * 128 * 2 B = 18,432 B = 1,152 uint4s
    if (d_cq_dst && d_cq_src && d_cq_dst[layer] && d_cq_src[layer]) {
        uint4* dq = reinterpret_cast<uint4*>(d_cq_dst[layer]);
        const uint4* sq = reinterpret_cast<const uint4*>(d_cq_src[layer]);
        for (int i = tid; i < 1152; i += 256) dq[i] = sq[i];
    }
    // conv_k: 24 * 3 * 3 * 128 * 2 B = 55,296 B = 3,456 uint4s
    if (d_ck_dst && d_ck_src && d_ck_dst[layer] && d_ck_src[layer]) {
        uint4* dk = reinterpret_cast<uint4*>(d_ck_dst[layer]);
        const uint4* sk = reinterpret_cast<const uint4*>(d_ck_src[layer]);
        for (int i = tid; i < 3456; i += 256) dk[i] = sk[i];
    }
    // conv_v: 24 * 3 * 3 * 64 * 2 B = 27,648 B = 1,728 uint4s
    if (d_cv_dst && d_cv_src && d_cv_dst[layer] && d_cv_src[layer]) {
        uint4* dv = reinterpret_cast<uint4*>(d_cv_dst[layer]);
        const uint4* sv = reinterpret_cast<const uint4*>(d_cv_src[layer]);
        for (int i = tid; i < 1728; i += 256) dv[i] = sv[i];
    }
}

__global__ void __launch_bounds__(256, 4) k_copy_gdp_snapshot_fp8s_slab(
    GdpStateFp8Slab                          dst_slab,
    GdpStateFp8Slab                          src_slab,
    __nv_bfloat16* const* __restrict__       d_cq_dst,
    __nv_bfloat16* const* __restrict__       d_ck_dst,
    __nv_bfloat16* const* __restrict__       d_cv_dst,
    const __nv_bfloat16* const* __restrict__ d_cq_src,
    const __nv_bfloat16* const* __restrict__ d_ck_src,
    const __nv_bfloat16* const* __restrict__ d_cv_src)
{
    const int layer = blockIdx.x;
    if (layer >= dst_slab.num_layers) return;
    const int tid = threadIdx.x;

    uint4* dst4 = reinterpret_cast<uint4*>(dst_slab.layer_fp8(layer));
    const uint4* src4 = reinterpret_cast<const uint4*>(src_slab.layer_fp8(layer));
    for (int i = tid; i < 12288; i += 256) dst4[i] = src4[i];
    if (tid < 192) {
        reinterpret_cast<uint4*>(dst_slab.layer_scale(layer))[tid] =
            reinterpret_cast<const uint4*>(src_slab.layer_scale(layer))[tid];
    }
    if (d_cq_dst && d_cq_src && d_cq_dst[layer] && d_cq_src[layer]) {
        uint4* dq = reinterpret_cast<uint4*>(d_cq_dst[layer]);
        const uint4* sq = reinterpret_cast<const uint4*>(d_cq_src[layer]);
        for (int i = tid; i < 1152; i += 256) dq[i] = sq[i];
    }
    if (d_ck_dst && d_ck_src && d_ck_dst[layer] && d_ck_src[layer]) {
        uint4* dk = reinterpret_cast<uint4*>(d_ck_dst[layer]);
        const uint4* sk = reinterpret_cast<const uint4*>(d_ck_src[layer]);
        for (int i = tid; i < 3456; i += 256) dk[i] = sk[i];
    }
    if (d_cv_dst && d_cv_src && d_cv_dst[layer] && d_cv_src[layer]) {
        uint4* dv = reinterpret_cast<uint4*>(d_cv_dst[layer]);
        const uint4* sv = reinterpret_cast<const uint4*>(d_cv_src[layer]);
        for (int i = tid; i < 1728; i += 256) dv[i] = sv[i];
    }
}

inline cudaError_t launch_copy_gdp_snapshot(
    float* const*               d_S_dst,
    const float* const*         d_S_src,
    int                         num_layers = 32,
    __nv_bfloat16* const*       d_cq_dst = nullptr,
    __nv_bfloat16* const*       d_ck_dst = nullptr,
    __nv_bfloat16* const*       d_cv_dst = nullptr,
    const __nv_bfloat16* const* d_cq_src = nullptr,
    const __nv_bfloat16* const* d_ck_src = nullptr,
    const __nv_bfloat16* const* d_cv_src = nullptr,
    cudaStream_t                stream = nullptr)
{
    if (num_layers <= 0) return cudaSuccess;
    k_copy_gdp_snapshot<false><<<static_cast<unsigned int>(num_layers), 256u, 0, stream>>>(
        d_S_dst, d_S_src, nullptr, nullptr, nullptr, nullptr,
        d_cq_dst, d_ck_dst, d_cv_dst, d_cq_src, d_ck_src, d_cv_src, num_layers);
    return cudaGetLastError();
}

inline cudaError_t launch_copy_gdp_snapshot_fp8s(
    uint8_t* const*             d_S_fp8_dst,
    __half* const*              d_S_sc_dst,
    const uint8_t* const*       d_S_fp8_src,
    const __half* const*        d_S_sc_src,
    int                         num_layers = 32,
    __nv_bfloat16* const*       d_cq_dst = nullptr,
    __nv_bfloat16* const*       d_ck_dst = nullptr,
    __nv_bfloat16* const*       d_cv_dst = nullptr,
    const __nv_bfloat16* const* d_cq_src = nullptr,
    const __nv_bfloat16* const* d_ck_src = nullptr,
    const __nv_bfloat16* const* d_cv_src = nullptr,
    cudaStream_t                stream = nullptr)
{
    if (num_layers <= 0) return cudaSuccess;
    k_copy_gdp_snapshot<true><<<static_cast<unsigned int>(num_layers), 256u, 0, stream>>>(
        nullptr, nullptr, d_S_fp8_dst, d_S_sc_dst, d_S_fp8_src, d_S_sc_src,
        d_cq_dst, d_ck_dst, d_cv_dst, d_cq_src, d_ck_src, d_cv_src, num_layers);
    return cudaGetLastError();
}

inline cudaError_t launch_copy_gdp_snapshot_fp8s(
    const GdpStateFp8Slab&      dst_slab,
    const GdpStateFp8Slab&      src_slab,
    __nv_bfloat16* const*       d_cq_dst = nullptr,
    __nv_bfloat16* const*       d_ck_dst = nullptr,
    __nv_bfloat16* const*       d_cv_dst = nullptr,
    const __nv_bfloat16* const* d_cq_src = nullptr,
    const __nv_bfloat16* const* d_ck_src = nullptr,
    const __nv_bfloat16* const* d_cv_src = nullptr,
    cudaStream_t                stream = nullptr)
{
    if (dst_slab.num_layers <= 0) return cudaSuccess;
    k_copy_gdp_snapshot_fp8s_slab<<<static_cast<unsigned int>(dst_slab.num_layers), 256u, 0, stream>>>(
        dst_slab, src_slab, d_cq_dst, d_ck_dst, d_cv_dst, d_cq_src, d_ck_src, d_cv_src);
    return cudaGetLastError();
}

// 6g. Batched FP8 S-State 48-CTA*B Deferred-Commit Ping-Pong GDP Decode (B = 1..64, T_per_seq = 1..4+)
template <bool SAVE_CACHE>
__global__ void __launch_bounds__(128, 4) k_gdp_decode_48cta_pingpong_batch_fp8s(
    const __nv_bfloat16* __restrict__ qkvz,
    const __nv_bfloat16* __restrict__ ab,
    const __nv_bfloat16* __restrict__ q_conv_w,
    const __nv_bfloat16* __restrict__ k_conv_w,
    const __nv_bfloat16* __restrict__ v_conv_w,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const int32_t* __restrict__       d_batch_slots,
    uint8_t* const* __restrict__      S_fp8_in_ptrs,
    __half* const* __restrict__       S_sc_in_ptrs,
    __nv_bfloat16* const* __restrict__ cq_in_ptrs,
    __nv_bfloat16* const* __restrict__ ck_in_ptrs,
    __nv_bfloat16* const* __restrict__ cv_in_ptrs,
    uint8_t* const* __restrict__      S_fp8_out_ptrs,
    __half* const* __restrict__       S_sc_out_ptrs,
    __nv_bfloat16* const* __restrict__ cq_out_ptrs,
    __nv_bfloat16* const* __restrict__ ck_out_ptrs,
    __nv_bfloat16* const* __restrict__ cv_out_ptrs,
    __nv_bfloat16* __restrict__       y_pre_norm,
    const GdpDeltaCache* __restrict__ d_slot_caches,
    int                               T_per_seq,
    int                               qkvz_stride,
    int                               ab_stride,
    uint32_t                          pdl_mode)
{
    using namespace detail_v8;

    const int v_half = static_cast<int>(blockIdx.x);
    const int h      = static_cast<int>(blockIdx.y);
    const int b      = static_cast<int>(blockIdx.z);
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int v_base = v_half * D_V_HALF;

    __shared__ alignas(16) float smem_q[D_QK];
    __shared__ alignas(16) float smem_k[P_HH][D_QK];
    __shared__ alignas(16) float smem_v[P_HH][D_V_HALF];
    __shared__ float smem_decay;
    __shared__ float smem_beta[P_HH];
    __shared__ alignas(16) __nv_bfloat16 sc_q[3][D_QK];
    __shared__ alignas(16) __nv_bfloat16 sc_k[3][P_HH * D_QK];
    __shared__ alignas(16) __nv_bfloat16 sc_v[3][P_HH * D_V_HALF];

    const float neg_exp_A = -expf(__bfloat162float(__ldg(A_log + h)));
    const float dt_b      = __bfloat162float(__ldg(dt_bias + h));
    const int q_base_ch   = h * D_QK;
    const int k_base_ch   = h * P_HH * D_QK;
    const int v_base_ch   = h * P_HH * D_V;

    const uint2 wq_reg  = __ldg(reinterpret_cast<const uint2*>(q_conv_w + static_cast<size_t>(q_base_ch + tid) * 4));
    const uint2 wk0_reg = __ldg(reinterpret_cast<const uint2*>(k_conv_w + static_cast<size_t>(k_base_ch + 0 * D_QK + tid) * 4));
    const uint2 wk1_reg = __ldg(reinterpret_cast<const uint2*>(k_conv_w + static_cast<size_t>(k_base_ch + 1 * D_QK + tid) * 4));
    const uint2 wk2_reg = __ldg(reinterpret_cast<const uint2*>(k_conv_w + static_cast<size_t>(k_base_ch + 2 * D_QK + tid) * 4));
    uint2 wv_reg = make_uint2(0u, 0u);
    if (tid < P_HH * D_V_HALF) {
        const int hh = tid >> 5;
        const int lv = tid & 31;
        wv_reg = __ldg(reinterpret_cast<const uint2*>(
            v_conv_w + static_cast<size_t>(v_base_ch + hh * D_V + v_base + lv) * 4));
    }

    pdl_wait_if(pdl_mode);

    const int slot = d_batch_slots[b];
    const uint8_t*       S_fp8_in  = S_fp8_in_ptrs[slot];
    const __half*        S_sc_in   = S_sc_in_ptrs[slot];
    const __nv_bfloat16* cq_in     = cq_in_ptrs[slot];
    const __nv_bfloat16* ck_in     = ck_in_ptrs[slot];
    const __nv_bfloat16* cv_in     = cv_in_ptrs[slot];
    uint8_t*             S_fp8_out = S_fp8_out_ptrs[slot];
    __half*              S_sc_out  = S_sc_out_ptrs[slot];
    __nv_bfloat16*       cq_out    = cq_out_ptrs[slot];
    __nv_bfloat16*       ck_out    = ck_out_ptrs[slot];
    __nv_bfloat16*       cv_out    = cv_out_ptrs[slot];
    GdpDeltaCache        cache{};
    if constexpr (SAVE_CACHE) {
        if (d_slot_caches != nullptr) cache = d_slot_caches[slot];
    }

    const size_t cq_head_off = static_cast<size_t>(h) * 3 * D_QK;
    const size_t ck_head_off = static_cast<size_t>(h) * 3 * P_HH * D_QK;
    const size_t cv_head_off = static_cast<size_t>(h) * 3 * P_HH * D_V;
    if (tid < 48) {
        reinterpret_cast<uint4*>(sc_q)[tid] = ld_coh_u4(reinterpret_cast<const uint4*>(cq_in + cq_head_off) + tid);
    }
    reinterpret_cast<uint4*>(sc_k)[tid] = ld_coh_u4(reinterpret_cast<const uint4*>(ck_in + ck_head_off) + tid);
    if (tid < 16) {
        reinterpret_cast<uint4*>(sc_k)[128 + tid] =
            ld_coh_u4(reinterpret_cast<const uint4*>(ck_in + ck_head_off) + 128 + tid);
    }
    if (tid < 36) {
        const int slot_hh = tid >> 2;
        const int off4    = tid & 3;
        const __nv_bfloat16* src_v = cv_in + cv_head_off + static_cast<size_t>(slot_hh) * D_V + v_base;
        reinterpret_cast<uint4*>(sc_v)[tid] = ld_coh_u4(reinterpret_cast<const uint4*>(src_v) + off4);
    }

    float4 S_reg[8];
    {
        const uint32_t* s8_u32 = reinterpret_cast<const uint32_t*>(
            S_fp8_in + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
        const __half* s8_sc = S_sc_in + static_cast<size_t>(h) * D_V + v_base;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int lv = warp * 8 + r;
            const float sc = __half2float(ld_coh_f16(s8_sc + lv));
            const uint32_t q4 = ld_coh_u32(s8_u32 + lv * 32 + lane);
            S_reg[r] = unpack_fp8x4_scaled(q4, sc);
        }
    }

    const int tok_base = b * T_per_seq;
    int ring = 0;
    __syncthreads();

    for (int lt = 0; lt < T_per_seq; ++lt) {
        const size_t gt = static_cast<size_t>(tok_base + lt);
        const int s0 = ring;
        const int s1 = (ring == 2) ? 0 : (ring + 1);
        const int s2 = (ring == 0) ? 2 : (ring - 1);

        const size_t qkvz_row = gt * static_cast<size_t>(qkvz_stride);
        const size_t ab_row   = gt * static_cast<size_t>(ab_stride);
        const __nv_bfloat16* q_tok = qkvz + qkvz_row + 0     + q_base_ch;
        const __nv_bfloat16* k_tok = qkvz + qkvz_row + 3072  + k_base_ch;
        const __nv_bfloat16* v_tok = qkvz + qkvz_row + 12288 + v_base_ch;

        {
            const __nv_bfloat16 xq = ld_coh_bf16(q_tok + tid);
            smem_q[tid] = v8_conv4_silu_w2(sc_q[s0][tid], sc_q[s1][tid], sc_q[s2][tid], xq, wq_reg);
            sc_q[s0][tid] = xq;
            if constexpr (SAVE_CACHE) {
                if (v_half == 0 && cache.raw_q != nullptr) {
                    cache.raw_q[(static_cast<size_t>(lt) * H_HEADS + h) * D_QK + tid] = xq;
                }
            }
        }
        {
            const __nv_bfloat16 xk0 = ld_coh_bf16(k_tok + 0 * D_QK + tid);
            const __nv_bfloat16 xk1 = ld_coh_bf16(k_tok + 1 * D_QK + tid);
            const __nv_bfloat16 xk2 = ld_coh_bf16(k_tok + 2 * D_QK + tid);
            smem_k[0][tid] = v8_conv4_silu_w2(sc_k[s0][0 * D_QK + tid], sc_k[s1][0 * D_QK + tid], sc_k[s2][0 * D_QK + tid], xk0, wk0_reg);
            smem_k[1][tid] = v8_conv4_silu_w2(sc_k[s0][1 * D_QK + tid], sc_k[s1][1 * D_QK + tid], sc_k[s2][1 * D_QK + tid], xk1, wk1_reg);
            smem_k[2][tid] = v8_conv4_silu_w2(sc_k[s0][2 * D_QK + tid], sc_k[s1][2 * D_QK + tid], sc_k[s2][2 * D_QK + tid], xk2, wk2_reg);
            sc_k[s0][0 * D_QK + tid] = xk0;
            sc_k[s0][1 * D_QK + tid] = xk1;
            sc_k[s0][2 * D_QK + tid] = xk2;
            if constexpr (SAVE_CACHE) {
                if (v_half == 0 && cache.raw_k != nullptr) {
                    const size_t rk_base = (static_cast<size_t>(lt) * H_HEADS + h) * P_HH * D_QK;
                    cache.raw_k[rk_base + 0 * D_QK + tid] = xk0;
                    cache.raw_k[rk_base + 1 * D_QK + tid] = xk1;
                    cache.raw_k[rk_base + 2 * D_QK + tid] = xk2;
                }
            }
        }
        if (tid < P_HH * D_V_HALF) {
            const int hh = tid >> 5;
            const int lv = tid & 31;
            const __nv_bfloat16 xv = ld_coh_bf16(v_tok + hh * D_V + v_base + lv);
            const float vp = v8_conv4_silu_w2(sc_v[s0][tid], sc_v[s1][tid], sc_v[s2][tid], xv, wv_reg);
            smem_v[hh][lv] = vp;
            sc_v[s0][tid] = xv;
            if constexpr (SAVE_CACHE) {
                const size_t rv_idx = (static_cast<size_t>(lt) * H_HEADS + h) * P_HH * D_V + hh * D_V + v_base + lv;
                if (cache.v_post != nullptr) cache.v_post[rv_idx] = __float2bfloat16_rn(vp);
                if (cache.raw_v  != nullptr) cache.raw_v[rv_idx]  = xv;
            }
        } else if (tid == P_HH * D_V_HALF) {
            const float a_val = __bfloat162float(ld_coh_bf16(ab + ab_row + h));
            const float dec   = expf(neg_exp_A * v8_softplus(a_val + dt_b));
            smem_decay = dec;
            if constexpr (SAVE_CACHE) {
                if (v_half == 0 && cache.decay != nullptr) {
                    cache.decay[static_cast<size_t>(lt) * H_HEADS + h] = dec;
                }
            }
            #pragma unroll
            for (int j = 0; j < P_HH; ++j) {
                const float bv = v8_sigmoid(__bfloat162float(ld_coh_bf16(ab + ab_row + H_HEADS + h * P_HH + j)));
                smem_beta[j] = bv;
                if constexpr (SAVE_CACHE) {
                    if (v_half == 0 && cache.beta != nullptr) {
                        cache.beta[(static_cast<size_t>(lt) * H_HEADS + h) * P_HH + j] = bv;
                    }
                }
            }
        }
        ring = s1;
        __syncthreads();

        {
            float* vec = (warp == 0) ? smem_q : smem_k[warp - 1];
            float4 v4 = reinterpret_cast<float4*>(vec)[lane];
            const float sq = v8_warp_sum(v4.x * v4.x + v4.y * v4.y + v4.z * v4.z + v4.w * v4.w);
            float inv_norm = rsqrtf(sq + L2_EPS);
            if (warp == 0) inv_norm *= Q_SCALE;
            v4.x *= inv_norm; v4.y *= inv_norm; v4.z *= inv_norm; v4.w *= inv_norm;
            reinterpret_cast<float4*>(vec)[lane] = v4;
            if constexpr (SAVE_CACHE) {
                if (v_half == 0) {
                    if (warp == 0 && cache.q_post != nullptr) {
                        st_cs_f4(reinterpret_cast<float4*>(
                            cache.q_post + (static_cast<size_t>(lt) * H_HEADS + h) * D_QK) + lane, v4);
                    } else if (warp > 0 && cache.k_post != nullptr) {
                        st_cs_f4(reinterpret_cast<float4*>(
                            cache.k_post + ((static_cast<size_t>(lt) * H_HEADS + h) * P_HH + (warp - 1)) * D_QK) + lane, v4);
                    }
                }
            }
        }
        __syncthreads();

        const float decay_lin = smem_decay;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            S_reg[r].x *= decay_lin; S_reg[r].y *= decay_lin;
            S_reg[r].z *= decay_lin; S_reg[r].w *= decay_lin;
        }
        #pragma unroll
        for (int j = 0; j < P_HH; ++j) {
            const float4 kh = reinterpret_cast<const float4*>(smem_k[j])[lane];
            const float beta_j = smem_beta[j];
            #pragma unroll
            for (int rb = 0; rb < 8; rb += 4) {
                float d0 = S_reg[rb + 0].x * kh.x + S_reg[rb + 0].y * kh.y + S_reg[rb + 0].z * kh.z + S_reg[rb + 0].w * kh.w;
                float d1 = S_reg[rb + 1].x * kh.x + S_reg[rb + 1].y * kh.y + S_reg[rb + 1].z * kh.z + S_reg[rb + 1].w * kh.w;
                float d2 = S_reg[rb + 2].x * kh.x + S_reg[rb + 2].y * kh.y + S_reg[rb + 2].z * kh.z + S_reg[rb + 2].w * kh.w;
                float d3 = S_reg[rb + 3].x * kh.x + S_reg[rb + 3].y * kh.y + S_reg[rb + 3].z * kh.z + S_reg[rb + 3].w * kh.w;
                v8_warp_sum4(d0, d1, d2, d3);
                const int lv = warp * 8 + rb;
                const float dl0 = beta_j * (smem_v[j][lv + 0] - d0);
                const float dl1 = beta_j * (smem_v[j][lv + 1] - d1);
                const float dl2 = beta_j * (smem_v[j][lv + 2] - d2);
                const float dl3 = beta_j * (smem_v[j][lv + 3] - d3);
                S_reg[rb + 0].x = fmaf(dl0, kh.x, S_reg[rb + 0].x); S_reg[rb + 0].y = fmaf(dl0, kh.y, S_reg[rb + 0].y);
                S_reg[rb + 0].z = fmaf(dl0, kh.z, S_reg[rb + 0].z); S_reg[rb + 0].w = fmaf(dl0, kh.w, S_reg[rb + 0].w);
                S_reg[rb + 1].x = fmaf(dl1, kh.x, S_reg[rb + 1].x); S_reg[rb + 1].y = fmaf(dl1, kh.y, S_reg[rb + 1].y);
                S_reg[rb + 1].z = fmaf(dl1, kh.z, S_reg[rb + 1].z); S_reg[rb + 1].w = fmaf(dl1, kh.w, S_reg[rb + 1].w);
                S_reg[rb + 2].x = fmaf(dl2, kh.x, S_reg[rb + 2].x); S_reg[rb + 2].y = fmaf(dl2, kh.y, S_reg[rb + 2].y);
                S_reg[rb + 2].z = fmaf(dl2, kh.z, S_reg[rb + 2].z); S_reg[rb + 2].w = fmaf(dl2, kh.w, S_reg[rb + 2].w);
                S_reg[rb + 3].x = fmaf(dl3, kh.x, S_reg[rb + 3].x); S_reg[rb + 3].y = fmaf(dl3, kh.y, S_reg[rb + 3].y);
                S_reg[rb + 3].z = fmaf(dl3, kh.z, S_reg[rb + 3].z); S_reg[rb + 3].w = fmaf(dl3, kh.w, S_reg[rb + 3].w);
            }
        }

        const float4 qh = reinterpret_cast<const float4*>(smem_q)[lane];
        const size_t y_base = gt * (H_HEADS * D_V) + h * D_V + v_base;
        #pragma unroll
        for (int rb = 0; rb < 8; rb += 4) {
            float o0 = S_reg[rb + 0].x * qh.x + S_reg[rb + 0].y * qh.y + S_reg[rb + 0].z * qh.z + S_reg[rb + 0].w * qh.w;
            float o1 = S_reg[rb + 1].x * qh.x + S_reg[rb + 1].y * qh.y + S_reg[rb + 1].z * qh.z + S_reg[rb + 1].w * qh.w;
            float o2 = S_reg[rb + 2].x * qh.x + S_reg[rb + 2].y * qh.y + S_reg[rb + 2].z * qh.z + S_reg[rb + 2].w * qh.w;
            float o3 = S_reg[rb + 3].x * qh.x + S_reg[rb + 3].y * qh.y + S_reg[rb + 3].z * qh.z + S_reg[rb + 3].w * qh.w;
            v8_warp_sum4(o0, o1, o2, o3);
            if (lane == 0) {
                const int lv = warp * 8 + rb;
                *reinterpret_cast<uint2*>(y_pre_norm + y_base + lv) =
                    make_uint2(pack_bf16x2_rn(o0, o1), pack_bf16x2_rn(o2, o3));
            }
        }
        if (lt + 1 < T_per_seq) __syncthreads();
    }

    __syncthreads();
    pdl_launch_dependents_if(pdl_mode);

    {
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(
            S_fp8_out + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
        __half* dst_sc = S_sc_out + static_cast<size_t>(h) * D_V + v_base;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int lv = warp * 8 + r;
            __half sh;
            const uint32_t q4 = quant_row_f4_to_fp8x4_and_f16scale(S_reg[r], sh);
            dst_u32[lv * 32 + lane] = q4;
            if (lane == 0) dst_sc[lv] = sh;
        }
    }

    const int cs0 = ring;
    const int cs1 = (ring == 2) ? 0 : (ring + 1);
    const int cs2 = (ring == 0) ? 2 : (ring - 1);
    if (v_half == 0) {
        if (tid < 48) {
            const int slot_out = tid >> 4;
            const int off = tid & 15;
            const int src_slot = (slot_out == 0) ? cs0 : ((slot_out == 1) ? cs1 : cs2);
            reinterpret_cast<uint4*>(cq_out + cq_head_off)[tid] =
                reinterpret_cast<const uint4*>(sc_q[src_slot])[off];
        }
        {
            auto store_k = [&](int idx) {
                const int slot_out = (idx < 48) ? 0 : ((idx < 96) ? 1 : 2);
                const int off = idx - slot_out * 48;
                const int src_slot = (slot_out == 0) ? cs0 : ((slot_out == 1) ? cs1 : cs2);
                reinterpret_cast<uint4*>(ck_out + ck_head_off)[idx] =
                    reinterpret_cast<const uint4*>(sc_k[src_slot])[off];
            };
            store_k(tid);
            if (tid < 16) store_k(128 + tid);
        }
    }
    if (tid < 36) {
        const int slot_out = tid / 12;
        const int rem      = tid - slot_out * 12;
        const int hh       = rem >> 2;
        const int off4     = rem & 3;
        const int src_slot = (slot_out == 0) ? cs0 : ((slot_out == 1) ? cs1 : cs2);
        __nv_bfloat16* dst_v = cv_out + cv_head_off
                             + static_cast<size_t>(slot_out * P_HH + hh) * D_V + v_base;
        reinterpret_cast<uint4*>(dst_v)[off4] = reinterpret_cast<const uint4*>(sc_v[src_slot])[rem];
    }
}

inline cudaError_t launch_gdp_decode_48cta_pingpong_batch_fp8s(
    const __nv_bfloat16*        qkvz,
    const __nv_bfloat16*        ab,
    const __nv_bfloat16*        q_conv_w,
    const __nv_bfloat16*        k_conv_w,
    const __nv_bfloat16*        v_conv_w,
    const __nv_bfloat16*        A_log,
    const __nv_bfloat16*        dt_bias,
    const __nv_bfloat16*        o_norm_w,
    const int32_t*              d_batch_slots,
    uint8_t* const*             S_fp8_in_ptrs,
    __half* const*              S_sc_in_ptrs,
    __nv_bfloat16* const*       cq_in_ptrs,
    __nv_bfloat16* const*       ck_in_ptrs,
    __nv_bfloat16* const*       cv_in_ptrs,
    uint8_t* const*             S_fp8_out_ptrs,
    __half* const*              S_sc_out_ptrs,
    __nv_bfloat16* const*       cq_out_ptrs,
    __nv_bfloat16* const*       ck_out_ptrs,
    __nv_bfloat16* const*       cv_out_ptrs,
    __nv_bfloat16*              y_out,
    int                         B,
    int                         T_per_seq,
    const GdpDeltaCache*        d_slot_caches = nullptr,
    bool                        enable_pdl = true,
    cudaStream_t                stream = nullptr,
    int                         qkvz_stride = 18432,
    int                         ab_stride = 96,
    bool                        skip_onorm_gated = false)
{
    if (B <= 0 || T_per_seq <= 0) return cudaSuccess;
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    const dim3 grid(2u, detail_v8::H_HEADS, static_cast<unsigned int>(B));
    const dim3 block(128u);
    cudaError_t err = cudaSuccess;
    if (d_slot_caches != nullptr) {
        err = launch_pdl(enable_pdl, grid, block, 0u, stream,
            k_gdp_decode_48cta_pingpong_batch_fp8s<true>,
            qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias,
            d_batch_slots, S_fp8_in_ptrs, S_sc_in_ptrs, cq_in_ptrs, ck_in_ptrs, cv_in_ptrs,
            S_fp8_out_ptrs, S_sc_out_ptrs, cq_out_ptrs, ck_out_ptrs, cv_out_ptrs,
            y_out, d_slot_caches, T_per_seq, qkvz_stride, ab_stride, pdl_mode);
    } else {
        err = launch_pdl(enable_pdl, grid, block, 0u, stream,
            k_gdp_decode_48cta_pingpong_batch_fp8s<false>,
            qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias,
            d_batch_slots, S_fp8_in_ptrs, S_sc_in_ptrs, cq_in_ptrs, ck_in_ptrs, cv_in_ptrs,
            S_fp8_out_ptrs, S_sc_out_ptrs, cq_out_ptrs, ck_out_ptrs, cv_out_ptrs,
            y_out, d_slot_caches, T_per_seq, qkvz_stride, ab_stride, pdl_mode);
    }
    if (err != cudaSuccess) return err;
    if (skip_onorm_gated) return cudaSuccess;
    const int M = B * T_per_seq;
    return launch_pdl(enable_pdl,
        dim3(detail_v8::H_HEADS, static_cast<unsigned int>((M + 3) >> 2)),
        dim3(128u), 0u, stream,
        k_gdp_rms_norm_gated_v8,
        y_out, qkvz, o_norm_w, M, qkvz_stride, pdl_mode);
}

} // namespace chonk::kernels
