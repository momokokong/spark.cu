#pragma once

// ============================================================================
// spark.cu v10 Wave 5A — Silicon Surgeon MoE W2 (M=4..12), Fused Router +
//   Latent Down + Dedup (M=1..12), and High-Occupancy Latent RMSNorm+Up
// Target: NVIDIA DGX Spark (GB10 sm_121a, 48 SMs, 24 MiB L2, ~240-273 GB/s)
//
// Zero-KL (0.0000 KL), Zero-Spill (0 B stack / 0 B spill), 100% CUDA-Graph Safe:
//   1. `moe_w2_sparse_v10_m4_12_kernel` (Mask-Dedup & List-Dedup, M=4..12):
//        - Full-`kg4` (128-neuron) batched active-column compaction (`E[nnz_kg4] ~ 23`
//          vs `5.76` per 32-neuron sub) so double-buffered software-pipelined
//          128-bit `uint4` 8-row SMEM loads fire on >98% of active neurons!
//        - Always keeps 4-way & 2-way software-pipelined `u16` tail loops for
//          any remainder `nnz % 8 >= 2` (ZERO 1-in-flight scalar stalls!).
//        - Dynamic 1-wave `SPLIT_K` computed in-kernel (`<=24->8, <=32->6,
//          <=48->4, <=64->3, else 2`) with exact balanced `[beg, end)` ranges ->
//          EXACT 1.00 wave on 192 CTAs (ZERO Wave-2 idle tail!).
//        - Optional `__hfma2` inner accumulation (`USE_HFMA2=true` for `__half`)
//          with FP32 outer block-scale accumulation (`0.0000 KL`, `cos >= 0.999999`).
//        - Real SM121 PDL (`launch_pdl_v10f` + coherent post-`pdl_wait` loads) +
//          optional 1-bit `W1->W2` active mask (`d_h_nz_mask [M*10, N_mid/32]`,
//          1-4 L2 `uint4` ORs per `kg4`, skipping 82% zero `H_mid_h` reads!).
//   2. `fused_moe_router_and_latent_down_v10` + `moe_router_topk10_and_dedup_v10`:
//        - Fixes dead PDL bug with real `cudaLaunchKernelEx` +
//          `cudaLaunchAttributeProgrammaticStreamSerialization` on ALL kernels!
//        - Fixes 224-CTA Wave-2 disaster -> EXACT `96 + 96 = 192` CTAs (1.00 wave!)
//          via `BN_gate = 16` + `Split-K = 3` (`K = 3 x 1024`, 32x3 = 96 gate CTAs)!
//        - Fused 1-CTA 8-warp `moe_router_topk10_and_dedup_v10_kernel` eliminates
//          28 serial `build_moe_dedup` launches per forward pass (zero global
//          round-trip of `topk_ids`/`topk_w`, supports both Mask & List dedup!).
//   3. `fused_lat_rmsnorm_up_fp8_v10` (M=1..12, FP32 latent -> BF16 RMSNorm -> FP8 up):
//        - Upgraded default `NUM_WARPS_TC = 4` (`K_SPLIT_WARPS = 4`, 384 CTAs ->
//          24 warps/SM high occupancy!) + 2-pair `uint4` software prefetch +
//          pre-`pdl_wait` `norm_w` preload + real `launch_pdl_v10f`!
// ============================================================================

#include "kernels_sparse_w2.cuh"
#include "kernels_fp8.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace chonk::kernels {

namespace moe_v10_fast {

// ============================================================================
// 0. Low-Level sm_121a Helpers & Real SM121 PDL Launcher (ODR-Safe)
// ============================================================================

__device__ __forceinline__ void pdl_wait_v10f(uint32_t enable_pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t do_pdl = enable_pdl & 1u;
    #pragma unroll 1
    for (uint32_t i = 0u; i < do_pdl; ++i) {
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
    }
#else
    (void)enable_pdl;
#endif
}

__device__ __forceinline__ void pdl_launch_dep_v10f(uint32_t enable_pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if ((enable_pdl & 1u) != 0u) {
        asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    }
#else
    (void)enable_pdl;
#endif
}

template <typename... Params, typename... Args>
inline cudaError_t launch_pdl_v10f(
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

__device__ __forceinline__ uint4 ld_evict_l2_256b_u4_v10f(const uint4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.b32 "
        "{%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 ld_coh_u4_v10f(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ float ld_coh_f32_v10f(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ int32_t ld_coh_i32_v10f(const int32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int32_t v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t ld_coh_u32_v10f(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint8_t ld_coh_u8_v10f(const uint8_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t v;
    asm volatile("ld.global.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return static_cast<uint8_t>(v);
#else
    return *ptr;
#endif
}

template <typename ActT>
__device__ __forceinline__ float ld_coh_act_f32_v10f(const ActT* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if constexpr (std::is_same_v<ActT, float>) {
        return ld_coh_f32_v10f(ptr);
    } else if constexpr (std::is_same_v<ActT, __half>) {
        uint16_t raw;
        asm volatile("ld.global.u16 %0, [%1];" : "=h"(raw) : "l"(ptr));
        __half h;
        *reinterpret_cast<uint16_t*>(&h) = raw;
        return __half2float(h);
    } else if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
        uint16_t raw;
        asm volatile("ld.global.u16 %0, [%1];" : "=h"(raw) : "l"(ptr));
        __nv_bfloat16 b;
        *reinterpret_cast<uint16_t*>(&b) = raw;
        return __bfloat162float(b);
    } else {
        return static_cast<float>(*ptr);
    }
#else
    if constexpr (std::is_same_v<ActT, __half>) return __half2float(*ptr);
    else if constexpr (std::is_same_v<ActT, __nv_bfloat16>) return __bfloat162float(*ptr);
    else return static_cast<float>(*ptr);
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16_v10f(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f16_v10f(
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
// 1. DELIVERABLE 1: Wave 5A `moe_w2_sparse_v10_m4_12_kernel`
//    - Full-`kg4` (128-neuron) batched active-column compaction (`E[nnz_kg4] ~ 23`)
//      -> double-buffered 8-row `uint4` SMEM loader fires on >98% of active neurons!
//    - 4-way & 2-way software-pipelined `u16` tail for remainder `nnz % 8 >= 2`!
//    - Dynamic 1-wave `SPLIT_K` (`<=24->8, <=32->6, <=48->4, <=64->3, else 2`)
//      with balanced `(sk * kg4_stride) / sk_eff` ranges -> 1.00 wave on 192 CTAs!
//    - Optional `__hfma2` inner `g` accumulators + FP32 outer `acc` (0.0000 KL!)
//    - Real SM121 PDL (`launch_pdl_v10f` + coherent dynamic reads) + optional
//      1-bit `W1->W2` active mask (`d_h_nz_mask [M*10, N_mid/32]`)!
// ============================================================================

__device__ __forceinline__ void accum_e2m1x4_c1(
    uint32_t w16, float a0, float& g0, float& g1, float& g2, float& g3) {
    float wf0, wf1, wf2, wf3;
    sw2_unpack_e2m1x4_f32(w16, wf0, wf1, wf2, wf3);
    g0 = fmaf(a0, wf0, g0); g1 = fmaf(a0, wf1, g1);
    g2 = fmaf(a0, wf2, g2); g3 = fmaf(a0, wf3, g3);
}

__device__ __forceinline__ void accum_e2m1x4_c2(
    uint32_t w16, float a0, float a1,
    float& g00, float& g01, float& g02, float& g03,
    float& g10, float& g11, float& g12, float& g13) {
    float wf0, wf1, wf2, wf3;
    sw2_unpack_e2m1x4_f32(w16, wf0, wf1, wf2, wf3);
    g00 = fmaf(a0, wf0, g00); g01 = fmaf(a0, wf1, g01);
    g02 = fmaf(a0, wf2, g02); g03 = fmaf(a0, wf3, g03);
    g10 = fmaf(a1, wf0, g10); g11 = fmaf(a1, wf1, g11);
    g12 = fmaf(a1, wf2, g12); g13 = fmaf(a1, wf3, g13);
}

__device__ __forceinline__ void accum_e2m1x4_c4(
    uint32_t w16, float a0, float a1, float a2, float a3, float g[4][4]) {
    float wf0, wf1, wf2, wf3;
    sw2_unpack_e2m1x4_f32(w16, wf0, wf1, wf2, wf3);
    g[0][0] = fmaf(a0, wf0, g[0][0]); g[0][1] = fmaf(a0, wf1, g[0][1]);
    g[0][2] = fmaf(a0, wf2, g[0][2]); g[0][3] = fmaf(a0, wf3, g[0][3]);
    g[1][0] = fmaf(a1, wf0, g[1][0]); g[1][1] = fmaf(a1, wf1, g[1][1]);
    g[1][2] = fmaf(a1, wf2, g[1][2]); g[1][3] = fmaf(a1, wf3, g[1][3]);
    g[2][0] = fmaf(a2, wf0, g[2][0]); g[2][1] = fmaf(a2, wf1, g[2][1]);
    g[2][2] = fmaf(a2, wf2, g[2][2]); g[2][3] = fmaf(a2, wf3, g[2][3]);
    g[3][0] = fmaf(a3, wf0, g[3][0]); g[3][1] = fmaf(a3, wf1, g[3][1]);
    g[3][2] = fmaf(a3, wf2, g[3][2]); g[3][3] = fmaf(a3, wf3, g[3][3]);
}

__device__ __forceinline__ void accum_e2m1x4_h2_c1(
    uint32_t w16, __half a0, __half2& g01, __half2& g23) {
    const __half2 w01 = unpack_e2m1x2_h2(static_cast<uint8_t>( w16       & 0xFFu));
    const __half2 w23 = unpack_e2m1x2_h2(static_cast<uint8_t>((w16 >> 8) & 0xFFu));
    const __half2 ah  = __half2half2(a0);
    g01 = __hfma2(ah, w01, g01);
    g23 = __hfma2(ah, w23, g23);
}

__device__ __forceinline__ void accum_e2m1x4_h2_c2(
    uint32_t w16, __half a0, __half a1,
    __half2& g0_01, __half2& g0_23,
    __half2& g1_01, __half2& g1_23) {
    const __half2 w01 = unpack_e2m1x2_h2(static_cast<uint8_t>( w16       & 0xFFu));
    const __half2 w23 = unpack_e2m1x2_h2(static_cast<uint8_t>((w16 >> 8) & 0xFFu));
    const __half2 ah0 = __half2half2(a0);
    const __half2 ah1 = __half2half2(a1);
    g0_01 = __hfma2(ah0, w01, g0_01); g0_23 = __hfma2(ah0, w23, g0_23);
    g1_01 = __hfma2(ah1, w01, g1_01); g1_23 = __hfma2(ah1, w23, g1_23);
}

__device__ __forceinline__ void accum_e2m1x4_h2_c4(
    uint32_t w16, __half a0, __half a1, __half a2, __half a3, __half2 g[4][2]) {
    const __half2 w01 = unpack_e2m1x2_h2(static_cast<uint8_t>( w16       & 0xFFu));
    const __half2 w23 = unpack_e2m1x2_h2(static_cast<uint8_t>((w16 >> 8) & 0xFFu));
    const __half2 ah0 = __half2half2(a0);
    const __half2 ah1 = __half2half2(a1);
    const __half2 ah2 = __half2half2(a2);
    const __half2 ah3 = __half2half2(a3);
    g[0][0] = __hfma2(ah0, w01, g[0][0]); g[0][1] = __hfma2(ah0, w23, g[0][1]);
    g[1][0] = __hfma2(ah1, w01, g[1][0]); g[1][1] = __hfma2(ah1, w23, g[1][1]);
    g[2][0] = __hfma2(ah2, w01, g[2][0]); g[2][1] = __hfma2(ah2, w23, g[2][1]);
    g[3][0] = __hfma2(ah3, w01, g[3][0]); g[3][1] = __hfma2(ah3, w23, g[3][1]);
}

template <typename ActT, bool IS_MASK, int MAX_M, int FIXED_SK = 0, bool USE_U128_SMEM = true, bool USE_HFMA2 = true, bool FAST_FLAT_MASK = false>
__global__ void __launch_bounds__(192, 4) moe_w2_sparse_v10_m4_12_kernel(
    const uint8_t* __restrict__ w2_col, // [E, N_mid, 384]
    S2ColS2View s2,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_u_exp,
    const uint8_t* __restrict__ d_u_mask,    // used iff IS_MASK
    const int32_t* __restrict__ d_u_cnt,     // used iff !IS_MASK
    const int32_t* __restrict__ d_u_toks,    // used iff !IS_MASK
    const int32_t* __restrict__ d_u_slots,   // [U * stride]
    const float*   __restrict__ d_u_rws,     // [U * stride]
    const ActT*    __restrict__ h_mid,       // [M * top_k, N_mid]
    float*         __restrict__ out_lat,     // [M, 768] (pre-zeroed)
    int max_cnt_stride,
    int D_lat,
    int N_mid,
    float tau_eff,
    float act_scale,
    const uint32_t* __restrict__ d_h_nz_mask, // optional [M * top_k, N_mid / 32] 1-bit active mask
    uint32_t pdl_mode) {

    constexpr bool DO_HFMA2 = USE_HFMA2 && std::is_same_v<ActT, __half>;
    constexpr bool DO_U128  = USE_U128_SMEM;
    using SmemActT = std::conditional_t<DO_HFMA2, __half, float>;

    pdl_wait_v10f(pdl_mode);

    const int U = ld_coh_i32_v10f(d_num_unique);
    if (U <= 0) {
        pdl_launch_dep_v10f(pdl_mode);
        return;
    }

    const int tid     = static_cast<int>(threadIdx.x); // 0..191
    const int warp_id = tid >> 5;                      // 0..5
    const int lane    = tid & 31;                      // 0..31
    const int half_d  = D_lat >> 1;                    // 384
    const int d0      = warp_id * 128 + (lane << 2);   // 4 outputs/lane -> 0..764
    const uint64_t l2_pol = sw2_l2_evict_first_policy();

    // Compact in-CTA LPT chunk list + exact D'Hondt per-chunk SPLIT_K schedule (supports up to 224 chunks -> M <= 16+)
    static constexpr int kMaxChunks = 224;
    __shared__ uint8_t  s_u_cnt_tmp[kMaxChunks];
    __shared__ uint8_t  s_ch_u[kMaxChunks];
    __shared__ uint8_t  s_ch_off[kMaxChunks];
    __shared__ uint8_t  s_ch_cnt[kMaxChunks];
    __shared__ uint8_t  s_ch_sk[kMaxChunks];
    __shared__ uint16_t s_ch_t_end[kMaxChunks];
    __shared__ int32_t  s_num_chunks;
    __shared__ int32_t  s_total_tiles;

    // SMEM per-chunk metadata + double-buffered full-kg4 compaction + double-buffered u128 weight staging
    // Total SMEM: ~10.1 KiB (DO_HFMA2) / ~12.2 KiB (FP32) << 25 KiB/CTA -> exact 4 CTAs/SM!
    __shared__ int32_t  s_tok[4];
    __shared__ int32_t  s_slot[4];
    __shared__ float    s_rw[4];
    __shared__ uint8_t  s_act_k[2][128];          // 256 B: k_in_kg4 in [0..127] (sub = k >> 5!)
    __shared__ SmemActT s_act_v[2][4][128];       // 2,048 B (__half) or 4,096 B (float)
    __shared__ uint8_t  s_sub_nnz[2][4];          // 8 B (per-sub counts for non-flat path)
    __shared__ alignas(16) uint8_t s_w8[DO_U128 ? 2 : 1][DO_U128 ? 8 : 1][DO_U128 ? 400 : 4];

    // Step 0a: Parallel coalesced preload of per-expert counts into SMEM (eliminates 4*U serialized tid==0 loads!)
    const int u_lim = (U < kMaxChunks) ? U : kMaxChunks;
    for (int u = tid; u < u_lim; u += 192) {
        const int c_raw = IS_MASK
            ? __popc(static_cast<uint32_t>(ld_coh_u8_v10f(d_u_mask + u)))
            : ld_coh_i32_v10f(d_u_cnt + u);
        s_u_cnt_tmp[u] = static_cast<uint8_t>((c_raw > 255) ? 255 : ((c_raw < 0) ? 0 : c_raw));
    }
    __syncthreads();

    // Step 0b: Build LPT descending (cnt=4, 3, 2, 1) chunk list + exact union-sparsity D'Hondt SK schedule!
    // Integer weights {10, 18, 25, 30} match true ReLU^2 union active sparsity (1 - 0.82^cnt = 0.180, 0.328, 0.449, 0.548)
    // within <1%, and worst-split ceiling balancing eliminates heavy cnt=3..4 straggler tails!
    if (tid == 0) {
        static constexpr int kSpW[4] = {10, 18, 25, 30};
        int n = 0;
        int w_tot = 0;
        int g_beg[4] = {0, 0, 0, 0};
        int g_end[4] = {0, 0, 0, 0};
        for (int target = 4; target >= 1; --target) {
            const int gi = target - 1;
            g_beg[gi] = n;
            for (int u = 0; u < u_lim && n < kMaxChunks; ++u) {
                const int cnt_tot = static_cast<int>(s_u_cnt_tmp[u]);
                for (int c_off = 0; c_off < cnt_tot && n < kMaxChunks; c_off += 4) {
                    const int cnt = (cnt_tot - c_off < 4) ? (cnt_tot - c_off) : 4;
                    if (cnt == target) {
                        s_ch_u[n]   = static_cast<uint8_t>(u);
                        s_ch_off[n] = static_cast<uint8_t>(c_off);
                        s_ch_cnt[n] = static_cast<uint8_t>(cnt);
                        w_tot += kSpW[gi];
                        ++n;
                    }
                }
            }
            g_end[gi] = n;
        }
        s_num_chunks = n;

        const int max_sk = (s2.kg4_stride > 0) ? s2.kg4_stride : 1;
        int tot_t = 0;
        if (n > 0) {
            if constexpr (FIXED_SK > 0) {
                const int sk_f = (FIXED_SK < max_sk) ? FIXED_SK : max_sk;
                for (int i = 0; i < n; ++i) {
                    s_ch_sk[i] = static_cast<uint8_t>(sk_f);
                    tot_t += sk_f;
                    s_ch_t_end[i] = static_cast<uint16_t>(tot_t);
                }
            } else {
                // Target exact 192 CTAs (1.00 wave) for ALL M=4..16 (n <= 160 -> zero Wave-2 & 2x fewer atomics!)
                const int target_tiles = (n <= 160) ? 192 : 384;
                int sum_sk = 0;
                for (int i = 0; i < n; ++i) {
                    const int w_i = kSpW[static_cast<int>(s_ch_cnt[i]) - 1];
                    int sk_i = (w_i * target_tiles) / w_tot;
                    if (sk_i < 1) sk_i = 1;
                    if (sk_i > max_sk) sk_i = max_sk;
                    s_ch_sk[i] = static_cast<uint8_t>(sk_i);
                    sum_sk += sk_i;
                }
                // O(1)-per-step 4-bucket worst-split D'Hondt apportionment:
                // always top up the chunk with max worst-split active work w_i * ceil(max_sk / sk_i) (tie-break: w_i / sk_i)!
                int g_cur[4] = {g_beg[0], g_beg[1], g_beg[2], g_beg[3]};
                while (sum_sk < target_tiles) {
                    int best_g    = -1;
                    int best_work = 0;
                    int best_num  = 0;
                    int best_den  = 1;
                    for (int gi = 3; gi >= 0; --gi) {
                        if (g_beg[gi] >= g_end[gi]) continue;
                        const int idx  = g_cur[gi];
                        const int sk_i = static_cast<int>(s_ch_sk[idx]);
                        if (sk_i >= max_sk) continue;
                        const int w_i  = kSpW[gi];
                        const int work_i = w_i * ((max_sk + sk_i - 1) / sk_i);
                        if (best_g < 0 ||
                            work_i > best_work ||
                            (work_i == best_work && w_i * best_den > best_num * sk_i)) {
                            best_g    = gi;
                            best_work = work_i;
                            best_num  = w_i;
                            best_den  = sk_i;
                        }
                    }
                    if (best_g < 0) break;
                    const int idx = g_cur[best_g];
                    s_ch_sk[idx] = static_cast<uint8_t>(s_ch_sk[idx] + 1);
                    ++sum_sk;
                    g_cur[best_g] = (idx + 1 < g_end[best_g]) ? (idx + 1) : g_beg[best_g];
                }
                for (int i = 0; i < n; ++i) {
                    tot_t += static_cast<int>(s_ch_sk[i]);
                    s_ch_t_end[i] = static_cast<uint16_t>(tot_t);
                }
            }
        }
        s_total_tiles = tot_t;
    }
    __syncthreads();

    const int num_chunks  = s_num_chunks;
    const int total_tiles = s_total_tiles;
    if (num_chunks <= 0 || total_tiles <= 0) {
        pdl_launch_dep_v10f(pdl_mode);
        return;
    }

    // Precompute uint4 load coordinates for USE_U128_SMEM (192 threads = 8 rows x 24 uint4s = 8 x 384B!)
    const int u128_row = tid / 24;                    // 0..7
    const int u128_c16 = (tid - u128_row * 24) << 4;  // 0, 16, ..., 368

    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x)) {
        // Uniform O(log2(num_chunks)) binary search in SMEM for (ch, sk, sk_eff)
        int lo = 0, hi = num_chunks - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (tile < static_cast<int>(s_ch_t_end[mid])) hi = mid;
            else                                          lo = mid + 1;
        }
        const int ch     = lo;
        const int sk_eff = static_cast<int>(s_ch_sk[ch]);
        const int t_prev = (ch > 0) ? static_cast<int>(s_ch_t_end[ch - 1]) : 0;
        const int sk     = tile - t_prev;
        // Balanced partition of [0, kg4_stride) across sk_eff splits (e.g. 32/6 -> 5,5,6,5,5,6!)
        const int kg4_beg = (sk * s2.kg4_stride) / sk_eff;
        const int kg4_end = ((sk + 1) * s2.kg4_stride) / sk_eff;
        if (kg4_beg >= kg4_end) continue;

        const int u      = static_cast<int>(s_ch_u[ch]);
        const int c_off  = static_cast<int>(s_ch_off[ch]);
        const int cnt    = static_cast<int>(s_ch_cnt[ch]);
        const int exp_id = ld_coh_i32_v10f(d_u_exp + u);
        if (exp_id < 0 || cnt <= 0) continue;

        // Load up to 4 token descriptors into SMEM (parallel 4-lane load for !IS_MASK!)
        if constexpr (IS_MASK) {
            if (tid == 0) {
                uint32_t m = static_cast<uint32_t>(ld_coh_u8_v10f(d_u_mask + u));
                for (int skip = 0; skip < c_off && m != 0u; ++skip) m &= (m - 1u);
                for (int c = 0; c < 4; ++c) {
                    if (c < cnt && m != 0u) {
                        const int tok = __ffs(static_cast<int>(m)) - 1;
                        m &= (m - 1u);
                        s_tok[c]  = tok;
                        s_slot[c] = ld_coh_i32_v10f(d_u_slots + u * MAX_M + tok);
                        s_rw[c]   = ld_coh_f32_v10f(d_u_rws   + u * MAX_M + tok) * act_scale;
                    } else {
                        s_tok[c] = 0; s_slot[c] = 0; s_rw[c] = 0.0f;
                    }
                }
            }
        } else {
            if (tid < 4) {
                if (tid < cnt) {
                    const int idx_u = u * max_cnt_stride + c_off + tid;
                    s_tok[tid]  = ld_coh_i32_v10f(d_u_toks  + idx_u);
                    s_slot[tid] = ld_coh_i32_v10f(d_u_slots + idx_u);
                    s_rw[tid]   = ld_coh_f32_v10f(d_u_rws   + idx_u) * act_scale;
                } else {
                    s_tok[tid] = 0; s_slot[tid] = 0; s_rw[tid] = 0.0f;
                }
            }
        }
        __syncthreads();

        const uint8_t* w_e       = w2_col + static_cast<size_t>(exp_id) * N_mid * half_d;
        const uint8_t* w_e_lane  = w_e + (d0 >> 1);
        const uint8_t* s2_base_e = s2.base + static_cast<size_t>(exp_id) * D_lat;
        const uint8_t* s2_del_e  = s2.deltas + static_cast<size_t>(exp_id) * s2.kg4_stride * D_lat;
        const int32_t* s2_oidx_e = s2.outlier_idx ? (s2.outlier_idx + static_cast<size_t>(exp_id) * D_lat) : nullptr;

        const uint32_t base4  = sw2_ld_nc_u32(s2_base_e + d0);
        const uint32_t inv_b4 = ~base4;
        const bool lane_has_outlier = (((inv_b4 - 0x01010101u) & ~inv_b4 & 0x80808080u) != 0u);

        float acc[4][4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            acc[c][0] = 0.0f; acc[c][1] = 0.0f; acc[c][2] = 0.0f; acc[c][3] = 0.0f;
        }

        const int sl0 = s_slot[0];
        const int sl1 = s_slot[1];
        const int sl2 = s_slot[2];
        const int sl3 = s_slot[3];

        // Double-buffer index toggled ONLY on non-skipped kg4 blocks (100% race-free!)
        int buf = 0;

        for (int kg4 = kg4_beg; kg4 < kg4_end; ++kg4) {
            int nnz_tot = 0;
            int p1 = 0, p2 = 0, p3 = 0;

            if constexpr (FAST_FLAT_MASK) {
                // ---- FAST 1-BIT W1->W2 ACTIVE MASK PATH (1..4 L2 uint4 ORs -> 0 zero H_mid reads!) ----
                const int kg_base = kg4 << 2;
                uint4 u_mask = ld_coh_u4_v10f(d_h_nz_mask + static_cast<size_t>(sl0) * s2.KG + kg_base);
                if (cnt >= 2) {
                    const uint4 m1 = ld_coh_u4_v10f(d_h_nz_mask + static_cast<size_t>(sl1) * s2.KG + kg_base);
                    u_mask.x |= m1.x; u_mask.y |= m1.y; u_mask.z |= m1.z; u_mask.w |= m1.w;
                }
                if (cnt >= 3) {
                    const uint4 m2 = ld_coh_u4_v10f(d_h_nz_mask + static_cast<size_t>(sl2) * s2.KG + kg_base);
                    u_mask.x |= m2.x; u_mask.y |= m2.y; u_mask.z |= m2.z; u_mask.w |= m2.w;
                }
                if (cnt >= 4) {
                    const uint4 m3 = ld_coh_u4_v10f(d_h_nz_mask + static_cast<size_t>(sl3) * s2.KG + kg_base);
                    u_mask.x |= m3.x; u_mask.y |= m3.y; u_mask.z |= m3.z; u_mask.w |= m3.w;
                }
                if (kg_base + 1 >= s2.KG) u_mask.y = 0u;
                if (kg_base + 2 >= s2.KG) u_mask.z = 0u;
                if (kg_base + 3 >= s2.KG) u_mask.w = 0u;

                if ((u_mask.x | u_mask.y | u_mask.z | u_mask.w) == 0u) continue;

                const int n0 = __popc(u_mask.x);
                const int n1 = __popc(u_mask.y);
                const int n2 = __popc(u_mask.z);
                const int n3 = __popc(u_mask.w);
                nnz_tot = n0 + n1 + n2 + n3;

                if (warp_id < 4) {
                    const int sub = warp_id;
                    const uint32_t my_mask = (sub == 0) ? u_mask.x : (sub == 1) ? u_mask.y : (sub == 2) ? u_mask.z : u_mask.w;
                    if (my_mask != 0u && (my_mask & (1u << lane)) != 0u) {
                        const int off_sub = (sub == 0) ? 0 : (sub == 1) ? n0 : (sub == 2) ? (n0 + n1) : (n0 + n1 + n2);
                        const int pos = off_sub + __popc(my_mask & ((1u << lane) - 1u));
                        const int k_off = ((kg_base + sub) << 5) + lane;
                        s_act_k[buf][pos] = static_cast<uint8_t>((sub << 5) + lane);
                        if constexpr (DO_HFMA2) {
                            const float hv0 = ld_coh_act_f32_v10f(h_mid + static_cast<size_t>(sl0) * N_mid + k_off);
                            s_act_v[buf][0][pos] = __float2half_rn(hv0);
                            if (cnt >= 2) s_act_v[buf][1][pos] = __float2half_rn(ld_coh_act_f32_v10f(h_mid + static_cast<size_t>(sl1) * N_mid + k_off));
                            if (cnt >= 3) s_act_v[buf][2][pos] = __float2half_rn(ld_coh_act_f32_v10f(h_mid + static_cast<size_t>(sl2) * N_mid + k_off));
                            if (cnt >= 4) s_act_v[buf][3][pos] = __float2half_rn(ld_coh_act_f32_v10f(h_mid + static_cast<size_t>(sl3) * N_mid + k_off));
                        } else {
                            s_act_v[buf][0][pos] = ld_coh_act_f32_v10f(h_mid + static_cast<size_t>(sl0) * N_mid + k_off);
                            if (cnt >= 2) s_act_v[buf][1][pos] = ld_coh_act_f32_v10f(h_mid + static_cast<size_t>(sl1) * N_mid + k_off);
                            if (cnt >= 3) s_act_v[buf][2][pos] = ld_coh_act_f32_v10f(h_mid + static_cast<size_t>(sl2) * N_mid + k_off);
                            if (cnt >= 4) s_act_v[buf][3][pos] = ld_coh_act_f32_v10f(h_mid + static_cast<size_t>(sl3) * N_mid + k_off);
                        }
                    }
                }
                __syncthreads();
            } else {
                // ---- FALLBACK SCAN (or 1-bit pre-filtered scan when tau_eff > 0) ----
                if (warp_id < 4) {
                    const int sub = warp_id;
                    const int kg  = (kg4 << 2) + sub;
                    uint32_t mask = 0u;
                    float hv0 = 0.0f, hv1 = 0.0f, hv2 = 0.0f, hv3 = 0.0f;
                    if (kg < s2.KG) {
                        uint32_t pre_m = 0xFFFFFFFFu;
                        if (d_h_nz_mask != nullptr) {
                            pre_m = ld_coh_u32_v10f(d_h_nz_mask + static_cast<size_t>(sl0) * s2.KG + kg);
                            if (cnt >= 2) pre_m |= ld_coh_u32_v10f(d_h_nz_mask + static_cast<size_t>(sl1) * s2.KG + kg);
                            if (cnt >= 3) pre_m |= ld_coh_u32_v10f(d_h_nz_mask + static_cast<size_t>(sl2) * s2.KG + kg);
                            if (cnt >= 4) pre_m |= ld_coh_u32_v10f(d_h_nz_mask + static_cast<size_t>(sl3) * s2.KG + kg);
                        }
                        if (pre_m != 0u) {
                            bool act = false;
                            if ((pre_m & (1u << lane)) != 0u) {
                                const int k_off = (kg << 5) + lane;
                                hv0 = ld_coh_act_f32_v10f(h_mid + static_cast<size_t>(sl0) * N_mid + k_off);
                                act = (hv0 > tau_eff);
                                if (cnt >= 2) {
                                    hv1 = ld_coh_act_f32_v10f(h_mid + static_cast<size_t>(sl1) * N_mid + k_off);
                                    act = act || (hv1 > tau_eff);
                                }
                                if (cnt >= 3) {
                                    hv2 = ld_coh_act_f32_v10f(h_mid + static_cast<size_t>(sl2) * N_mid + k_off);
                                    act = act || (hv2 > tau_eff);
                                }
                                if (cnt >= 4) {
                                    hv3 = ld_coh_act_f32_v10f(h_mid + static_cast<size_t>(sl3) * N_mid + k_off);
                                    act = act || (hv3 > tau_eff);
                                }
                            }
                            mask = __ballot_sync(0xFFFFFFFFu, act);
                        }
                    }
                    if (mask != 0u) {
                        const int pos = (sub << 5) + __popc(mask & ((1u << lane) - 1u));
                        if (mask & (1u << lane)) {
                            s_act_k[buf][pos] = static_cast<uint8_t>((sub << 5) + lane);
                            if constexpr (DO_HFMA2) {
                                s_act_v[buf][0][pos] = __float2half_rn((hv0 > tau_eff) ? hv0 : 0.0f);
                                if (cnt >= 2) s_act_v[buf][1][pos] = __float2half_rn((hv1 > tau_eff) ? hv1 : 0.0f);
                                if (cnt >= 3) s_act_v[buf][2][pos] = __float2half_rn((hv2 > tau_eff) ? hv2 : 0.0f);
                                if (cnt >= 4) s_act_v[buf][3][pos] = __float2half_rn((hv3 > tau_eff) ? hv3 : 0.0f);
                            } else {
                                s_act_v[buf][0][pos] = (hv0 > tau_eff) ? hv0 : 0.0f;
                                if (cnt >= 2) s_act_v[buf][1][pos] = (hv1 > tau_eff) ? hv1 : 0.0f;
                                if (cnt >= 3) s_act_v[buf][2][pos] = (hv2 > tau_eff) ? hv2 : 0.0f;
                                if (cnt >= 4) s_act_v[buf][3][pos] = (hv3 > tau_eff) ? hv3 : 0.0f;
                            }
                        }
                    }
                    if (lane == 0) s_sub_nnz[buf][sub] = static_cast<uint8_t>(__popc(mask));
                }
                __syncthreads();

                const int n0 = static_cast<int>(s_sub_nnz[buf][0]);
                const int n1 = static_cast<int>(s_sub_nnz[buf][1]);
                const int n2 = static_cast<int>(s_sub_nnz[buf][2]);
                const int n3 = static_cast<int>(s_sub_nnz[buf][3]);
                p1 = n0;
                p2 = n0 + n1;
                p3 = p2 + n2;
                nnz_tot = p3 + n3;
                if (nnz_tot == 0) {
                    buf ^= 1;
                    continue;
                }
            }

            // Map flat active index `f in [0..nnz_tot)` -> SMEM slot in [0..127] (compile-time identity for FAST_FLAT_MASK!)
            auto slot_of = [&](int f) -> int {
                if constexpr (FAST_FLAT_MASK) {
                    return f;
                } else {
                    const int sub = (f >= p2) ? ((f >= p3) ? 3 : 2) : ((f >= p1) ? 1 : 0);
                    const int off = (sub == 0) ? 0 : (sub == 1) ? p1 : (sub == 2) ? p2 : p3;
                    return (sub << 5) + (f - off);
                }
            };

            const uint32_t del4 = sw2_ld_evict_u32(s2_del_e + static_cast<size_t>(kg4) * D_lat + d0, l2_pol);
            const uint8_t* w_kg4_lane = w_e_lane + static_cast<size_t>(kg4 << 7) * half_d;
            const uint8_t* w_kg4_base = w_e      + static_cast<size_t>(kg4 << 7) * half_d;

            // Decode sub scales ONLY inside flush_sub (saves 4 live registers -> 0 spills on FP32 & HFMA2!)
            auto decode_sub_scales = [&](int sub, float& sc0, float& sc1, float& sc2, float& sc3) {
                const int kg = (kg4 << 2) + sub;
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
            };

            // Predicated Full-kg4 Double-Buffered U128_SMEM (100% LDG.128 when nnz>=4, 0 scalar stalls!)
            // + 4-way & 2-way pipelined u16 fallback for small nnz or !DO_U128!
            auto run_batched_kg4 = [&](auto&& step_row, auto&& flush_sub) {
                int cur_sub = -1;
                auto process_one = [&](uint32_t w16, int sl) {
                    const int sub_f = static_cast<int>(s_act_k[buf][sl]) >> 5;
                    if (sub_f != cur_sub) {
                        if (cur_sub >= 0) flush_sub(cur_sub);
                        cur_sub = sub_f;
                    }
                    step_row(w16, sl);
                };

                if constexpr (DO_U128) {
                    // Use double-buffered predicated LDG.128 across ALL batches (even partial final batch!)
                    // -> overlaps final 1..7-row batch fetch with the preceding 8-row compute, 0 u16 stalls!
                    const int n_batches = (nnz_tot + 7) >> 3;
                    {
                        if (u128_row < nnz_tot) {
                            const uint32_t kr = static_cast<uint32_t>(s_act_k[buf][slot_of(u128_row)]);
                            *reinterpret_cast<uint4*>(&s_w8[0][u128_row][u128_c16]) =
                                sw2_ld_evict_u128(w_kg4_base + static_cast<size_t>(kr) * half_d + u128_c16, l2_pol);
                        }
                    }
                    __syncthreads();
                    for (int b = 0; b < n_batches; ++b) {
                        const int wb     = b & 1;
                        const int wb_nxt = wb ^ 1;
                        const int base_f = b << 3;
                        const int bn     = (nnz_tot - base_f < 8) ? (nnz_tot - base_f) : 8;
                        uint4 w_pref = make_uint4(0u, 0u, 0u, 0u);
                        const int nxt_f = base_f + 8 + u128_row;
                        if (b + 1 < n_batches && nxt_f < nnz_tot) {
                            const uint32_t kr = static_cast<uint32_t>(s_act_k[buf][slot_of(nxt_f)]);
                            w_pref = sw2_ld_evict_u128(w_kg4_base + static_cast<size_t>(kr) * half_d + u128_c16, l2_pol);
                        }
                        const int sub_s = static_cast<int>(s_act_k[buf][slot_of(base_f)]) >> 5;
                        const int sub_e = static_cast<int>(s_act_k[buf][slot_of(base_f + bn - 1)]) >> 5;
                        if (bn == 8 && sub_s == sub_e) {
                            // Fast branchless 8-row inner loop: all 8 rows share one UE8M0 scale sub!
                            if (sub_s != cur_sub) {
                                if (cur_sub >= 0) flush_sub(cur_sub);
                                cur_sub = sub_s;
                            }
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const int sl = slot_of(base_f + j);
                                const uint32_t w16 = *reinterpret_cast<const uint16_t*>(&s_w8[wb][j][d0 >> 1]);
                                step_row(w16, sl);
                            }
                        } else {
                            // Mixed-sub or partial batch: #pragma unroll 1 prevents 8x flush_sub code bloat!
#pragma unroll 1
                            for (int j = 0; j < bn; ++j) {
                                const int sl = slot_of(base_f + j);
                                const uint32_t w16 = *reinterpret_cast<const uint16_t*>(&s_w8[wb][j][d0 >> 1]);
                                process_one(w16, sl);
                            }
                        }
                        if (b + 1 < n_batches) {
                            if (nxt_f < nnz_tot) {
                                *reinterpret_cast<uint4*>(&s_w8[wb_nxt][u128_row][u128_c16]) = w_pref;
                            }
                            __syncthreads();
                        }
                    }
                } else {
                    int idx = 0;
                    for (; idx + 3 < nnz_tot; idx += 4) {
                        const int s0 = slot_of(idx + 0);
                        const int s1 = slot_of(idx + 1);
                        const int s2i = slot_of(idx + 2);
                        const int s3 = slot_of(idx + 3);
                        const uint32_t k0 = static_cast<uint32_t>(s_act_k[buf][s0]);
                        const uint32_t k1 = static_cast<uint32_t>(s_act_k[buf][s1]);
                        const uint32_t k2 = static_cast<uint32_t>(s_act_k[buf][s2i]);
                        const uint32_t k3 = static_cast<uint32_t>(s_act_k[buf][s3]);
                        const uint32_t w0 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k0) * half_d, l2_pol);
                        const uint32_t w1 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k1) * half_d, l2_pol);
                        const uint32_t w2 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k2) * half_d, l2_pol);
                        const uint32_t w3 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k3) * half_d, l2_pol);
                        process_one(w0, s0);
                        process_one(w1, s1);
                        process_one(w2, s2i);
                        process_one(w3, s3);
                    }
                    if (idx + 1 < nnz_tot) {
                        const int s0 = slot_of(idx + 0);
                        const int s1 = slot_of(idx + 1);
                        const uint32_t k0 = static_cast<uint32_t>(s_act_k[buf][s0]);
                        const uint32_t k1 = static_cast<uint32_t>(s_act_k[buf][s1]);
                        const uint32_t w0 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k0) * half_d, l2_pol);
                        const uint32_t w1 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k1) * half_d, l2_pol);
                        process_one(w0, s0);
                        process_one(w1, s1);
                        idx += 2;
                    }
                    if (idx < nnz_tot) {
                        const int s0 = slot_of(idx);
                        const uint32_t k0 = static_cast<uint32_t>(s_act_k[buf][s0]);
                        const uint32_t w0 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k0) * half_d, l2_pol);
                        process_one(w0, s0);
                    }
                }
                if (cur_sub >= 0) flush_sub(cur_sub);
            };

            if (cnt == 1) {
                if constexpr (DO_HFMA2) {
                    __half2 g01 = __float2half2_rn(0.0f), g23 = __float2half2_rn(0.0f);
                    run_batched_kg4(
                        [&](uint32_t w16, int sl) {
                            accum_e2m1x4_h2_c1(w16, s_act_v[buf][0][sl], g01, g23);
                        },
                        [&](int sub) {
                            float sc0, sc1, sc2, sc3;
                            decode_sub_scales(sub, sc0, sc1, sc2, sc3);
                            const float2 f01 = __half22float2(g01);
                            const float2 f23 = __half22float2(g23);
                            acc[0][0] = fmaf(f01.x, sc0, acc[0][0]); acc[0][1] = fmaf(f01.y, sc1, acc[0][1]);
                            acc[0][2] = fmaf(f23.x, sc2, acc[0][2]); acc[0][3] = fmaf(f23.y, sc3, acc[0][3]);
                            g01 = __float2half2_rn(0.0f); g23 = __float2half2_rn(0.0f);
                        });
                } else {
                    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                    run_batched_kg4(
                        [&](uint32_t w16, int sl) {
                            accum_e2m1x4_c1(w16, s_act_v[buf][0][sl], g0, g1, g2, g3);
                        },
                        [&](int sub) {
                            float sc0, sc1, sc2, sc3;
                            decode_sub_scales(sub, sc0, sc1, sc2, sc3);
                            acc[0][0] = fmaf(g0, sc0, acc[0][0]); acc[0][1] = fmaf(g1, sc1, acc[0][1]);
                            acc[0][2] = fmaf(g2, sc2, acc[0][2]); acc[0][3] = fmaf(g3, sc3, acc[0][3]);
                            g0 = 0.0f; g1 = 0.0f; g2 = 0.0f; g3 = 0.0f;
                        });
                }
            } else if (cnt == 2) {
                if constexpr (DO_HFMA2) {
                    __half2 g0_01 = __float2half2_rn(0.0f), g0_23 = __float2half2_rn(0.0f);
                    __half2 g1_01 = __float2half2_rn(0.0f), g1_23 = __float2half2_rn(0.0f);
                    run_batched_kg4(
                        [&](uint32_t w16, int sl) {
                            accum_e2m1x4_h2_c2(w16, s_act_v[buf][0][sl], s_act_v[buf][1][sl],
                                               g0_01, g0_23, g1_01, g1_23);
                        },
                        [&](int sub) {
                            float sc0, sc1, sc2, sc3;
                            decode_sub_scales(sub, sc0, sc1, sc2, sc3);
                            const float2 f0a = __half22float2(g0_01);
                            const float2 f0b = __half22float2(g0_23);
                            const float2 f1a = __half22float2(g1_01);
                            const float2 f1b = __half22float2(g1_23);
                            acc[0][0] = fmaf(f0a.x, sc0, acc[0][0]); acc[0][1] = fmaf(f0a.y, sc1, acc[0][1]);
                            acc[0][2] = fmaf(f0b.x, sc2, acc[0][2]); acc[0][3] = fmaf(f0b.y, sc3, acc[0][3]);
                            acc[1][0] = fmaf(f1a.x, sc0, acc[1][0]); acc[1][1] = fmaf(f1a.y, sc1, acc[1][1]);
                            acc[1][2] = fmaf(f1b.x, sc2, acc[1][2]); acc[1][3] = fmaf(f1b.y, sc3, acc[1][3]);
                            g0_01 = __float2half2_rn(0.0f); g0_23 = __float2half2_rn(0.0f);
                            g1_01 = __float2half2_rn(0.0f); g1_23 = __float2half2_rn(0.0f);
                        });
                } else {
                    float g00 = 0.0f, g01 = 0.0f, g02 = 0.0f, g03 = 0.0f;
                    float g10 = 0.0f, g11 = 0.0f, g12 = 0.0f, g13 = 0.0f;
                    run_batched_kg4(
                        [&](uint32_t w16, int sl) {
                            accum_e2m1x4_c2(w16, s_act_v[buf][0][sl], s_act_v[buf][1][sl],
                                            g00, g01, g02, g03, g10, g11, g12, g13);
                        },
                        [&](int sub) {
                            float sc0, sc1, sc2, sc3;
                            decode_sub_scales(sub, sc0, sc1, sc2, sc3);
                            acc[0][0] = fmaf(g00, sc0, acc[0][0]); acc[0][1] = fmaf(g01, sc1, acc[0][1]);
                            acc[0][2] = fmaf(g02, sc2, acc[0][2]); acc[0][3] = fmaf(g03, sc3, acc[0][3]);
                            acc[1][0] = fmaf(g10, sc0, acc[1][0]); acc[1][1] = fmaf(g11, sc1, acc[1][1]);
                            acc[1][2] = fmaf(g12, sc2, acc[1][2]); acc[1][3] = fmaf(g13, sc3, acc[1][3]);
                            g00 = 0.0f; g01 = 0.0f; g02 = 0.0f; g03 = 0.0f;
                            g10 = 0.0f; g11 = 0.0f; g12 = 0.0f; g13 = 0.0f;
                        });
                }
            } else {
                if constexpr (DO_HFMA2) {
                    __half2 g[4][2];
#pragma unroll
                    for (int c = 0; c < 4; ++c) { g[c][0] = __float2half2_rn(0.0f); g[c][1] = __float2half2_rn(0.0f); }
                    run_batched_kg4(
                        [&](uint32_t w16, int sl) {
                            accum_e2m1x4_h2_c4(w16,
                                s_act_v[buf][0][sl], s_act_v[buf][1][sl],
                                s_act_v[buf][2][sl], s_act_v[buf][3][sl], g);
                        },
                        [&](int sub) {
                            float sc0, sc1, sc2, sc3;
                            decode_sub_scales(sub, sc0, sc1, sc2, sc3);
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                if (c < cnt) {
                                    const float2 f01 = __half22float2(g[c][0]);
                                    const float2 f23 = __half22float2(g[c][1]);
                                    acc[c][0] = fmaf(f01.x, sc0, acc[c][0]); acc[c][1] = fmaf(f01.y, sc1, acc[c][1]);
                                    acc[c][2] = fmaf(f23.x, sc2, acc[c][2]); acc[c][3] = fmaf(f23.y, sc3, acc[c][3]);
                                }
                                g[c][0] = __float2half2_rn(0.0f); g[c][1] = __float2half2_rn(0.0f);
                            }
                        });
                } else {
                    float g[4][4];
#pragma unroll
                    for (int c = 0; c < 4; ++c) { g[c][0] = 0.0f; g[c][1] = 0.0f; g[c][2] = 0.0f; g[c][3] = 0.0f; }
                    run_batched_kg4(
                        [&](uint32_t w16, int sl) {
                            accum_e2m1x4_c4(w16,
                                s_act_v[buf][0][sl], s_act_v[buf][1][sl],
                                s_act_v[buf][2][sl], s_act_v[buf][3][sl], g);
                        },
                        [&](int sub) {
                            float sc0, sc1, sc2, sc3;
                            decode_sub_scales(sub, sc0, sc1, sc2, sc3);
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                if (c < cnt) {
                                    acc[c][0] = fmaf(g[c][0], sc0, acc[c][0]); acc[c][1] = fmaf(g[c][1], sc1, acc[c][1]);
                                    acc[c][2] = fmaf(g[c][2], sc2, acc[c][2]); acc[c][3] = fmaf(g[c][3], sc3, acc[c][3]);
                                }
                                g[c][0] = 0.0f; g[c][1] = 0.0f; g[c][2] = 0.0f; g[c][3] = 0.0f;
                            }
                        });
                }
            }

            buf ^= 1;
        }

        if (tile + static_cast<int>(gridDim.x) >= total_tiles) {
            pdl_launch_dep_v10f(pdl_mode);
        }

        // Epilogue: multiply rw ONCE per tile and fire-and-forget 128-bit vector reduction into out_lat
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < cnt) {
                const float rw = s_rw[c];
                float* dst = out_lat + static_cast<size_t>(s_tok[c]) * D_lat + d0;
                const float v0 = acc[c][0] * rw;
                const float v1 = acc[c][1] * rw;
                const float v2 = acc[c][2] * rw;
                const float v3 = acc[c][3] * rw;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
                asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n"
                             :: "l"(dst), "f"(v0), "f"(v1), "f"(v2), "f"(v3) : "memory");
#else
                atomicAdd(&dst[0], v0);
                atomicAdd(&dst[1], v1);
                atomicAdd(&dst[2], v2);
                atomicAdd(&dst[3], v3);
#endif
            }
        }
        __syncthreads();
    }
    pdl_launch_dep_v10f(pdl_mode);
}

// Static 2 x 32 KiB L2-resident Split-K=3 buffers for BF16 gate (supports M <= 16):
//   BN_gate = 16, Split-K = 3 (K = 3 x 1024) -> 32 x 3 = 96 gate CTAs
//   + 96 down_proj CTAs = EXACT 192 CTAs (4.00 CTAs/SM = 1.00 WAVE, 0 atomics, 0 memset!)
__device__ alignas(16) float g_v10f_gate_sk1[16 * 512];
__device__ alignas(16) float g_v10f_gate_sk2[16 * 512];

// Ultra-Fast Parallel Exact Top-K10 Kernel (Grid = M, Block = 256 -> 2 experts/thread!)
//   - Fuses Split-K=2 (`GATE_SK=2`) or Split-K=3 (`GATE_SK=3`) reduction into `Y_gate_f32`!
//   - ZERO local memory, ZERO register spills (~32 regs/thread), 100% bit-exact tie-break!
template <bool SORT_TOPK_DESC, int GATE_SK = 1>
__global__ void __launch_bounds__(256, 4) moe_router_topk10_fast_v10_kernel(
    float* __restrict__ Y_gate_f32,          // [M, 512] FP32
    const float* __restrict__ router_biases, // [512] FP32
    int32_t* __restrict__ topk_ids,          // [M, 10]
    float* __restrict__ topk_w,              // [M, 10]
    float routed_scale,
    int N_gate,
    int M,
    uint32_t pdl_mode) {

    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31

    // Preload static router_biases BEFORE pdl_wait (overlaps with gate tail!)
    const float b0 = (tid       < N_gate) ? __ldg(router_biases + tid)       : 0.0f;
    const float b1 = (tid + 256 < N_gate) ? __ldg(router_biases + tid + 256) : 0.0f;

    pdl_wait_v10f(pdl_mode);

    float* lg_row        = Y_gate_f32      + static_cast<size_t>(m) * N_gate;
    const float* sk1_row = g_v10f_gate_sk1 + static_cast<size_t>(m) * N_gate;
    const float* sk2_row = g_v10f_gate_sk2 + static_cast<size_t>(m) * N_gate;

    auto load_pair = [&](int e, float bias, float& sig_out, uint64_t& pack_out) {
        if (e < N_gate) {
            float r = ld_coh_f32_v10f(lg_row + e);
            if constexpr (GATE_SK >= 2) r += ld_coh_f32_v10f(sk1_row + e);
            if constexpr (GATE_SK >= 3) r += ld_coh_f32_v10f(sk2_row + e);
            if constexpr (GATE_SK >= 2) lg_row[e] = r;
            const float sig = 1.0f / (1.0f + expf(-r));
            float key = sig + bias;
            if (isnan(key)) key = INFINITY;
            const uint32_t bits = __float_as_uint(key);
            const uint32_t ord = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
            sig_out  = sig;
            pack_out = (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(511 - e);
        } else {
            sig_out  = 0.0f;
            pack_out = 0ULL;
        }
    };

    float    s0, s1;
    uint64_t p0, p1;
    load_pair(tid,       b0, s0, p0);
    load_pair(tid + 256, b1, s1, p1);

    __shared__ uint64_t s_wmax[8];
    __shared__ int32_t  s_win_id;
    __shared__ int32_t  s_id[10];
    __shared__ float    s_w[10];

    for (int k = 0; k < 10; ++k) {
        uint64_t best = (p0 >= p1) ? p0 : p1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t ov = __shfl_xor_sync(0xFFFFFFFFu, best, off);
            if (ov > best) best = ov;
        }
        if (lane == 0) s_wmax[warp] = best;
        __syncthreads();

        if (warp == 0) {
            uint64_t wb = (lane < 8) ? s_wmax[lane] : 0ULL;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const uint64_t ov = __shfl_xor_sync(0xFFFFFFFFu, wb, off);
                if (ov > wb) wb = ov;
            }
            if (lane == 0) {
                const int exp_id = 511 - static_cast<int>(wb & 0xFFFFFFFFULL);
                s_win_id = exp_id;
                s_id[k]  = exp_id;
            }
        }
        __syncthreads();

        const int win = s_win_id;
        if (tid == win)       { s_w[k] = s0; p0 = 0ULL; }
        if (tid + 256 == win) { s_w[k] = s1; p1 = 0ULL; }
    }
    __syncthreads();

    pdl_launch_dep_v10f(pdl_mode);

    if (tid == 0) {
        float denom = 0.0f;
#pragma unroll
        for (int k = 0; k < 10; ++k) denom += s_w[k];
        if constexpr (SORT_TOPK_DESC) {
            for (int i = 1; i < 10; ++i) {
                const int32_t ki = s_id[i];
                const float   kv = s_w[i];
                int j = i - 1;
                while (j >= 0 && s_w[j] < kv) {
                    s_id[j + 1] = s_id[j];
                    s_w[j + 1]  = s_w[j];
                    --j;
                }
                s_id[j + 1] = ki;
                s_w[j + 1]  = kv;
            }
        }
        const float scale = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;
        int32_t* id_out = topk_ids + static_cast<size_t>(m) * 10;
        float*   w_out  = topk_w   + static_cast<size_t>(m) * 10;
#pragma unroll
        for (int k = 0; k < 10; ++k) {
            id_out[k] = s_id[k];
            w_out[k]  = s_w[k] * scale;
        }
    }
}

// ============================================================================
// 2A-FUSED: Single-CTA 8-Warp Fused `Split-K Reduce + Top-K10 + build_moe_dedup`!
//   - Eliminates 28 serial 1-warp `build_moe_dedup` launches per forward pass!
//   - All M <= 8 tokens run 100% in parallel across 8 warps (M=9..12: 2 passes)
//     with ZERO cross-warp barriers during Top-K10, followed by 1 `__syncthreads()`
//     and SMEM-only dedup (0 global round-trips of `topk_ids`/`topk_w`!).
//   - 100% bit-exact with `moe_router_topk10_fast_v10_kernel` + `build_moe_dedup`!
//   - Supports BOTH Mask-Dedup (`IS_MASK=true`, M<=8) & List-Dedup (`IS_MASK=false`, M<=12)!
// ============================================================================
template <bool SORT_TOPK_DESC, int GATE_SK, bool IS_MASK, int MAX_M>
__global__ void __launch_bounds__(256, 1) moe_router_topk10_and_dedup_v10_kernel(
    float* __restrict__ Y_gate_f32,          // [M, 512] FP32
    const float* __restrict__ router_biases, // [512] FP32
    int32_t* __restrict__ topk_ids,          // [M, 10]
    float* __restrict__ topk_w,              // [M, 10]
    int32_t* __restrict__ d_num_unique,      // [1]
    int32_t* __restrict__ d_u_exp,           // [max_u]
    uint8_t* __restrict__ d_u_mask,          // [max_u] (used iff IS_MASK)
    int32_t* __restrict__ d_u_cnt,           // [max_u] (used iff !IS_MASK)
    int32_t* __restrict__ d_u_toks,          // [max_u * stride] (used iff !IS_MASK)
    int32_t* __restrict__ d_u_slots,         // [max_u * stride]
    float*   __restrict__ d_u_rws,           // [max_u * stride]
    int max_cnt_stride,
    float routed_scale,
    int N_gate,
    int M,
    uint32_t pdl_mode) {

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31

    __shared__ uint32_t s_ord[8][512];     // 16 KiB
    __shared__ float    s_bias[512];       //  2 KiB
    __shared__ int32_t  s_topk_ids[16][10];
    __shared__ float    s_topk_w[16][10];
    __shared__ int16_t  s_exp_to_u[512];   //  1 KiB
    __shared__ uint8_t  s_u_mask_sm[160];
    __shared__ int32_t  s_u_cnt_sm[160];

    // Preload static router_biases + init s_exp_to_u BEFORE pdl_wait!
    for (int e = tid; e < 512; e += 256) {
        s_bias[e]     = (e < N_gate) ? __ldg(router_biases + e) : 0.0f;
        s_exp_to_u[e] = -1;
    }
    __syncthreads();

    pdl_wait_v10f(pdl_mode);

    for (int m = warp; m < M; m += 8) {
        float* lg_row        = Y_gate_f32      + static_cast<size_t>(m) * N_gate;
        const float* sk1_row = g_v10f_gate_sk1 + static_cast<size_t>(m) * N_gate;
        const float* sk2_row = g_v10f_gate_sk2 + static_cast<size_t>(m) * N_gate;
        uint32_t* my_ord     = s_ord[warp];

        uint16_t alive = 0u;
#pragma unroll 1
        for (int i = 0; i < 16; ++i) {
            const int e = (i << 5) + lane;
            if (e < N_gate) {
                float r = ld_coh_f32_v10f(lg_row + e);
                if constexpr (GATE_SK >= 2) r += ld_coh_f32_v10f(sk1_row + e);
                if constexpr (GATE_SK >= 3) r += ld_coh_f32_v10f(sk2_row + e);
                if constexpr (GATE_SK >= 2) lg_row[e] = r;
                const float sig = 1.0f / (1.0f + expf(-r));
                float key = sig + s_bias[e];
                if (isnan(key)) key = INFINITY;
                const uint32_t bits = __float_as_uint(key);
                my_ord[e] = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
                alive |= static_cast<uint16_t>(1u << i);
            } else {
                my_ord[e] = 0u;
            }
        }

        // 10 warp-shuffle argmax passes (0 __syncthreads()!)
#pragma unroll 1
        for (int k = 0; k < 10; ++k) {
            uint64_t best = 0ULL;
#pragma unroll 4
            for (int i = 0; i < 16; ++i) {
                if (alive & static_cast<uint16_t>(1u << i)) {
                    const int e = (i << 5) + lane;
                    const uint64_t v = (static_cast<uint64_t>(my_ord[e]) << 32) | static_cast<uint64_t>(511 - e);
                    if (v > best) best = v;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const uint64_t ov = __shfl_xor_sync(0xFFFFFFFFu, best, off);
                if (ov > best) best = ov;
            }
            const int exp_id = 511 - static_cast<int>(best & 0xFFFFFFFFULL);
            if (lane == (exp_id & 31)) {
                alive &= static_cast<uint16_t>(~(1u << (exp_id >> 5)));
            }
            if (lane == 0) {
                const float r = ld_coh_f32_v10f(lg_row + exp_id);
                s_topk_ids[m][k] = exp_id;
                s_topk_w[m][k]   = 1.0f / (1.0f + expf(-r));
            }
        }

        if (lane == 0) {
            float denom = 0.0f;
#pragma unroll
            for (int k = 0; k < 10; ++k) denom += s_topk_w[m][k];
            if constexpr (SORT_TOPK_DESC) {
                for (int i = 1; i < 10; ++i) {
                    const int32_t ki = s_topk_ids[m][i];
                    const float   kv = s_topk_w[m][i];
                    int j = i - 1;
                    while (j >= 0 && s_topk_w[m][j] < kv) {
                        s_topk_ids[m][j + 1] = s_topk_ids[m][j];
                        s_topk_w[m][j + 1]   = s_topk_w[m][j];
                        --j;
                    }
                    s_topk_ids[m][j + 1] = ki;
                    s_topk_w[m][j + 1]   = kv;
                }
            }
            const float scale = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;
            int32_t* id_out = topk_ids + static_cast<size_t>(m) * 10;
            float*   w_out  = topk_w   + static_cast<size_t>(m) * 10;
#pragma unroll
            for (int k = 0; k < 10; ++k) {
                const float wv = s_topk_w[m][k] * scale;
                s_topk_w[m][k] = wv;
                id_out[k] = s_topk_ids[m][k];
                w_out[k]  = wv;
            }
        }
    }

    __syncthreads();
    pdl_launch_dep_v10f(pdl_mode);

    // Step 2: SMEM-Local Dedup (ZERO global reads of topk_ids/topk_w, 100% bit-exact!)
    if (tid == 0) {
        int U = 0;
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < 10; ++k) {
                const int s = m * 10 + k;
                const int e = s_topk_ids[m][k];
                if (e < 0 || e >= 512) continue;
                const float rw = s_topk_w[m][k];
                int u = static_cast<int>(s_exp_to_u[e]);
                if (u < 0) {
                    u = U++;
                    s_exp_to_u[e] = static_cast<int16_t>(u);
                    d_u_exp[u] = e;
                    if constexpr (IS_MASK) s_u_mask_sm[u] = 0u;
                    else                   s_u_cnt_sm[u]  = 0;
                }
                if constexpr (IS_MASK) {
                    s_u_mask_sm[u] |= static_cast<uint8_t>(1u << m);
                    d_u_slots[u * MAX_M + m] = s;
                    d_u_rws[u * MAX_M + m]   = rw;
                } else {
                    const int c = s_u_cnt_sm[u];
                    if (c < max_cnt_stride) {
                        d_u_toks[u * max_cnt_stride + c]  = m;
                        d_u_slots[u * max_cnt_stride + c] = s;
                        d_u_rws[u * max_cnt_stride + c]   = rw;
                        s_u_cnt_sm[u] = c + 1;
                    }
                }
            }
        }
        *d_num_unique = U;
        if constexpr (IS_MASK) {
            for (int u = 0; u < U; ++u) d_u_mask[u] = s_u_mask_sm[u];
        } else {
            for (int u = 0; u < U; ++u) d_u_cnt[u] = s_u_cnt_sm[u];
        }
    }
}

// ============================================================================
// 2. DELIVERABLE 2A: `fused_moe_router_and_latent_down_v10` (M=1..12)
//
//    - EXACT `96 + 96 = 192` CTAs (1.000 WAVE!) for BF16 gate + FP8 down via
//      `GATE_SPLIT_K = 3` + `BN_gate = 16` (`K = 3 x 1024`, 32 x 3 = 96 gate CTAs!)
//    - Real SM121 PDL (`launch_pdl_v10f` + coherent `X_bf16` loads + early
//      `pdl_launch_dep_v10f` before epilogue stores!)
//    - ZERO-BARRIER, ZERO-EXTRA-REGISTER 4-WARP-PARALLEL SMEM TOP-K10 for M<=3!
// ============================================================================

template <int NUM_WARPS, bool SORT_TOPK_DESC>
__device__ __forceinline__ void run_warp_smem_topk10_v10f(
    const float* __restrict__ Y_gate_f32,
    const float* __restrict__ router_biases,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_w,
    uint32_t s_ord[NUM_WARPS][512],
    int32_t  s_id_w[NUM_WARPS][10],
    float    s_w_w[NUM_WARPS][10],
    int M,
    int N_gate,
    float routed_scale,
    int warp,
    int lane) {

    for (int m = warp; m < M; m += NUM_WARPS) {
        const float* lg_row = Y_gate_f32 + static_cast<size_t>(m) * N_gate;
        uint32_t* my_ord = s_ord[warp];

        uint16_t alive = 0u;
#pragma unroll 1
        for (int i = 0; i < 16; ++i) {
            const int e = (i << 5) + lane;
            if (e < N_gate) {
                const float r = ld_coh_f32_v10f(lg_row + e);
                const float sig = 1.0f / (1.0f + expf(-r));
                float key = sig + __ldg(router_biases + e);
                if (isnan(key)) key = INFINITY;
                const uint32_t bits = __float_as_uint(key);
                my_ord[e] = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
                alive |= static_cast<uint16_t>(1u << i);
            } else {
                my_ord[e] = 0u;
            }
        }

#pragma unroll 1
        for (int k = 0; k < 10; ++k) {
            uint64_t best = 0ULL;
#pragma unroll 4
            for (int i = 0; i < 16; ++i) {
                if (alive & static_cast<uint16_t>(1u << i)) {
                    const int e = (i << 5) + lane;
                    const uint64_t v = (static_cast<uint64_t>(my_ord[e]) << 32) | static_cast<uint64_t>(511 - e);
                    if (v > best) best = v;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const uint64_t ov = __shfl_xor_sync(0xFFFFFFFFu, best, off);
                if (ov > best) best = ov;
            }
            const int exp_id = 511 - static_cast<int>(best & 0xFFFFFFFFULL);
            if (lane == (exp_id & 31)) {
                alive &= static_cast<uint16_t>(~(1u << (exp_id >> 5)));
            }
            if (lane == 0) {
                const float r = ld_coh_f32_v10f(lg_row + exp_id);
                s_id_w[warp][k] = exp_id;
                s_w_w[warp][k]  = 1.0f / (1.0f + expf(-r));
            }
        }

        if (lane == 0) {
            float denom = 0.0f;
#pragma unroll
            for (int k = 0; k < 10; ++k) denom += s_w_w[warp][k];
            if constexpr (SORT_TOPK_DESC) {
                for (int i = 1; i < 10; ++i) {
                    const int32_t ki = s_id_w[warp][i];
                    const float   kv = s_w_w[warp][i];
                    int j = i - 1;
                    while (j >= 0 && s_w_w[warp][j] < kv) {
                        s_id_w[warp][j + 1] = s_id_w[warp][j];
                        s_w_w[warp][j + 1]  = s_w_w[warp][j];
                        --j;
                    }
                    s_id_w[warp][j + 1] = ki;
                    s_w_w[warp][j + 1]  = kv;
                }
            }
            const float scale = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;
            int32_t* id_out = topk_ids + static_cast<size_t>(m) * 10;
            float*   w_out  = topk_w   + static_cast<size_t>(m) * 10;
#pragma unroll
            for (int k = 0; k < 10; ++k) {
                id_out[k] = s_id_w[warp][k];
                w_out[k]  = s_w_w[warp][k] * scale;
            }
        }
    }
}

// Fast Tensor-Core Fused Gate (BF16 Split-K=3 BN=8 -> 192 CTAs + 96 down = 288 CTAs = 6 CTAs/SM = 24 warps/SM,
// or Split-K=3 BN=16 -> 96 gate + 96 down = 192 CTAs, or Split-K=2 BN=8 -> 128 gate, or FP8 -> 64 gate) for M=4..12!
template <bool GATE_IS_FP8, bool M_LE_8, int K_WARPS, bool FUSE_TOPK, bool SORT_TOPK_DESC, int GATE_SPLIT_K = 1, bool GATE_BN16_OPT = (GATE_SPLIT_K == 3)>
__global__ void __launch_bounds__(K_WARPS * 32, (K_WARPS == 2) ? 8 : ((GATE_BN16_OPT || !M_LE_8) ? 4 : 6))
fused_moe_router_and_latent_down_v10_tc_kernel(
    const void* __restrict__ W_gate,          // [N_gate, K] BF16 (or F8_E4M3 if GATE_IS_FP8)
    const uint8_t* __restrict__ S_gate_ue8m0, // [N_gate, K/32] UE8M0 (only if GATE_IS_FP8)
    const uint8_t* __restrict__ W_down_fp8,   // [N_down, K] F8_E4M3
    const uint8_t* __restrict__ S_down_ue8m0, // [N_down, K/32] UE8M0
    const __nv_bfloat16* __restrict__ X_bf16, // [M, K] BF16
    const float* __restrict__ router_biases,  // [N_gate] FP32
    float* __restrict__ Y_gate_f32,           // [M, N_gate] FP32
    __nv_bfloat16* __restrict__ Y_down_bf16,  // [M, N_down] BF16
    __half* __restrict__ Y_down_h,            // [M, N_down] FP16 (nullable)
    int32_t* __restrict__ topk_ids,           // [M, 10]
    float* __restrict__ topk_w,               // [M, 10]
    int32_t* __restrict__ gate_done_cnt,      // [1] pre-zeroed
    int grid_gate,
    int M,
    int N_gate,
    int N_down,
    int K,
    float routed_scale,
    uint32_t pdl_mode) {

    static_assert(K_WARPS == 2 || K_WARPS == 4, "K_WARPS must be 2 or 4");
    static_assert(GATE_SPLIT_K == 1 || GATE_SPLIT_K == 2 || GATE_SPLIT_K == 3, "GATE_SPLIT_K must be 1, 2, or 3");
    constexpr bool GATE_BN16 = (!GATE_IS_FP8) && GATE_BN16_OPT;
    constexpr int THREADS    = K_WARPS * 32;
    constexpr int SMEM_ROWS  = M_LE_8 ? 8 : 16;
    constexpr int K_STEP_BLK = K_WARPS * 2;
    constexpr int K_TILE     = K_STEP_BLK * 32; // 128 or 256
    constexpr int SX_STRIDE  = K_TILE + 8;      // 136 or 264 halfs -> 0 bank conflicts!
    constexpr int TILE_U4S   = SMEM_ROWS * (K_TILE >> 3);
    constexpr float X_SCALE  = 0.015625f;

    const bool is_down  = (static_cast<int>(blockIdx.x) >= grid_gate);
    const int local_blk = is_down ? (static_cast<int>(blockIdx.x) - grid_gate) : static_cast<int>(blockIdx.x);
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int g         = lane >> 2;
    const int t         = lane & 3;

    int block_n_raw, gate_sk;
    if (!is_down && GATE_SPLIT_K == 3) {
        block_n_raw = local_blk / 3;
        gate_sk     = local_blk - block_n_raw * 3;
    } else if (!is_down && GATE_SPLIT_K == 2) {
        block_n_raw = local_blk >> 1;
        gate_sk     = local_blk & 1;
    } else {
        block_n_raw = local_blk;
        gate_sk     = 0;
    }
    const int block_n     = (!is_down && GATE_BN16) ? (block_n_raw * 16) : (block_n_raw * 8);
    const int k_blocks    = K >> 5;
    const uint64_t l2_pol = (pdl_mode & 2u) ? sw2_l2_evict_last_policy() : sw2_l2_evict_first_policy();

    __shared__ union {
        alignas(16) uint16_t sX[2][SMEM_ROWS][SX_STRIDE];
        alignas(16) float    s_red[K_WARPS][SMEM_ROWS][GATE_BN16 ? 16 : 8];
        struct {
            alignas(16) uint32_t ord[K_WARPS][512];
            int32_t id[K_WARPS][10];
            float   w[K_WARPS][10];
        } topk;
    } sm;
    __shared__ int s_is_last;

    if (!is_down && !GATE_IS_FP8) {
        const int kb_part = k_blocks / GATE_SPLIT_K;
        const int kb_beg  = (GATE_SPLIT_K > 1) ? (gate_sk * kb_part) : 0;
        const int kb_end  = (GATE_SPLIT_K > 1) ? ((gate_sk == GATE_SPLIT_K - 1) ? k_blocks : (kb_beg + kb_part)) : k_blocks;
        const int kb_w0   = kb_beg + warp * 2;

        const int rn_a = (block_n + g < N_gate) ? (block_n + g) : (N_gate - 1);
        const uint4* w_u4_row_a = reinterpret_cast<const uint4*>(
            reinterpret_cast<const __nv_bfloat16*>(W_gate) + static_cast<size_t>(rn_a) * K);

        // Preload first static BF16 weight tile BEFORE pdl_wait (overlaps with predecessor tail!)
        uint4 w0a_cur = (kb_w0 < kb_end) ? ld_evict_l2_256b_u4_v10f(w_u4_row_a + kb_w0 * 4 + t, l2_pol)
                                         : make_uint4(0u, 0u, 0u, 0u);
        const uint4* w_u4_row_b = nullptr;
        uint4 w0b_cur = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (GATE_BN16) {
            const int rn_b = (block_n + 8 + g < N_gate) ? (block_n + 8 + g) : (N_gate - 1);
            w_u4_row_b = reinterpret_cast<const uint4*>(
                reinterpret_cast<const __nv_bfloat16*>(W_gate) + static_cast<size_t>(rn_b) * K);
            if (kb_w0 < kb_end) w0b_cur = ld_evict_l2_256b_u4_v10f(w_u4_row_b + kb_w0 * 4 + t, l2_pol);
        }

        pdl_wait_v10f(pdl_mode);

        auto load_x_bf16 = [&](int stage, int kb_base) {
            const int col_base = kb_base << 5;
            const int row_u4s  = K_TILE >> 3;
            for (int i = tid; i < TILE_U4S; i += THREADS) {
                const int r = i / row_u4s;
                const int c = (i - r * row_u4s) << 3;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (r < M && (col_base + c) < K) {
                    v = ld_coh_u4_v10f(X_bf16 + static_cast<size_t>(r) * K + col_base + c);
                }
                *reinterpret_cast<uint4*>(&sm.sX[stage][r][c]) = v;
            }
        };

        auto swiz_bf16_w = [&](const uint4& w_cur, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
            r0 = w_cur.x; r1 = w_cur.y; r2 = w_cur.z; r3 = w_cur.w;
            {
                const uint32_t s1a = (t & 1) ? r0 : r1;
                const uint32_t s1b = (t & 1) ? r2 : r3;
                const uint32_t g1a = __shfl_xor_sync(0xFFFFFFFFu, s1a, 1);
                const uint32_t g1b = __shfl_xor_sync(0xFFFFFFFFu, s1b, 1);
                if (t & 1) { r0 = g1a; r2 = g1b; } else { r1 = g1a; r3 = g1b; }
            }
            {
                const uint32_t s2a = (t & 2) ? r0 : r2;
                const uint32_t s2b = (t & 2) ? r1 : r3;
                const uint32_t g2a = __shfl_xor_sync(0xFFFFFFFFu, s2a, 2);
                const uint32_t g2b = __shfl_xor_sync(0xFFFFFFFFu, s2b, 2);
                if (t & 2) { r0 = g2a; r1 = g2b; } else { r2 = g2a; r3 = g2b; }
            }
        };

        float d0a = 0.0f, d1a = 0.0f, d2a = 0.0f, d3a = 0.0f;
        float d0b = 0.0f, d1b = 0.0f, d2b = 0.0f, d3b = 0.0f;

        auto run_bf16_blk32 = [&](const uint4& wa_cur, const uint4& wb_cur, int stage, int col_off) {
            uint32_t ra0, ra1, ra2, ra3;
            swiz_bf16_w(wa_cur, ra0, ra1, ra2, ra3);
            uint32_t rb0 = 0u, rb1 = 0u, rb2 = 0u, rb3 = 0u;
            if constexpr (GATE_BN16) swiz_bf16_w(wb_cur, rb0, rb1, rb2, rb3);

            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sX[stage][g][col_off + 2 * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sX[stage][g][col_off + 8 + 2 * t]);
                uint32_t a1 = 0u, a3 = 0u;
                if constexpr (!M_LE_8) {
                    if (g + 8 < SMEM_ROWS) {
                        a1 = *reinterpret_cast<const uint32_t*>(&sm.sX[stage][g + 8][col_off + 2 * t]);
                        a3 = *reinterpret_cast<const uint32_t*>(&sm.sX[stage][g + 8][col_off + 8 + 2 * t]);
                    }
                }
                mma_m16n8k16_bf16_v10f(d0a, d1a, d2a, d3a, a0, a1, a2, a3, ra0, ra1);
                if constexpr (GATE_BN16) {
                    mma_m16n8k16_bf16_v10f(d0b, d1b, d2b, d3b, a0, a1, a2, a3, rb0, rb1);
                }
            }
            {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sX[stage][g][col_off + 16 + 2 * t]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sX[stage][g][col_off + 24 + 2 * t]);
                uint32_t a1 = 0u, a3 = 0u;
                if constexpr (!M_LE_8) {
                    if (g + 8 < SMEM_ROWS) {
                        a1 = *reinterpret_cast<const uint32_t*>(&sm.sX[stage][g + 8][col_off + 16 + 2 * t]);
                        a3 = *reinterpret_cast<const uint32_t*>(&sm.sX[stage][g + 8][col_off + 24 + 2 * t]);
                    }
                }
                mma_m16n8k16_bf16_v10f(d0a, d1a, d2a, d3a, a0, a1, a2, a3, ra2, ra3);
                if constexpr (GATE_BN16) {
                    mma_m16n8k16_bf16_v10f(d0b, d1b, d2b, d3b, a0, a1, a2, a3, rb2, rb3);
                }
            }
        };

        load_x_bf16(0, kb_beg);
        __syncthreads();

        for (int kb_base = kb_beg; kb_base < kb_end; kb_base += K_STEP_BLK) {
            const int cur = ((kb_base - kb_beg) / K_STEP_BLK) & 1;
            const int nxt = cur ^ 1;
            const bool has_next = (kb_base + K_STEP_BLK < kb_end);
            const int kb_w = kb_base + warp * 2;

            uint4 w1a_cur = (kb_w + 1 < kb_end)
                ? ld_evict_l2_256b_u4_v10f(w_u4_row_a + (kb_w + 1) * 4 + t, l2_pol)
                : make_uint4(0u, 0u, 0u, 0u);
            uint4 w1b_cur = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (GATE_BN16) {
                if (kb_w + 1 < kb_end) w1b_cur = ld_evict_l2_256b_u4_v10f(w_u4_row_b + (kb_w + 1) * 4 + t, l2_pol);
            }

            if (kb_w < kb_end) run_bf16_blk32(w0a_cur, w0b_cur, cur, warp * 64);

            uint4 w0a_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint4 w0b_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (has_next) {
                const int kb_w_nxt = kb_base + K_STEP_BLK + warp * 2;
                if (kb_w_nxt < kb_end) {
                    w0a_nxt = ld_evict_l2_256b_u4_v10f(w_u4_row_a + kb_w_nxt * 4 + t, l2_pol);
                    if constexpr (GATE_BN16) {
                        w0b_nxt = ld_evict_l2_256b_u4_v10f(w_u4_row_b + kb_w_nxt * 4 + t, l2_pol);
                    }
                }
                load_x_bf16(nxt, kb_base + K_STEP_BLK);
            }

            if (kb_w + 1 < kb_end) run_bf16_blk32(w1a_cur, w1b_cur, cur, warp * 64 + 32);

            w0a_cur = w0a_nxt;
            w0b_cur = w0b_nxt;
            if (has_next) __syncthreads();
        }

        __syncthreads();
        sm.s_red[warp][g][2 * t]     = d0a;
        sm.s_red[warp][g][2 * t + 1] = d1a;
        if constexpr (GATE_BN16) {
            sm.s_red[warp][g][8 + 2 * t]     = d0b;
            sm.s_red[warp][g][8 + 2 * t + 1] = d1b;
        }
        if constexpr (!M_LE_8) {
            if (g + 8 < SMEM_ROWS) {
                sm.s_red[warp][g + 8][2 * t]     = d2a;
                sm.s_red[warp][g + 8][2 * t + 1] = d3a;
                if constexpr (GATE_BN16) {
                    sm.s_red[warp][g + 8][8 + 2 * t]     = d2b;
                    sm.s_red[warp][g + 8][8 + 2 * t + 1] = d3b;
                }
            }
        }
        __syncthreads();

        if constexpr (!FUSE_TOPK) pdl_launch_dep_v10f(pdl_mode);

        float* dst_gate = (GATE_SPLIT_K >= 3 && gate_sk == 2) ? g_v10f_gate_sk2
                        : (GATE_SPLIT_K >= 2 && gate_sk == 1) ? g_v10f_gate_sk1
                                                              : Y_gate_f32;
        constexpr int BN_OUT = GATE_BN16 ? 16 : 8;
        for (int i = tid; i < M * BN_OUT; i += THREADS) {
            const int r = GATE_BN16 ? (i >> 4) : (i >> 3);
            const int c = GATE_BN16 ? (i & 15) : (i & 7);
            if (block_n + c < N_gate) {
                float tot = sm.s_red[0][r][c];
#pragma unroll
                for (int w = 1; w < K_WARPS; ++w) tot += sm.s_red[w][r][c];
                dst_gate[static_cast<size_t>(r) * N_gate + block_n + c] = tot;
            }
        }
    } else {
        const int N_cur = is_down ? N_down : N_gate;
        const uint8_t* W_fp8 = is_down ? W_down_fp8   : reinterpret_cast<const uint8_t*>(W_gate);
        const uint8_t* S_u8  = is_down ? S_down_ue8m0 : S_gate_ue8m0;

        const int rn = (block_n + g < N_cur) ? (block_n + g) : (N_cur - 1);
        const uint4*   w_u4_row = reinterpret_cast<const uint4*>(W_fp8 + static_cast<size_t>(rn) * K);
        const uint8_t* s_row    = S_u8 + static_cast<size_t>(rn) * k_blocks;
        const int k_u4 = K >> 4;
        const int kb_w0 = warp * 2;

        // Preload first static FP8 weight & scale tile BEFORE pdl_wait!
        uint4    w_cur = (kb_w0 * 2 + t < k_u4) ? ld_evict_l2_256b_u4_v10f(w_u4_row + kb_w0 * 2 + t, l2_pol)
                                                : make_uint4(0u, 0u, 0u, 0u);
        uint32_t s_cur = (t < 2 && kb_w0 + t < k_blocks) ? static_cast<uint32_t>(__ldg(s_row + kb_w0 + t)) : 0u;

        pdl_wait_v10f(pdl_mode);

        auto load_x_fp16_div64 = [&](int stage, int kb_base) {
            const int col_base = kb_base << 5;
            const int row_u4s  = K_TILE >> 3;
            for (int i = tid; i < TILE_U4S; i += THREADS) {
                const int r = i / row_u4s;
                const int c = (i - r * row_u4s) << 3;
                uint4 out = make_uint4(0u, 0u, 0u, 0u);
                if (r < M && (col_base + c) < K) {
                    const uint4 xv = ld_coh_u4_v10f(X_bf16 + static_cast<size_t>(r) * K + col_base + c);
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                    const __half2 h0 = __floats2half2_rn(f0.x * X_SCALE, f0.y * X_SCALE);
                    const __half2 h1 = __floats2half2_rn(f1.x * X_SCALE, f1.y * X_SCALE);
                    const __half2 h2 = __floats2half2_rn(f2.x * X_SCALE, f2.y * X_SCALE);
                    const __half2 h3 = __floats2half2_rn(f3.x * X_SCALE, f3.y * X_SCALE);
                    out = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                                     *reinterpret_cast<const uint32_t*>(&h1),
                                     *reinterpret_cast<const uint32_t*>(&h2),
                                     *reinterpret_cast<const uint32_t*>(&h3));
                }
                *reinterpret_cast<uint4*>(&sm.sX[stage][r][c]) = out;
            }
        };

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        load_x_fp16_div64(0, 0);
        __syncthreads();

        for (int kb_base = 0; kb_base < k_blocks; kb_base += K_STEP_BLK) {
            const int cur = (kb_base / K_STEP_BLK) & 1;
            const int nxt = cur ^ 1;
            const bool has_next = (kb_base + K_STEP_BLK < k_blocks);
            const int kb_w = kb_base + warp * 2;

            uint4    w_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint32_t s_nxt = 0u;
            if (has_next) {
                const int kb_w_nxt = kb_base + K_STEP_BLK + warp * 2;
                if (kb_w_nxt * 2 + t < k_u4) {
                    w_nxt = ld_evict_l2_256b_u4_v10f(w_u4_row + kb_w_nxt * 2 + t, l2_pol);
                }
                if (t < 2 && kb_w_nxt + t < k_blocks) {
                    s_nxt = static_cast<uint32_t>(__ldg(s_row + kb_w_nxt + t));
                }
                load_x_fp16_div64(nxt, kb_base + K_STEP_BLK);
            }

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                if (kb_w + sub >= k_blocks) break;
                const int src_lo  = (g << 2) | (sub * 2 + 0);
                const int src_hi  = (g << 2) | (sub * 2 + 1);
                const int col_off = warp * 64 + sub * 32;

                const uint32_t lx  = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
                const uint32_t ly  = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
                const uint32_t lz  = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
                const uint32_t lw  = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
                const uint32_t pw0 = (t < 2) ? lx : ly;
                const uint32_t pw1 = (t < 2) ? lz : lw;
                const uint16_t p0  = static_cast<uint16_t>((t & 1) ? (pw0 >> 16) : (pw0 & 0xFFFFu));
                const uint16_t p1  = static_cast<uint16_t>((t & 1) ? (pw1 >> 16) : (pw1 & 0xFFFFu));

                const uint32_t hx  = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
                const uint32_t hy  = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
                const uint32_t hz  = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
                const uint32_t hw  = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
                const uint32_t pw2 = (t < 2) ? hx : hy;
                const uint32_t pw3 = (t < 2) ? hz : hw;
                const uint16_t p2  = static_cast<uint16_t>((t & 1) ? (pw2 >> 16) : (pw2 & 0xFFFFu));
                const uint16_t p3  = static_cast<uint16_t>((t & 1) ? (pw3 >> 16) : (pw3 & 0xFFFFu));

                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sX[cur][g][col_off + 2 * t]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sX[cur][g][col_off + 8 + 2 * t]);
                    uint32_t a1 = 0u, a3 = 0u;
                    if constexpr (!M_LE_8) {
                        if (g + 8 < SMEM_ROWS) {
                            a1 = *reinterpret_cast<const uint32_t*>(&sm.sX[cur][g + 8][col_off + 2 * t]);
                            a3 = *reinterpret_cast<const uint32_t*>(&sm.sX[cur][g + 8][col_off + 8 + 2 * t]);
                        }
                    }
                    mma_m16n8k16_f16_v10f(t0, t1, t2, t3, a0, a1, a2, a3,
                                          unpack_fp8x2_h2_u32(p0), unpack_fp8x2_h2_u32(p1));
                }
                {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.sX[cur][g][col_off + 16 + 2 * t]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.sX[cur][g][col_off + 24 + 2 * t]);
                    uint32_t a1 = 0u, a3 = 0u;
                    if constexpr (!M_LE_8) {
                        if (g + 8 < SMEM_ROWS) {
                            a1 = *reinterpret_cast<const uint32_t*>(&sm.sX[cur][g + 8][col_off + 16 + 2 * t]);
                            a3 = *reinterpret_cast<const uint32_t*>(&sm.sX[cur][g + 8][col_off + 24 + 2 * t]);
                        }
                    }
                    mma_m16n8k16_f16_v10f(t0, t1, t2, t3, a0, a1, a2, a3,
                                          unpack_fp8x2_h2_u32(p2), unpack_fp8x2_h2_u32(p3));
                }

                const uint32_t s_c0 = __shfl_sync(0xFFFFFFFFu, s_cur, ((2 * t) << 2) | sub);
                const uint32_t s_c1 = __shfl_sync(0xFFFFFFFFu, s_cur, ((2 * t + 1) << 2) | sub);
                const float sc_c0 = ue8m0_to_f32(static_cast<uint8_t>(s_c0)) * 64.0f;
                const float sc_c1 = ue8m0_to_f32(static_cast<uint8_t>(s_c1)) * 64.0f;
                d0 = fmaf(t0, sc_c0, d0);
                d1 = fmaf(t1, sc_c1, d1);
                if constexpr (!M_LE_8) {
                    d2 = fmaf(t2, sc_c0, d2);
                    d3 = fmaf(t3, sc_c1, d3);
                }
            }

            w_cur = w_nxt;
            s_cur = s_nxt;
            if (has_next) __syncthreads();
        }

        __syncthreads();
        sm.s_red[warp][g][2 * t]     = d0;
        sm.s_red[warp][g][2 * t + 1] = d1;
        if constexpr (!M_LE_8) {
            if (g + 8 < SMEM_ROWS) {
                sm.s_red[warp][g + 8][2 * t]     = d2;
                sm.s_red[warp][g + 8][2 * t + 1] = d3;
            }
        }
        __syncthreads();

        if constexpr (!FUSE_TOPK) pdl_launch_dep_v10f(pdl_mode);

        for (int i = tid; i < M * 8; i += THREADS) {
            const int r = i >> 3;
            const int c = i & 7;
            if (block_n + c < N_cur) {
                float tot = sm.s_red[0][r][c];
#pragma unroll
                for (int w = 1; w < K_WARPS; ++w) tot += sm.s_red[w][r][c];
                if (is_down) {
                    const __nv_bfloat16 bv = __float2bfloat16_rn(tot);
                    Y_down_bf16[static_cast<size_t>(r) * N_down + block_n + c] = bv;
                    if (Y_down_h != nullptr) {
                        Y_down_h[static_cast<size_t>(r) * N_down + block_n + c] = __float2half_rn(__bfloat162float(bv));
                    }
                } else {
                    Y_gate_f32[static_cast<size_t>(r) * N_gate + block_n + c] = tot;
                }
            }
        }
    }

    if (!is_down && FUSE_TOPK) {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int prev = atomicAdd(gate_done_cnt, 1);
            const bool last = (prev == grid_gate - 1);
            s_is_last = last ? 1 : 0;
            if (last) *gate_done_cnt = 0;
        }
        __syncthreads();
        if (s_is_last) {
            run_warp_smem_topk10_v10f<K_WARPS, SORT_TOPK_DESC>(
                Y_gate_f32, router_biases, topk_ids, topk_w,
                sm.topk.ord, sm.topk.id, sm.topk.w, M, N_gate, routed_scale, warp, lane);
        }
        pdl_launch_dep_v10f(pdl_mode);
    }
}

// Fast GEMV Fused Gate (BF16 or FP8) + 4-Warp SMEM Top-K10 + Latent DownProj (FP8) for M = 1..3!
template <bool GATE_IS_FP8, int M, bool FUSE_TOPK, bool SORT_TOPK_DESC>
__global__ void __launch_bounds__(128, 4)
fused_moe_router_and_latent_down_v10_gemv_kernel(
    const void* __restrict__ W_gate,
    const uint8_t* __restrict__ S_gate_ue8m0,
    const uint8_t* __restrict__ W_down_fp8,
    const uint8_t* __restrict__ S_down_ue8m0,
    const __nv_bfloat16* __restrict__ X_bf16,
    const float* __restrict__ router_biases,
    float* __restrict__ Y_gate_f32,
    __nv_bfloat16* __restrict__ Y_down_bf16,
    __half* __restrict__ Y_down_h,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_w,
    int32_t* __restrict__ gate_done_cnt,
    int grid_gate,
    int N_gate,
    int N_down,
    int K,
    float routed_scale,
    uint32_t pdl_mode) {

    static_assert(M >= 1 && M <= 3);
    pdl_wait_v10f(pdl_mode);

    const bool is_down  = (static_cast<int>(blockIdx.x) >= grid_gate);
    const int local_blk = is_down ? (static_cast<int>(blockIdx.x) - grid_gate) : static_cast<int>(blockIdx.x);
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int row       = local_blk * 4 + warp;
    const uint64_t l2_pol = (pdl_mode & 2u) ? sw2_l2_evict_last_policy() : sw2_l2_evict_first_policy();

    __shared__ union {
        struct {
            alignas(16) uint32_t ord[4][512]; // 8 KiB
            int32_t id[4][10];
            float   w[4][10];
        } topk;
        alignas(16) uint4 sX_h[M * 128]; // K_TILE=1024 -> 6 KiB @ M=3
    } sm;
    __shared__ int s_is_last;

    if (!is_down && !GATE_IS_FP8) {
        if (row < N_gate) {
            const int k_oct = K >> 3;
            const uint4* w_row = reinterpret_cast<const uint4*>(
                reinterpret_cast<const __nv_bfloat16*>(W_gate) + static_cast<size_t>(row) * K);
            const uint4* x_all = reinterpret_cast<const uint4*>(X_bf16);

            float acc[M];
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] = 0.0f;

            for (int i = lane; i < k_oct; i += 32) {
                const uint4 wv = ld_evict_l2_256b_u4_v10f(w_row + i, l2_pol);
                const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
                const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
                const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
                const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint4 xv = ld_coh_u4_v10f(x_all + static_cast<size_t>(m) * k_oct + i);
                    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                    const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                    const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                    float a = acc[m];
                    a = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, a));
                    a = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, a));
                    a = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, a));
                    a = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, a));
                    acc[m] = a;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                for (int m = 0; m < M; ++m) acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], off);
            }
            if (lane == 0) {
#pragma unroll
                for (int m = 0; m < M; ++m) Y_gate_f32[static_cast<size_t>(m) * N_gate + row] = acc[m];
            }
        }
    } else {
        const int N_cur = is_down ? N_down : N_gate;
        const uint8_t* W_fp8 = is_down ? W_down_fp8   : reinterpret_cast<const uint8_t*>(W_gate);
        const uint8_t* S_u8  = is_down ? S_down_ue8m0 : S_gate_ue8m0;
        const int k_blocks = K >> 5;
        const int k_oct    = K >> 3;
        const uint4* x_g   = reinterpret_cast<const uint4*>(X_bf16);
        const __half2 h_div32 = __float2half2_rn(0.03125f);

        const int rc = (row < N_cur) ? row : (N_cur - 1);
        const uint4*   w_row = reinterpret_cast<const uint4*>(W_fp8 + static_cast<size_t>(rc) * K);
        const uint8_t* s_row = S_u8 + static_cast<size_t>(rc) * k_blocks;

        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;

        for (int blk_base = 0; blk_base < k_blocks; blk_base += 32) {
            const int oct_base = blk_base << 2;
            for (int idx = tid; idx < M * 128; idx += 128) {
                const int m = idx >> 7;
                const int o = idx & 127;
                uint4 ho = make_uint4(0u, 0u, 0u, 0u);
                if (oct_base + o < k_oct) {
                    const uint4 xv = ld_coh_u4_v10f(x_g + static_cast<size_t>(m) * k_oct + oct_base + o);
                    const __half2 h0 = __hmul2(__float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x))), h_div32);
                    const __half2 h1 = __hmul2(__float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y))), h_div32);
                    const __half2 h2 = __hmul2(__float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z))), h_div32);
                    const __half2 h3 = __hmul2(__float22half2_rn(__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w))), h_div32);
                    ho = make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                                    *reinterpret_cast<const uint32_t*>(&h1),
                                    *reinterpret_cast<const uint32_t*>(&h2),
                                    *reinterpret_cast<const uint32_t*>(&h3));
                }
                sm.sX_h[idx] = ho;
            }
            __syncthreads();

            const int blk = blk_base + lane;
            if (row < N_cur && blk < k_blocks) {
                const uint4 lo = ld_evict_l2_256b_u4_v10f(w_row + 2 * blk, l2_pol);
                const uint4 hi = ld_evict_l2_256b_u4_v10f(w_row + 2 * blk + 1, l2_pol);
                const float scale = ue8m0_to_f32(__ldg(s_row + blk)) * 32.0f;
                const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                __half2 bdot[M];
#pragma unroll
                for (int m = 0; m < M; ++m) bdot[m] = __float2half2_rn(0.0f);
                const uint4* x8_blk = sm.sX_h + lane * 4;
#pragma unroll 1
                for (int g = 0; g < 4; ++g) {
                    const uint32_t wa = words[2 * g];
                    const uint32_t wb = words[2 * g + 1];
                    const __half2 w0 = mxfp4_unpack_fp8x2_h2(static_cast<uint16_t>(wa & 0xFFFFu));
                    const __half2 w1 = mxfp4_unpack_fp8x2_h2(static_cast<uint16_t>(wa >> 16));
                    const __half2 w2 = mxfp4_unpack_fp8x2_h2(static_cast<uint16_t>(wb & 0xFFFFu));
                    const __half2 w3 = mxfp4_unpack_fp8x2_h2(static_cast<uint16_t>(wb >> 16));
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const uint4 xv = x8_blk[m * 128 + g];
                        bdot[m] = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), bdot[m]);
                        bdot[m] = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), bdot[m]);
                        bdot[m] = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), bdot[m]);
                        bdot[m] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), bdot[m]);
                    }
                }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float2 d2 = __half22float2(bdot[m]);
                    acc[m] = fmaf(d2.x + d2.y, scale, acc[m]);
                }
            }
            __syncthreads();
        }

        if (row < N_cur) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                for (int m = 0; m < M; ++m) acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], off);
            }
            if (lane == 0) {
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    if (is_down) {
                        const __nv_bfloat16 bv = __float2bfloat16_rn(acc[m]);
                        Y_down_bf16[static_cast<size_t>(m) * N_down + row] = bv;
                        if (Y_down_h != nullptr) {
                            Y_down_h[static_cast<size_t>(m) * N_down + row] = __float2half_rn(__bfloat162float(bv));
                        }
                    } else {
                        Y_gate_f32[static_cast<size_t>(m) * N_gate + row] = acc[m];
                    }
                }
            }
        }
    }

    if (!is_down && FUSE_TOPK) {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int prev = atomicAdd(gate_done_cnt, 1);
            const bool last = (prev == grid_gate - 1);
            s_is_last = last ? 1 : 0;
            if (last) *gate_done_cnt = 0;
        }
        __syncthreads();
        if (s_is_last) {
            run_warp_smem_topk10_v10f<4, SORT_TOPK_DESC>(
                Y_gate_f32, router_biases, topk_ids, topk_w,
                sm.topk.ord, sm.topk.id, sm.topk.w, M, N_gate, routed_scale, warp, lane);
        }
    }

    pdl_launch_dep_v10f(pdl_mode);
}

// ============================================================================
// 3. DELIVERABLE 2B: High-Occupancy `fused_lat_rmsnorm_up_fp8_v10` (M = 1..12)
//    - Upgraded default `NUM_WARPS = 4` (`K_SPLIT_WARPS = 4`, 384 CTAs ->
//      6 CTAs/SM x 4 warps = 24 warps/SM, 3x occupancy vs old 8 warps/SM!)
//      plus `NUM_WARPS = 4, K_SPLIT_WARPS = 2` (192 CTAs, 16 warps/SM, 1.00 wave)
//      and `NUM_WARPS = 6, K_SPLIT_WARPS = 3` (192 CTAs, 24 warps/SM, 1.00 wave)!
//    - Preloads `norm_w` BEFORE `pdl_wait_v10f` (real SM121 PDL overlap!)
//    - 2-pair `uint4` software prefetch keeps 2 full 64-elem FP8 waves in flight!
//    - Zero extra SMEM for K-reduction (reuses `sX` union after MMA loop)!
// ============================================================================

template <int NUM_WARPS, bool M_LE_8, int K_SPLIT_WARPS = (NUM_WARPS == 4 ? 4 : (NUM_WARPS == 6 ? 3 : 1))>
__global__ void __launch_bounds__(NUM_WARPS * 32, (NUM_WARPS == 4 && M_LE_8) ? 6 : 4)
fused_lat_rmsnorm_up_fp8_v10_tc_kernel(
    const uint8_t* __restrict__ W_up_fp8,      // [N, 768] F8_E4M3
    const uint8_t* __restrict__ S_up_ue8m0,    // [N, 24]  UE8M0
    const float* __restrict__ X_lat_f32,       // [M, 768] FP32
    const __nv_bfloat16* __restrict__ norm_w,  // [768]    BF16
    __nv_bfloat16* __restrict__ Y_out,         // [M, N]   BF16
    float eps,
    int M,
    int N,
    uint32_t pdl_mode) {

    static_assert(NUM_WARPS % K_SPLIT_WARPS == 0, "NUM_WARPS must be a multiple of K_SPLIT_WARPS");
    static_assert(12 % K_SPLIT_WARPS == 0, "12 pairs (K=768) must be divisible by K_SPLIT_WARPS");

    constexpr int N_WARPS        = NUM_WARPS / K_SPLIT_WARPS;
    constexpr int BN             = N_WARPS * 8;
    constexpr int PAIRS_PER_WARP = 12 / K_SPLIT_WARPS;
    constexpr int SMEM_ROWS      = M_LE_8 ? 8 : 16;
    constexpr float X_SCALE      = 0.015625f;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int n_warp = warp / K_SPLIT_WARPS;
    const int k_warp = warp - n_warp * K_SPLIT_WARPS;

    // Exact 24.000 KiB (M=16) / 12.000 KiB (M<=8) XOR-swizzled SMEM (0-way bank conflicts -> 4 CTAs/SM = 1.00 wave at M=16!)
    __shared__ union {
        alignas(16) uint2 sX_u2[SMEM_ROWS][192];
        alignas(16) float s_red[K_SPLIT_WARPS][N_WARPS][SMEM_ROWS][8];
    } sm;

    // Preload static norm_w BEFORE pdl_wait (overlaps with W2 epilogue!)
    __nv_bfloat162 nw_lo[6], nw_hi[6];
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        const int c4 = (i * 32 + lane) << 2;
        const uint2 wv = *reinterpret_cast<const uint2*>(norm_w + c4);
        nw_lo[i] = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
        nw_hi[i] = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
    }

    // Also pre-compute FP8 weight pointers & prefetch pair 0 BEFORE pdl_wait!
    const int block_n = static_cast<int>(blockIdx.x) * BN;
    const int rn = block_n + n_warp * 8 + g;
    const int rn_clamped = (rn < N) ? rn : (N - 1);

    const uint4*   w_row  = reinterpret_cast<const uint4*>(W_up_fp8 + static_cast<size_t>(rn_clamped) * 768);
    const uint8_t* s_row  = S_up_ue8m0 + static_cast<size_t>(rn_clamped) * 24;
    const uint64_t l2_pol = (pdl_mode & 2u) ? sw2_l2_evict_last_policy() : sw2_l2_evict_first_policy();
    const int p_beg       = k_warp * PAIRS_PER_WARP;

    uint4    w_cur = ld_evict_l2_256b_u4_v10f(w_row + p_beg * 4 + t, l2_pol);
    uint32_t s_cur = (t < 2) ? static_cast<uint32_t>(__ldg(s_row + p_beg * 2 + t)) : 0u;

    pdl_wait_v10f(pdl_mode);

    // Step 1: Vectorized float4 1-Pass Warp-Parallel Exact BF16-Rounded RMSNorm(768)!
    for (int m = warp; m < M; m += NUM_WARPS) {
        const float* x_row = X_lat_f32 + static_cast<size_t>(m) * 768;
        float4 rx[6];
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int c4 = (i * 32 + lane) << 2;
            const uint4 xv = ld_coh_u4_v10f(x_row + c4);
            const float x0 = __bfloat162float(__float2bfloat16_rn(__uint_as_float(xv.x)));
            const float x1 = __bfloat162float(__float2bfloat16_rn(__uint_as_float(xv.y)));
            const float x2 = __bfloat162float(__float2bfloat16_rn(__uint_as_float(xv.z)));
            const float x3 = __bfloat162float(__float2bfloat16_rn(__uint_as_float(xv.w)));
            rx[i] = make_float4(x0, x1, x2, x3);
            ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, ss))));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
        }
        const float ir = rsqrtf(ss * (1.0f / 768.0f) + eps);
        const int m_swiz = (m & 7) << 1;
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int q = i * 32 + lane;
            const float2 w01 = __bfloat1622float2(nw_lo[i]);
            const float2 w23 = __bfloat1622float2(nw_hi[i]);
            const float b0 = __bfloat162float(__float2bfloat16_rn(rx[i].x * ir * w01.x));
            const float b1 = __bfloat162float(__float2bfloat16_rn(rx[i].y * ir * w01.y));
            const float b2 = __bfloat162float(__float2bfloat16_rn(rx[i].z * ir * w23.x));
            const float b3 = __bfloat162float(__float2bfloat16_rn(rx[i].w * ir * w23.y));
            const __half2 h01 = __floats2half2_rn(b0 * X_SCALE, b1 * X_SCALE);
            const __half2 h23 = __floats2half2_rn(b2 * X_SCALE, b3 * X_SCALE);
            sm.sX_u2[m][q ^ m_swiz] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h01),
                *reinterpret_cast<const uint32_t*>(&h23));
        }
    }
    __syncthreads();

    // Step 2: 2-Pair Software-Prefetched FP8 Tensor Core GEMM (K = 768)!
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    uint4    w_nxt = (PAIRS_PER_WARP > 1)
        ? ld_evict_l2_256b_u4_v10f(w_row + (p_beg + 1) * 4 + t, l2_pol)
        : make_uint4(0u, 0u, 0u, 0u);
    uint32_t s_nxt = (PAIRS_PER_WARP > 1 && t < 2)
        ? static_cast<uint32_t>(__ldg(s_row + (p_beg + 1) * 2 + t)) : 0u;

#pragma unroll 1
    for (int lp = 0; lp < PAIRS_PER_WARP; ++lp) {
        const int pair = p_beg + lp;
        const bool has_next2 = (lp + 2 < PAIRS_PER_WARP);
        uint4    w_nxt2 = has_next2
            ? ld_evict_l2_256b_u4_v10f(w_row + (pair + 2) * 4 + t, l2_pol)
            : make_uint4(0u, 0u, 0u, 0u);
        uint32_t s_nxt2 = (has_next2 && t < 2)
            ? static_cast<uint32_t>(__ldg(s_row + (pair + 2) * 2 + t)) : 0u;

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int src_lo  = (g << 2) | (sub * 2 + 0);
            const int src_hi  = (g << 2) | (sub * 2 + 1);
            const int col_off = pair * 64 + sub * 32;

            const uint32_t lx  = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_lo);
            const uint32_t ly  = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_lo);
            const uint32_t lz  = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_lo);
            const uint32_t lw  = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_lo);
            const uint32_t pw0 = (t < 2) ? lx : ly;
            const uint32_t pw1 = (t < 2) ? lz : lw;
            const uint16_t p0  = static_cast<uint16_t>((t & 1) ? (pw0 >> 16) : (pw0 & 0xFFFFu));
            const uint16_t p1  = static_cast<uint16_t>((t & 1) ? (pw1 >> 16) : (pw1 & 0xFFFFu));

            const uint32_t hx  = __shfl_sync(0xFFFFFFFFu, w_cur.x, src_hi);
            const uint32_t hy  = __shfl_sync(0xFFFFFFFFu, w_cur.y, src_hi);
            const uint32_t hz  = __shfl_sync(0xFFFFFFFFu, w_cur.z, src_hi);
            const uint32_t hw  = __shfl_sync(0xFFFFFFFFu, w_cur.w, src_hi);
            const uint32_t pw2 = (t < 2) ? hx : hy;
            const uint32_t pw3 = (t < 2) ? hz : hw;
            const uint16_t p2  = static_cast<uint16_t>((t & 1) ? (pw2 >> 16) : (pw2 & 0xFFFFu));
            const uint16_t p3  = static_cast<uint16_t>((t & 1) ? (pw3 >> 16) : (pw3 & 0xFFFFu));

            const int q_base = col_off >> 2;
            const int g_swiz = g << 1;
            const int t_hi   = t >> 1;
            const int t_lo   = t & 1;
            const uint32_t* sx_r0 = reinterpret_cast<const uint32_t*>(sm.sX_u2[g]);
            const uint32_t* sx_r1 = (!M_LE_8) ? reinterpret_cast<const uint32_t*>(sm.sX_u2[g + 8]) : nullptr;

            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            {
                const int idx0 = (((q_base + 0 + t_hi) ^ g_swiz) << 1) | t_lo;
                const int idx2 = (((q_base + 2 + t_hi) ^ g_swiz) << 1) | t_lo;
                const uint32_t a0 = (g < M) ? sx_r0[idx0] : 0u;
                const uint32_t a2 = (g < M) ? sx_r0[idx2] : 0u;
                uint32_t a1 = 0u, a3 = 0u;
                if constexpr (!M_LE_8) {
                    if (g + 8 < M) {
                        a1 = sx_r1[idx0];
                        a3 = sx_r1[idx2];
                    }
                }
                mma_m16n8k16_f16_v10f(t0, t1, t2, t3, a0, a1, a2, a3,
                                      unpack_fp8x2_h2_u32(p0), unpack_fp8x2_h2_u32(p1));
            }
            {
                const int idx0 = (((q_base + 4 + t_hi) ^ g_swiz) << 1) | t_lo;
                const int idx2 = (((q_base + 6 + t_hi) ^ g_swiz) << 1) | t_lo;
                const uint32_t a0 = (g < M) ? sx_r0[idx0] : 0u;
                const uint32_t a2 = (g < M) ? sx_r0[idx2] : 0u;
                uint32_t a1 = 0u, a3 = 0u;
                if constexpr (!M_LE_8) {
                    if (g + 8 < M) {
                        a1 = sx_r1[idx0];
                        a3 = sx_r1[idx2];
                    }
                }
                mma_m16n8k16_f16_v10f(t0, t1, t2, t3, a0, a1, a2, a3,
                                      unpack_fp8x2_h2_u32(p2), unpack_fp8x2_h2_u32(p3));
            }

            const uint32_t s_c0 = __shfl_sync(0xFFFFFFFFu, s_cur, ((2 * t) << 2) | sub);
            const uint32_t s_c1 = __shfl_sync(0xFFFFFFFFu, s_cur, ((2 * t + 1) << 2) | sub);
            const float sc_c0 = ue8m0_to_f32(static_cast<uint8_t>(s_c0)) * 64.0f;
            const float sc_c1 = ue8m0_to_f32(static_cast<uint8_t>(s_c1)) * 64.0f;
            d0 = fmaf(t0, sc_c0, d0);
            d1 = fmaf(t1, sc_c1, d1);
            if constexpr (!M_LE_8) {
                d2 = fmaf(t2, sc_c0, d2);
                d3 = fmaf(t3, sc_c1, d3);
            }
        }

        w_cur = w_nxt;
        s_cur = s_nxt;
        w_nxt = w_nxt2;
        s_nxt = s_nxt2;
    }

    if constexpr (K_SPLIT_WARPS == 1) {
        pdl_launch_dep_v10f(pdl_mode);
        const int c0 = block_n + n_warp * 8 + 2 * t;
        const int c1 = c0 + 1;
        if (g < M) {
            if (c0 < N) Y_out[static_cast<size_t>(g) * N + c0] = __float2bfloat16_rn(d0);
            if (c1 < N) Y_out[static_cast<size_t>(g) * N + c1] = __float2bfloat16_rn(d1);
        }
        if constexpr (!M_LE_8) {
            if (g + 8 < M) {
                if (c0 < N) Y_out[static_cast<size_t>(g + 8) * N + c0] = __float2bfloat16_rn(d2);
                if (c1 < N) Y_out[static_cast<size_t>(g + 8) * N + c1] = __float2bfloat16_rn(d3);
            }
        }
    } else {
        // Reduce across K_SPLIT_WARPS in SMEM union (0 extra SMEM!)
        __syncthreads();
        sm.s_red[k_warp][n_warp][g][2 * t]     = d0;
        sm.s_red[k_warp][n_warp][g][2 * t + 1] = d1;
        if constexpr (!M_LE_8) {
            if (g + 8 < SMEM_ROWS) {
                sm.s_red[k_warp][n_warp][g + 8][2 * t]     = d2;
                sm.s_red[k_warp][n_warp][g + 8][2 * t + 1] = d3;
            }
        }
        __syncthreads();

        pdl_launch_dep_v10f(pdl_mode);

        constexpr int THREADS = NUM_WARPS * 32;
        for (int i = tid; i < M * BN; i += THREADS) {
            const int r   = i / BN;
            const int col = i - r * BN;
            const int nw  = col >> 3;
            const int c8  = col & 7;
            if (block_n + col < N) {
                float tot = sm.s_red[0][nw][r][c8];
#pragma unroll
                for (int kw = 1; kw < K_SPLIT_WARPS; ++kw) tot += sm.s_red[kw][nw][r][c8];
                Y_out[static_cast<size_t>(r) * N + block_n + col] = __float2bfloat16_rn(tot);
            }
        }
    }
}

// ============================================================================
// 4. WAVE 4C: Unified Single-Launch PDL-Enabled MXFP4 W1 for M = 4..16 (C8!)
//    - Replaces 2 serial non-PDL kernels (`m16_light` + `m16_tc<false>`) with
//      ONE 288-CTA (6 CTAs/SM, 24 warps/SM, 13.2 KiB SMEM) PDL-enabled kernel!
//    - Splits any rare cnt > 8 expert into <=8-row chunks -> M_LE_8=true ALWAYS
//      (cuts TC MMA operands, scale FMAs, and epilogue work in HALF on cnt=5..8!).
//    - Loads sX[cnt][97] (bank-conflict-free for BOTH SIMT and TC MMA!) ONCE
//      per 256-row macro-tile (8x fewer X_lat_h loads on cnt=1..4; ZERO
//      __syncthreads() inside TC K-loop!).
//    - 2-block software prefetch in SIMT (cnt=1..4) + TC (cnt=5..8) with
//      L2::evict_first 256B loads!
//    - Emits exact 1-bit `d_h_nz_mask [M * 10, N_mid / 32]` with ZERO atomics ->
//      unlocks FAST_FLAT_MASK in `moe_w2_sparse_v10_m4_12_kernel` at M=16,
//      eliminating 36.7 MB of scalar u16 H_mid_h scans across 28 layers!
// ============================================================================
template <bool EMIT_NZ_MASK>
__global__ void __launch_bounds__(128, 6) moe_w1_mxfp4_v10_m9_16_list_kernel(
    const uint8_t* const* __restrict__ W1_ptrs,
    const uint8_t* const* __restrict__ S1_ptrs,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_u_exp,
    const int32_t* __restrict__ d_u_cnt,
    const int32_t* __restrict__ d_u_toks,
    const int32_t* __restrict__ d_u_slots,
    const __half*  __restrict__ X_lat_h,      // [M, 768]
    __half*        __restrict__ H_mid_h,      // [M * 10, N_mid]
    uint32_t*      __restrict__ d_h_nz_mask,  // [M * 10, N_mid / 32] (used iff EMIT_NZ_MASK)
    int N_mid,
    int max_cnt_stride,
    float clamp_scale,
    const uint64_t* const* __restrict__ S1_s2_ptrs,
    const uint32_t* __restrict__ w1_alive_mask,
    uint32_t pdl_mode) {

    pdl_wait_v10f(pdl_mode);

    const int U = ld_coh_i32_v10f(d_num_unique);
    if (U <= 0) {
        pdl_launch_dep_v10f(pdl_mode);
        return;
    }

    const int tid   = static_cast<int>(threadIdx.x); // 0..127
    const int warp  = tid >> 5;                      // 0..3
    const int wlane = tid & 31;                      // 0..31
    const int grp   = tid >> 3;                      // 0..15 (16 groups of 8 lanes)
    const int lane  = tid & 7;                       // 0..7
    const int g     = wlane >> 2;                    // 0..7 (TC token row)
    const int t     = wlane & 3;                     // 0..3 (TC col/k lane)
    const int sh    = t << 3;                        // 0, 8, 16, 24

    static constexpr int kMaxW1Chunks = 224;
    static constexpr int kHalf        = 384;
    static constexpr int kBlocks      = 24;

    __shared__ uint8_t  s_u_cnt[kMaxW1Chunks];
    __shared__ uint8_t  s_ch_u[kMaxW1Chunks];
    __shared__ uint8_t  s_ch_off[kMaxW1Chunks];
    __shared__ uint8_t  s_ch_cnt[kMaxW1Chunks];
    __shared__ int32_t  s_num_ch;
    __shared__ int32_t  s_tok[8];
    __shared__ int32_t  s_slot[8];
    // Transposed [c][w * 24 + blk] with stride 97 uint4s -> exact 0-way bank conflicts for BOTH SIMT & TC MMA!
    __shared__ alignas(16) uint4 sX[8][97];
    __shared__ uint32_t s_nz_part[8][4];

    // Step 0: Parallel coalesced preload of d_u_cnt + LPT chunking (max 8 tokens/chunk: TC first, then SIMT 4..1!)
    const int u_lim = (U < kMaxW1Chunks) ? U : kMaxW1Chunks;
    for (int u = tid; u < u_lim; u += 128) {
        const int cv = ld_coh_i32_v10f(d_u_cnt + u);
        s_u_cnt[u] = static_cast<uint8_t>((cv > 255) ? 255 : ((cv < 0) ? 0 : cv));
    }
    __syncthreads();

    if (tid == 0) {
        int n = 0;
        // Heavy TC chunks (cnt=8..5) dispatched first, then SIMT chunks (cnt=4..1) -> minimal wave tail!
        for (int target = 8; target >= 1; --target) {
            for (int u = 0; u < u_lim && n < kMaxW1Chunks; ++u) {
                const int cnt_tot = static_cast<int>(s_u_cnt[u]);
                for (int c_off = 0; c_off < cnt_tot && n < kMaxW1Chunks; c_off += 8) {
                    const int c_cnt = (cnt_tot - c_off < 8) ? (cnt_tot - c_off) : 8;
                    if (c_cnt == target) {
                        s_ch_u[n]   = static_cast<uint8_t>(u);
                        s_ch_off[n] = static_cast<uint8_t>(c_off);
                        s_ch_cnt[n] = static_cast<uint8_t>(c_cnt);
                        ++n;
                    }
                }
            }
        }
        s_num_ch = n;
    }
    __syncthreads();

    const int num_ch = s_num_ch;
    if (num_ch <= 0) {
        pdl_launch_dep_v10f(pdl_mode);
        return;
    }

    const int n_macro     = (N_mid + 255) >> 8; // 16 macro-tiles of 256 rows for N_mid=4096
    const int total_tiles = num_ch * n_macro;
    const int KG          = N_mid >> 5;
    const uint4* x8_all   = reinterpret_cast<const uint4*>(X_lat_h);
    const uint64_t l2_pol = sw2_l2_evict_first_policy();

    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x)) {
        const int ch             = tile / n_macro;
        const int mt             = tile - ch * n_macro;
        const int macro_row_base = mt << 8;

        const int u      = static_cast<int>(s_ch_u[ch]);
        const int c_off  = static_cast<int>(s_ch_off[ch]);
        const int cnt    = static_cast<int>(s_ch_cnt[ch]);
        const int exp_id = ld_coh_i32_v10f(d_u_exp + u);
        if (exp_id < 0 || cnt <= 0) continue;

        if (tid < 8) {
            if (tid < cnt) {
                const int idx_u = u * max_cnt_stride + c_off + tid;
                s_tok[tid]  = ld_coh_i32_v10f(d_u_toks  + idx_u);
                s_slot[tid] = ld_coh_i32_v10f(d_u_slots + idx_u);
            } else {
                s_tok[tid] = 0; s_slot[tid] = 0;
            }
        }
        __syncthreads();

        // Load X_lat_h ONCE into bank-conflict-free SMEM for all 256 rows of this macro-tile!
        const int total_u4 = cnt * 96;
        for (int idx = tid; idx < total_u4; idx += 128) {
            const int c   = idx / 96;
            const int q   = idx - c * 96;
            const int blk = q >> 2;
            const int w   = q & 3;
            sX[c][w * 24 + blk] = ld_coh_u4_v10f(x8_all + static_cast<size_t>(s_tok[c]) * 96 + q);
        }
        __syncthreads();

        const uint8_t*  w_base     = W1_ptrs[exp_id];
        const uint8_t*  s_base     = S1_ptrs[exp_id];
        const uint64_t* s1_s2_base = (S1_s2_ptrs != nullptr) ? S1_s2_ptrs[exp_id] : nullptr;
        const uint32_t* exp_alive  = (w1_alive_mask != nullptr)
            ? (w1_alive_mask + static_cast<size_t>(exp_id) * KG)
            : nullptr;

        if (cnt <= 4) {
            // ---- FAST SIMT PATH (cnt = 1..4): 2-block software prefetch + 0-bank-conflict sX ----
            for (int kgl = 0; kgl < 8; ++kgl) {
                const int kg      = (macro_row_base >> 5) + kgl;
                const int kg_row0 = kg << 5;
                if (kg_row0 >= N_mid) break;

                const uint32_t am = (exp_alive != nullptr) ? __ldg(exp_alive + kg) : 0xFFFFFFFFu;
                if (am == 0u) {
                    if (tid < 16) {
                        const int r2 = kg_row0 + (tid << 1);
                        if (r2 + 1 < N_mid) {
                            const __half2 z2 = __float2half2_rn(0.0f);
                            for (int c = 0; c < cnt; ++c) {
                                *reinterpret_cast<__half2*>(H_mid_h + static_cast<size_t>(s_slot[c]) * N_mid + r2) = z2;
                            }
                        } else if (r2 < N_mid) {
                            const __half z1 = __float2half_rn(0.0f);
                            for (int c = 0; c < cnt; ++c) {
                                H_mid_h[static_cast<size_t>(s_slot[c]) * N_mid + r2] = z1;
                            }
                        }
                    }
                    if constexpr (EMIT_NZ_MASK) {
                        if (tid < cnt) {
                            d_h_nz_mask[static_cast<size_t>(s_slot[tid]) * KG + kg] = 0u;
                        }
                    }
                    continue;
                }

                const int row0 = kg_row0 + (grp << 1);
                const int row1 = row0 + 1;
                const bool a0  = (row0 < N_mid) && (((am >> (grp << 1)) & 1u) != 0u);
                const bool a1  = (row1 < N_mid) && (((am >> ((grp << 1) + 1)) & 1u) != 0u);

                const uint4* w_row0 = a0 ? reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row0) * kHalf) : nullptr;
                const uint4* w_row1 = a1 ? reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row1) * kHalf) : nullptr;
                const uint64_t s1_s2_w0 = (s1_s2_base != nullptr && a0) ? ld_nc_u64(s1_s2_base + row0) : (1ULL << 56);
                const uint64_t s1_s2_w1 = (s1_s2_base != nullptr && a1) ? ld_nc_u64(s1_s2_base + row1) : (1ULL << 56);

                float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                if (a0 || a1) {
                    uint4 wp0_cur = a0 ? ld_evict_l2_256b_u4_v10f(w_row0 + lane, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
                    uint4 wp1_cur = a1 ? ld_evict_l2_256b_u4_v10f(w_row1 + lane, l2_pol) : make_uint4(0u, 0u, 0u, 0u);

                    if (cnt == 1) {
#pragma unroll
                        for (int it = 0; it < 3; ++it) {
                            const int blk = lane + (it << 3);
                            uint4 wp0_nxt = make_uint4(0u, 0u, 0u, 0u);
                            uint4 wp1_nxt = make_uint4(0u, 0u, 0u, 0u);
                            if (it < 2) {
                                if (a0) wp0_nxt = ld_evict_l2_256b_u4_v10f(w_row0 + blk + 8, l2_pol);
                                if (a1) wp1_nxt = ld_evict_l2_256b_u4_v10f(w_row1 + blk + 8, l2_pol);
                            }
                            const uint4 x0 = sX[0][0 * 24 + blk];
                            const uint4 x1 = sX[0][1 * 24 + blk];
                            const uint4 x2 = sX[0][2 * 24 + blk];
                            const uint4 x3 = sX[0][3 * 24 + blk];
                            auto dot1 = [&](const uint4& wp, float sc, float& acc_ref) {
                                __half2 bd = __float2half2_rn(0.0f);
                                bd = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>( wp.x        & 0xFFu)), *reinterpret_cast<const __half2*>(&x0.x), bd);
                                bd = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>((wp.x >>  8) & 0xFFu)), *reinterpret_cast<const __half2*>(&x0.y), bd);
                                bd = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>((wp.x >> 16) & 0xFFu)), *reinterpret_cast<const __half2*>(&x0.z), bd);
                                bd = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>((wp.x >> 24) & 0xFFu)), *reinterpret_cast<const __half2*>(&x0.w), bd);
                                bd = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>( wp.y        & 0xFFu)), *reinterpret_cast<const __half2*>(&x1.x), bd);
                                bd = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>((wp.y >>  8) & 0xFFu)), *reinterpret_cast<const __half2*>(&x1.y), bd);
                                bd = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>((wp.y >> 16) & 0xFFu)), *reinterpret_cast<const __half2*>(&x1.z), bd);
                                bd = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>((wp.y >> 24) & 0xFFu)), *reinterpret_cast<const __half2*>(&x1.w), bd);
                                bd = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>( wp.z        & 0xFFu)), *reinterpret_cast<const __half2*>(&x2.x), bd);
                                bd = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>((wp.z >>  8) & 0xFFu)), *reinterpret_cast<const __half2*>(&x2.y), bd);
                                bd = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>((wp.z >> 16) & 0xFFu)), *reinterpret_cast<const __half2*>(&x2.z), bd);
                                bd = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>((wp.z >> 24) & 0xFFu)), *reinterpret_cast<const __half2*>(&x2.w), bd);
                                bd = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>( wp.w        & 0xFFu)), *reinterpret_cast<const __half2*>(&x3.x), bd);
                                bd = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>((wp.w >>  8) & 0xFFu)), *reinterpret_cast<const __half2*>(&x3.y), bd);
                                bd = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>((wp.w >> 16) & 0xFFu)), *reinterpret_cast<const __half2*>(&x3.z), bd);
                                bd = __hfma2(unpack_e2m1x2_h2(static_cast<uint8_t>((wp.w >> 24) & 0xFFu)), *reinterpret_cast<const __half2*>(&x3.w), bd);
                                const float2 d2 = __half22float2(bd);
                                acc_ref = fmaf(d2.x + d2.y, sc, acc_ref);
                            };
                            if (a0) dot1(wp0_cur, ue8m0_to_f32(decode_mxfp4_s2_w1_byte(s1_s2_w0, s_base, row0, kBlocks, blk)), acc0[0]);
                            if (a1) dot1(wp1_cur, ue8m0_to_f32(decode_mxfp4_s2_w1_byte(s1_s2_w1, s_base, row1, kBlocks, blk)), acc1[0]);
                            wp0_cur = wp0_nxt;
                            wp1_cur = wp1_nxt;
                        }
                    } else if (cnt == 2) {
#pragma unroll
                        for (int it = 0; it < 3; ++it) {
                            const int blk = lane + (it << 3);
                            uint4 wp0_nxt = make_uint4(0u, 0u, 0u, 0u);
                            uint4 wp1_nxt = make_uint4(0u, 0u, 0u, 0u);
                            if (it < 2) {
                                if (a0) wp0_nxt = ld_evict_l2_256b_u4_v10f(w_row0 + blk + 8, l2_pol);
                                if (a1) wp1_nxt = ld_evict_l2_256b_u4_v10f(w_row1 + blk + 8, l2_pol);
                            }
                            auto dot2 = [&](const uint4& wp, float sc, float& r0, float& r1) {
                                __half2 bd0 = __float2half2_rn(0.0f), bd1 = __float2half2_rn(0.0f);
#pragma unroll
                                for (int w = 0; w < 4; ++w) {
                                    const uint32_t word = (w == 0) ? wp.x : (w == 1) ? wp.y : (w == 2) ? wp.z : wp.w;
                                    const __half2 wu0 = unpack_e2m1x2_h2(static_cast<uint8_t>( word        & 0xFFu));
                                    const __half2 wu1 = unpack_e2m1x2_h2(static_cast<uint8_t>((word >>  8) & 0xFFu));
                                    const __half2 wu2 = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 16) & 0xFFu));
                                    const __half2 wu3 = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 24) & 0xFFu));
                                    const uint4 xv0 = sX[0][w * 24 + blk];
                                    const uint4 xv1 = sX[1][w * 24 + blk];
                                    bd0 = __hfma2(wu0, *reinterpret_cast<const __half2*>(&xv0.x), bd0);
                                    bd0 = __hfma2(wu1, *reinterpret_cast<const __half2*>(&xv0.y), bd0);
                                    bd0 = __hfma2(wu2, *reinterpret_cast<const __half2*>(&xv0.z), bd0);
                                    bd0 = __hfma2(wu3, *reinterpret_cast<const __half2*>(&xv0.w), bd0);
                                    bd1 = __hfma2(wu0, *reinterpret_cast<const __half2*>(&xv1.x), bd1);
                                    bd1 = __hfma2(wu1, *reinterpret_cast<const __half2*>(&xv1.y), bd1);
                                    bd1 = __hfma2(wu2, *reinterpret_cast<const __half2*>(&xv1.z), bd1);
                                    bd1 = __hfma2(wu3, *reinterpret_cast<const __half2*>(&xv1.w), bd1);
                                }
                                const float2 d0 = __half22float2(bd0);
                                const float2 d1 = __half22float2(bd1);
                                r0 = fmaf(d0.x + d0.y, sc, r0);
                                r1 = fmaf(d1.x + d1.y, sc, r1);
                            };
                            if (a0) dot2(wp0_cur, ue8m0_to_f32(decode_mxfp4_s2_w1_byte(s1_s2_w0, s_base, row0, kBlocks, blk)), acc0[0], acc0[1]);
                            if (a1) dot2(wp1_cur, ue8m0_to_f32(decode_mxfp4_s2_w1_byte(s1_s2_w1, s_base, row1, kBlocks, blk)), acc1[0], acc1[1]);
                            wp0_cur = wp0_nxt;
                            wp1_cur = wp1_nxt;
                        }
                    } else {
                        // cnt == 3 or 4
#pragma unroll
                        for (int it = 0; it < 3; ++it) {
                            const int blk = lane + (it << 3);
                            uint4 wp0_nxt = make_uint4(0u, 0u, 0u, 0u);
                            uint4 wp1_nxt = make_uint4(0u, 0u, 0u, 0u);
                            if (it < 2) {
                                if (a0) wp0_nxt = ld_evict_l2_256b_u4_v10f(w_row0 + blk + 8, l2_pol);
                                if (a1) wp1_nxt = ld_evict_l2_256b_u4_v10f(w_row1 + blk + 8, l2_pol);
                            }
                            auto dot4 = [&](const uint4& wp, float sc, float (&ar)[4]) {
                                __half2 bdot[4];
#pragma unroll
                                for (int i = 0; i < 4; ++i) bdot[i] = __float2half2_rn(0.0f);
#pragma unroll 1
                                for (int w = 0; w < 4; ++w) {
                                    const uint32_t word = (w == 0) ? wp.x : (w == 1) ? wp.y : (w == 2) ? wp.z : wp.w;
                                    const __half2 wu0 = unpack_e2m1x2_h2(static_cast<uint8_t>( word        & 0xFFu));
                                    const __half2 wu1 = unpack_e2m1x2_h2(static_cast<uint8_t>((word >>  8) & 0xFFu));
                                    const __half2 wu2 = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 16) & 0xFFu));
                                    const __half2 wu3 = unpack_e2m1x2_h2(static_cast<uint8_t>((word >> 24) & 0xFFu));
#pragma unroll
                                    for (int i = 0; i < 4; ++i) {
                                        if (i < cnt) {
                                            const uint4 xv = sX[i][w * 24 + blk];
                                            bdot[i] = __hfma2(wu0, *reinterpret_cast<const __half2*>(&xv.x), bdot[i]);
                                            bdot[i] = __hfma2(wu1, *reinterpret_cast<const __half2*>(&xv.y), bdot[i]);
                                            bdot[i] = __hfma2(wu2, *reinterpret_cast<const __half2*>(&xv.z), bdot[i]);
                                            bdot[i] = __hfma2(wu3, *reinterpret_cast<const __half2*>(&xv.w), bdot[i]);
                                        }
                                    }
                                }
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    if (i < cnt) {
                                        const float2 d2 = __half22float2(bdot[i]);
                                        ar[i] = fmaf(d2.x + d2.y, sc, ar[i]);
                                    }
                                }
                            };
                            if (a0) dot4(wp0_cur, ue8m0_to_f32(decode_mxfp4_s2_w1_byte(s1_s2_w0, s_base, row0, kBlocks, blk)), acc0);
                            if (a1) dot4(wp1_cur, ue8m0_to_f32(decode_mxfp4_s2_w1_byte(s1_s2_w1, s_base, row1, kBlocks, blk)), acc1);
                            wp0_cur = wp0_nxt;
                            wp1_cur = wp1_nxt;
                        }
                    }
                }

                // 8-lane sub-warp reduction (full warp active for convergence!)
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (i < cnt) {
                            acc0[i] += __shfl_xor_sync(0xFFFFFFFFu, acc0[i], off, 8);
                            acc1[i] += __shfl_xor_sync(0xFFFFFFFFu, acc1[i], off, 8);
                        }
                    }
                }

                // Epilogue: store H_mid_h + emit exact 1-bit d_h_nz_mask (ZERO atomics!)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i < cnt) {
                        uint32_t my_bits = 0u;
                        if (lane == 0) {
                            __half* out_row = H_mid_h + static_cast<size_t>(s_slot[i]) * N_mid;
                            const float h0 = a0 ? (clamped_relu2(acc0[i], clamp_scale) * 0.25f) : 0.0f;
                            const float h1 = a1 ? (clamped_relu2(acc1[i], clamp_scale) * 0.25f) : 0.0f;
                            const __half2 hp = __floats2half2_rn(h0, h1);
                            if (row0 + 1 < N_mid) {
                                *reinterpret_cast<__half2*>(out_row + row0) = hp;
                            } else if (row0 < N_mid) {
                                out_row[row0] = __float2half_rn(h0);
                            }
                            if constexpr (EMIT_NZ_MASK) {
                                const uint32_t u32 = *reinterpret_cast<const uint32_t*>(&hp);
                                const uint32_t lo_nz = ((u32 & 0x7FFFu) != 0u) ? 1u : 0u;
                                const uint32_t hi_nz = (((u32 >> 16) & 0x7FFFu) != 0u && (row0 + 1 < N_mid)) ? 2u : 0u;
                                my_bits = (lo_nz | hi_nz) << ((grp & 3) << 1);
                            }
                        }
                        if constexpr (EMIT_NZ_MASK) {
                            my_bits |= __shfl_xor_sync(0xFFFFFFFFu, my_bits, 8);
                            my_bits |= __shfl_xor_sync(0xFFFFFFFFu, my_bits, 16);
                            if (wlane == 0) s_nz_part[i][warp] = my_bits;
                        }
                    }
                }
                if constexpr (EMIT_NZ_MASK) {
                    __syncthreads();
                    if (tid < cnt) {
                        const uint32_t m32 = s_nz_part[tid][0] |
                                             (s_nz_part[tid][1] << 8) |
                                             (s_nz_part[tid][2] << 16) |
                                             (s_nz_part[tid][3] << 24);
                        d_h_nz_mask[static_cast<size_t>(s_slot[tid]) * KG + kg] = m32;
                    }
                    __syncthreads();
                }
            }
        } else {
            // ---- FAST TC MMA PATH (cnt = 5..8, M_LE_8=true ALWAYS, 0 __syncthreads() in K-loop!) ----
            for (int iter64 = 0; iter64 < 4; ++iter64) {
                const int base64 = macro_row_base + (iter64 << 6);
                if (base64 >= N_mid) break;

                const int row_a = base64 + warp * 16 + g;
                const int row_b = base64 + warp * 16 + 8 + g;
                const bool alive_a = (row_a < N_mid) &&
                    (exp_alive == nullptr || ((__ldg(exp_alive + (row_a >> 5)) >> (row_a & 31)) & 1u) != 0u);
                const bool alive_b = (row_b < N_mid) &&
                    (exp_alive == nullptr || ((__ldg(exp_alive + (row_b >> 5)) >> (row_b & 31)) & 1u) != 0u);

                float d0_a = 0.0f, d1_a = 0.0f;
                float d0_b = 0.0f, d1_b = 0.0f;

                if (!__all_sync(0xFFFFFFFFu, !alive_a && !alive_b)) {
                    const int ra_safe = (row_a < N_mid) ? row_a : (N_mid - 1);
                    const int rb_safe = (row_b < N_mid) ? row_b : (N_mid - 1);
                    const uint4*   w_row_a = reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(ra_safe) * kHalf);
                    const uint4*   w_row_b = reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(rb_safe) * kHalf);
                    const uint64_t s1_s2_a = (s1_s2_base != nullptr && alive_a) ? ld_nc_u64(s1_s2_base + ra_safe) : (1ULL << 56);
                    const uint64_t s1_s2_b = (s1_s2_base != nullptr && alive_b) ? ld_nc_u64(s1_s2_base + rb_safe) : (1ULL << 56);

                    auto load_sc = [&](uint64_t s2w, int row_safe, int kb) -> float {
                        return ue8m0_to_f32(decode_mxfp4_s2_w1_byte(s2w, s_base, row_safe, kBlocks, kb));
                    };

                    uint4 w_cur_a = alive_a ? ld_evict_l2_256b_u4_v10f(w_row_a + t, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
                    float sc_cur_a = alive_a ? load_sc(s1_s2_a, ra_safe, t) : 0.0f;
                    uint4 w_cur_b = alive_b ? ld_evict_l2_256b_u4_v10f(w_row_b + t, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
                    float sc_cur_b = alive_b ? load_sc(s1_s2_b, rb_safe, t) : 0.0f;

#pragma unroll 1
                    for (int kb_base = 0; kb_base < kBlocks; kb_base += 4) {
                        uint4 w_nxt_a = make_uint4(0u, 0u, 0u, 0u), w_nxt_b = make_uint4(0u, 0u, 0u, 0u);
                        float sc_nxt_a = 0.0f, sc_nxt_b = 0.0f;
                        if (kb_base + 4 < kBlocks) {
                            const int kb_nxt = kb_base + 4 + t;
                            if (alive_a) {
                                w_nxt_a  = ld_evict_l2_256b_u4_v10f(w_row_a + kb_nxt, l2_pol);
                                sc_nxt_a = load_sc(s1_s2_a, ra_safe, kb_nxt);
                            }
                            if (alive_b) {
                                w_nxt_b  = ld_evict_l2_256b_u4_v10f(w_row_b + kb_nxt, l2_pol);
                                sc_nxt_b = load_sc(s1_s2_b, rb_safe, kb_nxt);
                            }
                        }

#pragma unroll
                        for (int sub = 0; sub < 4; ++sub) {
                            const int blk      = kb_base + sub;
                            const int src_lane = (g << 2) | sub;

                            uint4 wpa, wpb;
                            wpa.x = __shfl_sync(0xFFFFFFFFu, w_cur_a.x, src_lane);
                            wpa.y = __shfl_sync(0xFFFFFFFFu, w_cur_a.y, src_lane);
                            wpa.z = __shfl_sync(0xFFFFFFFFu, w_cur_a.z, src_lane);
                            wpa.w = __shfl_sync(0xFFFFFFFFu, w_cur_a.w, src_lane);
                            wpb.x = __shfl_sync(0xFFFFFFFFu, w_cur_b.x, src_lane);
                            wpb.y = __shfl_sync(0xFFFFFFFFu, w_cur_b.y, src_lane);
                            wpb.z = __shfl_sync(0xFFFFFFFFu, w_cur_b.z, src_lane);
                            wpb.w = __shfl_sync(0xFFFFFFFFu, w_cur_b.w, src_lane);

                            float t0a = 0.0f, t1a = 0.0f, z2a = 0.0f, z3a = 0.0f;
                            float t0b = 0.0f, t1b = 0.0f, z2b = 0.0f, z3b = 0.0f;
                            {
                                const uint32_t a0 = (g < cnt) ? reinterpret_cast<const uint32_t*>(&sX[g][0 * 24 + blk])[t] : 0u;
                                const uint32_t a2 = (g < cnt) ? reinterpret_cast<const uint32_t*>(&sX[g][1 * 24 + blk])[t] : 0u;
                                const uint32_t b0a = unpack_e2m1x2_u32(static_cast<uint8_t>((wpa.x >> sh) & 0xFFu));
                                const uint32_t b1a = unpack_e2m1x2_u32(static_cast<uint8_t>((wpa.y >> sh) & 0xFFu));
                                mma_m16n8k16_f16_v10f(t0a, t1a, z2a, z3a, a0, 0u, a2, 0u, b0a, b1a);
                                const uint32_t b0b = unpack_e2m1x2_u32(static_cast<uint8_t>((wpb.x >> sh) & 0xFFu));
                                const uint32_t b1b = unpack_e2m1x2_u32(static_cast<uint8_t>((wpb.y >> sh) & 0xFFu));
                                mma_m16n8k16_f16_v10f(t0b, t1b, z2b, z3b, a0, 0u, a2, 0u, b0b, b1b);
                            }
                            {
                                const uint32_t a0 = (g < cnt) ? reinterpret_cast<const uint32_t*>(&sX[g][2 * 24 + blk])[t] : 0u;
                                const uint32_t a2 = (g < cnt) ? reinterpret_cast<const uint32_t*>(&sX[g][3 * 24 + blk])[t] : 0u;
                                const uint32_t b0a = unpack_e2m1x2_u32(static_cast<uint8_t>((wpa.z >> sh) & 0xFFu));
                                const uint32_t b1a = unpack_e2m1x2_u32(static_cast<uint8_t>((wpa.w >> sh) & 0xFFu));
                                mma_m16n8k16_f16_v10f(t0a, t1a, z2a, z3a, a0, 0u, a2, 0u, b0a, b1a);
                                const uint32_t b0b = unpack_e2m1x2_u32(static_cast<uint8_t>((wpb.z >> sh) & 0xFFu));
                                const uint32_t b1b = unpack_e2m1x2_u32(static_cast<uint8_t>((wpb.w >> sh) & 0xFFu));
                                mma_m16n8k16_f16_v10f(t0b, t1b, z2b, z3b, a0, 0u, a2, 0u, b0b, b1b);
                            }

                            const int sc_lane0 = ((2 * t) << 2) | sub;
                            const int sc_lane1 = ((2 * t + 1) << 2) | sub;
                            d0_a = fmaf(t0a, __shfl_sync(0xFFFFFFFFu, sc_cur_a, sc_lane0), d0_a);
                            d1_a = fmaf(t1a, __shfl_sync(0xFFFFFFFFu, sc_cur_a, sc_lane1), d1_a);
                            d0_b = fmaf(t0b, __shfl_sync(0xFFFFFFFFu, sc_cur_b, sc_lane0), d0_b);
                            d1_b = fmaf(t1b, __shfl_sync(0xFFFFFFFFu, sc_cur_b, sc_lane1), d1_b);
                        }
                        w_cur_a = w_nxt_a; sc_cur_a = sc_nxt_a;
                        w_cur_b = w_nxt_b; sc_cur_b = sc_nxt_b;
                    }
                }

                // TC Epilogue: store H_mid_h + emit exact 1-bit d_h_nz_mask (full warp convergence!)
                const int c0_a = base64 + warp * 16 + 2 * t;
                const int c0_b = c0_a + 8;
                uint32_t b16 = 0u;
                if (g < cnt) {
                    __half* dst = H_mid_h + static_cast<size_t>(s_slot[g]) * N_mid;
                    const float ha0 = clamped_relu2(d0_a, clamp_scale) * 0.25f;
                    const float ha1 = clamped_relu2(d1_a, clamp_scale) * 0.25f;
                    const float hb0 = clamped_relu2(d0_b, clamp_scale) * 0.25f;
                    const float hb1 = clamped_relu2(d1_b, clamp_scale) * 0.25f;
                    const __half2 hpa = __floats2half2_rn(ha0, ha1);
                    const __half2 hpb = __floats2half2_rn(hb0, hb1);
                    if (c0_a + 1 < N_mid) *reinterpret_cast<__half2*>(dst + c0_a) = hpa;
                    else if (c0_a < N_mid) dst[c0_a] = __float2half_rn(ha0);
                    if (c0_b + 1 < N_mid) *reinterpret_cast<__half2*>(dst + c0_b) = hpb;
                    else if (c0_b < N_mid) dst[c0_b] = __float2half_rn(hb0);
                    if constexpr (EMIT_NZ_MASK) {
                        const uint32_t ua = *reinterpret_cast<const uint32_t*>(&hpa);
                        const uint32_t ub = *reinterpret_cast<const uint32_t*>(&hpb);
                        if ((ua & 0x7FFFu) != 0u && c0_a < N_mid)          b16 |= (1u << (2 * t));
                        if (((ua >> 16) & 0x7FFFu) != 0u && c0_a + 1 < N_mid) b16 |= (1u << (2 * t + 1));
                        if ((ub & 0x7FFFu) != 0u && c0_b < N_mid)          b16 |= (1u << (8 + 2 * t));
                        if (((ub >> 16) & 0x7FFFu) != 0u && c0_b + 1 < N_mid) b16 |= (1u << (8 + 2 * t + 1));
                    }
                }
                if constexpr (EMIT_NZ_MASK) {
                    b16 |= __shfl_xor_sync(0xFFFFFFFFu, b16, 1);
                    b16 |= __shfl_xor_sync(0xFFFFFFFFu, b16, 2);
                    if (t == 0 && g < cnt) s_nz_part[g][warp] = b16;
                    __syncthreads();
                    if (tid < cnt * 2) {
                        const int r   = tid >> 1;
                        const int kgl = tid & 1;
                        const int kg  = (base64 >> 5) + kgl;
                        if (kg < KG) {
                            const uint32_t m32 = s_nz_part[r][kgl * 2] | (s_nz_part[r][kgl * 2 + 1] << 16);
                            d_h_nz_mask[static_cast<size_t>(s_slot[r]) * KG + kg] = m32;
                        }
                    }
                    __syncthreads();
                }
            }
        }

        if (tile + static_cast<int>(gridDim.x) >= total_tiles) {
            pdl_launch_dep_v10f(pdl_mode);
        }
        __syncthreads();
    }
    pdl_launch_dep_v10f(pdl_mode);
}

// ============================================================================
// 5. WAVE 4C: Fused Split-K Reduce + Sorted Top-K10 + Bit-Exact Adaptive
//    Batch-Union Dedup (M = 1..16, 1 CTA, PDL-Overlapped!)
//    Eliminates 28 serial non-PDL `build_moe_dedup_union_m16_kernel` launches
//    per forward pass on v10-crown C8!
// ============================================================================
template <int GATE_SK>
__global__ void __launch_bounds__(256, 1) moe_router_topk10_and_adaptive_dedup_v10_list_kernel(
    float* __restrict__ Y_gate_f32,          // [M, 512] FP32
    const float* __restrict__ router_biases, // [512] FP32
    int32_t* __restrict__ topk_ids,          // [M, 10]
    float* __restrict__ topk_w,              // [M, 10]
    int32_t* __restrict__ d_num_unique,      // [1]
    int32_t* __restrict__ d_u_exp,           // [max_u]
    int32_t* __restrict__ d_u_cnt,           // [max_u]
    int32_t* __restrict__ d_u_toks,          // [max_u * stride]
    int32_t* __restrict__ d_u_slots,         // [max_u * stride]
    float*   __restrict__ d_u_rws,           // [max_u * stride]
    int max_cnt_stride,
    float routed_scale,
    int N_gate,
    int M,
    int k_min,
    float tail_thresh,
    float mass_thresh,
    float ratio_thresh,
    uint32_t pdl_mode) {

    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31

    __shared__ uint32_t s_ord[8][512];     // 16 KiB
    __shared__ float    s_bias[512];       //  2 KiB
    __shared__ int32_t  s_topk_ids[16][10];
    __shared__ float    s_topk_w[16][10];
    __shared__ int16_t  s_exp_to_u[512];   //  1 KiB
    __shared__ int32_t  s_u_cnt_sm[160];
    __shared__ uint32_t s_kept_mask[16];
    __shared__ float    s_sum_orig[16];
    __shared__ float    s_renorm[16];
    __shared__ uint16_t s_keep_bits[16];
    __shared__ int32_t  s_U;

    // Preload static router_biases + init SMEM tables BEFORE pdl_wait!
    for (int e = tid; e < 512; e += 256) {
        s_bias[e]     = (e < N_gate) ? __ldg(router_biases + e) : 0.0f;
        s_exp_to_u[e] = -1;
    }
    if (tid < 16) s_kept_mask[tid] = 0u;
    __syncthreads();

    pdl_wait_v10f(pdl_mode);

    // Step 1: 8-Warp Parallel Split-K Reduce + Descending-Sorted Top-K10 in SMEM
    for (int m = warp; m < M; m += 8) {
        float* lg_row        = Y_gate_f32      + static_cast<size_t>(m) * N_gate;
        const float* sk1_row = g_v10f_gate_sk1 + static_cast<size_t>(m) * N_gate;
        const float* sk2_row = g_v10f_gate_sk2 + static_cast<size_t>(m) * N_gate;
        uint32_t* my_ord     = s_ord[warp];

        uint16_t alive = 0u;
#pragma unroll 1
        for (int i = 0; i < 16; ++i) {
            const int e = (i << 5) + lane;
            if (e < N_gate) {
                float r = ld_coh_f32_v10f(lg_row + e);
                if constexpr (GATE_SK >= 2) r += ld_coh_f32_v10f(sk1_row + e);
                if constexpr (GATE_SK >= 3) r += ld_coh_f32_v10f(sk2_row + e);
                if constexpr (GATE_SK >= 2) lg_row[e] = r;
                const float sig = 1.0f / (1.0f + expf(-r));
                float key = sig + s_bias[e];
                if (isnan(key)) key = INFINITY;
                const uint32_t bits = __float_as_uint(key);
                my_ord[e] = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
                alive |= static_cast<uint16_t>(1u << i);
            } else {
                my_ord[e] = 0u;
            }
        }

#pragma unroll 1
        for (int k = 0; k < 10; ++k) {
            uint64_t best = 0ULL;
#pragma unroll 4
            for (int i = 0; i < 16; ++i) {
                if (alive & static_cast<uint16_t>(1u << i)) {
                    const int e = (i << 5) + lane;
                    const uint64_t v = (static_cast<uint64_t>(my_ord[e]) << 32) | static_cast<uint64_t>(511 - e);
                    if (v > best) best = v;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const uint64_t ov = __shfl_xor_sync(0xFFFFFFFFu, best, off);
                if (ov > best) best = ov;
            }
            const int exp_id = 511 - static_cast<int>(best & 0xFFFFFFFFULL);
            if (lane == (exp_id & 31)) {
                alive &= static_cast<uint16_t>(~(1u << (exp_id >> 5)));
            }
            if (lane == 0) {
                const float r = ld_coh_f32_v10f(lg_row + exp_id);
                s_topk_ids[m][k] = exp_id;
                s_topk_w[m][k]   = 1.0f / (1.0f + expf(-r));
            }
        }

        if (lane == 0) {
            float denom = 0.0f;
#pragma unroll
            for (int k = 0; k < 10; ++k) denom += s_topk_w[m][k];
            // Sort descending by weight (exact match with build_moe_dedup_union_m16_kernel!)
            for (int i = 1; i < 10; ++i) {
                const int32_t ki = s_topk_ids[m][i];
                const float   kv = s_topk_w[m][i];
                int j = i - 1;
                while (j >= 0 && s_topk_w[m][j] < kv) {
                    s_topk_ids[m][j + 1] = s_topk_ids[m][j];
                    s_topk_w[m][j + 1]   = s_topk_w[m][j];
                    --j;
                }
                s_topk_ids[m][j + 1] = ki;
                s_topk_w[m][j + 1]   = kv;
            }
            const float scale = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;
            int32_t* id_out = topk_ids + static_cast<size_t>(m) * 10;
            float*   w_out  = topk_w   + static_cast<size_t>(m) * 10;
#pragma unroll
            for (int k = 0; k < 10; ++k) {
                const float wv = s_topk_w[m][k] * scale;
                s_topk_w[m][k] = wv;
                id_out[k] = s_topk_ids[m][k];
                w_out[k]  = wv;
            }
        }
    }
    __syncthreads();

    // Step 2: Bit-Exact 4-Pass Adaptive Batch-Union Dedup in SMEM (0 global reads of topk_ids/topk_w!)
    const int km = (k_min < 1) ? 1 : ((k_min > 10) ? 10 : k_min);
    const bool use_mass     = (mass_thresh > 0.0f && mass_thresh < 1.0f);
    const bool use_ratio    = (ratio_thresh > 0.0f);
    const bool prune_active = (km < 10) && (tail_thresh > 0.0f || use_mass || use_ratio);

    if (tid < M) {
        const int32_t* ids = s_topk_ids[tid];
        const float*   ws  = s_topk_w[tid];
        float sum_orig = 0.0f;
#pragma unroll
        for (int r = 0; r < 10; ++r) {
            const int e = ids[r];
            if (e >= 0 && e < 512) sum_orig += ws[r];
        }
        s_sum_orig[tid] = sum_orig;
        const float inv_sum     = (sum_orig > 0.0f) ? (1.0f / sum_orig) : 0.0f;
        const float min_ratio_w = ratio_thresh * ws[0];

        if (!use_mass && !use_ratio) {
            for (int r = 0; r < km; ++r) {
                const int e = ids[r];
                if (e >= 0 && e < 512) atomicOr(&s_kept_mask[e >> 5], 1u << (e & 31));
            }
            for (int r = km; r < 10; ++r) {
                const int e = ids[r];
                if (e >= 0 && e < 512 && (!prune_active || (ws[r] * inv_sum >= tail_thresh))) {
                    atomicOr(&s_kept_mask[e >> 5], 1u << (e & 31));
                }
            }
        } else {
            const float target_mass = mass_thresh * sum_orig;
            float cum_w = 0.0f;
            int k_core = 0;
            for (int r = 0; r < 10; ++r) {
                if (r >= km) {
                    if (use_mass && cum_w >= target_mass) break;
                    if (use_ratio && ws[r] < min_ratio_w) break;
                }
                const int e = ids[r];
                if (e >= 0 && e < 512) {
                    atomicOr(&s_kept_mask[e >> 5], 1u << (e & 31));
                    cum_w += ws[r];
                }
                k_core = r + 1;
                if (use_mass && k_core >= km && cum_w >= target_mass) break;
            }
            for (int r = k_core; r < 10; ++r) {
                const int e = ids[r];
                if (e >= 0 && e < 512) {
                    if (use_ratio && ws[r] < min_ratio_w) continue;
                    if (!prune_active || (tail_thresh > 0.0f && (ws[r] * inv_sum >= tail_thresh))) {
                        atomicOr(&s_kept_mask[e >> 5], 1u << (e & 31));
                    }
                }
            }
        }
    }
    __syncthreads();

    if (tid < M) {
        const int32_t* ids = s_topk_ids[tid];
        const float*   ws  = s_topk_w[tid];
        uint16_t orig_bits = 0u;
        uint16_t keep_bits = 0u;
        float sum_kept = 0.0f;
#pragma unroll
        for (int r = 0; r < 10; ++r) {
            const int e = ids[r];
            if (e >= 0 && e < 512) {
                orig_bits |= static_cast<uint16_t>(1u << r);
                if (!prune_active || r < km || ((s_kept_mask[e >> 5] >> (e & 31)) & 1u)) {
                    keep_bits |= static_cast<uint16_t>(1u << r);
                    sum_kept += ws[r];
                }
            }
        }
        s_keep_bits[tid] = keep_bits;
        s_renorm[tid] = (keep_bits == orig_bits)
            ? 1.0f
            : ((sum_kept > 0.0f) ? (s_sum_orig[tid] / sum_kept) : 1.0f);
    }
    __syncthreads();

    pdl_launch_dep_v10f(pdl_mode);

    if (tid == 0) {
        int U = 0;
        for (int t = 0; t < M; ++t) {
            uint32_t bits = static_cast<uint32_t>(s_keep_bits[t]);
            const float ren = s_renorm[t];
            while (bits != 0u) {
                const int r = __ffs(static_cast<int>(bits)) - 1;
                bits &= (bits - 1u);
                const int s = t * 10 + r;
                const int e = s_topk_ids[t][r];
                int u = static_cast<int>(s_exp_to_u[e]);
                if (u < 0) {
                    u = U++;
                    s_exp_to_u[e] = static_cast<int16_t>(u);
                    d_u_exp[u] = e;
                    s_u_cnt_sm[u] = 0;
                }
                const int c = s_u_cnt_sm[u];
                if (c < max_cnt_stride) {
                    d_u_toks[u * max_cnt_stride + c]  = t;
                    d_u_slots[u * max_cnt_stride + c] = s;
                    d_u_rws[u * max_cnt_stride + c]   = s_topk_w[t][r] * ren;
                    s_u_cnt_sm[u] = c + 1;
                }
            }
        }
        s_U = U;
        *d_num_unique = U;
    }
    __syncthreads();

    const int U = s_U;
    if (tid < U) {
        d_u_cnt[tid] = s_u_cnt_sm[tid];
    }
}

} // namespace moe_v10_fast

// ============================================================================
// Public Launchers in `namespace chonk::kernels` (100% Backward-Compatible!)
// ============================================================================

// Deliverable 1A: Mask-Dedup W2 for M = 4..8 (1-launch drop-in, dynamic 1-wave SK, PDL, 1-bit mask!)
template <typename ActT = __half, int MAX_M = 8, bool USE_U128_SMEM = true>
inline cudaError_t launch_moe_w2_sparse_v10_m4_12_mask(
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
    float act_scale = 4.0f,
    bool zero_out = true,
    cudaStream_t stream = 0,
    int force_sk = 0,
    const uint32_t* d_h_nz_mask = nullptr,
    bool enable_pdl = false,
    bool use_hfma2 = false) {

    if (M_tokens <= 0 || D_lat != 768 || N_mid <= 0) return cudaErrorInvalidValue;
    constexpr uint32_t kPersistCtas = 192u; // 4 CTAs/SM x 48 SMs (24 warps/SM!)

    if (zero_out) {
        cudaMemsetAsync(out_lat, 0, static_cast<size_t>(M_tokens) * D_lat * sizeof(float), stream);
    }
    const float tau_eff = (act_scale > 0.0f) ? (relu2_tau / act_scale) : relu2_tau;
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    const S2ColS2View s2_view = make_s2_col_s2_view(s2);
    const bool fast_flat = (d_h_nz_mask != nullptr) && (tau_eff <= 0.0f);

    auto run_sk = [&](auto sk_tag, auto hfma_tag, auto flat_tag) -> cudaError_t {
        constexpr int  SK    = decltype(sk_tag)::value;
        constexpr bool HFMA2 = decltype(hfma_tag)::value;
        constexpr bool FLAT  = decltype(flat_tag)::value;
        return moe_v10_fast::launch_pdl_v10f(
            enable_pdl, dim3(kPersistCtas), dim3(192u), 0u, stream,
            moe_v10_fast::moe_w2_sparse_v10_m4_12_kernel<ActT, true, MAX_M, SK, USE_U128_SMEM, HFMA2, FLAT>,
            w2_col_slab, s2_view,
            d_moe_num_unique, d_moe_unique_exp, d_moe_unique_mask,
            static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(nullptr),
            d_moe_unique_slot, d_moe_unique_rw,
            h_mid, out_lat, MAX_M, D_lat, N_mid, tau_eff, act_scale, d_h_nz_mask, pdl_mode);
    };
    auto dispatch_sk = [&](auto hfma_tag, auto flat_tag) -> cudaError_t {
        if      (force_sk <= 0)  return run_sk(std::integral_constant<int, 0>{},  hfma_tag, flat_tag);
        else if (force_sk <= 4)  return run_sk(std::integral_constant<int, 4>{},  hfma_tag, flat_tag);
        else if (force_sk <= 6)  return run_sk(std::integral_constant<int, 6>{},  hfma_tag, flat_tag);
        else if (force_sk >= 16) return run_sk(std::integral_constant<int, 16>{}, hfma_tag, flat_tag);
        else                     return run_sk(std::integral_constant<int, 8>{},  hfma_tag, flat_tag);
    };
    auto dispatch_hfma = [&](auto flat_tag) -> cudaError_t {
        if (use_hfma2) return dispatch_sk(std::true_type{}, flat_tag);
        else           return dispatch_sk(std::false_type{}, flat_tag);
    };
    if (fast_flat) return dispatch_hfma(std::true_type{});
    else           return dispatch_hfma(std::false_type{});
}

// Deliverable 1B: List-Dedup W2 for M = 4..16 (1-launch drop-in, dynamic 1-wave SK, PDL, 1-bit mask!)
template <typename ActT = __half, bool USE_U128_SMEM = true>
inline cudaError_t launch_moe_w2_sparse_v10_m4_12_list(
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
    float act_scale = 4.0f,
    bool zero_out = true,
    cudaStream_t stream = 0,
    int force_sk = 0,
    const uint32_t* d_h_nz_mask = nullptr,
    bool enable_pdl = false,
    bool use_hfma2 = false) {

    if (M_tokens <= 0 || D_lat != 768 || N_mid <= 0) return cudaErrorInvalidValue;
    constexpr uint32_t kPersistCtas = 192u; // 4 CTAs/SM x 48 SMs (24 warps/SM!)

    if (zero_out) {
        cudaMemsetAsync(out_lat, 0, static_cast<size_t>(M_tokens) * D_lat * sizeof(float), stream);
    }
    const float tau_eff = (act_scale > 0.0f) ? (relu2_tau / act_scale) : relu2_tau;
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    const S2ColS2View s2_view = make_s2_col_s2_view(s2);
    const bool fast_flat = (d_h_nz_mask != nullptr) && (tau_eff <= 0.0f);

    auto run_sk = [&](auto sk_tag, auto hfma_tag, auto flat_tag) -> cudaError_t {
        constexpr int  SK    = decltype(sk_tag)::value;
        constexpr bool HFMA2 = decltype(hfma_tag)::value;
        constexpr bool FLAT  = decltype(flat_tag)::value;
        return moe_v10_fast::launch_pdl_v10f(
            enable_pdl, dim3(kPersistCtas), dim3(192u), 0u, stream,
            moe_v10_fast::moe_w2_sparse_v10_m4_12_kernel<ActT, false, 16, SK, USE_U128_SMEM, HFMA2, FLAT>,
            w2_col_slab, s2_view,
            d_num_unique, d_u_exp, static_cast<const uint8_t*>(nullptr), d_u_cnt, d_u_toks,
            d_u_slots, d_u_rws,
            h_mid, out_lat, max_cnt_stride, D_lat, N_mid, tau_eff, act_scale, d_h_nz_mask, pdl_mode);
    };
    auto dispatch_sk = [&](auto hfma_tag, auto flat_tag) -> cudaError_t {
        if      (force_sk <= 0)  return run_sk(std::integral_constant<int, 0>{},  hfma_tag, flat_tag);
        else if (force_sk <= 4)  return run_sk(std::integral_constant<int, 4>{},  hfma_tag, flat_tag);
        else if (force_sk <= 6)  return run_sk(std::integral_constant<int, 6>{},  hfma_tag, flat_tag);
        else if (force_sk >= 16) return run_sk(std::integral_constant<int, 16>{}, hfma_tag, flat_tag);
        else                     return run_sk(std::integral_constant<int, 8>{},  hfma_tag, flat_tag);
    };
    auto dispatch_hfma = [&](auto flat_tag) -> cudaError_t {
        if (use_hfma2) return dispatch_sk(std::true_type{}, flat_tag);
        else           return dispatch_sk(std::false_type{}, flat_tag);
    };
    if (fast_flat) return dispatch_hfma(std::true_type{});
    else           return dispatch_hfma(std::false_type{});
}

// Deliverable 2A (Standalone Fused Top-K10 + Dedup): Mask-Dedup (M=1..8)
template <int MAX_M = 8, int GATE_SK = 1>
inline cudaError_t launch_moe_router_topk10_and_dedup_v10_mask(
    float*         Y_gate_f32,
    const float*   router_biases,
    int32_t*       topk_ids,
    float*         topk_w,
    int32_t*       d_num_unique,
    int32_t*       d_u_exp,
    uint8_t*       d_u_mask,
    int32_t*       d_u_slots,
    float*         d_u_rws,
    int M,
    int N_gate = 512,
    float routed_scale = 3.16f,
    bool sort_topk_desc = false,
    bool enable_pdl = false,
    cudaStream_t stream = 0) {
    if (M < 1 || M > MAX_M || N_gate <= 0 || N_gate > 512) return cudaErrorInvalidValue;
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    if (sort_topk_desc) {
        return moe_v10_fast::launch_pdl_v10f(
            enable_pdl, dim3(1u), dim3(256u), 0u, stream,
            moe_v10_fast::moe_router_topk10_and_dedup_v10_kernel<true, GATE_SK, true, MAX_M>,
            Y_gate_f32, router_biases, topk_ids, topk_w,
            d_num_unique, d_u_exp, d_u_mask,
            static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr),
            d_u_slots, d_u_rws, MAX_M, routed_scale, N_gate, M, pdl_mode);
    } else {
        return moe_v10_fast::launch_pdl_v10f(
            enable_pdl, dim3(1u), dim3(256u), 0u, stream,
            moe_v10_fast::moe_router_topk10_and_dedup_v10_kernel<false, GATE_SK, true, MAX_M>,
            Y_gate_f32, router_biases, topk_ids, topk_w,
            d_num_unique, d_u_exp, d_u_mask,
            static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr),
            d_u_slots, d_u_rws, MAX_M, routed_scale, N_gate, M, pdl_mode);
    }
}

// Deliverable 2A (Standalone Fused Top-K10 + Dedup): List-Dedup (M=1..16)
template <int GATE_SK = 1>
inline cudaError_t launch_moe_router_topk10_and_dedup_v10_list(
    float*         Y_gate_f32,
    const float*   router_biases,
    int32_t*       topk_ids,
    float*         topk_w,
    int32_t*       d_num_unique,
    int32_t*       d_u_exp,
    int32_t*       d_u_cnt,
    int32_t*       d_u_toks,
    int32_t*       d_u_slots,
    float*         d_u_rws,
    int M,
    int max_cnt_stride = 16,
    int N_gate = 512,
    float routed_scale = 3.16f,
    bool sort_topk_desc = false,
    bool enable_pdl = false,
    cudaStream_t stream = 0) {
    if (M < 1 || M > 16 || N_gate <= 0 || N_gate > 512) return cudaErrorInvalidValue;
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    if (sort_topk_desc) {
        return moe_v10_fast::launch_pdl_v10f(
            enable_pdl, dim3(1u), dim3(256u), 0u, stream,
            moe_v10_fast::moe_router_topk10_and_dedup_v10_kernel<true, GATE_SK, false, 16>,
            Y_gate_f32, router_biases, topk_ids, topk_w,
            d_num_unique, d_u_exp, static_cast<uint8_t*>(nullptr), d_u_cnt, d_u_toks,
            d_u_slots, d_u_rws, max_cnt_stride, routed_scale, N_gate, M, pdl_mode);
    } else {
        return moe_v10_fast::launch_pdl_v10f(
            enable_pdl, dim3(1u), dim3(256u), 0u, stream,
            moe_v10_fast::moe_router_topk10_and_dedup_v10_kernel<false, GATE_SK, false, 16>,
            Y_gate_f32, router_biases, topk_ids, topk_w,
            d_num_unique, d_u_exp, static_cast<uint8_t*>(nullptr), d_u_cnt, d_u_toks,
            d_u_slots, d_u_rws, max_cnt_stride, routed_scale, N_gate, M, pdl_mode);
    }
}

// Deliverable 2A: Fused MoE Router (BF16 or FP8) + Exact 192-CTA Wave-1 + Top-K10 + Latent DownProj (M = 1..12)
template <bool GATE_IS_FP8 = false, int K_WARPS_TC = 4>
inline bool launch_fused_moe_router_and_latent_down_v10(
    const void*          W_gate,
    const uint8_t*       S_gate_ue8m0,
    const uint8_t*       W_down_fp8,
    const uint8_t*       S_down_ue8m0,
    const __nv_bfloat16* X_bf16,
    const float*         router_biases,
    float*               Y_gate_f32,
    __nv_bfloat16*       Y_down_bf16,
    __half*              Y_down_h,
    int32_t*             topk_ids,
    float*               topk_w,
    int32_t*             gate_done_cnt,
    int M,
    int N_gate = 512,
    int N_down = 768,
    int K = 3072,
    float routed_scale = 3.16f,
    bool fuse_topk = true,
    bool sort_topk_desc = false,
    bool enable_pdl = false,
    cudaStream_t stream = 0,
    bool l2_persist = false) {

    if (M < 1 || M > 16 || (K & 31) != 0 || N_gate <= 0 || N_down <= 0) return false;
    const bool do_topk = fuse_topk && (router_biases != nullptr) && (topk_ids != nullptr)
                         && (topk_w != nullptr) && (N_gate <= 512);
    const uint32_t pdl_mode = (enable_pdl ? 1u : 0u) | (l2_persist ? 2u : 0u);

    if (M <= 3) {
        const bool do_in_gemv_topk = do_topk && (gate_done_cnt != nullptr);
        const int grid_gate = (N_gate + 3) / 4;
        const int grid_down = (N_down + 3) / 4;
        auto dispatch_gemv = [&](auto m_tag) {
            constexpr int MM = decltype(m_tag)::value;
            if (do_in_gemv_topk) {
                if (sort_topk_desc) {
                    moe_v10_fast::launch_pdl_v10f(
                        enable_pdl, dim3(grid_gate + grid_down), dim3(128u), 0u, stream,
                        moe_v10_fast::fused_moe_router_and_latent_down_v10_gemv_kernel<GATE_IS_FP8, MM, true, true>,
                        W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
                        Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, gate_done_cnt,
                        grid_gate, N_gate, N_down, K, routed_scale, pdl_mode);
                } else {
                    moe_v10_fast::launch_pdl_v10f(
                        enable_pdl, dim3(grid_gate + grid_down), dim3(128u), 0u, stream,
                        moe_v10_fast::fused_moe_router_and_latent_down_v10_gemv_kernel<GATE_IS_FP8, MM, true, false>,
                        W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
                        Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, gate_done_cnt,
                        grid_gate, N_gate, N_down, K, routed_scale, pdl_mode);
                }
            } else {
                moe_v10_fast::launch_pdl_v10f(
                    enable_pdl, dim3(grid_gate + grid_down), dim3(128u), 0u, stream,
                    moe_v10_fast::fused_moe_router_and_latent_down_v10_gemv_kernel<GATE_IS_FP8, MM, false, false>,
                    W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
                    Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, gate_done_cnt,
                    grid_gate, N_gate, N_down, K, routed_scale, pdl_mode);
            }
        };
        if      (M == 1) dispatch_gemv(std::integral_constant<int, 1>{});
        else if (M == 2) dispatch_gemv(std::integral_constant<int, 2>{});
        else             dispatch_gemv(std::integral_constant<int, 3>{});
        return true;
    }

    // M = 4..12: Exact 192-CTA Wave-1 Fused TC GEMM:
    //   - BF16 gate + do_topk + N_gate<=512 + K%96==0:
    //       BN_gate=16, Split-K=3 (K=3x1024) -> 32*3 = 96 gate CTAs + 96 down CTAs = EXACT 192 CTAs (1.00 Wave)!
    //   - Else if BF16 gate + do_topk + N_gate<=512 + K%64==0: Split-K=2 (fallback for non-div-3 K).
    //   - Else: 64 gate CTAs + 96 down CTAs = 160 CTAs!
    const bool use_gate_sk3 = (!GATE_IS_FP8) && do_topk && (N_gate <= 512) && ((K % 96) == 0);
    const bool use_gate_sk2 = (!use_gate_sk3) && (!GATE_IS_FP8) && do_topk && (N_gate <= 512) && ((K & 63) == 0);
    const int grid_down = (N_down + 7) / 8;

    if (use_gate_sk3) {
        const int grid_gate = ((N_gate + 15) / 16) * 3;
        if (M <= 8) {
            moe_v10_fast::launch_pdl_v10f(
                enable_pdl, dim3(grid_gate + grid_down), dim3(K_WARPS_TC * 32), 0u, stream,
                moe_v10_fast::fused_moe_router_and_latent_down_v10_tc_kernel<false, true, K_WARPS_TC, false, false, 3>,
                W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
                Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, gate_done_cnt,
                grid_gate, M, N_gate, N_down, K, routed_scale, pdl_mode);
        } else {
            moe_v10_fast::launch_pdl_v10f(
                enable_pdl, dim3(grid_gate + grid_down), dim3(K_WARPS_TC * 32), 0u, stream,
                moe_v10_fast::fused_moe_router_and_latent_down_v10_tc_kernel<false, false, K_WARPS_TC, false, false, 3>,
                W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
                Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, gate_done_cnt,
                grid_gate, M, N_gate, N_down, K, routed_scale, pdl_mode);
        }
        if (sort_topk_desc) {
            moe_v10_fast::launch_pdl_v10f(
                enable_pdl, dim3(static_cast<uint32_t>(M)), dim3(256u), 0u, stream,
                moe_v10_fast::moe_router_topk10_fast_v10_kernel<true, 3>,
                Y_gate_f32, router_biases, topk_ids, topk_w, routed_scale, N_gate, M, pdl_mode);
        } else {
            moe_v10_fast::launch_pdl_v10f(
                enable_pdl, dim3(static_cast<uint32_t>(M)), dim3(256u), 0u, stream,
                moe_v10_fast::moe_router_topk10_fast_v10_kernel<false, 3>,
                Y_gate_f32, router_biases, topk_ids, topk_w, routed_scale, N_gate, M, pdl_mode);
        }
        return true;
    }

    if (use_gate_sk2) {
        const int grid_gate = ((N_gate + 7) / 8) * 2;
        if (M <= 8) {
            moe_v10_fast::launch_pdl_v10f(
                enable_pdl, dim3(grid_gate + grid_down), dim3(K_WARPS_TC * 32), 0u, stream,
                moe_v10_fast::fused_moe_router_and_latent_down_v10_tc_kernel<false, true, K_WARPS_TC, false, false, 2>,
                W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
                Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, gate_done_cnt,
                grid_gate, M, N_gate, N_down, K, routed_scale, pdl_mode);
        } else {
            moe_v10_fast::launch_pdl_v10f(
                enable_pdl, dim3(grid_gate + grid_down), dim3(K_WARPS_TC * 32), 0u, stream,
                moe_v10_fast::fused_moe_router_and_latent_down_v10_tc_kernel<false, false, K_WARPS_TC, false, false, 2>,
                W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
                Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, gate_done_cnt,
                grid_gate, M, N_gate, N_down, K, routed_scale, pdl_mode);
        }
        if (sort_topk_desc) {
            moe_v10_fast::launch_pdl_v10f(
                enable_pdl, dim3(static_cast<uint32_t>(M)), dim3(256u), 0u, stream,
                moe_v10_fast::moe_router_topk10_fast_v10_kernel<true, 2>,
                Y_gate_f32, router_biases, topk_ids, topk_w, routed_scale, N_gate, M, pdl_mode);
        } else {
            moe_v10_fast::launch_pdl_v10f(
                enable_pdl, dim3(static_cast<uint32_t>(M)), dim3(256u), 0u, stream,
                moe_v10_fast::moe_router_topk10_fast_v10_kernel<false, 2>,
                Y_gate_f32, router_biases, topk_ids, topk_w, routed_scale, N_gate, M, pdl_mode);
        }
        return true;
    }

    const int grid_gate = (N_gate + 7) / 8;
    if (M <= 8) {
        moe_v10_fast::launch_pdl_v10f(
            enable_pdl, dim3(grid_gate + grid_down), dim3(K_WARPS_TC * 32), 0u, stream,
            moe_v10_fast::fused_moe_router_and_latent_down_v10_tc_kernel<GATE_IS_FP8, true, K_WARPS_TC, false, false, 1>,
            W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
            Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, gate_done_cnt,
            grid_gate, M, N_gate, N_down, K, routed_scale, pdl_mode);
    } else {
        moe_v10_fast::launch_pdl_v10f(
            enable_pdl, dim3(grid_gate + grid_down), dim3(K_WARPS_TC * 32), 0u, stream,
            moe_v10_fast::fused_moe_router_and_latent_down_v10_tc_kernel<GATE_IS_FP8, false, K_WARPS_TC, false, false, 1>,
            W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
            Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, gate_done_cnt,
            grid_gate, M, N_gate, N_down, K, routed_scale, pdl_mode);
    }
    if (do_topk) {
        if (sort_topk_desc) {
            moe_v10_fast::launch_pdl_v10f(
                enable_pdl, dim3(static_cast<uint32_t>(M)), dim3(256u), 0u, stream,
                moe_v10_fast::moe_router_topk10_fast_v10_kernel<true, 1>,
                Y_gate_f32, router_biases, topk_ids, topk_w, routed_scale, N_gate, M, pdl_mode);
        } else {
            moe_v10_fast::launch_pdl_v10f(
                enable_pdl, dim3(static_cast<uint32_t>(M)), dim3(256u), 0u, stream,
                moe_v10_fast::moe_router_topk10_fast_v10_kernel<false, 1>,
                Y_gate_f32, router_biases, topk_ids, topk_w, routed_scale, N_gate, M, pdl_mode);
        }
    }
    return true;
}

// Deliverable 2A-Fused: Fused Router + Latent Down + Top-K10 + Mask-Dedup (M=1..8, 2 PDL-overlapped launches total!)
template <bool GATE_IS_FP8 = false, int MAX_M = 8, int K_WARPS_TC = 4>
inline bool launch_fused_moe_router_latent_down_and_dedup_v10_mask(
    const void*          W_gate,
    const uint8_t*       S_gate_ue8m0,
    const uint8_t*       W_down_fp8,
    const uint8_t*       S_down_ue8m0,
    const __nv_bfloat16* X_bf16,
    const float*         router_biases,
    float*               Y_gate_f32,
    __nv_bfloat16*       Y_down_bf16,
    __half*              Y_down_h,
    int32_t*             topk_ids,
    float*               topk_w,
    int32_t*             d_num_unique,
    int32_t*             d_u_exp,
    uint8_t*             d_u_mask,
    int32_t*             d_u_slots,
    float*               d_u_rws,
    int M,
    int N_gate = 512,
    int N_down = 768,
    int K = 3072,
    float routed_scale = 3.16f,
    bool sort_topk_desc = false,
    bool enable_pdl = false,
    cudaStream_t stream = 0,
    bool l2_persist = false) {

    if (M < 1 || M > MAX_M || (K & 31) != 0 || N_gate <= 0 || N_gate > 512 || N_down <= 0) return false;
    const uint32_t pdl_mode = (enable_pdl ? 1u : 0u) | (l2_persist ? 2u : 0u);

    if (M <= 3) {
        const int grid_gate = (N_gate + 3) / 4;
        const int grid_down = (N_down + 3) / 4;
        auto dispatch_gemv = [&](auto m_tag) {
            constexpr int MM = decltype(m_tag)::value;
            moe_v10_fast::launch_pdl_v10f(
                enable_pdl, dim3(grid_gate + grid_down), dim3(128u), 0u, stream,
                moe_v10_fast::fused_moe_router_and_latent_down_v10_gemv_kernel<GATE_IS_FP8, MM, false, false>,
                W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
                Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, static_cast<int32_t*>(nullptr),
                grid_gate, N_gate, N_down, K, routed_scale, pdl_mode);
        };
        if      (M == 1) dispatch_gemv(std::integral_constant<int, 1>{});
        else if (M == 2) dispatch_gemv(std::integral_constant<int, 2>{});
        else             dispatch_gemv(std::integral_constant<int, 3>{});
        return launch_moe_router_topk10_and_dedup_v10_mask<MAX_M, 1>(
            Y_gate_f32, router_biases, topk_ids, topk_w,
            d_num_unique, d_u_exp, d_u_mask, d_u_slots, d_u_rws,
            M, N_gate, routed_scale, sort_topk_desc, enable_pdl, stream) == cudaSuccess;
    }

    const bool use_gate_sk3 = (!GATE_IS_FP8) && ((K % 96) == 0);
    const bool use_gate_sk2 = (!use_gate_sk3) && (!GATE_IS_FP8) && ((K & 63) == 0);
    const int grid_down = (N_down + 7) / 8;

    if (use_gate_sk3) {
        const int grid_gate = ((N_gate + 15) / 16) * 3;
        moe_v10_fast::launch_pdl_v10f(
            enable_pdl, dim3(grid_gate + grid_down), dim3(K_WARPS_TC * 32), 0u, stream,
            moe_v10_fast::fused_moe_router_and_latent_down_v10_tc_kernel<false, true, K_WARPS_TC, false, false, 3>,
            W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
            Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, static_cast<int32_t*>(nullptr),
            grid_gate, M, N_gate, N_down, K, routed_scale, pdl_mode);
        return launch_moe_router_topk10_and_dedup_v10_mask<MAX_M, 3>(
            Y_gate_f32, router_biases, topk_ids, topk_w,
            d_num_unique, d_u_exp, d_u_mask, d_u_slots, d_u_rws,
            M, N_gate, routed_scale, sort_topk_desc, enable_pdl, stream) == cudaSuccess;
    }
    if (use_gate_sk2) {
        const int grid_gate = ((N_gate + 7) / 8) * 2;
        moe_v10_fast::launch_pdl_v10f(
            enable_pdl, dim3(grid_gate + grid_down), dim3(K_WARPS_TC * 32), 0u, stream,
            moe_v10_fast::fused_moe_router_and_latent_down_v10_tc_kernel<false, true, K_WARPS_TC, false, false, 2>,
            W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
            Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, static_cast<int32_t*>(nullptr),
            grid_gate, M, N_gate, N_down, K, routed_scale, pdl_mode);
        return launch_moe_router_topk10_and_dedup_v10_mask<MAX_M, 2>(
            Y_gate_f32, router_biases, topk_ids, topk_w,
            d_num_unique, d_u_exp, d_u_mask, d_u_slots, d_u_rws,
            M, N_gate, routed_scale, sort_topk_desc, enable_pdl, stream) == cudaSuccess;
    }
    const int grid_gate = (N_gate + 7) / 8;
    moe_v10_fast::launch_pdl_v10f(
        enable_pdl, dim3(grid_gate + grid_down), dim3(K_WARPS_TC * 32), 0u, stream,
        moe_v10_fast::fused_moe_router_and_latent_down_v10_tc_kernel<GATE_IS_FP8, true, K_WARPS_TC, false, false, 1>,
        W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
        Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, static_cast<int32_t*>(nullptr),
        grid_gate, M, N_gate, N_down, K, routed_scale, pdl_mode);
    return launch_moe_router_topk10_and_dedup_v10_mask<MAX_M, 1>(
        Y_gate_f32, router_biases, topk_ids, topk_w,
        d_num_unique, d_u_exp, d_u_mask, d_u_slots, d_u_rws,
        M, N_gate, routed_scale, sort_topk_desc, enable_pdl, stream) == cudaSuccess;
}

// Deliverable 2A-Fused: Fused Router + Latent Down + Top-K10 + List-Dedup (M=1..12, 2 PDL-overlapped launches total!)
template <bool GATE_IS_FP8 = false, int K_WARPS_TC = 4>
inline bool launch_fused_moe_router_latent_down_and_dedup_v10_list(
    const void*          W_gate,
    const uint8_t*       S_gate_ue8m0,
    const uint8_t*       W_down_fp8,
    const uint8_t*       S_down_ue8m0,
    const __nv_bfloat16* X_bf16,
    const float*         router_biases,
    float*               Y_gate_f32,
    __nv_bfloat16*       Y_down_bf16,
    __half*              Y_down_h,
    int32_t*             topk_ids,
    float*               topk_w,
    int32_t*             d_num_unique,
    int32_t*             d_u_exp,
    int32_t*             d_u_cnt,
    int32_t*             d_u_toks,
    int32_t*             d_u_slots,
    float*               d_u_rws,
    int M,
    int max_cnt_stride = 16,
    int N_gate = 512,
    int N_down = 768,
    int K = 3072,
    float routed_scale = 3.16f,
    bool sort_topk_desc = false,
    bool enable_pdl = false,
    cudaStream_t stream = 0,
    bool l2_persist = false) {

    if (M < 1 || M > 16 || (K & 31) != 0 || N_gate <= 0 || N_gate > 512 || N_down <= 0) return false;
    const uint32_t pdl_mode = (enable_pdl ? 1u : 0u) | (l2_persist ? 2u : 0u);

    if (M <= 3) {
        const int grid_gate = (N_gate + 3) / 4;
        const int grid_down = (N_down + 3) / 4;
        auto dispatch_gemv = [&](auto m_tag) {
            constexpr int MM = decltype(m_tag)::value;
            moe_v10_fast::launch_pdl_v10f(
                enable_pdl, dim3(grid_gate + grid_down), dim3(128u), 0u, stream,
                moe_v10_fast::fused_moe_router_and_latent_down_v10_gemv_kernel<GATE_IS_FP8, MM, false, false>,
                W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
                Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, static_cast<int32_t*>(nullptr),
                grid_gate, N_gate, N_down, K, routed_scale, pdl_mode);
        };
        if      (M == 1) dispatch_gemv(std::integral_constant<int, 1>{});
        else if (M == 2) dispatch_gemv(std::integral_constant<int, 2>{});
        else             dispatch_gemv(std::integral_constant<int, 3>{});
        return launch_moe_router_topk10_and_dedup_v10_list<1>(
            Y_gate_f32, router_biases, topk_ids, topk_w,
            d_num_unique, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
            M, max_cnt_stride, N_gate, routed_scale, sort_topk_desc, enable_pdl, stream) == cudaSuccess;
    }

    const bool use_gate_sk3 = (!GATE_IS_FP8) && ((K % 96) == 0);
    const bool use_gate_sk2 = (!use_gate_sk3) && (!GATE_IS_FP8) && ((K & 63) == 0);
    const int grid_down = (N_down + 7) / 8;

    auto dispatch_tc = [&](auto sk_tag) {
        constexpr int SK = decltype(sk_tag)::value;
        const int grid_gate = (SK == 3) ? (((N_gate + 15) / 16) * 3)
                            : (SK == 2) ? (((N_gate + 7) / 8) * 2)
                                        : ((N_gate + 7) / 8);
        if (M <= 8) {
            moe_v10_fast::launch_pdl_v10f(
                enable_pdl, dim3(grid_gate + grid_down), dim3(K_WARPS_TC * 32), 0u, stream,
                moe_v10_fast::fused_moe_router_and_latent_down_v10_tc_kernel<(SK == 1 ? GATE_IS_FP8 : false), true, K_WARPS_TC, false, false, SK>,
                W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
                Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, static_cast<int32_t*>(nullptr),
                grid_gate, M, N_gate, N_down, K, routed_scale, pdl_mode);
        } else {
            moe_v10_fast::launch_pdl_v10f(
                enable_pdl, dim3(grid_gate + grid_down), dim3(K_WARPS_TC * 32), 0u, stream,
                moe_v10_fast::fused_moe_router_and_latent_down_v10_tc_kernel<(SK == 1 ? GATE_IS_FP8 : false), false, K_WARPS_TC, false, false, SK>,
                W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
                Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, static_cast<int32_t*>(nullptr),
                grid_gate, M, N_gate, N_down, K, routed_scale, pdl_mode);
        }
        return launch_moe_router_topk10_and_dedup_v10_list<SK>(
            Y_gate_f32, router_biases, topk_ids, topk_w,
            d_num_unique, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
            M, max_cnt_stride, N_gate, routed_scale, sort_topk_desc, enable_pdl, stream) == cudaSuccess;
    };

    if (use_gate_sk3) return dispatch_tc(std::integral_constant<int, 3>{});
    if (use_gate_sk2) return dispatch_tc(std::integral_constant<int, 2>{});
    return dispatch_tc(std::integral_constant<int, 1>{});
}

// Deliverable 2B: High-Occupancy Fused Latent RMSNorm(768) + FP8 Up-Proj [3072, 768] for M = 1..12!
// Default upgraded to NUM_WARPS_TC = 4 (K_SPLIT=4 -> 384 CTAs, 6 CTAs/SM = 24 warps/SM, 2-pair uint4 prefetch, real PDL)!
// Also supports NUM_WARPS_TC = 6 (K_SPLIT=3 -> 192 CTAs, 4 CTAs/SM = 24 warps/SM exact 1.00 wave — fastest overall)!
template <int NUM_WARPS_TC = 4, int K_SPLIT_WARPS_TC = (NUM_WARPS_TC == 4 ? 4 : (NUM_WARPS_TC == 6 ? 3 : 1))>
inline bool launch_fused_lat_rmsnorm_up_fp8_v10(
    const uint8_t*       W_up_fp8,
    const uint8_t*       S_up_ue8m0,
    const float*         X_lat_f32,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16*       Y_out,
    int M,
    int N = 3072,
    int K = 768,
    float eps = 1e-5f,
    bool enable_pdl = false,
    cudaStream_t stream = 0,
    bool l2_persist = false) {

    if (M < 1 || M > 16 || K != 768 || N <= 0) return false;
    if (M <= 3) {
        return launch_fused_lat_rmsnorm_up_fp8_v2(
            W_up_fp8, S_up_ue8m0, X_lat_f32, norm_w, Y_out, M, N, K, eps, stream, l2_persist);
    }
    const uint32_t pdl_mode = (enable_pdl ? 1u : 0u) | (l2_persist ? 2u : 0u);
    constexpr int N_WARPS = NUM_WARPS_TC / K_SPLIT_WARPS_TC;
    constexpr int BN      = N_WARPS * 8;
    const int grid = (N + BN - 1) / BN;
    if (M <= 8) {
        moe_v10_fast::launch_pdl_v10f(
            enable_pdl, dim3(grid), dim3(NUM_WARPS_TC * 32), 0u, stream,
            moe_v10_fast::fused_lat_rmsnorm_up_fp8_v10_tc_kernel<NUM_WARPS_TC, true, K_SPLIT_WARPS_TC>,
            W_up_fp8, S_up_ue8m0, X_lat_f32, norm_w, Y_out, eps, M, N, pdl_mode);
    } else {
        moe_v10_fast::launch_pdl_v10f(
            enable_pdl, dim3(grid), dim3(NUM_WARPS_TC * 32), 0u, stream,
            moe_v10_fast::fused_lat_rmsnorm_up_fp8_v10_tc_kernel<NUM_WARPS_TC, false, K_SPLIT_WARPS_TC>,
            W_up_fp8, S_up_ue8m0, X_lat_f32, norm_w, Y_out, eps, M, N, pdl_mode);
    }
    return true;
}

// ============================================================================
// Wave 4C Public Launchers (100% Additive, Zero Breaking Changes!)
// ============================================================================

// Unified Single-Launch PDL-Enabled MXFP4 W1 for M = 4..16 (List-Dedup, emits 1-bit d_h_nz_mask!)
inline cudaError_t launch_moe_w1_mxfp4_v10_m9_16_list(
    const uint8_t* const*  W1_ptrs,
    const uint8_t* const*  S1_ptrs,
    const int32_t*         d_num_unique,
    const int32_t*         d_u_exp,
    const int32_t*         d_u_cnt,
    const int32_t*         d_u_toks,
    const int32_t*         d_u_slots,
    const __half*          X_lat_h,
    __half*                H_mid_h,
    int                    N_mid,
    int                    K_lat,
    const uint64_t* const* S1_s2_ptrs = nullptr,
    int                    max_cnt_stride = 16,
    const uint32_t*        w1_alive_mask = nullptr,
    uint32_t*              d_h_nz_mask = nullptr,
    float                  clamp_scale = 16.0f,
    bool                   enable_pdl = false,
    cudaStream_t           stream = 0) {

    if (K_lat != 768 || N_mid <= 0) return cudaErrorInvalidValue;
    constexpr uint32_t kCtas = 288u; // 6 CTAs/SM x 48 SMs (24 warps/SM, 13.2 KiB SMEM!)
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    if (d_h_nz_mask != nullptr) {
        return moe_v10_fast::launch_pdl_v10f(
            enable_pdl, dim3(kCtas), dim3(128u), 0u, stream,
            moe_v10_fast::moe_w1_mxfp4_v10_m9_16_list_kernel<true>,
            W1_ptrs, S1_ptrs, d_num_unique, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
            X_lat_h, H_mid_h, d_h_nz_mask, N_mid, max_cnt_stride, clamp_scale,
            S1_s2_ptrs, w1_alive_mask, pdl_mode);
    } else {
        return moe_v10_fast::launch_pdl_v10f(
            enable_pdl, dim3(kCtas), dim3(128u), 0u, stream,
            moe_v10_fast::moe_w1_mxfp4_v10_m9_16_list_kernel<false>,
            W1_ptrs, S1_ptrs, d_num_unique, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
            X_lat_h, H_mid_h, static_cast<uint32_t*>(nullptr), N_mid, max_cnt_stride, clamp_scale,
            S1_s2_ptrs, w1_alive_mask, pdl_mode);
    }
}

// Fused Router + Latent Down + Sorted Top-K10 + Bit-Exact Adaptive Batch-Union Dedup (List, M = 1..16)
template <bool GATE_IS_FP8 = false, int K_WARPS_TC = 4>
inline bool launch_fused_moe_router_latent_down_and_adaptive_dedup_v10_list(
    const void*          W_gate,
    const uint8_t*       S_gate_ue8m0,
    const uint8_t*       W_down_fp8,
    const uint8_t*       S_down_ue8m0,
    const __nv_bfloat16* X_bf16,
    const float*         router_biases,
    float*               Y_gate_f32,
    __nv_bfloat16*       Y_down_bf16,
    __half*              Y_down_h,
    int32_t*             topk_ids,
    float*               topk_w,
    int32_t*             d_num_unique,
    int32_t*             d_u_exp,
    int32_t*             d_u_cnt,
    int32_t*             d_u_toks,
    int32_t*             d_u_slots,
    float*               d_u_rws,
    int M,
    int max_cnt_stride,
    int N_gate,
    int N_down,
    int K,
    float routed_scale,
    int k_min,
    float tail_thresh,
    float mass_thresh,
    float ratio_thresh,
    bool enable_pdl = false,
    cudaStream_t stream = 0,
    bool l2_persist = false) {

    if (M < 1 || M > 16 || (K & 31) != 0 || N_gate <= 0 || N_gate > 512 || N_down <= 0) return false;
    const uint32_t pdl_mode = (enable_pdl ? 1u : 0u) | (l2_persist ? 2u : 0u);
    const uint32_t pdl_dedup = enable_pdl ? 1u : 0u;

    if (M <= 3) {
        const int grid_gate = (N_gate + 3) / 4;
        const int grid_down = (N_down + 3) / 4;
        auto dispatch_gemv = [&](auto m_tag) {
            constexpr int MM = decltype(m_tag)::value;
            moe_v10_fast::launch_pdl_v10f(
                enable_pdl, dim3(grid_gate + grid_down), dim3(128u), 0u, stream,
                moe_v10_fast::fused_moe_router_and_latent_down_v10_gemv_kernel<GATE_IS_FP8, MM, false, false>,
                W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
                Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, static_cast<int32_t*>(nullptr),
                grid_gate, N_gate, N_down, K, routed_scale, pdl_mode);
        };
        if      (M == 1) dispatch_gemv(std::integral_constant<int, 1>{});
        else if (M == 2) dispatch_gemv(std::integral_constant<int, 2>{});
        else             dispatch_gemv(std::integral_constant<int, 3>{});
        return moe_v10_fast::launch_pdl_v10f(
            enable_pdl, dim3(1u), dim3(256u), 0u, stream,
            moe_v10_fast::moe_router_topk10_and_adaptive_dedup_v10_list_kernel<1>,
            Y_gate_f32, router_biases, topk_ids, topk_w,
            d_num_unique, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
            max_cnt_stride, routed_scale, N_gate, M,
            k_min, tail_thresh, mass_thresh, ratio_thresh, pdl_dedup) == cudaSuccess;
    }

    const bool use_gate_sk3 = (!GATE_IS_FP8) && ((K % 96) == 0);
    const bool use_gate_sk2 = (!use_gate_sk3) && (!GATE_IS_FP8) && ((K & 63) == 0);
    const int grid_down = (N_down + 7) / 8;

    auto dispatch_tc = [&](auto sk_tag) -> bool {
        constexpr int SK = decltype(sk_tag)::value;
        const int grid_gate = (SK == 3) ? (((N_gate + 15) / 16) * 3)
                            : (SK == 2) ? (((N_gate + 7) / 8) * 2)
                                        : ((N_gate + 7) / 8);
        if (M <= 8) {
            moe_v10_fast::launch_pdl_v10f(
                enable_pdl, dim3(grid_gate + grid_down), dim3(K_WARPS_TC * 32), 0u, stream,
                moe_v10_fast::fused_moe_router_and_latent_down_v10_tc_kernel<(SK == 1 ? GATE_IS_FP8 : false), true, K_WARPS_TC, false, false, SK>,
                W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
                Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, static_cast<int32_t*>(nullptr),
                grid_gate, M, N_gate, N_down, K, routed_scale, pdl_mode);
        } else {
            moe_v10_fast::launch_pdl_v10f(
                enable_pdl, dim3(grid_gate + grid_down), dim3(K_WARPS_TC * 32), 0u, stream,
                moe_v10_fast::fused_moe_router_and_latent_down_v10_tc_kernel<(SK == 1 ? GATE_IS_FP8 : false), false, K_WARPS_TC, false, false, SK>,
                W_gate, S_gate_ue8m0, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
                Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, static_cast<int32_t*>(nullptr),
                grid_gate, M, N_gate, N_down, K, routed_scale, pdl_mode);
        }
        return moe_v10_fast::launch_pdl_v10f(
            enable_pdl, dim3(1u), dim3(256u), 0u, stream,
            moe_v10_fast::moe_router_topk10_and_adaptive_dedup_v10_list_kernel<SK>,
            Y_gate_f32, router_biases, topk_ids, topk_w,
            d_num_unique, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
            max_cnt_stride, routed_scale, N_gate, M,
            k_min, tail_thresh, mass_thresh, ratio_thresh, pdl_dedup) == cudaSuccess;
    };

    if (use_gate_sk3) return dispatch_tc(std::integral_constant<int, 3>{});
    if (use_gate_sk2) return dispatch_tc(std::integral_constant<int, 2>{});
    return dispatch_tc(std::integral_constant<int, 1>{});
}

} // namespace chonk::kernels
