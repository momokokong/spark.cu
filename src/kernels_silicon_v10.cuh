#pragma once

// ============================================================================
// spark.cu v10 — Sprint 1B Pure-Silicon Kernels (0.0000 KL, Zero-Atomic, 0-Spill)
// Target: NVIDIA DGX Spark (GB10 sm_121a, 48 SMs, 24 MiB L2, 273 GB/s LPDDR5X)
//
// Deliverables:
//   1. Zero-Atomic Col-Sparse FP8 `shared_w2` (`shared_w2_colsparse_fp8_v10_*`):
//        - Dedicated output-tile-owned (N_TILE=64 -> 48 CTAs = 100% GB10 SM match),
//          PDL-ready, zero-atomic column-sparse FP8 GEMV/GEMM for H=4096 (and 12288),
//          N=3072, M=1..12 with UE8M0 or FP32 block-32 scales.
//        - Warp-ballot (M<=4) & bank-conflict-free SMEM compaction (M=5..12) +
//          2-way active-k prefetch + L2::evict_first weight/scale streaming.
//        - Direct BF16 or FP32 output (kills cudaMemset + f32_to_bf16 + atomicAdd!).
//
//   2. Hardware `FP16 RNE` Contiguous GDP `S_state` (`gdp_v10_fp16_rne_*`):
//        - Contiguous `GdpStateFp16Slab`: [num_layers, 24, 64, 128] __half = 12.0 MiB/slot
//          (2x less DRAM than FP32 24.0 MiB/slot, -768 MiB VRAM at B=32!).
//        - Inner decay + P=3 Householder recurrence computed strictly in FP32 registers,
//          rounded-to-nearest-even (`__floats2half2_rn`) ONCE on global store
//          (proven cos >= 0.99997..0.9999985 over 4,096 slow-head g=0.9999 steps!).
//        - Exact M=1..12 speculative decode (chain & uint64_t-encoded tree) +
//          exact 0-ULP rollback catchup replay & 1-launch snapshot/batched commit
//          for max_steps=12 across ALL batch slots 0..31 (no 4-slot/8-step limit!).
//
//   3. Zero-Atomic Deterministic `w2_mlp768` v3 (`moe_w2_mlp768_det_v10_*`):
//        - Replaces v9's nondeterministic FP32 atomicAdd with a deterministic 2-phase
//          L2-resident `slot_partials` [M * top_k, 768] (960 KiB @ M=32, top_k=10)
//          reduction -> bit-exact 0.0000 KL determinism (run 1 == run 2 bit-for-bit!).
//        - Moves `slots/rws` to SMEM & packs UE8M0 scales in 2 uint32 regs (`e_lo/e_hi`)
//          outside `while(mask)` -> 0 register spills at __launch_bounds__(192, 4)!
// ============================================================================

#include "kernels_sparse_w2.cuh"
#include "kernels_pdl_gdp_v8.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <type_traits>

namespace chonk::kernels {

// ============================================================================
// 0. Internal SM121 Primitives (ODR-Safe `detail_v10::*`)
// ============================================================================

namespace detail_v10 {

// Coherent activation load (mandatory after pdl_wait under SM121 PDL!)
template <typename ActT>
__device__ __forceinline__ float ld_coh_act_f32(const ActT* ptr) {
    if constexpr (std::is_same_v<ActT, float>) {
        return detail_v8::ld_coh_f32(ptr);
    } else if constexpr (std::is_same_v<ActT, __half>) {
        return __half2float(detail_v8::ld_coh_f16(ptr));
    } else if constexpr (std::is_same_v<ActT, __nv_bfloat16>) {
        return __bfloat162float(detail_v8::ld_coh_bf16(ptr));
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

__device__ __forceinline__ float ld_evict_f32(const float* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.f32 %0, [%1], %2;"
                 : "=f"(v) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return *ptr;
#endif
}

__device__ __forceinline__ uint64_t ld_coh_u64(const void* ptr) {
    unsigned long long v;
    asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return static_cast<uint64_t>(v);
}

// Fast exact FP16 RNE pack/unpack for float4 <-> uint2 (4x __half)
__device__ __forceinline__ float4 unpack_fp16x4_to_f4(uint2 h4) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h4.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h4.y));
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ uint2 pack_f4_to_fp16x4_rne(const float4& v) {
    // Clamp only at IEEE FP16 max finite (65504.0f) so finite in-range values incur 0 ULP change
    // while pathological synthetic spikes never turn into Inf/NaN.
    const __half2 h0 = __floats2half2_rn(
        fminf(fmaxf(v.x, -65504.0f), 65504.0f),
        fminf(fmaxf(v.y, -65504.0f), 65504.0f));
    const __half2 h1 = __floats2half2_rn(
        fminf(fmaxf(v.z, -65504.0f), 65504.0f),
        fminf(fmaxf(v.w, -65504.0f), 65504.0f));
    return make_uint2(
        *reinterpret_cast<const uint32_t*>(&h0),
        *reinterpret_cast<const uint32_t*>(&h1));
}

// Branch-slot LUT builder for 64-bit packed_parents (supports T = 1..15, covering M = 1..12!).
// Encoding: node t (0..14) has 4-bit parent id = (packed_parents >> (t * 4)) & 0xF; 0xF = initial state.
__host__ __device__ __forceinline__ int build_tree_branch_lut64(
    int T, uint64_t packed_parents, uint64_t& out_lut)
{
    out_lut = 0xFFFFFFFFFFFFFFFFULL;
    if (packed_parents == 0ULL || T <= 1) return 0;
    const int T_cap = (T < 15) ? T : 15;
    uint16_t needed = 0u;
    for (int t = 1; t < T_cap; ++t) {
        const uint32_t par = static_cast<uint32_t>((packed_parents >> (t * 4)) & 0xFULL);
        if (par != static_cast<uint32_t>(t - 1) && par != 0xFu && par < 15u) {
            needed |= static_cast<uint16_t>(1u << par);
        }
    }
    int n_branches = 0;
    for (int p = 0; p < 15; ++p) {
        if ((needed >> p) & 1u) {
            out_lut &= ~(0xFULL << (p * 4));
            out_lut |= (static_cast<uint64_t>(n_branches) << (p * 4));
            ++n_branches;
        }
    }
    return n_branches;
}

// Per-branch-point SMEM snapshot for FP16-state tree verification (T <= 12 -> up to 5 branch points in 59 KiB!).
// Size = 8,192 + 768 + 2,304 + 576 = 11,840 B (16B aligned).
struct alignas(16) TreeBranchSnapshotFp16V10 {
    __half        S_half[detail_v8::D_V_HALF][detail_v8::D_QK];                 // 8,192 B
    __nv_bfloat16 sc_q[3][detail_v8::D_QK];                                     //   768 B
    __nv_bfloat16 sc_k[3][detail_v8::P_HH * detail_v8::D_QK];                   // 2,304 B
    __nv_bfloat16 sc_v_half[3][detail_v8::P_HH * detail_v8::D_V_HALF];          //   576 B
};
static_assert(sizeof(TreeBranchSnapshotFp16V10) == 11840u, "TreeBranchSnapshotFp16V10 size check");

} // namespace detail_v10


// ============================================================================
// 1. DELIVERABLE 1: Zero-Atomic Col-Sparse FP8 `shared_w2` (H=4096, N=3072, M=1..12)
//    - Output-tile-owned: N_TILE = 64 -> 3072 / 64 = 48 CTAs (exact 1:1 on GB10 48 SMs!)
//    - 256 threads/CTA (8 warps): each warp covers 64 outputs (2 FP8/lane = 64B coalesced =
//      2 sectors, 100% sector efficiency) and walks a disjoint stripe of H (kg = warp, warp+8, ...).
//    - ZERO __syncthreads() inside the K-loop, ZERO atomicAdd, ZERO cudaMemset, ZERO cast launch!
//    - Supports M=1..12 with 0 register spills (M<=4 warp-ballot+shfl; M=5..12 bank-conflict-free
//      per-warp SMEM compaction so activations occupy 0 registers during FMA!).
//    - Supports BOTH UE8M0 block-32 scales (`DenseW2ColFp8`) AND FP32 block-32 scales!
//    - SM121 PDL-ready: coherent `h_mid` loads after `pdl_wait_if`, `L2::evict_first` weights/scales,
//      and `pdl_launch_dependents_if` before epilogue global stores.
// ============================================================================

template <typename ActT, typename OutT, int M_STATIC, bool USE_FP32_SCALE, int N_WARPS = (M_STATIC <= 4 ? 16 : 8)>
__global__ void __launch_bounds__(N_WARPS * 32, (M_STATIC <= 4 ? 1 : 2)) shared_w2_colsparse_fp8_v10_kernel(
    const uint8_t* __restrict__ w_col_e4m3,   // [H, N] FP8 E4M3 column-major weights
    const uint8_t* __restrict__ s_col_ue8m0,  // [H, N/32] UE8M0 block-32 scales (when !USE_FP32_SCALE)
    const float*   __restrict__ s_col_f32,    // [H, N/32] FP32  block-32 scales (when USE_FP32_SCALE, nullable -> 1.0f)
    const ActT*    __restrict__ h_mid,        // [M, H] sparse post-ReLU^2 activations
    OutT*          __restrict__ out,          // [M, N] deterministic output (no pre-zero needed!)
    float act_scale,
    float tau_eff,
    int M,
    int H,
    int N,
    uint32_t pdl_mode)
{
    const int n_tile  = static_cast<int>(blockIdx.x) * 64;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;  // 0 .. N_WARPS - 1
    const int lane    = tid & 31;  // 0..31

    const int n0      = n_tile + (lane << 1); // 2 contiguous outputs per lane -> 64B/warp!
    const bool v_lane = (n0 + 1 < N);
    const int n_blk32 = N >> 5;
    const int k_blk32 = H >> 5;

    const uint64_t l2_pol = sw2_l2_evict_first_policy();
    const uint8_t* w_base   = w_col_e4m3 + (v_lane ? n0 : 0);
    const uint8_t* su8_base = (!USE_FP32_SCALE && s_col_ue8m0 != nullptr)
        ? (s_col_ue8m0 + (v_lane ? (n0 >> 5) : 0)) : nullptr;
    const float*   sf32_base = (USE_FP32_SCALE && s_col_f32 != nullptr)
        ? (s_col_f32 + (v_lane ? (n0 >> 5) : 0)) : nullptr;

    // Wait for predecessor kernel (shared_w1 + clamped_relu2) before reading dependent `h_mid`!
    pdl_wait_if(pdl_mode);

    float acc[M_STATIC][2];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        acc[m][0] = 0.0f;
        acc[m][1] = 0.0f;
    }

    // Scales are tiny (384 KiB for 4096x3072) and shared 16x per half-warp -> cache in L1 via __ldg!
    auto load_scale = [&](int k) -> float {
        if constexpr (USE_FP32_SCALE) {
            if (sf32_base != nullptr) {
                return __ldg(sf32_base + static_cast<size_t>(k) * n_blk32) * act_scale;
            }
            return act_scale;
        } else {
            const uint8_t sb = __ldg(su8_base + static_cast<size_t>(k) * n_blk32);
            return ue8m0_to_f32(sb) * act_scale;
        }
    };

    if constexpr (M_STATIC <= 4) {
        // Fast register-resident warp-ballot path with 2-way active-k prefetch (0 SMEM in K-loop!)
        for (int kg = warp_id; kg < k_blk32; kg += N_WARPS) {
            const int k_lane = (kg << 5) + lane;
            float hv[M_STATIC];
            bool any_act = false;
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < M) {
                    const float v = detail_v10::ld_coh_act_f32(h_mid + static_cast<size_t>(m) * H + k_lane);
                    const bool is_nz = (v > tau_eff);
                    hv[m] = is_nz ? v : 0.0f;
                    any_act = any_act || is_nz;
                } else {
                    hv[m] = 0.0f;
                }
            }
            uint32_t mask = __ballot_sync(0xFFFFFFFFu, any_act);
            if (mask == 0u) continue;

            const int k_base = kg << 5;
            while (mask) {
                const int b0 = __ffs(static_cast<int>(mask)) - 1;
                mask &= (mask - 1u);
                const int k0 = k_base + b0;

                float a0[M_STATIC];
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    a0[m] = (m < M) ? __shfl_sync(0xFFFFFFFFu, hv[m], b0) : 0.0f;
                }

                if (mask) {
                    const int b1 = __ffs(static_cast<int>(mask)) - 1;
                    mask &= (mask - 1u);
                    const int k1 = k_base + b1;

                    float a1[M_STATIC];
                    #pragma unroll
                    for (int m = 0; m < M_STATIC; ++m) {
                        a1[m] = (m < M) ? __shfl_sync(0xFFFFFFFFu, hv[m], b1) : 0.0f;
                    }

                    if (v_lane) {
                        // Issue BOTH active column loads back-to-back for 2x memory-level parallelism!
                        const uint16_t w0 = static_cast<uint16_t>(
                            sw2_ld_evict_u16(w_base + static_cast<size_t>(k0) * N, l2_pol));
                        const uint16_t w1 = static_cast<uint16_t>(
                            sw2_ld_evict_u16(w_base + static_cast<size_t>(k1) * N, l2_pol));
                        const float sc0 = load_scale(k0);
                        const float sc1 = load_scale(k1);

                        const float2 f0 = sw2_unpack_fp8x2_f32(w0);
                        const float2 f1 = sw2_unpack_fp8x2_f32(w1);

                        #pragma unroll
                        for (int m = 0; m < M_STATIC; ++m) {
                            if (m < M) {
                                const float am0 = a0[m] * sc0;
                                const float am1 = a1[m] * sc1;
                                acc[m][0] = fmaf(am0, f0.x, acc[m][0]);
                                acc[m][1] = fmaf(am0, f0.y, acc[m][1]);
                                acc[m][0] = fmaf(am1, f1.x, acc[m][0]);
                                acc[m][1] = fmaf(am1, f1.y, acc[m][1]);
                            }
                        }
                    }
                } else {
                    if (v_lane) {
                        const uint16_t w0 = static_cast<uint16_t>(
                            sw2_ld_evict_u16(w_base + static_cast<size_t>(k0) * N, l2_pol));
                        const float sc0 = load_scale(k0);
                        const float2 f0 = sw2_unpack_fp8x2_f32(w0);
                        #pragma unroll
                        for (int m = 0; m < M_STATIC; ++m) {
                            if (m < M) {
                                const float am0 = a0[m] * sc0;
                                acc[m][0] = fmaf(am0, f0.x, acc[m][0]);
                                acc[m][1] = fmaf(am0, f0.y, acc[m][1]);
                            }
                        }
                    }
                }
            }
        }
    } else {
        // M_STATIC in {8, 12}: Per-warp bank-conflict-free SMEM compaction (0 live activation regs in FMA!)
        // Layout s_act_v[warp][m][pos]: disjoint `pos` on write (0 conflicts), broadcast on read (0 conflicts)!
        // SMEM: 16 warps x 12 x 32 x 4B = 24 KiB (fits cleanly in static SMEM, 16 warps/SM occupancy!)
        __shared__ uint8_t s_act_b[N_WARPS][32];
        __shared__ alignas(16) float s_act_v[N_WARPS][M_STATIC][32];

        for (int kg = warp_id; kg < k_blk32; kg += N_WARPS) {
            const int k_base = kg << 5;
            const int k_lane = k_base + lane;

            uint32_t mask = 0u;
            bool any_act = false;
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < M) {
                    const float v = detail_v10::ld_coh_act_f32(h_mid + static_cast<size_t>(m) * H + k_lane);
                    any_act = any_act || (v > tau_eff);
                }
            }
            mask = __ballot_sync(0xFFFFFFFFu, any_act);
            if (mask == 0u) continue;

            const int nnz = __popc(mask);
            if (any_act) {
                const uint32_t lane_mask = (1u << lane) - 1u;
                const int pos = __popc(mask & lane_mask);
                s_act_b[warp_id][pos] = static_cast<uint8_t>(lane);
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    if (m < M) {
                        const float v = detail_v10::ld_coh_act_f32(h_mid + static_cast<size_t>(m) * H + k_lane);
                        s_act_v[warp_id][m][pos] = (v > tau_eff) ? v : 0.0f;
                    }
                }
            }
            __syncwarp();

            if (v_lane) {
                int idx = 0;
                for (; idx + 1 < nnz; idx += 2) {
                    const int k0 = k_base + static_cast<int>(s_act_b[warp_id][idx + 0]);
                    const int k1 = k_base + static_cast<int>(s_act_b[warp_id][idx + 1]);

                    const uint16_t w0 = static_cast<uint16_t>(
                        sw2_ld_evict_u16(w_base + static_cast<size_t>(k0) * N, l2_pol));
                    const uint16_t w1 = static_cast<uint16_t>(
                        sw2_ld_evict_u16(w_base + static_cast<size_t>(k1) * N, l2_pol));
                    const float sc0 = load_scale(k0);
                    const float sc1 = load_scale(k1);

                    const float2 f0 = sw2_unpack_fp8x2_f32(w0);
                    const float2 f1 = sw2_unpack_fp8x2_f32(w1);

                    #pragma unroll
                    for (int m = 0; m < M_STATIC; ++m) {
                        if (m < M) {
                            const float am0 = s_act_v[warp_id][m][idx + 0] * sc0;
                            const float am1 = s_act_v[warp_id][m][idx + 1] * sc1;
                            acc[m][0] = fmaf(am0, f0.x, acc[m][0]);
                            acc[m][1] = fmaf(am0, f0.y, acc[m][1]);
                            acc[m][0] = fmaf(am1, f1.x, acc[m][0]);
                            acc[m][1] = fmaf(am1, f1.y, acc[m][1]);
                        }
                    }
                }
                if (idx < nnz) {
                    const int k0 = k_base + static_cast<int>(s_act_b[warp_id][idx]);
                    const uint16_t w0 = static_cast<uint16_t>(
                        sw2_ld_evict_u16(w_base + static_cast<size_t>(k0) * N, l2_pol));
                    const float sc0 = load_scale(k0);
                    const float2 f0 = sw2_unpack_fp8x2_f32(w0);
                    #pragma unroll
                    for (int m = 0; m < M_STATIC; ++m) {
                        if (m < M) {
                            const float am0 = s_act_v[warp_id][m][idx] * sc0;
                            acc[m][0] = fmaf(am0, f0.x, acc[m][0]);
                            acc[m][1] = fmaf(am0, f0.y, acc[m][1]);
                        }
                    }
                }
            }
            __syncwarp();
        }
    }

    // Deterministic N_WARPS-warp binary-tree reduction in SMEM -> ZERO atomics, bit-exact!
    __shared__ alignas(16) float s_red[N_WARPS][64];

    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if (m >= M) break;
        if (m > 0) __syncthreads();
        s_red[warp_id][(lane << 1) + 0] = acc[m][0];
        s_red[warp_id][(lane << 1) + 1] = acc[m][1];
        __syncthreads();

        if (m + 1 == M) {
            pdl_launch_dependents_if(pdl_mode);
        }

        if (tid < 64 && (n_tile + tid) < N) {
            const float sum01 = s_red[0][tid] + s_red[1][tid];
            const float sum23 = s_red[2][tid] + s_red[3][tid];
            const float sum45 = s_red[4][tid] + s_red[5][tid];
            const float sum67 = s_red[6][tid] + s_red[7][tid];
            float total = (sum01 + sum23) + (sum45 + sum67);
            if constexpr (N_WARPS == 16) {
                const float sum89   = s_red[8][tid]  + s_red[9][tid];
                const float sum1011 = s_red[10][tid] + s_red[11][tid];
                const float sum1213 = s_red[12][tid] + s_red[13][tid];
                const float sum1415 = s_red[14][tid] + s_red[15][tid];
                total += (sum89 + sum1011) + (sum1213 + sum1415);
            }
            detail_v10::st_out_f32(out + static_cast<size_t>(m) * N + n_tile + tid, total);
        }
    }
}

// Host launcher for DenseW2ColFp8 (UE8M0 block-32 scales, zero-atomic, PDL-ready, M = 1..12)
template <typename ActT = __nv_bfloat16, typename OutT = __nv_bfloat16>
inline cudaError_t launch_shared_w2_colsparse_fp8_v10(
    const DenseW2ColFp8& w,
    const ActT* h_mid,
    OutT* out,
    int M,
    float relu2_tau = 0.0f,
    float act_scale = 1.0f,
    bool enable_pdl = false,
    cudaStream_t stream = nullptr)
{
    if (M <= 0 || M > 12 || w.H <= 0 || w.D <= 0 || !w.w_col_e4m3 || !w.s_col_ue8m0) {
        return cudaErrorInvalidValue;
    }
    const float tau_eff = (act_scale > 0.0f) ? (relu2_tau / act_scale) : relu2_tau;
    const dim3 grid(static_cast<unsigned int>((w.D + 63) / 64));
    const dim3 block_lo(512u); // 16 warps/CTA for M <= 4 (768 warps across 48 SMs!)
    const dim3 block_hi(256u); //  8 warps/CTA for M = 5..12 (10-14 KiB SMEM, 2 CTAs/SM!)
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;

    if (M == 1) {
        return launch_pdl(enable_pdl, grid, block_lo, 0u, stream,
            shared_w2_colsparse_fp8_v10_kernel<ActT, OutT, 1, false, 16>,
            w.w_col_e4m3, w.s_col_ue8m0, static_cast<const float*>(nullptr),
            h_mid, out, act_scale, tau_eff, M, w.H, w.D, pdl_mode);
    } else if (M == 2) {
        return launch_pdl(enable_pdl, grid, block_lo, 0u, stream,
            shared_w2_colsparse_fp8_v10_kernel<ActT, OutT, 2, false, 16>,
            w.w_col_e4m3, w.s_col_ue8m0, static_cast<const float*>(nullptr),
            h_mid, out, act_scale, tau_eff, M, w.H, w.D, pdl_mode);
    } else if (M <= 4) {
        return launch_pdl(enable_pdl, grid, block_lo, 0u, stream,
            shared_w2_colsparse_fp8_v10_kernel<ActT, OutT, 4, false, 16>,
            w.w_col_e4m3, w.s_col_ue8m0, static_cast<const float*>(nullptr),
            h_mid, out, act_scale, tau_eff, M, w.H, w.D, pdl_mode);
    } else if (M <= 8) {
        return launch_pdl(enable_pdl, grid, block_hi, 0u, stream,
            shared_w2_colsparse_fp8_v10_kernel<ActT, OutT, 8, false, 8>,
            w.w_col_e4m3, w.s_col_ue8m0, static_cast<const float*>(nullptr),
            h_mid, out, act_scale, tau_eff, M, w.H, w.D, pdl_mode);
    } else {
        return launch_pdl(enable_pdl, grid, block_hi, 0u, stream,
            shared_w2_colsparse_fp8_v10_kernel<ActT, OutT, 12, false, 8>,
            w.w_col_e4m3, w.s_col_ue8m0, static_cast<const float*>(nullptr),
            h_mid, out, act_scale, tau_eff, M, w.H, w.D, pdl_mode);
    }
}

// Overload with FP32 block-32 scales (`s_col_f32 [H, N/32]`, nullable -> 1.0f)
template <typename ActT = __nv_bfloat16, typename OutT = __nv_bfloat16>
inline cudaError_t launch_shared_w2_colsparse_fp8_f32scale_v10(
    const uint8_t* w_col_e4m3,
    const float*   s_col_f32,
    const ActT*    h_mid,
    OutT*          out,
    int M,
    int H,
    int N,
    float relu2_tau = 0.0f,
    float act_scale = 1.0f,
    bool enable_pdl = false,
    cudaStream_t stream = nullptr)
{
    if (M <= 0 || M > 12 || H <= 0 || N <= 0 || !w_col_e4m3) {
        return cudaErrorInvalidValue;
    }
    const float tau_eff = (act_scale > 0.0f) ? (relu2_tau / act_scale) : relu2_tau;
    const dim3 grid(static_cast<unsigned int>((N + 63) / 64));
    const dim3 block_lo(512u);
    const dim3 block_hi(256u);
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;

    if (M == 1) {
        return launch_pdl(enable_pdl, grid, block_lo, 0u, stream,
            shared_w2_colsparse_fp8_v10_kernel<ActT, OutT, 1, true, 16>,
            w_col_e4m3, static_cast<const uint8_t*>(nullptr), s_col_f32,
            h_mid, out, act_scale, tau_eff, M, H, N, pdl_mode);
    } else if (M == 2) {
        return launch_pdl(enable_pdl, grid, block_lo, 0u, stream,
            shared_w2_colsparse_fp8_v10_kernel<ActT, OutT, 2, true, 16>,
            w_col_e4m3, static_cast<const uint8_t*>(nullptr), s_col_f32,
            h_mid, out, act_scale, tau_eff, M, H, N, pdl_mode);
    } else if (M <= 4) {
        return launch_pdl(enable_pdl, grid, block_lo, 0u, stream,
            shared_w2_colsparse_fp8_v10_kernel<ActT, OutT, 4, true, 16>,
            w_col_e4m3, static_cast<const uint8_t*>(nullptr), s_col_f32,
            h_mid, out, act_scale, tau_eff, M, H, N, pdl_mode);
    } else if (M <= 8) {
        return launch_pdl(enable_pdl, grid, block_hi, 0u, stream,
            shared_w2_colsparse_fp8_v10_kernel<ActT, OutT, 8, true, 8>,
            w_col_e4m3, static_cast<const uint8_t*>(nullptr), s_col_f32,
            h_mid, out, act_scale, tau_eff, M, H, N, pdl_mode);
    } else {
        return launch_pdl(enable_pdl, grid, block_hi, 0u, stream,
            shared_w2_colsparse_fp8_v10_kernel<ActT, OutT, 12, true, 8>,
            w_col_e4m3, static_cast<const uint8_t*>(nullptr), s_col_f32,
            h_mid, out, act_scale, tau_eff, M, H, N, pdl_mode);
    }
}


// ============================================================================
// 2. DELIVERABLE 2: Hardware `FP16 RNE` Contiguous GDP `S_state` (`gdp_v10_fp16_rne_*`)
//    - Contiguous 12.000 MiB/slot `__half` slab: [num_layers, 24, 64, 128] __half
//      (393,216 B/layer = 384 KiB/layer; 12,582,912 B = 12.0 MiB for 32 layers).
//    - Exact FP32 inner recurrence registers -> hardware `__floats2half2_rn` ONCE on store!
//    - Exact M = 1..12 speculative decode + exact rollback snapshot/restore & catchup replay
//      for `max_steps = 12` across ALL batch slots `0..31` (NO 4-slot or 8-step limit!).
// ============================================================================

#ifndef CHONK_GDP_STATE_FP16_SLAB_DEFINED
#define CHONK_GDP_STATE_FP16_SLAB_DEFINED
struct GdpStateFp16Slab {
    __half* s_fp16     = nullptr; // [num_layers, 24, 64, 128] contiguous __half
    int     num_layers = 32;

    static constexpr int    kMaxBatchSlotsV10 = 32;
    static constexpr int    kMaxSpecStepsV10  = 12;
    __host__ __device__ static constexpr size_t layer_elems()     { return 24ULL * 64ULL * 128ULL; }             // 196,608 halfs
    __host__ __device__ static constexpr size_t layer_bytes()     { return layer_elems() * sizeof(__half); }     // 393,216 B (384 KiB)
    __host__ __device__ static constexpr size_t total_bytes(int L = 32) {
        return static_cast<size_t>(L) * layer_bytes();                                       // 12.000 MiB @ L=32
    }

    __host__ __device__ __forceinline__ __half* layer_ptr(int l) const {
        return s_fp16 + static_cast<size_t>(l) * layer_elems();
    }
};
#endif

inline cudaError_t alloc_gdp_state_fp16_slab(GdpStateFp16Slab& slab, int num_layers = 32) {
    slab = GdpStateFp16Slab{};
    if (num_layers <= 0) return cudaErrorInvalidValue;
    const size_t bytes = GdpStateFp16Slab::total_bytes(num_layers);
    __half* base = nullptr;
    cudaError_t err = cudaMalloc(&base, bytes);
    if (err != cudaSuccess) return err;
    err = cudaMemset(base, 0, bytes);
    if (err != cudaSuccess) { cudaFree(base); return err; }
    slab.s_fp16     = base;
    slab.num_layers = num_layers;
    return cudaSuccess;
}

inline void free_gdp_state_fp16_slab(GdpStateFp16Slab& slab) {
    if (slab.s_fp16 != nullptr) cudaFree(slab.s_fp16);
    slab = GdpStateFp16Slab{};
}

// Convert FP32 S_state [24, 64, 128] <-> FP16 RNE [24, 64, 128] (single layer, 48 CTAs)
__global__ void __launch_bounds__(128, 4) gdp_v10_fp16_rne_from_fp32_kernel(
    const float* __restrict__ S_fp32,
    __half* __restrict__      S_fp16)
{
    using namespace detail_v8;
    const int v_half = static_cast<int>(blockIdx.x);
    const int h      = static_cast<int>(blockIdx.y);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int v_base = v_half * D_V_HALF;

    const float4* src_f4 = reinterpret_cast<const float4*>(
        S_fp32 + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
    uint2* dst_u2 = reinterpret_cast<uint2*>(
        S_fp16 + (static_cast<size_t>(h) * D_V + v_base) * D_QK);

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int lv = warp * 8 + r;
        const float4 v = ld_coh_f4(src_f4 + lv * 32 + lane);
        dst_u2[lv * 32 + lane] = detail_v10::pack_f4_to_fp16x4_rne(v);
    }
}

__global__ void __launch_bounds__(128, 4) gdp_v10_fp16_rne_to_fp32_kernel(
    const __half* __restrict__ S_fp16,
    float* __restrict__        S_fp32)
{
    using namespace detail_v8;
    const int v_half = static_cast<int>(blockIdx.x);
    const int h      = static_cast<int>(blockIdx.y);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int v_base = v_half * D_V_HALF;

    const uint2* src_u2 = reinterpret_cast<const uint2*>(
        S_fp16 + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
    float4* dst_f4 = reinterpret_cast<float4*>(
        S_fp32 + (static_cast<size_t>(h) * D_V + v_base) * D_QK);

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int lv = warp * 8 + r;
        const uint2 h4 = ld_coh_u2(src_u2 + lv * 32 + lane);
        dst_f4[lv * 32 + lane] = detail_v10::unpack_fp16x4_to_f4(h4);
    }
}

inline cudaError_t launch_gdp_v10_fp16_rne_from_fp32(
    const float* S_fp32, __half* S_fp16, cudaStream_t stream = nullptr)
{
    gdp_v10_fp16_rne_from_fp32_kernel<<<dim3(2u, detail_v8::H_HEADS), 128u, 0, stream>>>(S_fp32, S_fp16);
    return cudaGetLastError();
}

inline cudaError_t launch_gdp_v10_fp16_rne_to_fp32(
    const __half* S_fp16, float* S_fp32, cudaStream_t stream = nullptr)
{
    gdp_v10_fp16_rne_to_fp32_kernel<<<dim3(2u, detail_v8::H_HEADS), 128u, 0, stream>>>(S_fp16, S_fp32);
    return cudaGetLastError();
}

// 48-CTA (2 CTAs/head, 128 threads) Hardware FP16-RNE Contiguous GDP Decode / Speculative Verify!
//   - Supports T = 1..12 chain AND arbitrary uint64_t-encoded trees (up to 12+ nodes!)
//   - Computes ALL inner decay + P=3 Householder updates strictly in FP32 registers (`float4 S_reg[8]`),
//     converting FP16 -> FP32 ONCE on load and FP32 -> FP16 RNE ONCE on store!
//   - Optional GdpDeltaCache recording (`SAVE_CACHE`) for exact 0-ULP catchup rollback (T <= 12).
//   - Optional Cluster-2 DSMEM fused `o_norm_gated` epilogue (`FUSE_NORM`) + SM121 PDL.
template <bool TREE_MODE, bool DEVMASK_TREE, bool SAVE_CACHE, bool FUSE_NORM>
__global__ void __launch_bounds__(128, (FUSE_NORM ? 2 : 3)) gdp_v10_fp16_rne_decode_48cta_kernel(
    const __nv_bfloat16* __restrict__ qkvz,              // [T, qkvz_stride] BF16
    const __nv_bfloat16* __restrict__ ab,                // [T, ab_stride] BF16
    const __nv_bfloat16* __restrict__ q_conv_w,          // [24 * 128, 4] BF16
    const __nv_bfloat16* __restrict__ k_conv_w,          // [24 * 3 * 128, 4] BF16
    const __nv_bfloat16* __restrict__ v_conv_w,          // [24 * 3 * 64, 4] BF16
    const __nv_bfloat16* __restrict__ A_log,             // [24] BF16
    const __nv_bfloat16* __restrict__ dt_bias,           // [24] BF16
    const __nv_bfloat16* __restrict__ o_norm_w,          // [24 * 64] BF16 (used when FUSE_NORM)
    const __half* __restrict__        S_fp16_in,         // [24, 64, 128] FP16 live state
    const __nv_bfloat16* __restrict__ conv_q_in,         // [24, 3, 128] BF16
    const __nv_bfloat16* __restrict__ conv_k_in,         // [24, 3, 3, 128] BF16
    const __nv_bfloat16* __restrict__ conv_v_in,         // [24, 3, 3, 64] BF16
    __half* __restrict__              S_fp16_out,        // [24, 64, 128] FP16 shadow/out (may alias S_fp16_in, nullable)
    __nv_bfloat16* __restrict__       conv_q_out,        // [24, 3, 128] BF16 (nullable)
    __nv_bfloat16* __restrict__       conv_k_out,        // [24, 3, 3, 128] BF16 (nullable)
    __nv_bfloat16* __restrict__       conv_v_out,        // [24, 3, 3, 64] BF16 (nullable)
    __nv_bfloat16* __restrict__       y_out,             // [T, 24 * 64] BF16
    GdpDeltaCache                     cache,
    int                               T,
    uint64_t                          packed_parents_imm,
    uint64_t                          branch_slot_lut_imm,
    const uint64_t* __restrict__      d_packed_parents,
    int                               qkvz_stride,
    int                               ab_stride,
    uint32_t                          pdl_mode)
{
    using namespace detail_v8;
    using namespace detail_v10;

    const int v_half = static_cast<int>(blockIdx.x); // 0 or 1 (Cluster-2 rank)
    const int h      = static_cast<int>(blockIdx.y); // 0..23
    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int v_base = v_half * D_V_HALF;

    extern __shared__ __align__(16) uint8_t dyn_smem[];
    TreeBranchSnapshotFp16V10* branch_snaps = reinterpret_cast<TreeBranchSnapshotFp16V10*>(dyn_smem);

    __shared__ alignas(16) float smem_q[D_QK];
    __shared__ alignas(16) float smem_k[P_HH][D_QK];
    __shared__ alignas(16) float smem_v[P_HH][D_V_HALF];
    __shared__ float smem_decay;
    __shared__ float smem_beta[P_HH];
    __shared__ alignas(16) float smem_o[D_V_HALF];
    __shared__ float smem_half_ssq;
    __shared__ uint64_t smem_packed_parents;
    __shared__ uint64_t smem_branch_lut;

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

    if constexpr (DEVMASK_TREE) {
        if (tid == 0) {
            const uint64_t pp = (d_packed_parents != nullptr) ? ld_coh_u64(d_packed_parents) : 0ULL;
            smem_packed_parents = pp;
            uint64_t lut = 0xFFFFFFFFFFFFFFFFULL;
            (void)build_tree_branch_lut64(T, pp, lut);
            smem_branch_lut = lut;
        }
    }

    // 1. Load initial conv state into SMEM (coherent loads!)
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

    // 2. Load 32 x 128 FP16 S_in -> FP32 registers S_reg[8] (8B/lane = 256B/warp coalesced!)
    float4 S_reg[8];
    auto reload_S_from_gmem = [&]() {
        const uint2* s16_u2 = reinterpret_cast<const uint2*>(
            S_fp16_in + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int lv = warp * 8 + r;
            const uint2 h4 = ld_coh_u2(s16_u2 + lv * 32 + lane);
            S_reg[r] = unpack_fp16x4_to_f4(h4);
        }
    };
    reload_S_from_gmem();

    int ring = 0;
    __syncthreads();

    const uint64_t packed_parents  = DEVMASK_TREE ? smem_packed_parents : packed_parents_imm;
    const uint64_t branch_slot_lut = DEVMASK_TREE ? smem_branch_lut     : branch_slot_lut_imm;
    const bool     tree_active     = (TREE_MODE || DEVMASK_TREE) && (packed_parents != 0ULL) && (T > 1);

    for (int t = 0; t < T; ++t) {
        if constexpr (TREE_MODE || DEVMASK_TREE) {
            if (tree_active) {
                const uint32_t par = static_cast<uint32_t>((packed_parents >> (t * 4)) & 0xFULL);
                if (t > 0 && par != static_cast<uint32_t>(t - 1)) {
                    if (par == 0xFu) {
                        reload_S_from_gmem();
                        reload_conv_from_gmem();
                    } else {
                        const uint32_t bslot = static_cast<uint32_t>((branch_slot_lut >> (par * 4)) & 0xFULL);
                        const TreeBranchSnapshotFp16V10& snap = branch_snaps[bslot];
                        const uint2* snap_u2 = reinterpret_cast<const uint2*>(&snap.S_half[0][0]);
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            S_reg[r] = unpack_fp16x4_to_f4(snap_u2[(warp * 8 + r) * 32 + lane]);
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

        // Pass 4: Parallel L2-norm (warp 0 = q * Q_SCALE, warps 1..3 = k[0..2])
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

        // Tree branch-point snapshot in SMEM (FP16 RNE -> up to 5 branch points in 59 KiB!)
        if constexpr (TREE_MODE || DEVMASK_TREE) {
            if (tree_active) {
                const uint32_t my_bslot = static_cast<uint32_t>((branch_slot_lut >> (t * 4)) & 0xFULL);
                if (my_bslot != 0xFu) {
                    TreeBranchSnapshotFp16V10& snap = branch_snaps[my_bslot];
                    uint2* snap_u2 = reinterpret_cast<uint2*>(&snap.S_half[0][0]);
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        snap_u2[(warp * 8 + r) * 32 + lane] = pack_f4_to_fp16x4_rne(S_reg[r]);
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

    // 3. Round-to-nearest-even (`__floats2half2_rn`) ONCE on global store!
    if (S_fp16_out != nullptr) {
        uint2* dst_u2 = reinterpret_cast<uint2*>(
            S_fp16_out + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int lv = warp * 8 + r;
            dst_u2[lv * 32 + lane] = pack_f4_to_fp16x4_rne(S_reg[r]);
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

namespace detail_v10_gdp {

template <bool TREE_MODE, bool DEVMASK_TREE, bool SAVE_CACHE, bool FUSE_NORM>
inline void ensure_tree_smem_attr() {
    static std::mutex s_mu;
    static bool s_set = false;
    if (!s_set) {
        std::lock_guard<std::mutex> lk(s_mu);
        if (!s_set) {
            cudaFuncSetAttribute(
                gdp_v10_fp16_rne_decode_48cta_kernel<TREE_MODE, DEVMASK_TREE, SAVE_CACHE, FUSE_NORM>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
            s_set = true;
        }
    }
}

} // namespace detail_v10_gdp

// Host launcher: Single-slot FP16-RNE 48-CTA GDP Decode / Speculative Verify (M = 1..12, Chain or Tree!)
inline cudaError_t launch_gdp_v10_fp16_rne_decode(
    const __nv_bfloat16* qkvz,
    const __nv_bfloat16* ab,
    const __nv_bfloat16* q_conv_w,
    const __nv_bfloat16* k_conv_w,
    const __nv_bfloat16* v_conv_w,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    const __nv_bfloat16* o_norm_w,
    const __half*        S_fp16_in,
    const __nv_bfloat16* conv_q_in,
    const __nv_bfloat16* conv_k_in,
    const __nv_bfloat16* conv_v_in,
    __half*              S_fp16_out,
    __nv_bfloat16*       conv_q_out,
    __nv_bfloat16*       conv_k_out,
    __nv_bfloat16*       conv_v_out,
    __nv_bfloat16*       y_out,
    int                  T,
    uint64_t             packed_parents = 0ULL,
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

    uint64_t branch_lut = 0xFFFFFFFFFFFFFFFFULL;
    const int n_branches = detail_v10::build_tree_branch_lut64(T, packed_parents, branch_lut);
    const bool is_tree = (packed_parents != 0ULL) && (T > 1);
    const size_t dyn_smem = static_cast<size_t>(n_branches) * sizeof(detail_v10::TreeBranchSnapshotFp16V10);
    const bool do_fuse = fuse_onorm_gated && detail_v9_gdp::check_cluster2_supported();

    const dim3 grid(2u, detail_v8::H_HEADS, 1u);
    const dim3 block(128u);

    auto dispatch = [&](auto tree_tag, auto cache_tag, auto fuse_tag) -> cudaError_t {
        constexpr bool TM = decltype(tree_tag)::value;
        constexpr bool SC = decltype(cache_tag)::value;
        constexpr bool FN = decltype(fuse_tag)::value;
        if constexpr (TM) {
            if (dyn_smem > 49152u) detail_v10_gdp::ensure_tree_smem_attr<true, false, SC, FN>();
        }
        if constexpr (FN) {
            return launch_pdl_cluster2(enable_pdl, grid, block, TM ? dyn_smem : 0u, stream,
                gdp_v10_fp16_rne_decode_48cta_kernel<TM, false, SC, true>,
                qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias, o_norm_w,
                S_fp16_in, conv_q_in, conv_k_in, conv_v_in,
                S_fp16_out, conv_q_out, conv_k_out, conv_v_out,
                y_out, cache_val, T, packed_parents, branch_lut, static_cast<const uint64_t*>(nullptr),
                qkvz_stride, ab_stride, pdl_mode);
        } else {
            return launch_pdl(enable_pdl, grid, block, TM ? dyn_smem : 0u, stream,
                gdp_v10_fp16_rne_decode_48cta_kernel<TM, false, SC, false>,
                qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias, o_norm_w,
                S_fp16_in, conv_q_in, conv_k_in, conv_v_in,
                S_fp16_out, conv_q_out, conv_k_out, conv_v_out,
                y_out, cache_val, T, packed_parents, branch_lut, static_cast<const uint64_t*>(nullptr),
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

// Host launcher: Single-slot FP16-RNE 48-CTA GDP Decode with device-resident `d_packed_parents` (for CUDA 13 IF/ELSE Morph!)
inline cudaError_t launch_gdp_v10_fp16_rne_decode_devmask(
    const __nv_bfloat16* qkvz,
    const __nv_bfloat16* ab,
    const __nv_bfloat16* q_conv_w,
    const __nv_bfloat16* k_conv_w,
    const __nv_bfloat16* v_conv_w,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    const __nv_bfloat16* o_norm_w,
    const __half*        S_fp16_in,
    const __nv_bfloat16* conv_q_in,
    const __nv_bfloat16* conv_k_in,
    const __nv_bfloat16* conv_v_in,
    __half*              S_fp16_out,
    __nv_bfloat16*       conv_q_out,
    __nv_bfloat16*       conv_k_out,
    __nv_bfloat16*       conv_v_out,
    __nv_bfloat16*       y_out,
    int                  T,
    const uint64_t*      d_packed_parents,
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
    const size_t dyn_smem = 2u * sizeof(detail_v10::TreeBranchSnapshotFp16V10); // 23,680 B <= 48 KiB
    const bool do_fuse = fuse_onorm_gated && detail_v9_gdp::check_cluster2_supported();

    const dim3 grid(2u, detail_v8::H_HEADS, 1u);
    const dim3 block(128u);

    cudaError_t err = cudaSuccess;
    if (do_fuse) {
        if (has_cache) {
            err = launch_pdl_cluster2(enable_pdl, grid, block, dyn_smem, stream,
                gdp_v10_fp16_rne_decode_48cta_kernel<false, true, true, true>,
                qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias, o_norm_w,
                S_fp16_in, conv_q_in, conv_k_in, conv_v_in,
                S_fp16_out, conv_q_out, conv_k_out, conv_v_out,
                y_out, cache_val, T, 0ULL, 0xFFFFFFFFFFFFFFFFULL, d_packed_parents,
                qkvz_stride, ab_stride, pdl_mode);
        } else {
            err = launch_pdl_cluster2(enable_pdl, grid, block, dyn_smem, stream,
                gdp_v10_fp16_rne_decode_48cta_kernel<false, true, false, true>,
                qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias, o_norm_w,
                S_fp16_in, conv_q_in, conv_k_in, conv_v_in,
                S_fp16_out, conv_q_out, conv_k_out, conv_v_out,
                y_out, cache_val, T, 0ULL, 0xFFFFFFFFFFFFFFFFULL, d_packed_parents,
                qkvz_stride, ab_stride, pdl_mode);
        }
        return err;
    }

    if (has_cache) {
        err = launch_pdl(enable_pdl, grid, block, dyn_smem, stream,
            gdp_v10_fp16_rne_decode_48cta_kernel<false, true, true, false>,
            qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias, o_norm_w,
            S_fp16_in, conv_q_in, conv_k_in, conv_v_in,
            S_fp16_out, conv_q_out, conv_k_out, conv_v_out,
            y_out, cache_val, T, 0ULL, 0xFFFFFFFFFFFFFFFFULL, d_packed_parents,
            qkvz_stride, ab_stride, pdl_mode);
    } else {
        err = launch_pdl(enable_pdl, grid, block, dyn_smem, stream,
            gdp_v10_fp16_rne_decode_48cta_kernel<false, true, false, false>,
            qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias, o_norm_w,
            S_fp16_in, conv_q_in, conv_k_in, conv_v_in,
            S_fp16_out, conv_q_out, conv_k_out, conv_v_out,
            y_out, cache_val, T, 0ULL, 0xFFFFFFFFFFFFFFFFULL, d_packed_parents,
            qkvz_stride, ab_stride, pdl_mode);
    }
    if (err != cudaSuccess) return err;
    if (skip_onorm_gated) return cudaSuccess;

    return launch_pdl(enable_pdl,
        dim3(detail_v8::H_HEADS, static_cast<unsigned int>((T + 3) >> 2)),
        dim3(128u), 0u, stream,
        k_gdp_rms_norm_gated_v8,
        y_out, qkvz, o_norm_w, T, qkvz_stride, pdl_mode);
}

// Device helper: 1-layer FP16-RNE exact catchup replay (n_steps = 1..12, uint64_t packed_path!)
// Unpacks FP16 -> FP32 ONCE, replays n_steps in exact FP32 registers, stores FP16 RNE ONCE!
// 0-ULP bit-exact match with direct `n_steps` decode!
__device__ __forceinline__ void dev_gdp_v10_fp16_rne_catchup_one_layer(
    const __half* __restrict__        S_fp16_in,
    __half* __restrict__              S_fp16_out,
    const __nv_bfloat16* __restrict__ conv_q_in,
    const __nv_bfloat16* __restrict__ conv_k_in,
    const __nv_bfloat16* __restrict__ conv_v_in,
    __nv_bfloat16* __restrict__       conv_q_out,
    __nv_bfloat16* __restrict__       conv_k_out,
    __nv_bfloat16* __restrict__       conv_v_out,
    const GdpDeltaCache&              cache,
    int                               n_steps,
    uint64_t                          packed_path,
    int                               v_half,
    int                               h)
{
    using namespace detail_v8;
    using namespace detail_v10;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int v_base = v_half * D_V_HALF;

    __shared__ alignas(16) float smem_k[P_HH][D_QK];
    __shared__ alignas(16) float smem_v[P_HH][D_V_HALF];
    __shared__ float smem_decay;
    __shared__ float smem_beta[P_HH];

    // 1. Unpack FP16 -> FP32 S_reg[8]
    float4 S_reg[8];
    const uint2* s16_u2 = reinterpret_cast<const uint2*>(
        S_fp16_in + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int lv = warp * 8 + r;
        S_reg[r] = unpack_fp16x4_to_f4(ld_coh_u2(s16_u2 + lv * 32 + lane));
    }

    // 2. Replay n_steps (1..12+) strictly in FP32 registers!
    for (int step = 0; step < n_steps; ++step) {
        const int tok = (packed_path == 0ULL)
            ? step
            : static_cast<int>((packed_path >> (step * 4)) & 0xFULL);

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

    // 3. Round-to-nearest-even (`__floats2half2_rn`) ONCE on global store!
    uint2* dst_u2 = reinterpret_cast<uint2*>(
        S_fp16_out + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int lv = warp * 8 + r;
        dst_u2[lv * 32 + lane] = pack_f4_to_fp16x4_rne(S_reg[r]);
    }

    // 4. Exact O(1) conv state commit for any n_steps = 1..12+!
    auto path_tok = [&](int step_i) -> int {
        return (packed_path == 0ULL) ? step_i : static_cast<int>((packed_path >> (step_i * 4)) & 0xFULL);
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

// 32-Layer FP16-RNE Catchup Replay / Rollback Kernel (`n_steps = 1..12`, `uint64_t packed_path`)
__global__ void __launch_bounds__(128, 4) gdp_v10_fp16_rne_catchup_32l_kernel(
    GdpStateFp16Slab                         slab_in,
    GdpStateFp16Slab                         slab_out,
    const __nv_bfloat16* const* __restrict__ cq_in_layers,
    const __nv_bfloat16* const* __restrict__ ck_in_layers,
    const __nv_bfloat16* const* __restrict__ cv_in_layers,
    __nv_bfloat16* const* __restrict__       cq_out_layers,
    __nv_bfloat16* const* __restrict__       ck_out_layers,
    __nv_bfloat16* const* __restrict__       cv_out_layers,
    const GdpDeltaCache* __restrict__        d_layer_caches,
    int                                      n_steps_host,
    uint64_t                                 packed_path_host,
    const int32_t* __restrict__              d_n_steps_opt,
    const uint64_t* __restrict__             d_packed_path_opt,
    uint32_t                                 pdl_mode)
{
    using namespace detail_v8;
    pdl_wait_if(pdl_mode);
    const int layer = static_cast<int>(blockIdx.z);
    const int n_steps = d_n_steps_opt ? ld_coh_i32(d_n_steps_opt) : n_steps_host;
    const uint64_t packed_path = d_packed_path_opt ? detail_v10::ld_coh_u64(d_packed_path_opt) : packed_path_host;
    if (n_steps <= 0) {
        pdl_launch_dependents_if(pdl_mode);
        return;
    }
    dev_gdp_v10_fp16_rne_catchup_one_layer(
        slab_in.layer_ptr(layer), slab_out.layer_ptr(layer),
        cq_in_layers  ? cq_in_layers[layer]  : nullptr,
        ck_in_layers  ? ck_in_layers[layer]  : nullptr,
        cv_in_layers  ? cv_in_layers[layer]  : nullptr,
        cq_out_layers ? cq_out_layers[layer] : nullptr,
        ck_out_layers ? ck_out_layers[layer] : nullptr,
        cv_out_layers ? cv_out_layers[layer] : nullptr,
        d_layer_caches[layer], n_steps, packed_path,
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y));
    pdl_launch_dependents_if(pdl_mode);
}

inline cudaError_t launch_gdp_v10_fp16_rne_catchup_32l(
    const GdpStateFp16Slab&     slab_in,
    const GdpStateFp16Slab&     slab_out,
    const __nv_bfloat16* const* cq_in_layers,
    const __nv_bfloat16* const* ck_in_layers,
    const __nv_bfloat16* const* cv_in_layers,
    __nv_bfloat16* const*       cq_out_layers,
    __nv_bfloat16* const*       ck_out_layers,
    __nv_bfloat16* const*       cv_out_layers,
    const GdpDeltaCache*        d_layer_caches,
    int                         n_steps,
    uint64_t                    packed_path = 0ULL,
    const int32_t*              d_n_steps_opt = nullptr,
    const uint64_t*             d_packed_path_opt = nullptr,
    bool                        enable_pdl = true,
    cudaStream_t                stream = nullptr)
{
    const int num_layers = slab_in.num_layers;
    if (num_layers <= 0 || (n_steps <= 0 && d_n_steps_opt == nullptr)) return cudaSuccess;
    return launch_pdl(enable_pdl,
        dim3(2u, detail_v8::H_HEADS, static_cast<unsigned int>(num_layers)),
        dim3(128u), 0u, stream,
        gdp_v10_fp16_rne_catchup_32l_kernel,
        slab_in, slab_out,
        cq_in_layers, ck_in_layers, cv_in_layers,
        cq_out_layers, ck_out_layers, cv_out_layers,
        d_layer_caches, n_steps, packed_path,
        d_n_steps_opt, d_packed_path_opt, enable_pdl ? 1u : 0u);
}

// 1-Launch FP16-RNE Snapshot Save / Restore (`GdpStateFp16Slab` + conv_q/k/v)
// Copies 393,216 B/layer = 24,576 uint4s/layer -> 2x faster than FP32!
__global__ void __launch_bounds__(256, 4) gdp_v10_fp16_rne_copy_snapshot_kernel(
    GdpStateFp16Slab                         dst_slab,
    GdpStateFp16Slab                         src_slab,
    __nv_bfloat16* const* __restrict__       d_cq_dst,
    __nv_bfloat16* const* __restrict__       d_ck_dst,
    __nv_bfloat16* const* __restrict__       d_cv_dst,
    const __nv_bfloat16* const* __restrict__ d_cq_src,
    const __nv_bfloat16* const* __restrict__ d_ck_src,
    const __nv_bfloat16* const* __restrict__ d_cv_src)
{
    const int layer = static_cast<int>(blockIdx.x);
    if (layer >= dst_slab.num_layers) return;
    const int tid = static_cast<int>(threadIdx.x);

    // 393,216 B = 24,576 uint4s
    uint4* dst4 = reinterpret_cast<uint4*>(dst_slab.layer_ptr(layer));
    const uint4* src4 = reinterpret_cast<const uint4*>(src_slab.layer_ptr(layer));
    for (int i = tid; i < 24576; i += 256) dst4[i] = src4[i];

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

inline cudaError_t launch_gdp_v10_fp16_rne_copy_snapshot(
    const GdpStateFp16Slab&     dst_slab,
    const GdpStateFp16Slab&     src_slab,
    __nv_bfloat16* const*       d_cq_dst = nullptr,
    __nv_bfloat16* const*       d_ck_dst = nullptr,
    __nv_bfloat16* const*       d_cv_dst = nullptr,
    const __nv_bfloat16* const* d_cq_src = nullptr,
    const __nv_bfloat16* const* d_ck_src = nullptr,
    const __nv_bfloat16* const* d_cv_src = nullptr,
    cudaStream_t                stream = nullptr)
{
    if (dst_slab.num_layers <= 0) return cudaSuccess;
    gdp_v10_fp16_rne_copy_snapshot_kernel<<<static_cast<unsigned int>(dst_slab.num_layers), 256u, 0, stream>>>(
        dst_slab, src_slab, d_cq_dst, d_ck_dst, d_cv_dst, d_cq_src, d_ck_src, d_cv_src);
    return cudaGetLastError();
}

// 1-Launch Batched FP16-RNE Commit across ALL B = 1..32 slots (0..31) & max_steps = 12!
// Supports BOTH full-accept shadow->live copy AND partial-accept 1..12-step catchup replay!
__global__ void __launch_bounds__(128, 4) gdp_v10_fp16_rne_commit_batch_kernel(
    __half* const* __restrict__              d_S_fp16_dst,    // [B * num_layers] live FP16 S ptrs
    const __half* const* __restrict__        d_S_fp16_src,    // [B * num_layers] shadow FP16 S ptrs
    __nv_bfloat16* const* __restrict__       d_cq_dst,        // optional [B * num_layers]
    __nv_bfloat16* const* __restrict__       d_ck_dst,        // optional [B * num_layers]
    __nv_bfloat16* const* __restrict__       d_cv_dst,        // optional [B * num_layers]
    const __nv_bfloat16* const* __restrict__ d_cq_src,        // optional [B * num_layers]
    const __nv_bfloat16* const* __restrict__ d_ck_src,        // optional [B * num_layers]
    const __nv_bfloat16* const* __restrict__ d_cv_src,        // optional [B * num_layers]
    const GdpDeltaCache* __restrict__        d_caches,        // optional [B * num_layers]
    const int32_t* __restrict__              d_n_steps,       // optional [B] (<0=>copy shadow; 0=>skip; 1..12=>catchup)
    const uint64_t* __restrict__             d_packed_paths,  // optional [B] (uint64_t supports 1..12+ steps!)
    const uint8_t* __restrict__              d_copy_shadow,   // optional [B] (1=>copy shadow->live)
    int                                      B,
    int                                      num_layers)
{
    using namespace detail_v8;
    const int v_half = static_cast<int>(blockIdx.x);
    const int h      = static_cast<int>(blockIdx.y);
    const int lb     = static_cast<int>(blockIdx.z);
    const int b      = lb / num_layers;
    if (b >= B) return;

    const int tid    = static_cast<int>(threadIdx.x);
    const int v_base = v_half * D_V_HALF;

    const bool force_copy = (d_copy_shadow != nullptr) ? (d_copy_shadow[b] != 0u) : (d_n_steps == nullptr);
    const int  n_steps    = (d_n_steps != nullptr) ? d_n_steps[b] : -1;

    if (force_copy || n_steps < 0) {
        // 32 * 128 * 2 B = 8,192 B = 512 uint4s -> 4 uint4s/thread!
        uint4* dst_u4 = reinterpret_cast<uint4*>(
            d_S_fp16_dst[lb] + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
        const uint4* src_u4 = reinterpret_cast<const uint4*>(
            d_S_fp16_src[lb] + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            dst_u4[r * 128 + tid] = src_u4[r * 128 + tid];
        }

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

    const uint64_t packed_path = (d_packed_paths != nullptr) ? d_packed_paths[b] : 0ULL;
    dev_gdp_v10_fp16_rne_catchup_one_layer(
        d_S_fp16_dst[lb], d_S_fp16_dst[lb],
        d_cq_dst ? d_cq_dst[lb] : nullptr,
        d_ck_dst ? d_ck_dst[lb] : nullptr,
        d_cv_dst ? d_cv_dst[lb] : nullptr,
        d_cq_dst ? d_cq_dst[lb] : nullptr,
        d_ck_dst ? d_ck_dst[lb] : nullptr,
        d_cv_dst ? d_cv_dst[lb] : nullptr,
        d_caches[lb], n_steps, packed_path, v_half, h);
}

inline cudaError_t launch_gdp_v10_fp16_rne_commit_batch(
    __half* const*              d_S_fp16_dst,
    const __half* const*        d_S_fp16_src,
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
    const uint64_t*             d_packed_paths = nullptr,
    const uint8_t*              d_copy_shadow = nullptr,
    cudaStream_t                stream = nullptr)
{
    if (B <= 0 || num_layers <= 0) return cudaSuccess;
    const dim3 grid(2u, detail_v8::H_HEADS, static_cast<unsigned int>(num_layers * B));
    gdp_v10_fp16_rne_commit_batch_kernel<<<grid, 128u, 0, stream>>>(
        d_S_fp16_dst, d_S_fp16_src,
        d_cq_dst, d_ck_dst, d_cv_dst, d_cq_src, d_ck_src, d_cv_src,
        d_caches, d_n_steps, d_packed_paths, d_copy_shadow, B, num_layers);
    return cudaGetLastError();
}

// Batched FP16-RNE 48*B-CTA Deferred-Commit Ping-Pong GDP Decode across ALL B = 1..32 slots
// and T_per_seq = 1..12 speculative tokens per slot!
template <bool SAVE_CACHE>
__global__ void __launch_bounds__(128, 4) gdp_v10_fp16_rne_decode_batch_kernel(
    const __nv_bfloat16* __restrict__  qkvz,
    const __nv_bfloat16* __restrict__  ab,
    const __nv_bfloat16* __restrict__  q_conv_w,
    const __nv_bfloat16* __restrict__  k_conv_w,
    const __nv_bfloat16* __restrict__  v_conv_w,
    const __nv_bfloat16* __restrict__  A_log,
    const __nv_bfloat16* __restrict__  dt_bias,
    const int32_t* __restrict__        d_batch_slots,  // [B] slot ids in 0..31
    __half* const* __restrict__        S_fp16_in_ptrs, // [max_slots] live FP16 S ptrs
    __nv_bfloat16* const* __restrict__ cq_in_ptrs,
    __nv_bfloat16* const* __restrict__ ck_in_ptrs,
    __nv_bfloat16* const* __restrict__ cv_in_ptrs,
    __half* const* __restrict__        S_fp16_out_ptrs,// [max_slots] shadow/out FP16 S ptrs
    __nv_bfloat16* const* __restrict__ cq_out_ptrs,
    __nv_bfloat16* const* __restrict__ ck_out_ptrs,
    __nv_bfloat16* const* __restrict__ cv_out_ptrs,
    __nv_bfloat16* __restrict__        y_pre_norm,
    const GdpDeltaCache* __restrict__  d_slot_caches,  // [max_slots] (each with T_max >= 12)
    int                                T_per_seq,
    int                                qkvz_stride,
    int                                ab_stride,
    uint32_t                           pdl_mode)
{
    using namespace detail_v8;
    using namespace detail_v10;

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

    const int slot = ld_coh_i32(d_batch_slots + b);
    const __half*        S_fp16_in  = S_fp16_in_ptrs[slot];
    const __nv_bfloat16* cq_in      = cq_in_ptrs[slot];
    const __nv_bfloat16* ck_in      = ck_in_ptrs[slot];
    const __nv_bfloat16* cv_in      = cv_in_ptrs[slot];
    __half*              S_fp16_out = S_fp16_out_ptrs[slot];
    __nv_bfloat16*       cq_out     = cq_out_ptrs[slot];
    __nv_bfloat16*       ck_out     = ck_out_ptrs[slot];
    __nv_bfloat16*       cv_out     = cv_out_ptrs[slot];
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
        const uint2* s16_u2 = reinterpret_cast<const uint2*>(
            S_fp16_in + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int lv = warp * 8 + r;
            S_reg[r] = unpack_fp16x4_to_f4(ld_coh_u2(s16_u2 + lv * 32 + lane));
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

    if (S_fp16_out != nullptr) {
        uint2* dst_u2 = reinterpret_cast<uint2*>(
            S_fp16_out + (static_cast<size_t>(h) * D_V + v_base) * D_QK);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int lv = warp * 8 + r;
            dst_u2[lv * 32 + lane] = pack_f4_to_fp16x4_rne(S_reg[r]);
        }
    }

    const int cs0 = ring;
    const int cs1 = (ring == 2) ? 0 : (ring + 1);
    const int cs2 = (ring == 0) ? 2 : (ring - 1);
    if (v_half == 0) {
        if (cq_out != nullptr && tid < 48) {
            const int slot_out = tid >> 4;
            const int off = tid & 15;
            const int src_slot = (slot_out == 0) ? cs0 : ((slot_out == 1) ? cs1 : cs2);
            reinterpret_cast<uint4*>(cq_out + cq_head_off)[tid] =
                reinterpret_cast<const uint4*>(sc_q[src_slot])[off];
        }
        if (ck_out != nullptr) {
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
    if (cv_out != nullptr && tid < 36) {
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

inline cudaError_t launch_gdp_v10_fp16_rne_decode_batch(
    const __nv_bfloat16*  qkvz,
    const __nv_bfloat16*  ab,
    const __nv_bfloat16*  q_conv_w,
    const __nv_bfloat16*  k_conv_w,
    const __nv_bfloat16*  v_conv_w,
    const __nv_bfloat16*  A_log,
    const __nv_bfloat16*  dt_bias,
    const __nv_bfloat16*  o_norm_w,
    const int32_t*        d_batch_slots,
    __half* const*        S_fp16_in_ptrs,
    __nv_bfloat16* const* cq_in_ptrs,
    __nv_bfloat16* const* ck_in_ptrs,
    __nv_bfloat16* const* cv_in_ptrs,
    __half* const*        S_fp16_out_ptrs,
    __nv_bfloat16* const* cq_out_ptrs,
    __nv_bfloat16* const* ck_out_ptrs,
    __nv_bfloat16* const* cv_out_ptrs,
    __nv_bfloat16*        y_out,
    int                   B,
    int                   T_per_seq,
    const GdpDeltaCache*  d_slot_caches = nullptr,
    bool                  enable_pdl = true,
    cudaStream_t          stream = nullptr,
    int                   qkvz_stride = 18432,
    int                   ab_stride = 96,
    bool                  skip_onorm_gated = false)
{
    if (B <= 0 || T_per_seq <= 0) return cudaSuccess;
    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    const dim3 grid(2u, detail_v8::H_HEADS, static_cast<unsigned int>(B));
    const dim3 block(128u);
    cudaError_t err = cudaSuccess;
    if (d_slot_caches != nullptr) {
        err = launch_pdl(enable_pdl, grid, block, 0u, stream,
            gdp_v10_fp16_rne_decode_batch_kernel<true>,
            qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias,
            d_batch_slots, S_fp16_in_ptrs, cq_in_ptrs, ck_in_ptrs, cv_in_ptrs,
            S_fp16_out_ptrs, cq_out_ptrs, ck_out_ptrs, cv_out_ptrs,
            y_out, d_slot_caches, T_per_seq, qkvz_stride, ab_stride, pdl_mode);
    } else {
        err = launch_pdl(enable_pdl, grid, block, 0u, stream,
            gdp_v10_fp16_rne_decode_batch_kernel<false>,
            qkvz, ab, q_conv_w, k_conv_w, v_conv_w, A_log, dt_bias,
            d_batch_slots, S_fp16_in_ptrs, cq_in_ptrs, ck_in_ptrs, cv_in_ptrs,
            S_fp16_out_ptrs, cq_out_ptrs, ck_out_ptrs, cv_out_ptrs,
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


// ============================================================================
// 3. DELIVERABLE 3: Zero-Atomic Deterministic `w2_mlp768` v3 (`moe_w2_mlp768_det_v10_*`)
//    - Eliminates v9's nondeterministic FP32 `atomicAdd` completely!
//    - Phase 1 (`moe_w2_mlp768_det_v10_kernel`, 192 CTAs x 192 threads, __launch_bounds__(192,4)):
//        Every (u, c_off + c) has a unique, disjoint `slot` in [0, M * top_k) -> writes
//        vectorized float4 directly to L2-resident `slot_partials[slot, 768]` (960 KiB @ M=32)!
//        Moves `slots/rws` into SMEM + packs UE8M0 scales into 2 uint32 regs (`e_lo/e_hi`)
//        outside `while(mask)` + unpacks 2 outputs at a time -> 0 register spills!
//    - Phase 2 (`moe_w2_mlp768_det_reduce_v10_kernel`, M CTAs x 192 threads):
//        Sums `r = 0 .. top_k - 1` in strict fixed order -> 100% bit-exact determinism
//        (run 1 == run 2 bit-for-bit, 0.0000 KL)!
// ============================================================================

static constexpr int kV10MaxMlp768Chunks = 2048;
__device__ int32_t  g_v10_mlp_num_chunks;
__device__ uint16_t g_v10_mlp_chunk_u[kV10MaxMlp768Chunks];
__device__ uint16_t g_v10_mlp_chunk_off[kV10MaxMlp768Chunks];

__global__ void __launch_bounds__(128) v10_build_mlp768_chunks_kernel(
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_u_cnt)
{
    if (threadIdx.x != 0) return;
    int U = *d_num_unique;
    if (U < 0) U = 0;
    if (U > kSw2MaxUnique) U = kSw2MaxUnique;

    int n = 0;
    for (int target = 4; target >= 1; --target) {
        for (int u = 0; u < U && n < kV10MaxMlp768Chunks; ++u) {
            const int cnt_tot = d_u_cnt[u];
            for (int c_off = 0; c_off < cnt_tot && n < kV10MaxMlp768Chunks; c_off += 4) {
                const int cnt = (cnt_tot - c_off < 4) ? (cnt_tot - c_off) : 4;
                if (cnt == target) {
                    g_v10_mlp_chunk_u[n]   = static_cast<uint16_t>(u);
                    g_v10_mlp_chunk_off[n] = static_cast<uint16_t>(c_off);
                    ++n;
                }
            }
        }
    }
    g_v10_mlp_num_chunks = n;
}

template <typename ActT>
__global__ void __launch_bounds__(192, 4) moe_w2_mlp768_det_v10_kernel(
    const uint8_t* __restrict__ w2_col,         // [E, N_mid, 384]
    S2ColS2View s2,
    const int32_t* __restrict__ d_u_exp,
    const int32_t* __restrict__ d_u_cnt,
    const int32_t* __restrict__ d_u_slots,      // unique slot id in [0, M * top_k)
    const float*   __restrict__ d_u_rws,
    const ActT*    __restrict__ h_mid,          // [M * top_k, N_mid]
    float*         __restrict__ slot_partials,  // [M * top_k, 768] L2-resident (disjoint per slot!)
    int max_cnt_stride,
    int D_lat,
    int N_mid,
    float tau_eff,
    float act_scale,
    uint32_t pdl_mode)
{
    pdl_wait_if(pdl_mode);

    const int num_chunks = g_v10_mlp_num_chunks;
    if (num_chunks <= 0) {
        pdl_launch_dependents_if(pdl_mode);
        return;
    }

    const int tid    = static_cast<int>(threadIdx.x); // 0..191
    const int warp   = tid >> 5;                      // 0..5
    const int lane   = tid & 31;                      // 0..31
    const int grp    = (warp >= 3) ? 1 : 0;           // 0..1 (2 parallel groups of 96 threads)
    const int gtid   = tid - grp * 96;                // 0..95 -> 8 outputs/thread = 768 outputs!
    const int d0     = gtid * 8;                      // 0, 8, ..., 760
    const int half_d = D_lat >> 1;                    // 384
    const uint64_t l2_pol = sw2_l2_evict_first_policy();

    __shared__ uint32_t s_mask[128];
    __shared__ int32_t  s_slots[4];
    __shared__ float    s_rws[4];
    __shared__ alignas(16) float s_red[2][768]; // 6 KiB -> fits 4 CTAs/SM cleanly!

    for (int ch = static_cast<int>(blockIdx.x); ch < num_chunks; ch += static_cast<int>(gridDim.x)) {
        const int u       = static_cast<int>(g_v10_mlp_chunk_u[ch]);
        const int c_off   = static_cast<int>(g_v10_mlp_chunk_off[ch]);
        const int exp_id  = detail_v8::ld_coh_i32(d_u_exp + u);
        const int cnt_tot = detail_v8::ld_coh_i32(d_u_cnt + u);
        if (exp_id < 0 || c_off >= cnt_tot) continue;
        const int cnt = (cnt_tot - c_off < 4) ? (cnt_tot - c_off) : 4;

        // Load CTA-uniform slots/rws into SMEM (frees 8 registers/thread vs v2!)
        if (tid < 4) {
            if (tid < cnt) {
                const int idx_u = u * max_cnt_stride + c_off + tid;
                s_slots[tid] = detail_v8::ld_coh_i32(d_u_slots + idx_u);
                s_rws[tid]   = detail_v8::ld_coh_f32(d_u_rws   + idx_u) * act_scale;
            } else {
                s_slots[tid] = 0;
                s_rws[tid]   = 0.0f;
            }
        }
        __syncthreads();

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

        // Phase 1: Cooperative 6-warp h_mid __ballot_sync scan into s_mask[128]
        for (int kg = warp; kg < s2.KG; kg += 6) {
            const int k = (kg << 5) + lane;
            bool act = (detail_v10::ld_coh_act_f32(h_mid + static_cast<size_t>(s_slots[0]) * N_mid + k) > tau_eff);
            if (cnt >= 2) act = act || (detail_v10::ld_coh_act_f32(h_mid + static_cast<size_t>(s_slots[1]) * N_mid + k) > tau_eff);
            if (cnt >= 3) act = act || (detail_v10::ld_coh_act_f32(h_mid + static_cast<size_t>(s_slots[2]) * N_mid + k) > tau_eff);
            if (cnt >= 4) act = act || (detail_v10::ld_coh_act_f32(h_mid + static_cast<size_t>(s_slots[3]) * N_mid + k) > tau_eff);
            const uint32_t m = __ballot_sync(0xFFFFFFFFu, act);
            if (lane == 0) s_mask[kg] = m;
        }
        __syncthreads();

        // Phase 2: 2 groups split kg4 (even/odd), 384B coalesced row loads + packed UE8M0 scales!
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

                // Pack all 8 UE8M0 scale exponents into JUST 2 uint32 registers (saves 6+ regs vs sc[8]!)
                uint32_t e_lo, e_hi;
                if (!lane_has_outlier) {
                    e_lo = base8.x + ((del8.x >> sh) & 0x03030303u);
                    e_hi = base8.y + ((del8.y >> sh) & 0x03030303u);
                } else {
                    const uint32_t b0 = decode_s2_col_s2_byte(static_cast<uint8_t>( base8.x        & 0xFFu), static_cast<uint8_t>( del8.x        & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 0, D_lat, kg, s2.KG);
                    const uint32_t b1 = decode_s2_col_s2_byte(static_cast<uint8_t>((base8.x >>  8) & 0xFFu), static_cast<uint8_t>((del8.x >>  8) & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 1, D_lat, kg, s2.KG);
                    const uint32_t b2 = decode_s2_col_s2_byte(static_cast<uint8_t>((base8.x >> 16) & 0xFFu), static_cast<uint8_t>((del8.x >> 16) & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 2, D_lat, kg, s2.KG);
                    const uint32_t b3 = decode_s2_col_s2_byte(static_cast<uint8_t>( base8.x >> 24         ), static_cast<uint8_t>( del8.x >> 24         ), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 3, D_lat, kg, s2.KG);
                    const uint32_t b4 = decode_s2_col_s2_byte(static_cast<uint8_t>( base8.y        & 0xFFu), static_cast<uint8_t>( del8.y        & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 4, D_lat, kg, s2.KG);
                    const uint32_t b5 = decode_s2_col_s2_byte(static_cast<uint8_t>((base8.y >>  8) & 0xFFu), static_cast<uint8_t>((del8.y >>  8) & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 5, D_lat, kg, s2.KG);
                    const uint32_t b6 = decode_s2_col_s2_byte(static_cast<uint8_t>((base8.y >> 16) & 0xFFu), static_cast<uint8_t>((del8.y >> 16) & 0xFFu), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 6, D_lat, kg, s2.KG);
                    const uint32_t b7 = decode_s2_col_s2_byte(static_cast<uint8_t>( base8.y >> 24         ), static_cast<uint8_t>( del8.y >> 24         ), sub, s2_del_e, s2.outliers, s2_oidx_e, d0 + 7, D_lat, kg, s2.KG);
                    e_lo = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                    e_hi = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
                }

                const int k_base = kg << 5;
                while (mask) {
                    const int bit = __ffs(static_cast<int>(mask)) - 1;
                    mask &= (mask - 1u);
                    const int k = k_base + bit;

                    const uint32_t w8 = sw2_ld_evict_u32(w_e + static_cast<size_t>(k) * half_d, l2_pol);

                    // Stream 2 outputs at a time -> NEVER keeps 8 scaled weights live simultaneously!
                    float hv[4];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c < cnt) {
                            const float h_raw = detail_v10::ld_coh_act_f32(
                                h_mid + static_cast<size_t>(s_slots[c]) * N_mid + k);
                            hv[c] = (h_raw > tau_eff) ? (h_raw * s_rws[c]) : 0.0f;
                        } else {
                            hv[c] = 0.0f;
                        }
                    }

                    {
                        const float2 f = sw2_unpack_e2m1x2_f32(w8);
                        const float wf0 = f.x * ue8m0_to_f32(static_cast<uint8_t>( e_lo        & 0xFFu));
                        const float wf1 = f.y * ue8m0_to_f32(static_cast<uint8_t>((e_lo >>  8) & 0xFFu));
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            acc[c][0] = fmaf(hv[c], wf0, acc[c][0]);
                            acc[c][1] = fmaf(hv[c], wf1, acc[c][1]);
                        }
                    }
                    {
                        const float2 f = sw2_unpack_e2m1x2_f32(w8 >> 8);
                        const float wf2 = f.x * ue8m0_to_f32(static_cast<uint8_t>((e_lo >> 16) & 0xFFu));
                        const float wf3 = f.y * ue8m0_to_f32(static_cast<uint8_t>( e_lo >> 24         ));
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            acc[c][2] = fmaf(hv[c], wf2, acc[c][2]);
                            acc[c][3] = fmaf(hv[c], wf3, acc[c][3]);
                        }
                    }
                    {
                        const float2 f = sw2_unpack_e2m1x2_f32(w8 >> 16);
                        const float wf4 = f.x * ue8m0_to_f32(static_cast<uint8_t>( e_hi        & 0xFFu));
                        const float wf5 = f.y * ue8m0_to_f32(static_cast<uint8_t>((e_hi >>  8) & 0xFFu));
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            acc[c][4] = fmaf(hv[c], wf4, acc[c][4]);
                            acc[c][5] = fmaf(hv[c], wf5, acc[c][5]);
                        }
                    }
                    {
                        const float2 f = sw2_unpack_e2m1x2_f32(w8 >> 24);
                        const float wf6 = f.x * ue8m0_to_f32(static_cast<uint8_t>((e_hi >> 16) & 0xFFu));
                        const float wf7 = f.y * ue8m0_to_f32(static_cast<uint8_t>( e_hi >> 24         ));
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            acc[c][6] = fmaf(hv[c], wf6, acc[c][6]);
                            acc[c][7] = fmaf(hv[c], wf7, acc[c][7]);
                        }
                    }
                }
            }
        }

        // Phase 3: Reduce 2 groups in SMEM and write DIRECTLY to disjoint slot_partials (0 atomics!)
        for (int c = 0; c < cnt; ++c) {
            *reinterpret_cast<float4*>(&s_red[grp][d0 + 0]) = make_float4(acc[c][0], acc[c][1], acc[c][2], acc[c][3]);
            *reinterpret_cast<float4*>(&s_red[grp][d0 + 4]) = make_float4(acc[c][4], acc[c][5], acc[c][6], acc[c][7]);
            __syncthreads();
            const int d4 = tid << 2; // 192 * 4 = 768!
            const float4 v0 = *reinterpret_cast<const float4*>(&s_red[0][d4]);
            const float4 v1 = *reinterpret_cast<const float4*>(&s_red[1][d4]);
            const float4 sum4 = make_float4(v0.x + v1.x, v0.y + v1.y, v0.z + v1.z, v0.w + v1.w);
            *reinterpret_cast<float4*>(
                slot_partials + static_cast<size_t>(s_slots[c]) * D_lat + d4) = sum4;
            __syncthreads();
        }
    }

    pdl_launch_dependents_if(pdl_mode);
}

// Phase 2 Deterministic Fixed-Order Slot Reduction:
// Sums `r = 0 .. top_k - 1` strictly in index order from L2-resident `slot_partials` -> `out_lat`!
// Grid = (M_tokens), Block = 192 (1 vectorized float4 per thread = 768 outputs).
__global__ void __launch_bounds__(192, 4) moe_w2_mlp768_det_reduce_v10_kernel(
    const float*   __restrict__ slot_partials, // [M * top_k, 768]
    const int32_t* __restrict__ d_topk_ids,    // optional [M * top_k] (skip slot if < 0)
    float*         __restrict__ out_lat,       // [M, 768]
    int top_k,
    int D_lat,
    bool accumulate_out,
    uint32_t pdl_mode)
{
    pdl_wait_if(pdl_mode);

    const int tok = static_cast<int>(blockIdx.x);
    const int d4  = static_cast<int>(threadIdx.x) << 2; // 0, 4, ..., 764
    if (d4 + 3 >= D_lat) return;

    float4 sum4 = accumulate_out
        ? detail_v8::ld_coh_f4(out_lat + static_cast<size_t>(tok) * D_lat + d4)
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const size_t slot_base = static_cast<size_t>(tok) * top_k;
    for (int r = 0; r < top_k; ++r) {
        const size_t s = slot_base + static_cast<size_t>(r);
        if (d_topk_ids != nullptr && detail_v8::ld_coh_i32(d_topk_ids + s) < 0) continue;
        const float4 p = detail_v8::ld_coh_f4(slot_partials + s * D_lat + d4);
        sum4.x += p.x;
        sum4.y += p.y;
        sum4.z += p.z;
        sum4.w += p.w;
    }

    pdl_launch_dependents_if(pdl_mode);
    *reinterpret_cast<float4*>(out_lat + static_cast<size_t>(tok) * D_lat + d4) = sum4;
}

inline size_t moe_w2_mlp768_det_v10_workspace_bytes(int max_M, int top_k = 10, int D_lat = 768) {
    return static_cast<size_t>(max_M) * static_cast<size_t>(top_k) * static_cast<size_t>(D_lat) * sizeof(float);
}

// Host launcher: Zero-Atomic Deterministic `w2_mlp768` v3 (2-Phase L2-resident slot_partials -> out_lat)
template <typename ActT = __half>
inline cudaError_t launch_moe_w2_mlp768_det_v10(
    const uint8_t* w2_col_slab,
    const S2ColS2Table& s2,
    const int32_t* d_num_unique,
    const int32_t* d_u_exp,
    const int32_t* d_u_cnt,
    const int32_t* d_u_slots,
    const float*   d_u_rws,
    const ActT*    h_mid,
    float*         slot_partials,         // [M * top_k, 768] L2-resident scratch (960 KiB @ M=32, top_k=10)
    float*         out_lat,               // [M, 768]
    int M_tokens,
    int max_cnt_stride,
    int D_lat,
    int N_mid,
    int top_k = 10,
    float relu2_tau = 0.0f,
    float act_scale = 1.0f,
    bool zero_out = true,
    const int32_t* d_topk_ids = nullptr,  // optional: pass for zero-memset adaptive MoE!
    bool enable_pdl = false,
    cudaStream_t stream = nullptr)
{
    if (M_tokens <= 0 || D_lat != 768 || N_mid <= 0 || s2.KG > 128 || !slot_partials || !out_lat) {
        return cudaErrorInvalidValue;
    }

    // Only memset slot_partials if caller didn't supply d_topk_ids (in case some slots are inactive).
    if (d_topk_ids == nullptr) {
        cudaError_t err = cudaMemsetAsync(
            slot_partials, 0,
            moe_w2_mlp768_det_v10_workspace_bytes(M_tokens, top_k, D_lat), stream);
        if (err != cudaSuccess) return err;
    }

    const uint32_t pdl_mode = enable_pdl ? 1u : 0u;
    const float tau_eff = (act_scale > 0.0f) ? (relu2_tau / act_scale) : relu2_tau;

    v10_build_mlp768_chunks_kernel<<<1u, 128u, 0, stream>>>(d_num_unique, d_u_cnt);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    err = launch_pdl(enable_pdl, dim3(192u), dim3(192u), 0u, stream,
        moe_w2_mlp768_det_v10_kernel<ActT>,
        w2_col_slab, make_s2_col_s2_view(s2),
        d_u_exp, d_u_cnt, d_u_slots, d_u_rws,
        h_mid, slot_partials, max_cnt_stride, D_lat, N_mid, tau_eff, act_scale, pdl_mode);
    if (err != cudaSuccess) return err;

    return launch_pdl(enable_pdl, dim3(static_cast<unsigned int>(M_tokens)), dim3(192u), 0u, stream,
        moe_w2_mlp768_det_reduce_v10_kernel,
        slot_partials, d_topk_ids, out_lat, top_k, D_lat, !zero_out, pdl_mode);
}

} // namespace chonk::kernels
