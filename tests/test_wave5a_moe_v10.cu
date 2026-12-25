// ============================================================================
// Wave 5A Verification & Cold-DRAM 28-Layer Benchmark Suite (GB10 sm_121a)
//   Tests & benchmarks ALL 3 Wave 5A subsystems:
//     1. MoE Sparse W2 (`moe_w2_sparse_v10_m4_12_kernel`):
//        batched-kg4 U128_SMEM + 4-way/2-way tail + dynamic 1-wave SPLIT_K +
//        __hfma2 vs FP32 + 1-bit W1->W2 active mask + real SM121 PDL
//     2. Router + Latent Down + Fused Dedup + High-Occupancy Latent RMSNorm+Up:
//        96+96=192 CTAs (BN=16, SK=3) + fused 1-CTA TopK10+Dedup +
//        NUM_WARPS=4/6 Latent Up w/ 2-pair prefetch + real SM121 PDL
//     3. Bijective Contiguous Split-Plane Bit-Plane W1 + permute_moe_layer_v10:
//        0 extra bytes Split-Plane + 2-stage Phase-2 uint4/uint2 prefetch +
//        d_n_mid_alive dead-tail truncation + d_h_nz_mask_out + real SM121 PDL
//
// Compile on Spark GB10 (standalone, < 1.8 GiB VRAM, safe alongside llama-swap):
//   nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a \
//        --ptxas-options=-v -Isrc tests/test_wave5a_moe_v10.cu -o /tmp/test_wave5a_moe_v10
// ============================================================================

#include "kernels_mxfp4.cuh"
#include "kernels_fp8.cuh"
#include "kernels_sparse_w2.cuh"
#include "kernels_bitplane_w1_v10.cuh"
#include "kernels_moe_v10_fast.cuh"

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
#include <numeric>
#include <random>
#include <vector>

#define CK(call) do {                                                          \
    cudaError_t _e = (call);                                                   \
    if (_e != cudaSuccess) {                                                   \
        fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__,          \
                cudaGetErrorString(_e));                                       \
        std::exit(1);                                                          \
    }                                                                          \
} while (0)

using namespace chonk::kernels;
using namespace spark_v10::bitplane_w1;

// ============================================================================
// Exact Pre-Wave5A Baseline Kernels (for Apples-to-Apples Before-vs-After Bench)
// ============================================================================
namespace baseline_pre5a {

// Pre-Wave5A W2: SPLIT_K=8, per-sub nnz>=8 U128_SMEM bug (falls into 1-in-flight scalar tail!), no PDL, no 1-bit mask
template <typename ActT, bool IS_MASK, int MAX_M, int SPLIT_K = 8, bool USE_U128_SMEM = true>
__global__ void __launch_bounds__(192, 4) moe_w2_pre5a_kernel(
    const uint8_t* __restrict__ w2_col,
    S2ColS2View s2,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ d_u_exp,
    const uint8_t* __restrict__ d_u_mask,
    const int32_t* __restrict__ d_u_cnt,
    const int32_t* __restrict__ d_u_toks,
    const int32_t* __restrict__ d_u_slots,
    const float*   __restrict__ d_u_rws,
    const ActT*    __restrict__ h_mid,
    float*         __restrict__ out_lat,
    int max_cnt_stride,
    int D_lat,
    int N_mid,
    float tau_eff,
    float act_scale) {

    const int U = *d_num_unique;
    if (U <= 0) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int half_d  = D_lat >> 1;
    const int d0      = warp_id * 128 + (lane << 2);
    const uint64_t l2_pol = sw2_l2_evict_first_policy();

    static constexpr int kMaxChunks = 160;
    __shared__ uint8_t  s_ch_u[kMaxChunks];
    __shared__ uint8_t  s_ch_off[kMaxChunks];
    __shared__ uint8_t  s_ch_cnt[kMaxChunks];
    __shared__ int32_t  s_num_chunks;

    __shared__ int32_t  s_tok[4];
    __shared__ int32_t  s_slot[4];
    __shared__ float    s_rw[4];
    __shared__ uint8_t  s_act_k[2][4][32];
    __shared__ float    s_act_v[2][4][4][32];
    __shared__ uint8_t  s_nnz[2][4];
    __shared__ alignas(16) uint8_t s_w8[USE_U128_SMEM ? 8 : 1][USE_U128_SMEM ? 400 : 4];

    if (tid == 0) {
        int n = 0;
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
        s_num_chunks = n;
    }
    __syncthreads();

    const int num_chunks  = s_num_chunks;
    const int total_tiles = num_chunks * SPLIT_K;
    const int kg4_step    = (s2.kg4_stride + SPLIT_K - 1) / SPLIT_K;
    const int u128_row = tid / 24;
    const int u128_c16 = (tid - u128_row * 24) << 4;

    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x)) {
        const int ch  = tile / SPLIT_K;
        const int sk  = tile - ch * SPLIT_K;
        const int kg4_beg = sk * kg4_step;
        if (kg4_beg >= s2.kg4_stride) continue;
        int kg4_end = kg4_beg + kg4_step;
        if (kg4_end > s2.kg4_stride) kg4_end = s2.kg4_stride;

        const int u      = static_cast<int>(s_ch_u[ch]);
        const int c_off  = static_cast<int>(s_ch_off[ch]);
        const int cnt    = static_cast<int>(s_ch_cnt[ch]);
        const int exp_id = __ldg(d_u_exp + u);
        if (exp_id < 0 || cnt <= 0) continue;

        if (tid == 0) {
            if constexpr (IS_MASK) {
                uint32_t m = static_cast<uint32_t>(__ldg(d_u_mask + u));
                for (int skip = 0; skip < c_off && m != 0u; ++skip) m &= (m - 1u);
                for (int c = 0; c < 4; ++c) {
                    if (c < cnt && m != 0u) {
                        const int tok = __ffs(static_cast<int>(m)) - 1;
                        m &= (m - 1u);
                        s_tok[c]  = tok;
                        s_slot[c] = __ldg(d_u_slots + u * MAX_M + tok);
                        s_rw[c]   = __ldg(d_u_rws   + u * MAX_M + tok) * act_scale;
                    } else { s_tok[c] = 0; s_slot[c] = 0; s_rw[c] = 0.0f; }
                }
            } else {
                for (int c = 0; c < 4; ++c) {
                    if (c < cnt) {
                        const int idx_u = u * max_cnt_stride + c_off + c;
                        s_tok[c]  = __ldg(d_u_toks  + idx_u);
                        s_slot[c] = __ldg(d_u_slots + idx_u);
                        s_rw[c]   = __ldg(d_u_rws   + idx_u) * act_scale;
                    } else { s_tok[c] = 0; s_slot[c] = 0; s_rw[c] = 0.0f; }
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
        for (int c = 0; c < 4; ++c) { acc[c][0] = 0.0f; acc[c][1] = 0.0f; acc[c][2] = 0.0f; acc[c][3] = 0.0f; }

        const int sl0 = s_slot[0], sl1 = s_slot[1], sl2 = s_slot[2], sl3 = s_slot[3];

        for (int kg4 = kg4_beg; kg4 < kg4_end; ++kg4) {
            const int buf = (kg4 - kg4_beg) & 1;
            if (warp_id < 4) {
                const int sub = warp_id;
                const int kg  = (kg4 << 2) + sub;
                uint32_t mask = 0u;
                float hv0 = 0.0f, hv1 = 0.0f, hv2 = 0.0f, hv3 = 0.0f;
                if (kg < s2.KG) {
                    const int k_off = (kg << 5) + lane;
                    hv0 = sw2_load_act_f32(h_mid + static_cast<size_t>(sl0) * N_mid + k_off);
                    bool act = (hv0 > tau_eff);
                    if (cnt >= 2) { hv1 = sw2_load_act_f32(h_mid + static_cast<size_t>(sl1) * N_mid + k_off); act = act || (hv1 > tau_eff); }
                    if (cnt >= 3) { hv2 = sw2_load_act_f32(h_mid + static_cast<size_t>(sl2) * N_mid + k_off); act = act || (hv2 > tau_eff); }
                    if (cnt >= 4) { hv3 = sw2_load_act_f32(h_mid + static_cast<size_t>(sl3) * N_mid + k_off); act = act || (hv3 > tau_eff); }
                    mask = __ballot_sync(0xFFFFFFFFu, act);
                }
                if (mask != 0u) {
                    const int pos = __popc(mask & ((1u << lane) - 1u));
                    if (mask & (1u << lane)) {
                        s_act_k[buf][sub][pos]    = static_cast<uint8_t>((sub << 5) + lane);
                        s_act_v[buf][sub][0][pos] = (hv0 > tau_eff) ? hv0 : 0.0f;
                        if (cnt >= 2) s_act_v[buf][sub][1][pos] = (hv1 > tau_eff) ? hv1 : 0.0f;
                        if (cnt >= 3) s_act_v[buf][sub][2][pos] = (hv2 > tau_eff) ? hv2 : 0.0f;
                        if (cnt >= 4) s_act_v[buf][sub][3][pos] = (hv3 > tau_eff) ? hv3 : 0.0f;
                    }
                }
                if (lane == 0) s_nnz[buf][sub] = static_cast<uint8_t>(__popc(mask));
            }
            __syncthreads();

            const uint32_t any_nnz = s_nnz[buf][0] | s_nnz[buf][1] | s_nnz[buf][2] | s_nnz[buf][3];
            if (any_nnz == 0u) continue;

            const uint32_t del4 = sw2_ld_evict_u32(s2_del_e + static_cast<size_t>(kg4) * D_lat + d0, l2_pol);
            const uint8_t* w_kg4_lane = w_e_lane + static_cast<size_t>(kg4 << 7) * half_d;
            const uint8_t* w_kg4_base = w_e      + static_cast<size_t>(kg4 << 7) * half_d;

#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int nnz = static_cast<int>(s_nnz[buf][sub]);
                if (nnz == 0) continue;
                const int kg = (kg4 << 2) + sub;
                float sc0, sc1, sc2, sc3;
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

                if (cnt == 1) {
                    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                    int idx = 0;
                    if constexpr (USE_U128_SMEM) {
                        for (; idx + 7 < nnz; idx += 8) {
                            const uint32_t kr = static_cast<uint32_t>(s_act_k[buf][sub][idx + u128_row]);
                            *reinterpret_cast<uint4*>(&s_w8[u128_row][u128_c16]) =
                                sw2_ld_evict_u128(w_kg4_base + static_cast<size_t>(kr) * half_d + u128_c16, l2_pol);
                            __syncthreads();
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const uint32_t w16 = *reinterpret_cast<const uint16_t*>(&s_w8[j][d0 >> 1]);
                                moe_v10_fast::accum_e2m1x4_c1(w16, s_act_v[buf][sub][0][idx + j], g0, g1, g2, g3);
                            }
                            __syncthreads();
                        }
                    }
                    for (; idx < nnz; ++idx) {
                        const uint32_t k0 = static_cast<uint32_t>(s_act_k[buf][sub][idx]);
                        const uint32_t w0 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k0) * half_d, l2_pol);
                        moe_v10_fast::accum_e2m1x4_c1(w0, s_act_v[buf][sub][0][idx], g0, g1, g2, g3);
                    }
                    acc[0][0] = fmaf(g0, sc0, acc[0][0]); acc[0][1] = fmaf(g1, sc1, acc[0][1]);
                    acc[0][2] = fmaf(g2, sc2, acc[0][2]); acc[0][3] = fmaf(g3, sc3, acc[0][3]);
                } else if (cnt == 2) {
                    float g00 = 0.0f, g01 = 0.0f, g02 = 0.0f, g03 = 0.0f;
                    float g10 = 0.0f, g11 = 0.0f, g12 = 0.0f, g13 = 0.0f;
                    int idx = 0;
                    if constexpr (USE_U128_SMEM) {
                        for (; idx + 7 < nnz; idx += 8) {
                            const uint32_t kr = static_cast<uint32_t>(s_act_k[buf][sub][idx + u128_row]);
                            *reinterpret_cast<uint4*>(&s_w8[u128_row][u128_c16]) =
                                sw2_ld_evict_u128(w_kg4_base + static_cast<size_t>(kr) * half_d + u128_c16, l2_pol);
                            __syncthreads();
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const uint32_t w16 = *reinterpret_cast<const uint16_t*>(&s_w8[j][d0 >> 1]);
                                moe_v10_fast::accum_e2m1x4_c2(w16, s_act_v[buf][sub][0][idx + j], s_act_v[buf][sub][1][idx + j],
                                                              g00, g01, g02, g03, g10, g11, g12, g13);
                            }
                            __syncthreads();
                        }
                    }
                    for (; idx < nnz; ++idx) {
                        const uint32_t k0 = static_cast<uint32_t>(s_act_k[buf][sub][idx]);
                        const uint32_t w0 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k0) * half_d, l2_pol);
                        moe_v10_fast::accum_e2m1x4_c2(w0, s_act_v[buf][sub][0][idx], s_act_v[buf][sub][1][idx],
                                                      g00, g01, g02, g03, g10, g11, g12, g13);
                    }
                    acc[0][0] = fmaf(g00, sc0, acc[0][0]); acc[0][1] = fmaf(g01, sc1, acc[0][1]);
                    acc[0][2] = fmaf(g02, sc2, acc[0][2]); acc[0][3] = fmaf(g03, sc3, acc[0][3]);
                    acc[1][0] = fmaf(g10, sc0, acc[1][0]); acc[1][1] = fmaf(g11, sc1, acc[1][1]);
                    acc[1][2] = fmaf(g12, sc2, acc[1][2]); acc[1][3] = fmaf(g13, sc3, acc[1][3]);
                } else {
                    float g[4][4];
#pragma unroll
                    for (int c = 0; c < 4; ++c) { g[c][0] = 0.0f; g[c][1] = 0.0f; g[c][2] = 0.0f; g[c][3] = 0.0f; }
                    int idx = 0;
                    if constexpr (USE_U128_SMEM) {
                        for (; idx + 7 < nnz; idx += 8) {
                            const uint32_t kr = static_cast<uint32_t>(s_act_k[buf][sub][idx + u128_row]);
                            *reinterpret_cast<uint4*>(&s_w8[u128_row][u128_c16]) =
                                sw2_ld_evict_u128(w_kg4_base + static_cast<size_t>(kr) * half_d + u128_c16, l2_pol);
                            __syncthreads();
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const uint32_t w16 = *reinterpret_cast<const uint16_t*>(&s_w8[j][d0 >> 1]);
                                moe_v10_fast::accum_e2m1x4_c4(w16, s_act_v[buf][sub][0][idx + j], s_act_v[buf][sub][1][idx + j],
                                                              s_act_v[buf][sub][2][idx + j], s_act_v[buf][sub][3][idx + j], g);
                            }
                            __syncthreads();
                        }
                    }
                    for (; idx < nnz; ++idx) {
                        const uint32_t k0 = static_cast<uint32_t>(s_act_k[buf][sub][idx]);
                        const uint32_t w0 = sw2_ld_evict_u16(w_kg4_lane + static_cast<size_t>(k0) * half_d, l2_pol);
                        moe_v10_fast::accum_e2m1x4_c4(w0, s_act_v[buf][sub][0][idx], s_act_v[buf][sub][1][idx],
                                                      s_act_v[buf][sub][2][idx], s_act_v[buf][sub][3][idx], g);
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c < cnt) {
                            acc[c][0] = fmaf(g[c][0], sc0, acc[c][0]); acc[c][1] = fmaf(g[c][1], sc1, acc[c][1]);
                            acc[c][2] = fmaf(g[c][2], sc2, acc[c][2]); acc[c][3] = fmaf(g[c][3], sc3, acc[c][3]);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < cnt) {
                const float rw = s_rw[c];
                float* dst = out_lat + static_cast<size_t>(s_tok[c]) * D_lat + d0;
                atomicAdd(&dst[0], acc[c][0] * rw);
                atomicAdd(&dst[1], acc[c][1] * rw);
                atomicAdd(&dst[2], acc[c][2] * rw);
                atomicAdd(&dst[3], acc[c][3] * rw);
            }
        }
        __syncthreads();
    }
}

// Pre-Wave5A Router+Down launcher (224 CTAs = 128 gate SK=2 + 96 down, dead PDL, separate build_moe_dedup!)
template <int MAX_M>
inline void launch_router_down_pre5a(
    const __nv_bfloat16* W_gate,
    const uint8_t* W_down_fp8, const uint8_t* S_down_ue8m0,
    const __nv_bfloat16* X_bf16, const float* router_biases,
    float* Y_gate_f32, __nv_bfloat16* Y_down_bf16, __half* Y_down_h,
    int32_t* topk_ids, float* topk_w,
    int32_t* d_num_unique, int32_t* d_u_exp, uint8_t* d_u_mask, int32_t* d_u_slots, float* d_u_rws,
    int M, int N_gate, int N_down, int K, float routed_scale, cudaStream_t stream) {
    const int grid_gate = ((N_gate + 7) / 8) * 2; // 128 CTAs
    const int grid_down = (N_down + 7) / 8;       //  96 CTAs -> 224 CTAs (Wave-2 disaster!)
    moe_v10_fast::fused_moe_router_and_latent_down_v10_tc_kernel<false, true, 4, false, false, 2>
        <<<grid_gate + grid_down, 128, 0, stream>>>(
            W_gate, nullptr, W_down_fp8, S_down_ue8m0, X_bf16, router_biases,
            Y_gate_f32, Y_down_bf16, Y_down_h, topk_ids, topk_w, nullptr,
            grid_gate, M, N_gate, N_down, K, routed_scale, 0u);
    moe_v10_fast::moe_router_topk10_fast_v10_kernel<false, 2><<<M, 256, 0, stream>>>(
        Y_gate_f32, router_biases, topk_ids, topk_w, routed_scale, N_gate, M, 0u);
    build_moe_dedup_kernel<MAX_M><<<1, 32, 0, stream>>>(
        topk_ids, topk_w, d_num_unique, d_u_exp, d_u_mask, d_u_slots, d_u_rws, M);
}

} // namespace baseline_pre5a

// ============================================================================
// Host Reference Helpers
// ============================================================================

static float host_ue8m0(uint8_t e) {
    if (e == 0u) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static float host_e2m1(uint8_t nib) {
    static constexpr float lut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return lut[nib & 0xFu];
}

static float host_clamped_relu2(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    float y = clamp_scale * tanhf(x / clamp_scale);
    return y * y;
}

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b, double* max_abs_out = nullptr) {
    double dot = 0.0, na = 0.0, nb = 0.0, ma = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double da = a[i], db = b[i];
        dot += da * db;
        na += da * da;
        nb += db * db;
        double d = std::fabs(da - db);
        if (d > ma) ma = d;
    }
    if (max_abs_out) *max_abs_out = ma;
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

static void build_s2_col_s2_host(
    const std::vector<uint8_t>& s2_row, // [E, D_lat, KG]
    int E, int D_lat, int KG,
    S2ColS2Table& tbl_dev) {
    const int kg4_stride = (KG + 3) / 4;
    std::vector<uint8_t> h_base(static_cast<size_t>(E) * D_lat);
    std::vector<uint8_t> h_deltas(static_cast<size_t>(E) * kg4_stride * D_lat, 0u);
    std::vector<uint8_t> h_outliers;
    int num_outliers = 0;

    for (int e = 0; e < E; ++e) {
        for (int d = 0; d < D_lat; ++d) {
            const uint8_t* row = &s2_row[(static_cast<size_t>(e) * D_lat + d) * KG];
            uint8_t mn = 255, mx = 0;
            for (int kg = 0; kg < KG; ++kg) {
                mn = std::min(mn, row[kg]);
                mx = std::max(mx, row[kg]);
            }
            if (mx - mn <= 3 && mn < 0xFFu) {
                h_base[static_cast<size_t>(e) * D_lat + d] = mn;
                for (int kg = 0; kg < KG; ++kg) {
                    int kg4 = kg >> 2;
                    int sub = kg & 3;
                    uint8_t dv = static_cast<uint8_t>(row[kg] - mn);
                    h_deltas[(static_cast<size_t>(e) * kg4_stride + kg4) * D_lat + d] |= static_cast<uint8_t>(dv << (sub << 1));
                }
            } else {
                h_base[static_cast<size_t>(e) * D_lat + d] = 0xFFu;
                uint32_t oidx = static_cast<uint32_t>(num_outliers++);
                h_deltas[(static_cast<size_t>(e) * kg4_stride + 0) * D_lat + d] = static_cast<uint8_t>( oidx        & 0xFFu);
                h_deltas[(static_cast<size_t>(e) * kg4_stride + 1) * D_lat + d] = static_cast<uint8_t>((oidx >>  8) & 0xFFu);
                h_deltas[(static_cast<size_t>(e) * kg4_stride + 2) * D_lat + d] = static_cast<uint8_t>((oidx >> 16) & 0xFFu);
                h_deltas[(static_cast<size_t>(e) * kg4_stride + 3) * D_lat + d] = static_cast<uint8_t>((oidx >> 24) & 0xFFu);
                h_outliers.insert(h_outliers.end(), row, row + KG);
            }
        }
    }

    tbl_dev.E = E;
    tbl_dev.D_lat = D_lat;
    tbl_dev.KG = KG;
    tbl_dev.kg4_stride = kg4_stride;
    tbl_dev.num_outliers = num_outliers;
    tbl_dev.outlier_idx = nullptr;
    CK(cudaMalloc(&tbl_dev.base, h_base.size()));
    CK(cudaMalloc(&tbl_dev.deltas, h_deltas.size()));
    CK(cudaMemcpy(tbl_dev.base, h_base.data(), h_base.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(tbl_dev.deltas, h_deltas.data(), h_deltas.size(), cudaMemcpyHostToDevice));
    if (num_outliers > 0) {
        CK(cudaMalloc(&tbl_dev.outliers, h_outliers.size()));
        CK(cudaMemcpy(tbl_dev.outliers, h_outliers.data(), h_outliers.size(), cudaMemcpyHostToDevice));
    } else {
        tbl_dev.outliers = nullptr;
    }
}

static void free_s2_col_s2(S2ColS2Table& t) {
    if (t.base) cudaFree(t.base);
    if (t.deltas) cudaFree(t.deltas);
    if (t.outliers) cudaFree(t.outliers);
    if (t.outlier_idx) cudaFree(t.outlier_idx);
    t = {};
}

// ============================================================================
// TEST 1: Bijective Split-Plane Bit-Plane W1 + permute_moe_layer_v10 +
//         d_n_mid_alive + d_h_nz_mask_out + PDL (0.0000 KL!)
// ============================================================================
static bool test_split_bitplane_w1_and_permute() {
    printf("\n=== TEST 1: Split-Plane Bit-Plane W1 + Permute + n_mid_alive + 1-bit Mask + PDL ===\n");
    constexpr int E = 32;
    constexpr int N_mid = 4096;
    constexpr int K_lat = 768;
    constexpr int KG = N_mid / 32;
    constexpr int KB = K_lat / 32; // 24
    constexpr int M = 5;
    constexpr int TOP_K = 10;
    constexpr float clamp_scale = 16.0f;

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> sc_dist(121, 124); // small UE8M0 scales (2^-6 .. 2^-3)
    std::normal_distribution<float> x_dist(0.0f, 0.8f);

    const size_t w1_exp_bytes = static_cast<size_t>(N_mid) * (K_lat / 2);
    const size_t s1_exp_bytes = static_cast<size_t>(N_mid) * KB;
    std::vector<uint8_t> h_w1_raw(E * w1_exp_bytes);
    std::vector<uint8_t> h_s1(E * s1_exp_bytes);
    std::vector<uint8_t> h_w2_col(E * w1_exp_bytes);
    std::vector<uint8_t> h_s2_row(static_cast<size_t>(E) * K_lat * KG);
    std::vector<uint32_t> h_alive(E * KG, 0xFFFFFFFFu);

    for (auto& b : h_w1_raw) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& b : h_w2_col) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& s : h_s1)     s = static_cast<uint8_t>(sc_dist(rng));
    for (int e = 0; e < E; ++e) {
        for (int d = 0; d < K_lat; ++d) {
            uint8_t base = static_cast<uint8_t>(120 + (d % 4));
            bool is_outlier = (d % 64 == 0);
            for (int kg = 0; kg < KG; ++kg) {
                h_s2_row[(static_cast<size_t>(e) * K_lat + d) * KG + kg] =
                    is_outlier ? static_cast<uint8_t>(118 + (kg % 9)) : static_cast<uint8_t>(base + (kg & 3));
            }
        }
        // Make last 20% of neurons dead in alive mask for testing tail truncation
        int dead_start = 96 + (e % 16); // kg in [96..111] -> 3072..3552 alive
        for (int kg = dead_start; kg < KG; ++kg) h_alive[e * KG + kg] = 0u;
    }

    // 1a. Bijective Split-Plane Round-Trip Test (raw -> split -> raw == exact raw!)
    uint8_t *d_w1 = nullptr, *d_w1_chk = nullptr, *d_s1 = nullptr, *d_w2 = nullptr;
    uint32_t *d_alive = nullptr;
    int32_t  *d_n_alive = nullptr;
    CK(cudaMalloc(&d_w1, h_w1_raw.size()));
    CK(cudaMalloc(&d_w1_chk, h_w1_raw.size()));
    CK(cudaMalloc(&d_s1, h_s1.size()));
    CK(cudaMalloc(&d_w2, h_w2_col.size()));
    CK(cudaMalloc(&d_alive, h_alive.size() * sizeof(uint32_t)));
    CK(cudaMalloc(&d_n_alive, E * sizeof(int32_t)));

    CK(cudaMemcpy(d_w1, h_w1_raw.data(), h_w1_raw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w1_chk, h_w1_raw.data(), h_w1_raw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_s1, h_s1.data(), h_s1.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w2, h_w2_col.data(), h_w2_col.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_alive, h_alive.data(), h_alive.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    // Compare repack_raw_to_split vs (repack_raw_to_bitplane + convert_bitplane_to_split)
    CK(repack_w1_mxfp4_to_split_bitplane_v10(d_w1, E, N_mid, K_lat));
    CK(repack_w1_mxfp4_to_bitplane_v10(d_w1_chk, E, N_mid, K_lat));
    CK(convert_w1_bitplane_to_split_bitplane_v10(d_w1_chk, E, N_mid, K_lat));
    CK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_sp1(h_w1_raw.size()), h_sp2(h_w1_raw.size());
    CK(cudaMemcpy(h_sp1.data(), d_w1, h_sp1.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_sp2.data(), d_w1_chk, h_sp2.size(), cudaMemcpyDeviceToHost));
    if (h_sp1 != h_sp2) {
        printf("  [FAIL] convert_w1_bitplane_to_split != repack_w1_mxfp4_to_split!\n");
        return false;
    }

    // Round-trip back to raw MXFP4
    CK(unpack_w1_split_bitplane_to_mxfp4_v10(d_w1_chk, E, N_mid, K_lat));
    std::vector<uint8_t> h_rt(h_w1_raw.size());
    CK(cudaMemcpy(h_rt.data(), d_w1_chk, h_rt.size(), cudaMemcpyDeviceToHost));
    if (h_rt != h_w1_raw) {
        printf("  [FAIL] Split-Plane round-trip mismatch!\n");
        return false;
    }
    printf("  [PASS] Split-Plane exact bijection & converter equivalence (0 byte diffs over %.1f MiB)\n",
           h_w1_raw.size() / (1024.0 * 1024.0));

    // Build pointer arrays
    std::vector<const uint8_t*> h_w1_ptrs(E), h_s1_ptrs(E);
    for (int e = 0; e < E; ++e) {
        h_w1_ptrs[e] = d_w1 + e * w1_exp_bytes;
        h_s1_ptrs[e] = d_s1 + e * s1_exp_bytes;
    }
    const uint8_t **d_w1_ptrs = nullptr, **d_s1_ptrs = nullptr;
    CK(cudaMalloc(&d_w1_ptrs, E * sizeof(uint8_t*)));
    CK(cudaMalloc(&d_s1_ptrs, E * sizeof(uint8_t*)));
    CK(cudaMemcpy(d_w1_ptrs, h_w1_ptrs.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_s1_ptrs, h_s1_ptrs.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));

    CK(build_n_mid_alive_from_mask_v10(d_alive, d_n_alive, E, N_mid));

    // Prepare M=5 activations + routing
    std::vector<__half> h_X(M * K_lat);
    for (auto& v : h_X) v = __float2half_rn(x_dist(rng));
    std::vector<int32_t> h_topk_ids(M * TOP_K);
    std::vector<float>   h_topk_w(M * TOP_K);
    for (int m = 0; m < M; ++m) {
        std::vector<int> perm(E);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int k = 0; k < TOP_K; ++k) {
            h_topk_ids[m * TOP_K + k] = perm[k];
            h_topk_w[m * TOP_K + k]   = 0.316f;
        }
    }

    __half *d_X = nullptr, *d_H_ref = nullptr, *d_H_sp = nullptr, *d_H_t1 = nullptr;
    int32_t *d_topk_ids = nullptr, *d_num_u = nullptr, *d_u_exp = nullptr, *d_u_slot = nullptr;
    uint8_t *d_u_mask = nullptr;
    float   *d_topk_w = nullptr, *d_u_rw = nullptr;
    uint32_t *d_h_nz = nullptr, *d_h_nz_t1 = nullptr;

    CK(cudaMalloc(&d_X, h_X.size() * sizeof(__half)));
    CK(cudaMalloc(&d_H_ref, M * TOP_K * N_mid * sizeof(__half)));
    CK(cudaMalloc(&d_H_sp,  M * TOP_K * N_mid * sizeof(__half)));
    CK(cudaMalloc(&d_H_t1,  TOP_K * N_mid * sizeof(__half)));
    CK(cudaMalloc(&d_topk_ids, M * TOP_K * sizeof(int32_t)));
    CK(cudaMalloc(&d_topk_w,   M * TOP_K * sizeof(float)));
    CK(cudaMalloc(&d_num_u, sizeof(int32_t)));
    CK(cudaMalloc(&d_u_exp, M * TOP_K * sizeof(int32_t)));
    CK(cudaMalloc(&d_u_mask, M * TOP_K * sizeof(uint8_t)));
    CK(cudaMalloc(&d_u_slot, M * TOP_K * M * sizeof(int32_t)));
    CK(cudaMalloc(&d_u_rw,   M * TOP_K * M * sizeof(float)));
    CK(cudaMalloc(&d_h_nz,   M * TOP_K * KG * sizeof(uint32_t)));
    CK(cudaMalloc(&d_h_nz_t1, TOP_K * KG * sizeof(uint32_t)));

    CK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_topk_ids, h_topk_ids.data(), M * TOP_K * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_topk_w,   h_topk_w.data(),   M * TOP_K * sizeof(float),   cudaMemcpyHostToDevice));

    build_moe_dedup_kernel<M><<<1, 32>>>(
        d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw, M);

    // Run Split-Plane W1 (c_conf = 1.0f -> 0.0000 KL EXACT, with d_n_mid_alive + d_h_nz_mask_out + PDL!)
    CK(cudaMemset(d_H_sp, 0x55, M * TOP_K * N_mid * sizeof(__half))); // poison buffer to verify tail zeroing!
    CK(cudaMemset(d_h_nz, 0xFF, M * TOP_K * KG * sizeof(uint32_t)));
    CK(launch_moe_w1_bitplane_v10_mask(
        d_w1_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_mask, d_u_slot,
        d_X, d_H_sp, M, M, N_mid, K_lat,
        1.0f, 0.0f, 0.0f, clamp_scale, nullptr, d_alive, nullptr, 0,
        /*split_plane_layout=*/true, d_n_alive, d_h_nz, /*enable_pdl=*/true));

    // Also test T=1 Split-Plane kernel with d_n_mid_alive + d_h_nz_mask_out + PDL
    CK(cudaMemset(d_H_t1, 0x55, TOP_K * N_mid * sizeof(__half)));
    CK(cudaMemset(d_h_nz_t1, 0xFF, TOP_K * KG * sizeof(uint32_t)));
    CK(launch_moe_w1_bitplane_v10_t1(
        d_w1_ptrs, d_s1_ptrs, d_topk_ids, d_X, d_H_t1,
        TOP_K, N_mid, K_lat, 1.0f, 0.0f, 0.0f, clamp_scale, nullptr, d_alive, nullptr, 0,
        /*split_plane_layout=*/true, d_n_alive, d_h_nz_t1, /*enable_pdl=*/true));
    CK(cudaDeviceSynchronize());

    // CPU exact MXFP4 reference
    std::vector<__half> h_H_sp(M * TOP_K * N_mid), h_H_t1(TOP_K * N_mid);
    std::vector<uint32_t> h_nz_out(M * TOP_K * KG), h_nz_t1(TOP_K * KG);
    CK(cudaMemcpy(h_H_sp.data(), d_H_sp, h_H_sp.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_H_t1.data(), d_H_t1, h_H_t1.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_nz_out.data(), d_h_nz, h_nz_out.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_nz_t1.data(), d_h_nz_t1, h_nz_t1.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    std::vector<float> ref_f(M * TOP_K * N_mid, 0.0f), got_f(M * TOP_K * N_mid, 0.0f);
    int mask_mismatches = 0, t1_mask_mismatches = 0;
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < TOP_K; ++k) {
            const int slot = m * TOP_K + k;
            const int e = h_topk_ids[slot];
            for (int r = 0; r < N_mid; ++r) {
                const bool alive = ((h_alive[e * KG + (r >> 5)] >> (r & 31)) & 1u) != 0u;
                float val_ref = 0.0f;
                if (alive) {
                    const uint8_t* w_row = &h_w1_raw[e * w1_exp_bytes + r * (K_lat / 2)];
                    const uint8_t* s_row = &h_s1[e * s1_exp_bytes + r * KB];
                    float acc = 0.0f;
                    for (int b = 0; b < KB; ++b) {
                        float sc = host_ue8m0(s_row[b]);
                        float bdot = 0.0f;
                        for (int j = 0; j < 16; ++j) {
                            uint8_t byte = w_row[b * 16 + j];
                            bdot += host_e2m1(byte & 0xFu) * __half2float(h_X[m * K_lat + b * 32 + 2 * j]);
                            bdot += host_e2m1(byte >> 4)   * __half2float(h_X[m * K_lat + b * 32 + 2 * j + 1]);
                        }
                        acc += bdot * sc;
                    }
                    val_ref = __half2float(__float2half_rn(host_clamped_relu2(acc, clamp_scale) * 0.25f));
                }
                const __half hv = h_H_sp[slot * N_mid + r];
                ref_f[slot * N_mid + r] = val_ref;
                got_f[slot * N_mid + r] = __half2float(hv);

                const bool nz_actual = ((*reinterpret_cast<const uint16_t*>(&hv) & 0x7FFFu) != 0u);
                const bool nz_bit = ((h_nz_out[slot * KG + (r >> 5)] >> (r & 31)) & 1u) != 0u;
                if (nz_actual != nz_bit) ++mask_mismatches;

                if (m == 0) {
                    const __half hv1 = h_H_t1[slot * N_mid + r];
                    const bool nz1_actual = ((*reinterpret_cast<const uint16_t*>(&hv1) & 0x7FFFu) != 0u);
                    const bool nz1_bit = ((h_nz_t1[slot * KG + (r >> 5)] >> (r & 31)) & 1u) != 0u;
                    if (nz1_actual != nz1_bit) ++t1_mask_mismatches;
                }
            }
        }
    }
    double max_err = 0.0;
    double cos_w1 = cosine_sim(ref_f, got_f, &max_err);
    printf("  [W1 Split-Plane M=5 c=1.0 + n_mid_alive + PDL] cos=%.8f max_abs_err=%.6f mask_mismatches=%d t1_mask_mismatches=%d\n",
           cos_w1, max_err, mask_mismatches, t1_mask_mismatches);
    if (cos_w1 < 0.999999 || mask_mismatches != 0 || t1_mask_mismatches != 0) {
        printf("  [FAIL] W1 Split-Plane accuracy or 1-bit mask check failed!\n");
        return false;
    }

    // 1b. Test permute_moe_layer_v10 ON Split-Plane W1 + W2_col + S2ColS2 (0.0000 KL end-to-end equivalence!)
    S2ColS2Table s2_tbl{};
    build_s2_col_s2_host(h_s2_row, E, K_lat, KG, s2_tbl);

    float *d_out_before = nullptr, *d_out_after = nullptr;
    CK(cudaMalloc(&d_out_before, M * K_lat * sizeof(float)));
    CK(cudaMalloc(&d_out_after,  M * K_lat * sizeof(float)));

    CK((launch_moe_w2_sparse_v10_m4_12_mask<__half, M>(
        d_w2, s2_tbl, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw,
        d_H_sp, d_out_before, M, K_lat, N_mid, 0.0f, 4.0f, true, 0, 0, d_h_nz, true, false)));
    CK(cudaDeviceSynchronize());

    std::vector<float> exp_freq(E), h_w2_diag(E * N_mid);
    for (int e = 0; e < E; ++e) {
        exp_freq[e] = static_cast<float>((e * 17 + 5) % E);
        for (int r = 0; r < N_mid; ++r) {
            bool al = ((h_alive[e * KG + (r >> 5)] >> (r & 31)) & 1u) != 0u;
            h_w2_diag[e * N_mid + r] = al ? (1.0f + static_cast<float>((r * 31 + e) % 97)) : 0.0f;
        }
    }
    MoeLayerPermuteDesc pdesc{};
    pdesc.exp_w1_slab          = d_w1;
    pdesc.exp_s1_slab          = d_s1;
    pdesc.exp_w2_slab          = d_w2;
    pdesc.s2_col_s2            = &s2_tbl;
    pdesc.w1_alive_mask        = d_alive;
    pdesc.E                    = E;
    pdesc.N_mid                = N_mid;
    pdesc.K_lat                = K_lat;
    pdesc.w2_is_col_major      = true;
    pdesc.w1_is_split_bitplane = true;

    MoePermutationV10 perm{};
    CK(permute_moe_layer_v10(pdesc, exp_freq.data(), h_w2_diag.data(), true, &perm));
    CK(build_n_mid_alive_from_mask_v10(d_alive, d_n_alive, E, N_mid));

    // Remap topk_ids through inv_perm_e
    std::vector<int32_t> h_topk_perm(M * TOP_K);
    for (int i = 0; i < M * TOP_K; ++i) h_topk_perm[i] = perm.inv_perm_e[h_topk_ids[i]];
    CK(cudaMemcpy(d_topk_ids, h_topk_perm.data(), M * TOP_K * sizeof(int32_t), cudaMemcpyHostToDevice));
    build_moe_dedup_kernel<M><<<1, 32>>>(
        d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw, M);

    CK(launch_moe_w1_bitplane_v10_mask(
        d_w1_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_mask, d_u_slot,
        d_X, d_H_sp, M, M, N_mid, K_lat,
        1.0f, 0.0f, 0.0f, clamp_scale, nullptr, d_alive, nullptr, 0,
        true, d_n_alive, d_h_nz, true));
    CK((launch_moe_w2_sparse_v10_m4_12_mask<__half, M>(
        d_w2, s2_tbl, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw,
        d_H_sp, d_out_after, M, K_lat, N_mid, 0.0f, 4.0f, true, 0, 0, d_h_nz, true, false)));
    CK(cudaDeviceSynchronize());

    std::vector<float> h_ob(M * K_lat), h_oa(M * K_lat);
    CK(cudaMemcpy(h_ob.data(), d_out_before, h_ob.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_oa.data(), d_out_after,  h_oa.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double perm_err = 0.0;
    double perm_cos = cosine_sim(h_ob, h_oa, &perm_err);
    printf("  [permute_moe_layer_v10 on Split-Plane W1 + W2 + S2ColS2] cos=%.8f max_abs_err=%.6f\n",
           perm_cos, perm_err);
    if (perm_cos < 0.999999) {
        printf("  [FAIL] permute_moe_layer_v10 Split-Plane equivalence failed!\n");
        return false;
    }

    free_s2_col_s2(s2_tbl);
    cudaFree(d_w1); cudaFree(d_w1_chk); cudaFree(d_s1); cudaFree(d_w2); cudaFree(d_alive); cudaFree(d_n_alive);
    cudaFree(d_w1_ptrs); cudaFree(d_s1_ptrs); cudaFree(d_X); cudaFree(d_H_ref); cudaFree(d_H_sp); cudaFree(d_H_t1);
    cudaFree(d_topk_ids); cudaFree(d_topk_w); cudaFree(d_num_u); cudaFree(d_u_exp); cudaFree(d_u_mask);
    cudaFree(d_u_slot); cudaFree(d_u_rw); cudaFree(d_h_nz); cudaFree(d_h_nz_t1);
    cudaFree(d_out_before); cudaFree(d_out_after);
    printf("  [PASS] TEST 1 ALL CHECKS PASSED!\n");
    return true;
}

// ============================================================================
// TEST 2: Sparse W2 Correctness (Batched-kg4 U128_SMEM, Dynamic SK, __hfma2 vs
//         FP32, 1-Bit Mask vs Scan, Mask-Dedup & List-Dedup, M=4,5,8,12)
// ============================================================================
static bool test_sparse_w2_correctness() {
    printf("\n=== TEST 2: Sparse W2 Wave 5A Correctness (M=4, 5, 8, 12; HFMA2 vs FP32; 1-Bit Mask; PDL) ===\n");
    constexpr int E = 64;
    constexpr int N_mid = 4096;
    constexpr int D_lat = 768;
    constexpr int KG = N_mid / 32;
    constexpr int TOP_K = 10;

    std::mt19937 rng(123);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::uniform_real_distribution<float> act_dist(0.05f, 8.0f); // realistic post-relu2*0.25 magnitudes

    const size_t w2_exp_bytes = static_cast<size_t>(N_mid) * (D_lat / 2);
    std::vector<uint8_t> h_w2_col(E * w2_exp_bytes);
    std::vector<uint8_t> h_s2_row(static_cast<size_t>(E) * D_lat * KG);
    for (auto& b : h_w2_col) b = static_cast<uint8_t>(byte_dist(rng));
    for (int e = 0; e < E; ++e) {
        for (int d = 0; d < D_lat; ++d) {
            uint8_t base = static_cast<uint8_t>(120 + (d % 4));
            bool is_out = (d % 48 == 0);
            for (int kg = 0; kg < KG; ++kg) {
                h_s2_row[(static_cast<size_t>(e) * D_lat + d) * KG + kg] =
                    is_out ? static_cast<uint8_t>(118 + (kg % 9)) : static_cast<uint8_t>(base + (kg & 3));
            }
        }
    }

    uint8_t* d_w2 = nullptr;
    CK(cudaMalloc(&d_w2, h_w2_col.size()));
    CK(cudaMemcpy(d_w2, h_w2_col.data(), h_w2_col.size(), cudaMemcpyHostToDevice));
    S2ColS2Table s2_tbl{};
    build_s2_col_s2_host(h_s2_row, E, D_lat, KG, s2_tbl);

    const int Ms[4] = {4, 5, 8, 12};
    for (int mi = 0; mi < 4; ++mi) {
        const int M = Ms[mi];
        std::vector<int32_t> h_topk_ids(M * TOP_K);
        std::vector<float>   h_topk_w(M * TOP_K);
        for (int m = 0; m < M; ++m) {
            std::vector<int> perm(E);
            std::iota(perm.begin(), perm.end(), 0);
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int k = 0; k < TOP_K; ++k) {
                h_topk_ids[m * TOP_K + k] = perm[k];
                h_topk_w[m * TOP_K + k]   = 0.1f + 0.05f * k;
            }
        }
        std::vector<__half>   h_H(M * TOP_K * N_mid, __float2half_rn(0.0f));
        std::vector<uint32_t> h_nz(M * TOP_K * KG, 0u);
        for (int s = 0; s < M * TOP_K; ++s) {
            for (int r = 0; r < N_mid; ++r) {
                if (u01(rng) < 0.18f) {
                    __half hv = __float2half_rn(act_dist(rng));
                    h_H[s * N_mid + r] = hv;
                    h_nz[s * KG + (r >> 5)] |= (1u << (r & 31));
                }
            }
        }

        // Exact CPU FP32 reference
        std::vector<float> h_ref(M * D_lat, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < TOP_K; ++k) {
                const int slot = m * TOP_K + k;
                const int e = h_topk_ids[slot];
                const float rw = h_topk_w[slot] * 4.0f;
                for (int r = 0; r < N_mid; ++r) {
                    float a = __half2float(h_H[slot * N_mid + r]);
                    if (a <= 0.0f) continue;
                    const int kg = r >> 5;
                    const uint8_t* wrow = &h_w2_col[e * w2_exp_bytes + r * (D_lat / 2)];
                    for (int d = 0; d < D_lat; ++d) {
                        uint8_t byte = wrow[d >> 1];
                        float wv = host_e2m1((d & 1) ? (byte >> 4) : (byte & 0xFu));
                        float sc = host_ue8m0(h_s2_row[(static_cast<size_t>(e) * D_lat + d) * KG + kg]);
                        h_ref[m * D_lat + d] += a * wv * sc * rw;
                    }
                }
            }
        }

        __half* d_H = nullptr;
        uint32_t* d_nz = nullptr;
        int32_t *d_ids = nullptr, *d_nu = nullptr, *d_ue = nullptr, *d_uc = nullptr, *d_ut = nullptr, *d_us = nullptr;
        uint8_t *d_um = nullptr;
        float *d_tw = nullptr, *d_urw = nullptr, *d_out_fp32 = nullptr, *d_out_hfma2 = nullptr, *d_out_nomask = nullptr;

        CK(cudaMalloc(&d_H, h_H.size() * sizeof(__half)));
        CK(cudaMalloc(&d_nz, h_nz.size() * sizeof(uint32_t)));
        CK(cudaMalloc(&d_ids, M * TOP_K * sizeof(int32_t)));
        CK(cudaMalloc(&d_tw,  M * TOP_K * sizeof(float)));
        CK(cudaMalloc(&d_nu,  sizeof(int32_t)));
        CK(cudaMalloc(&d_ue,  160 * sizeof(int32_t)));
        CK(cudaMalloc(&d_um,  160 * sizeof(uint8_t)));
        CK(cudaMalloc(&d_uc,  160 * sizeof(int32_t)));
        CK(cudaMalloc(&d_ut,  160 * 16 * sizeof(int32_t)));
        CK(cudaMalloc(&d_us,  160 * 16 * sizeof(int32_t)));
        CK(cudaMalloc(&d_urw, 160 * 16 * sizeof(float)));
        CK(cudaMalloc(&d_out_fp32,   M * D_lat * sizeof(float)));
        CK(cudaMalloc(&d_out_hfma2,  M * D_lat * sizeof(float)));
        CK(cudaMalloc(&d_out_nomask, M * D_lat * sizeof(float)));

        CK(cudaMemcpy(d_H, h_H.data(), h_H.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_nz, h_nz.data(), h_nz.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ids, h_topk_ids.data(), M * TOP_K * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tw,  h_topk_w.data(),   M * TOP_K * sizeof(float),   cudaMemcpyHostToDevice));

        if (M <= 8) {
            build_moe_dedup_kernel<8><<<1, 32>>>(d_ids, d_tw, d_nu, d_ue, d_um, d_us, d_urw, M);
            CK((launch_moe_w2_sparse_v10_m4_12_mask<__half, 8, true>(
                d_w2, s2_tbl, d_nu, d_ue, d_um, d_us, d_urw, d_H, d_out_fp32,
                M, D_lat, N_mid, 0.0f, 4.0f, true, 0, 0, d_nz, true, /*use_hfma2=*/false)));
            CK((launch_moe_w2_sparse_v10_m4_12_mask<__half, 8, true>(
                d_w2, s2_tbl, d_nu, d_ue, d_um, d_us, d_urw, d_H, d_out_hfma2,
                M, D_lat, N_mid, 0.0f, 4.0f, true, 0, 0, d_nz, true, /*use_hfma2=*/true)));
            CK((launch_moe_w2_sparse_v10_m4_12_mask<__half, 8, true>(
                d_w2, s2_tbl, d_nu, d_ue, d_um, d_us, d_urw, d_H, d_out_nomask,
                M, D_lat, N_mid, 0.0f, 4.0f, true, 0, 0, nullptr, true, /*use_hfma2=*/false)));
        } else {
            build_moe_dedup_m16_kernel<<<1, 32>>>(d_ids, d_tw, d_nu, d_ue, d_uc, d_ut, d_us, d_urw, M, 16);
            CK((launch_moe_w2_sparse_v10_m4_12_list<__half, true>(
                d_w2, s2_tbl, d_nu, d_ue, d_uc, d_ut, d_us, d_urw, d_H, d_out_fp32,
                M, 16, D_lat, N_mid, 0.0f, 4.0f, true, 0, 0, d_nz, true, /*use_hfma2=*/false)));
            CK((launch_moe_w2_sparse_v10_m4_12_list<__half, true>(
                d_w2, s2_tbl, d_nu, d_ue, d_uc, d_ut, d_us, d_urw, d_H, d_out_hfma2,
                M, 16, D_lat, N_mid, 0.0f, 4.0f, true, 0, 0, d_nz, true, /*use_hfma2=*/true)));
            CK((launch_moe_w2_sparse_v10_m4_12_list<__half, true>(
                d_w2, s2_tbl, d_nu, d_ue, d_uc, d_ut, d_us, d_urw, d_H, d_out_nomask,
                M, 16, D_lat, N_mid, 0.0f, 4.0f, true, 0, 0, nullptr, true, /*use_hfma2=*/false)));
        }
        CK(cudaDeviceSynchronize());

        std::vector<float> o_fp32(M * D_lat), o_hfma2(M * D_lat), o_nomask(M * D_lat);
        CK(cudaMemcpy(o_fp32.data(),   d_out_fp32,   o_fp32.size() * sizeof(float),   cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o_hfma2.data(),  d_out_hfma2,  o_hfma2.size() * sizeof(float),  cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o_nomask.data(), d_out_nomask, o_nomask.size() * sizeof(float), cudaMemcpyDeviceToHost));

        double e_fp32 = 0, e_hfma2 = 0, e_maskdiff = 0;
        double c_fp32     = cosine_sim(h_ref, o_fp32, &e_fp32);
        double c_hfma2    = cosine_sim(h_ref, o_hfma2, &e_hfma2);
        double c_maskdiff = cosine_sim(o_fp32, o_nomask, &e_maskdiff);
        printf("  M=%2d (%s): FP32 cos=%.8f (max_err=%.5f) | HFMA2 cos=%.8f (max_err=%.5f) | mask_vs_scan cos=%.8f (max_err=%.6f)\n",
               M, (M <= 8 ? "mask" : "list"), c_fp32, e_fp32, c_hfma2, e_hfma2, c_maskdiff, e_maskdiff);

        cudaFree(d_H); cudaFree(d_nz); cudaFree(d_ids); cudaFree(d_tw); cudaFree(d_nu);
        cudaFree(d_ue); cudaFree(d_um); cudaFree(d_uc); cudaFree(d_ut); cudaFree(d_us);
        cudaFree(d_urw); cudaFree(d_out_fp32); cudaFree(d_out_hfma2); cudaFree(d_out_nomask);

        if (c_fp32 < 0.999999 || c_hfma2 < 0.999999 || c_maskdiff < 0.9999999) {
            printf("  [FAIL] W2 accuracy below 0.999999!\n");
            free_s2_col_s2(s2_tbl);
            cudaFree(d_w2);
            return false;
        }
    }
    free_s2_col_s2(s2_tbl);
    cudaFree(d_w2);
    printf("  [PASS] TEST 2 ALL CHECKS PASSED!\n");
    return true;
}

// ============================================================================
// TEST 3: Router (96+96=192 CTAs) + Fused TopK10+Dedup + High-Occ Latent Up + PDL
// ============================================================================
static bool test_router_dedup_and_lat_up() {
    printf("\n=== TEST 3: Router (96+96=192 CTAs) + Fused TopK10+Dedup + Latent Up (NW=4,6) + PDL ===\n");
    constexpr int N_gate = 512, N_down = 768, K_model = 3072;
    constexpr int N_up = 3072, K_lat = 768;

    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::uniform_int_distribution<int> fp8_dist(0, 255);
    std::uniform_int_distribution<int> sc_dist(121, 125);

    std::vector<__nv_bfloat16> h_W_gate(N_gate * K_model);
    std::vector<uint8_t> h_W_down(N_down * K_model), h_S_down(N_down * (K_model / 32));
    std::vector<uint8_t> h_W_up(N_up * K_lat), h_S_up(N_up * (K_lat / 32));
    std::vector<float>   h_bias(N_gate);
    std::vector<__nv_bfloat16> h_norm_w(K_lat);

    for (auto& v : h_W_gate) v = __float2bfloat16_rn(nd(rng));
    for (auto& b : h_W_down) { uint8_t x = static_cast<uint8_t>(fp8_dist(rng)); if ((x & 0x7Fu) == 0x7Fu) x = 0; b = x; }
    for (auto& s : h_S_down) s = static_cast<uint8_t>(sc_dist(rng));
    for (auto& b : h_W_up)   { uint8_t x = static_cast<uint8_t>(fp8_dist(rng)); if ((x & 0x7Fu) == 0x7Fu) x = 0; b = x; }
    for (auto& s : h_S_up)   s = static_cast<uint8_t>(sc_dist(rng));
    for (auto& b : h_bias)   b = nd(rng) * 0.2f;
    for (auto& w : h_norm_w) w = __float2bfloat16_rn(1.0f + nd(rng) * 0.2f);

    __nv_bfloat16 *d_W_gate = nullptr, *d_norm_w = nullptr;
    uint8_t *d_W_down = nullptr, *d_S_down = nullptr, *d_W_up = nullptr, *d_S_up = nullptr;
    float *d_bias = nullptr;
    CK(cudaMalloc(&d_W_gate, h_W_gate.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_W_down, h_W_down.size()));
    CK(cudaMalloc(&d_S_down, h_S_down.size()));
    CK(cudaMalloc(&d_W_up,   h_W_up.size()));
    CK(cudaMalloc(&d_S_up,   h_S_up.size()));
    CK(cudaMalloc(&d_bias,   h_bias.size() * sizeof(float)));
    CK(cudaMalloc(&d_norm_w, h_norm_w.size() * sizeof(__nv_bfloat16)));

    CK(cudaMemcpy(d_W_gate, h_W_gate.data(), h_W_gate.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_W_down, h_W_down.data(), h_W_down.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_S_down, h_S_down.data(), h_S_down.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_W_up,   h_W_up.data(),   h_W_up.size(),   cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_S_up,   h_S_up.data(),   h_S_up.size(),   cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bias,   h_bias.data(),   h_bias.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_norm_w, h_norm_w.data(), h_norm_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    const int Ms[4] = {1, 4, 5, 12};
    for (int mi = 0; mi < 4; ++mi) {
        const int M = Ms[mi];
        std::vector<__nv_bfloat16> h_X(M * K_model);
        std::vector<float> h_X_lat(M * K_lat);
        for (auto& v : h_X)     v = __float2bfloat16_rn(nd(rng));
        for (auto& v : h_X_lat) v = nd(rng) * 2.0f;

        __nv_bfloat16 *d_X = nullptr, *d_Yd_ref = nullptr, *d_Yd_new = nullptr;
        __nv_bfloat16 *d_Yup2 = nullptr, *d_Yup4 = nullptr, *d_Yup42 = nullptr, *d_Yup6 = nullptr;
        __half *d_Yh_ref = nullptr, *d_Yh_new = nullptr;
        float *d_Yg_ref = nullptr, *d_Yg_new = nullptr, *d_X_lat = nullptr;
        int32_t *d_ids_ref = nullptr, *d_ids_new = nullptr, *d_done = nullptr;
        float *d_w_ref = nullptr, *d_w_new = nullptr;
        int32_t *d_nu_r = nullptr, *d_ue_r = nullptr, *d_uc_r = nullptr, *d_ut_r = nullptr, *d_us_r = nullptr;
        int32_t *d_nu_n = nullptr, *d_ue_n = nullptr, *d_uc_n = nullptr, *d_ut_n = nullptr, *d_us_n = nullptr;
        uint8_t *d_um_r = nullptr, *d_um_n = nullptr;
        float *d_urw_r = nullptr, *d_urw_n = nullptr;

        CK(cudaMalloc(&d_X, h_X.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_X_lat, h_X_lat.size() * sizeof(float)));
        CK(cudaMalloc(&d_Yg_ref, M * N_gate * sizeof(float)));
        CK(cudaMalloc(&d_Yg_new, M * N_gate * sizeof(float)));
        CK(cudaMalloc(&d_Yd_ref, M * N_down * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_Yd_new, M * N_down * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_Yh_ref, M * N_down * sizeof(__half)));
        CK(cudaMalloc(&d_Yh_new, M * N_down * sizeof(__half)));
        CK(cudaMalloc(&d_ids_ref, M * 10 * sizeof(int32_t)));
        CK(cudaMalloc(&d_ids_new, M * 10 * sizeof(int32_t)));
        CK(cudaMalloc(&d_w_ref, M * 10 * sizeof(float)));
        CK(cudaMalloc(&d_w_new, M * 10 * sizeof(float)));
        CK(cudaMalloc(&d_done, sizeof(int32_t)));
        CK(cudaMemset(d_done, 0, sizeof(int32_t)));

        CK(cudaMalloc(&d_nu_r, sizeof(int32_t))); CK(cudaMalloc(&d_nu_n, sizeof(int32_t)));
        CK(cudaMalloc(&d_ue_r, 160 * sizeof(int32_t))); CK(cudaMalloc(&d_ue_n, 160 * sizeof(int32_t)));
        CK(cudaMalloc(&d_um_r, 160)); CK(cudaMalloc(&d_um_n, 160));
        CK(cudaMalloc(&d_uc_r, 160 * sizeof(int32_t))); CK(cudaMalloc(&d_uc_n, 160 * sizeof(int32_t)));
        CK(cudaMalloc(&d_ut_r, 160 * 16 * sizeof(int32_t))); CK(cudaMalloc(&d_ut_n, 160 * 16 * sizeof(int32_t)));
        CK(cudaMalloc(&d_us_r, 160 * 16 * sizeof(int32_t))); CK(cudaMalloc(&d_us_n, 160 * 16 * sizeof(int32_t)));
        CK(cudaMalloc(&d_urw_r, 160 * 16 * sizeof(float))); CK(cudaMalloc(&d_urw_n, 160 * 16 * sizeof(float)));

        CK(cudaMalloc(&d_Yup2,  M * N_up * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_Yup4,  M * N_up * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_Yup42, M * N_up * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_Yup6,  M * N_up * sizeof(__nv_bfloat16)));

        CK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_X_lat, h_X_lat.data(), h_X_lat.size() * sizeof(float), cudaMemcpyHostToDevice));

        // Reference: non-fused dedup path
        launch_fused_moe_router_and_latent_down_v10<false, 4>(
            d_W_gate, nullptr, d_W_down, d_S_down, d_X, d_bias,
            d_Yg_ref, d_Yd_ref, d_Yh_ref, d_ids_ref, d_w_ref, d_done,
            M, N_gate, N_down, K_model, 3.16f, true, false, false, 0);
        if (M <= 8) {
            build_moe_dedup_kernel<8><<<1, 32>>>(d_ids_ref, d_w_ref, d_nu_r, d_ue_r, d_um_r, d_us_r, d_urw_r, M);
        } else {
            build_moe_dedup_m16_kernel<<<1, 32>>>(d_ids_ref, d_w_ref, d_nu_r, d_ue_r, d_uc_r, d_ut_r, d_us_r, d_urw_r, M, 16);
        }

        // Wave 5A Fused Router + Down (96+96=192) + Fused TopK10+Dedup + REAL PDL!
        if (M <= 8) {
            launch_fused_moe_router_latent_down_and_dedup_v10_mask<false, 8, 4>(
                d_W_gate, nullptr, d_W_down, d_S_down, d_X, d_bias,
                d_Yg_new, d_Yd_new, d_Yh_new, d_ids_new, d_w_new,
                d_nu_n, d_ue_n, d_um_n, d_us_n, d_urw_n,
                M, N_gate, N_down, K_model, 3.16f, false, true, 0);
        } else {
            launch_fused_moe_router_latent_down_and_dedup_v10_list<false, 4>(
                d_W_gate, nullptr, d_W_down, d_S_down, d_X, d_bias,
                d_Yg_new, d_Yd_new, d_Yh_new, d_ids_new, d_w_new,
                d_nu_n, d_ue_n, d_uc_n, d_ut_n, d_us_n, d_urw_n,
                M, 16, N_gate, N_down, K_model, 3.16f, false, true, 0);
        }

        // Latent RMSNorm + FP8 Up: compare NW=2 vs NW=4(1x4) vs NW=4(2x2) vs NW=6(2x3)
        launch_fused_lat_rmsnorm_up_fp8_v10<2, 1>(d_W_up, d_S_up, d_X_lat, d_norm_w, d_Yup2,  M, N_up, K_lat, 1e-5f, false, 0);
        launch_fused_lat_rmsnorm_up_fp8_v10<4, 4>(d_W_up, d_S_up, d_X_lat, d_norm_w, d_Yup4,  M, N_up, K_lat, 1e-5f, true,  0);
        launch_fused_lat_rmsnorm_up_fp8_v10<4, 2>(d_W_up, d_S_up, d_X_lat, d_norm_w, d_Yup42, M, N_up, K_lat, 1e-5f, true,  0);
        launch_fused_lat_rmsnorm_up_fp8_v10<6, 3>(d_W_up, d_S_up, d_X_lat, d_norm_w, d_Yup6,  M, N_up, K_lat, 1e-5f, true,  0);
        CK(cudaDeviceSynchronize());

        // Verify Gate vs CPU FP32 reference!
        std::vector<float> h_Yg_cpu(M * N_gate, 0.0f), h_Yg_n(M * N_gate);
        CK(cudaMemcpy(h_Yg_n.data(), d_Yg_new, h_Yg_n.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N_gate; ++n) {
                float s = 0.0f;
                for (int k = 0; k < K_model; ++k) {
                    s += __bfloat162float(h_X[m * K_model + k]) * __bfloat162float(h_W_gate[n * K_model + k]);
                }
                h_Yg_cpu[m * N_gate + n] = s;
            }
        }
        double g_err = 0.0;
        double g_cos = cosine_sim(h_Yg_cpu, h_Yg_n, &g_err);

        // Verify exact TopK10 + Dedup match!
        std::vector<int32_t> id_r(M * 10), id_n(M * 10);
        int32_t nu_r = 0, nu_n = 0;
        CK(cudaMemcpy(id_r.data(), d_ids_ref, M * 10 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(id_n.data(), d_ids_new, M * 10 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&nu_r, d_nu_r, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&nu_n, d_nu_n, sizeof(int32_t), cudaMemcpyDeviceToHost));
        int dedup_diff = (nu_r != nu_n) ? 1 : 0;
        for (int i = 0; i < M * 10; ++i) if (id_r[i] != id_n[i]) ++dedup_diff;
        std::vector<int32_t> ue_r(nu_r), ue_n(nu_n);
        if (nu_r == nu_n && nu_r > 0) {
            CK(cudaMemcpy(ue_r.data(), d_ue_r, nu_r * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ue_n.data(), d_ue_n, nu_n * sizeof(int32_t), cudaMemcpyDeviceToHost));
            for (int u = 0; u < nu_r; ++u) if (ue_r[u] != ue_n[u]) ++dedup_diff;
            if (M <= 8) {
                std::vector<uint8_t> um_r(nu_r), um_n(nu_n);
                CK(cudaMemcpy(um_r.data(), d_um_r, nu_r, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(um_n.data(), d_um_n, nu_n, cudaMemcpyDeviceToHost));
                for (int u = 0; u < nu_r; ++u) if (um_r[u] != um_n[u]) ++dedup_diff;
            } else {
                std::vector<int32_t> uc_r(nu_r), uc_n(nu_n);
                CK(cudaMemcpy(uc_r.data(), d_uc_r, nu_r * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(uc_n.data(), d_uc_n, nu_n * sizeof(int32_t), cudaMemcpyDeviceToHost));
                for (int u = 0; u < nu_r; ++u) if (uc_r[u] != uc_n[u]) ++dedup_diff;
            }
        }

        // Verify Latent Up NW=4(1x4), NW=4(2x2), NW=6(2x3) vs NW=2!
        auto read_bf16 = [&](__nv_bfloat16* p) {
            std::vector<__nv_bfloat16> tmp(M * N_up);
            CK(cudaMemcpy(tmp.data(), p, tmp.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            std::vector<float> out(M * N_up);
            for (size_t i = 0; i < tmp.size(); ++i) out[i] = __bfloat162float(tmp[i]);
            return out;
        };
        auto u2 = read_bf16(d_Yup2), u4 = read_bf16(d_Yup4), u42 = read_bf16(d_Yup42), u6 = read_bf16(d_Yup6);
        double c4 = cosine_sim(u2, u4), c42 = cosine_sim(u2, u42), c6 = cosine_sim(u2, u6);

        printf("  M=%2d: Gate_SK3 cos=%.8f (err=%.5f) | Dedup(U=%2d) diffs=%d | LatUp cos: NW4(1x4)=%.8f NW4(2x2)=%.8f NW6(2x3)=%.8f\n",
               M, g_cos, g_err, nu_n, dedup_diff, c4, c42, c6);

        cudaFree(d_X); cudaFree(d_X_lat); cudaFree(d_Yg_ref); cudaFree(d_Yg_new);
        cudaFree(d_Yd_ref); cudaFree(d_Yd_new); cudaFree(d_Yh_ref); cudaFree(d_Yh_new);
        cudaFree(d_ids_ref); cudaFree(d_ids_new); cudaFree(d_w_ref); cudaFree(d_w_new); cudaFree(d_done);
        cudaFree(d_nu_r); cudaFree(d_nu_n); cudaFree(d_ue_r); cudaFree(d_ue_n);
        cudaFree(d_um_r); cudaFree(d_um_n); cudaFree(d_uc_r); cudaFree(d_uc_n);
        cudaFree(d_ut_r); cudaFree(d_ut_n); cudaFree(d_us_r); cudaFree(d_us_n);
        cudaFree(d_urw_r); cudaFree(d_urw_n);
        cudaFree(d_Yup2); cudaFree(d_Yup4); cudaFree(d_Yup42); cudaFree(d_Yup6);

        if (g_cos < 0.99999 || dedup_diff != 0 || c4 < 0.999999 || c42 < 0.999999 || c6 < 0.999999) {
            printf("  [FAIL] Router/Dedup/LatUp verification failed at M=%d!\n", M);
            return false;
        }
    }

    cudaFree(d_W_gate); cudaFree(d_W_down); cudaFree(d_S_down);
    cudaFree(d_W_up); cudaFree(d_S_up); cudaFree(d_bias); cudaFree(d_norm_w);
    printf("  [PASS] TEST 3 ALL CHECKS PASSED!\n");
    return true;
}

// ============================================================================
// COLD-DRAM 28-LAYER BENCHMARK (M = 1, 4, 5, 8) — Safe < 1.8 GiB VRAM!
//   Uses rotating cold-DRAM weight rings (> 280 MiB W1, > 280 MiB W2,
//   > 160 MiB Gate/Down, > 70 MiB Up -> > 10x larger than 24 MiB GB10 L2!)
// ============================================================================
static void benchmark_cold_dram_28l() {
    printf("\n================================================================================\n");
    printf("COLD-DRAM 28-LAYER BENCHMARK ON REAL SPARK GB10 (sm_121a) — BEFORE vs AFTER\n");
    printf("================================================================================\n");

    constexpr int LAYERS  = 28;
    constexpr int E_SLAB  = 192; // 192 experts x 1.5 MiB = 288 MiB per slab (>12x 24 MiB L2 -> 100% cold DRAM!)
    constexpr int N_mid   = 4096;
    constexpr int K_lat   = 768;
    constexpr int D_model = 3072;
    constexpr int N_gate  = 512;
    constexpr int KG      = N_mid / 32; // 128
    constexpr int KB      = K_lat / 32; // 24
    constexpr int TOP_K   = 10;

    // 1. Allocate cold-DRAM slabs (total ~820 MiB VRAM << 55 GiB free!)
    const size_t w_exp_bytes  = static_cast<size_t>(N_mid) * (K_lat / 2); // 1.5 MiB
    const size_t s1_exp_bytes = static_cast<size_t>(N_mid) * KB;          // 96 KiB

    uint8_t *d_w1_inter = nullptr, *d_w1_split = nullptr, *d_s1 = nullptr, *d_w2 = nullptr;
    uint32_t *d_alive = nullptr;
    int32_t  *d_n_alive_full = nullptr, *d_n_alive_trim = nullptr;
    CK(cudaMalloc(&d_w1_inter, E_SLAB * w_exp_bytes)); // 288 MiB
    CK(cudaMalloc(&d_w1_split, E_SLAB * w_exp_bytes)); // 288 MiB
    CK(cudaMalloc(&d_s1,       E_SLAB * s1_exp_bytes)); // 18 MiB
    CK(cudaMalloc(&d_w2,       E_SLAB * w_exp_bytes)); // 288 MiB
    CK(cudaMalloc(&d_alive,    E_SLAB * KG * sizeof(uint32_t)));
    CK(cudaMalloc(&d_n_alive_full, E_SLAB * sizeof(int32_t)));
    CK(cudaMalloc(&d_n_alive_trim, E_SLAB * sizeof(int32_t)));

    // Fill with realistic random patterns
    std::mt19937 rng(2026);
    std::vector<uint8_t> one_exp(w_exp_bytes);
    for (size_t i = 0; i < one_exp.size(); ++i) one_exp[i] = static_cast<uint8_t>(rng() & 0xFFu);
    for (int e = 0; e < E_SLAB; ++e) {
        CK(cudaMemcpy(d_w1_inter + e * w_exp_bytes, one_exp.data(), w_exp_bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w2       + e * w_exp_bytes, one_exp.data(), w_exp_bytes, cudaMemcpyHostToDevice));
    }
    CK(cudaMemset(d_s1, 122, E_SLAB * s1_exp_bytes));
    CK(repack_w1_mxfp4_to_bitplane_v10(d_w1_inter, E_SLAB, N_mid, K_lat));
    CK(cudaMemcpy(d_w1_split, d_w1_inter, E_SLAB * w_exp_bytes, cudaMemcpyDeviceToDevice));
    CK(convert_w1_bitplane_to_split_bitplane_v10(d_w1_split, E_SLAB, N_mid, K_lat));

    std::vector<uint32_t> h_alive(E_SLAB * KG, 0xFFFFFFFFu);
    std::vector<int32_t> h_na_full(E_SLAB, N_mid), h_na_trim(E_SLAB, 3264); // 20.3% dead tail after permute_moe_layer_v10
    CK(cudaMemcpy(d_alive, h_alive.data(), h_alive.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_n_alive_full, h_na_full.data(), E_SLAB * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_n_alive_trim, h_na_trim.data(), E_SLAB * sizeof(int32_t), cudaMemcpyHostToDevice));

    std::vector<const uint8_t*> p_w1_i(E_SLAB), p_w1_s(E_SLAB), p_s1(E_SLAB);
    for (int e = 0; e < E_SLAB; ++e) {
        p_w1_i[e] = d_w1_inter + e * w_exp_bytes;
        p_w1_s[e] = d_w1_split + e * w_exp_bytes;
        p_s1[e]   = d_s1       + e * s1_exp_bytes;
    }
    const uint8_t **d_w1_i_ptrs = nullptr, **d_w1_s_ptrs = nullptr, **d_s1_ptrs = nullptr;
    CK(cudaMalloc(&d_w1_i_ptrs, E_SLAB * sizeof(uint8_t*)));
    CK(cudaMalloc(&d_w1_s_ptrs, E_SLAB * sizeof(uint8_t*)));
    CK(cudaMalloc(&d_s1_ptrs,   E_SLAB * sizeof(uint8_t*)));
    CK(cudaMemcpy(d_w1_i_ptrs, p_w1_i.data(), E_SLAB * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w1_s_ptrs, p_w1_s.data(), E_SLAB * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_s1_ptrs,   p_s1.data(),   E_SLAB * sizeof(uint8_t*), cudaMemcpyHostToDevice));

    std::vector<uint8_t> h_s2_row(static_cast<size_t>(E_SLAB) * K_lat * KG, 122u);
    S2ColS2Table s2_tbl{};
    build_s2_col_s2_host(h_s2_row, E_SLAB, K_lat, KG, s2_tbl);

    // Cold-DRAM 28-layer Router/Down/Up slabs (28 * (3.15 + 2.43 + 2.43) = 224 MiB -> >9x L2!)
    const size_t gate_l = static_cast<size_t>(N_gate) * D_model;
    const size_t down_l = static_cast<size_t>(K_lat) * D_model;
    const size_t sdn_l  = static_cast<size_t>(K_lat) * (D_model / 32);
    const size_t up_l   = static_cast<size_t>(D_model) * K_lat;
    const size_t sup_l  = static_cast<size_t>(D_model) * (K_lat / 32);

    __nv_bfloat16 *d_W_gate = nullptr, *d_norm_w = nullptr;
    uint8_t *d_W_down = nullptr, *d_S_down = nullptr, *d_W_up = nullptr, *d_S_up = nullptr;
    float *d_bias = nullptr;
    CK(cudaMalloc(&d_W_gate, LAYERS * gate_l * sizeof(__nv_bfloat16))); // 88 MiB
    CK(cudaMalloc(&d_W_down, LAYERS * down_l));                         // 66 MiB
    CK(cudaMalloc(&d_S_down, LAYERS * sdn_l));
    CK(cudaMalloc(&d_W_up,   LAYERS * up_l));                           // 66 MiB
    CK(cudaMalloc(&d_S_up,   LAYERS * sup_l));
    CK(cudaMalloc(&d_bias,   LAYERS * N_gate * sizeof(float)));
    CK(cudaMalloc(&d_norm_w, LAYERS * K_lat * sizeof(__nv_bfloat16)));
    {
        // Populate realistic random zero-mean weights so E2E 28L routes diverse U~30 experts & produces realistic ~25% W1->W2 sparsity!
        std::normal_distribution<float> nd_w(0.0f, 0.08f);
        std::vector<__nv_bfloat16> one_gate(gate_l);
        for (size_t i = 0; i < gate_l; ++i) one_gate[i] = __float2bfloat16(nd_w(rng));
        std::vector<uint8_t> one_down(down_l);
        // Random signed E4M3 values in [-1.5, +1.5] (avoid NaN 0x7F/0xFF and huge exponents)
        for (size_t i = 0; i < down_l; ++i) {
            uint32_t r = rng();
            uint8_t sign = (r & 1u) << 7;
            uint8_t mag  = static_cast<uint8_t>(0x28u + ((r >> 1) & 0x17u)); // ~0.125..1.75
            one_down[i]  = sign | mag;
        }
        for (int l = 0; l < LAYERS; ++l) {
            CK(cudaMemcpy(d_W_gate + l * gate_l, one_gate.data(), gate_l * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_W_down + l * down_l, one_down.data(), down_l, cudaMemcpyHostToDevice));
        }
    }
    CK(cudaMemset(d_S_down, 121,  LAYERS * sdn_l));
    CK(cudaMemset(d_W_up,   0x38, LAYERS * up_l));
    CK(cudaMemset(d_S_up,   122,  LAYERS * sup_l));
    {
        // Bias-guided valid routing into [base_e .. base_e+47] (< E_SLAB) so E2E 28L routes realistic U~27..40 cold-DRAM experts!
        std::vector<float> h_b(LAYERS * N_gate, -100.0f);
        for (int l = 0; l < LAYERS; ++l) {
            const int base_e = (l * 47) % (E_SLAB - 48);
            for (int e = 0; e < 48; ++e) {
                h_b[l * N_gate + base_e + e] = 0.0f;
            }
        }
        CK(cudaMemcpy(d_bias, h_b.data(), h_b.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    CK(cudaMemset(d_norm_w, 0x3F, LAYERS * K_lat * sizeof(__nv_bfloat16)));

    // L2 flusher buffer (48 MiB)
    uint8_t* d_flush = nullptr;
    CK(cudaMalloc(&d_flush, 48u * 1024u * 1024u));

    // Shared activations/outputs
    constexpr int MAX_M_BENCH = 8;
    __nv_bfloat16 *d_X_bf16 = nullptr, *d_Y_down_bf16 = nullptr, *d_Y_up = nullptr;
    __half *d_X_lat_h = nullptr, *d_H_mid = nullptr;
    float *d_Y_gate = nullptr, *d_out_lat = nullptr;
    int32_t *d_topk_ids = nullptr, *d_done = nullptr;
    float   *d_topk_w = nullptr;
    uint32_t *d_h_nz = nullptr;

    CK(cudaMalloc(&d_X_bf16,      MAX_M_BENCH * D_model * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Y_down_bf16, MAX_M_BENCH * K_lat * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Y_up,        MAX_M_BENCH * D_model * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_X_lat_h,     MAX_M_BENCH * K_lat * sizeof(__half)));
    CK(cudaMalloc(&d_H_mid,       MAX_M_BENCH * TOP_K * N_mid * sizeof(__half)));
    CK(cudaMalloc(&d_Y_gate,      MAX_M_BENCH * N_gate * sizeof(float)));
    CK(cudaMalloc(&d_out_lat,     MAX_M_BENCH * K_lat * sizeof(float)));
    CK(cudaMalloc(&d_topk_ids,    LAYERS * MAX_M_BENCH * TOP_K * sizeof(int32_t)));
    CK(cudaMalloc(&d_topk_w,      LAYERS * MAX_M_BENCH * TOP_K * sizeof(float)));
    CK(cudaMalloc(&d_done,        sizeof(int32_t)));
    CK(cudaMalloc(&d_h_nz,        MAX_M_BENCH * TOP_K * KG * sizeof(uint32_t)));
    CK(cudaMemset(d_done, 0, sizeof(int32_t)));

    // Per-layer dedup tables (28 layers with rotating disjoint experts in [0..E_SLAB-1] -> 100% cold DRAM!)
    int32_t *d_nu_arr = nullptr, *d_ue_arr = nullptr, *d_us_arr = nullptr;
    uint8_t *d_um_arr = nullptr;
    float   *d_urw_arr = nullptr;
    CK(cudaMalloc(&d_nu_arr,  LAYERS * sizeof(int32_t)));
    CK(cudaMalloc(&d_ue_arr,  LAYERS * 80 * sizeof(int32_t)));
    CK(cudaMalloc(&d_um_arr,  LAYERS * 80 * sizeof(uint8_t)));
    CK(cudaMalloc(&d_us_arr,  LAYERS * 80 * 8 * sizeof(int32_t)));
    CK(cudaMalloc(&d_urw_arr, LAYERS * 80 * 8 * sizeof(float)));

    std::vector<__nv_bfloat16> h_X_bf16(MAX_M_BENCH * D_model);
    std::vector<__half> h_X_lat(MAX_M_BENCH * K_lat);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (auto& v : h_X_bf16) v = __float2bfloat16(nd(rng));
    for (auto& v : h_X_lat)  v = __float2half_rn(nd(rng));
    CK(cudaMemcpy(d_X_bf16,  h_X_bf16.data(), h_X_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_X_lat_h, h_X_lat.data(),  h_X_lat.size()  * sizeof(__half),        cudaMemcpyHostToDevice));

    // Realistic 18% active H_mid + exact 1-bit d_h_nz mask for W2 benchmarking
    std::vector<__half>   h_H_18(MAX_M_BENCH * TOP_K * N_mid, __float2half_rn(0.0f));
    std::vector<uint32_t> h_nz_18(MAX_M_BENCH * TOP_K * KG, 0u);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    for (int s = 0; s < MAX_M_BENCH * TOP_K; ++s) {
        for (int r = 0; r < N_mid; ++r) {
            if (u01(rng) < 0.18f) {
                h_H_18[s * N_mid + r] = __float2half_rn(0.5f + 4.0f * u01(rng));
                h_nz_18[s * KG + (r >> 5)] |= (1u << (r & 31));
            }
        }
    }
    CK(cudaMemcpy(d_H_mid, h_H_18.data(), h_H_18.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_h_nz, h_nz_18.data(), h_nz_18.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    auto time_ms = [&](auto&& fn, int warmup = 4, int iters = 12) -> double {
        for (int i = 0; i < warmup; ++i) fn();
        CK(cudaDeviceSynchronize());
        std::vector<float> samples;
        samples.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            CK(cudaMemsetAsync(d_flush, i & 0xFF, 48u * 1024u * 1024u));
            CK(cudaEventRecord(ev0));
            fn();
            CK(cudaEventRecord(ev1));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            samples.push_back(ms);
        }
        std::sort(samples.begin(), samples.end());
        return samples[iters / 2]; // median
    };

    const int bench_Ms[4] = {1, 4, 5, 8};
    for (int bi = 0; bi < 4; ++bi) {
        const int M = bench_Ms[bi];
        // Build realistic routing per layer matching NemoChonk:
        //   M=1 -> U=10; M=4 -> U~25; M=5 -> U~30 (65% cnt=1, 25% cnt=2, 10% cnt=3..4); M=8 -> U~44
        const int pool_per_layer = (M == 1) ? 10 : (M == 4 ? 38 : (M == 5 ? 46 : 64));
        int total_u_28l = 0;
        for (int l = 0; l < LAYERS; ++l) {
            const int base_e = (l * 47) % (E_SLAB - pool_per_layer);
            std::vector<int32_t> ids(M * TOP_K);
            std::vector<float>   ws(M * TOP_K, 0.316f);
            for (int m = 0; m < M; ++m) {
                std::vector<int> perm(pool_per_layer);
                std::iota(perm.begin(), perm.end(), 0);
                // Zipf-like bias so ~65% cnt=1, ~25% cnt=2, ~10% cnt=3..4
                std::shuffle(perm.begin(), perm.end(), rng);
                for (int k = 0; k < TOP_K; ++k) {
                    int idx_p = (k < 2) ? (k * 2 + (rng() % 5)) : perm[k];
                    idx_p %= pool_per_layer;
                    ids[m * TOP_K + k] = base_e + idx_p;
                }
                // ensure unique within token
                std::sort(ids.begin() + m * TOP_K, ids.begin() + (m + 1) * TOP_K);
                for (int k = 1; k < TOP_K; ++k) {
                    if (ids[m * TOP_K + k] <= ids[m * TOP_K + k - 1]) {
                        ids[m * TOP_K + k] = ids[m * TOP_K + k - 1] + 1;
                    }
                }
            }
            CK(cudaMemcpy(d_topk_ids + l * M * TOP_K, ids.data(), M * TOP_K * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_topk_w   + l * M * TOP_K, ws.data(),  M * TOP_K * sizeof(float),   cudaMemcpyHostToDevice));
            build_moe_dedup_kernel<8><<<1, 32>>>(
                d_topk_ids + l * M * TOP_K, d_topk_w + l * M * TOP_K,
                d_nu_arr + l, d_ue_arr + l * 80, d_um_arr + l * 80,
                d_us_arr + l * 80 * 8, d_urw_arr + l * 80 * 8, M);
        }
        CK(cudaDeviceSynchronize());
        std::vector<int32_t> h_nu(LAYERS);
        CK(cudaMemcpy(h_nu.data(), d_nu_arr, LAYERS * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int u : h_nu) total_u_28l += u;
        const double avg_u = static_cast<double>(total_u_28l) / LAYERS;

        printf("\n--- M = %d (28 layers, avg U = %.1f unique experts/layer) ---\n", M, avg_u);

        // ---- SUBSYSTEM 1: Sparse W2 (M >= 4) ----
        if (M >= 4) {
            CK(cudaMemcpy(d_H_mid, h_H_18.data(), h_H_18.size() * sizeof(__half), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_h_nz, h_nz_18.data(), h_nz_18.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

            double t_w2_before = time_ms([&]() {
                for (int l = 0; l < LAYERS; ++l) {
                    cudaMemsetAsync(d_out_lat, 0, M * K_lat * sizeof(float));
                    baseline_pre5a::moe_w2_pre5a_kernel<__half, true, 8, 8, true><<<192, 192>>>(
                        d_w2, make_s2_col_s2_view(s2_tbl),
                        d_nu_arr + l, d_ue_arr + l * 80, d_um_arr + l * 80, nullptr, nullptr,
                        d_us_arr + l * 80 * 8, d_urw_arr + l * 80 * 8,
                        d_H_mid, d_out_lat, 8, K_lat, N_mid, 0.0f, 4.0f);
                }
            });
            double t_w2_after_fp32 = time_ms([&]() {
                for (int l = 0; l < LAYERS; ++l) {
                    launch_moe_w2_sparse_v10_m4_12_mask<__half, 8, true>(
                        d_w2, s2_tbl, d_nu_arr + l, d_ue_arr + l * 80, d_um_arr + l * 80,
                        d_us_arr + l * 80 * 8, d_urw_arr + l * 80 * 8,
                        d_H_mid, d_out_lat, M, K_lat, N_mid, 0.0f, 4.0f, true, 0, 0, d_h_nz, true, false);
                }
            });
            double t_w2_after_hfma2 = time_ms([&]() {
                for (int l = 0; l < LAYERS; ++l) {
                    launch_moe_w2_sparse_v10_m4_12_mask<__half, 8, true>(
                        d_w2, s2_tbl, d_nu_arr + l, d_ue_arr + l * 80, d_um_arr + l * 80,
                        d_us_arr + l * 80 * 8, d_urw_arr + l * 80 * 8,
                        d_H_mid, d_out_lat, M, K_lat, N_mid, 0.0f, 4.0f, true, 0, 0, d_h_nz, true, true);
                }
            });
            double t_w2_after_nomask = time_ms([&]() {
                for (int l = 0; l < LAYERS; ++l) {
                    launch_moe_w2_sparse_v10_m4_12_mask<__half, 8, true>(
                        d_w2, s2_tbl, d_nu_arr + l, d_ue_arr + l * 80, d_um_arr + l * 80,
                        d_us_arr + l * 80 * 8, d_urw_arr + l * 80 * 8,
                        d_H_mid, d_out_lat, M, K_lat, N_mid, 0.0f, 4.0f, true, 0, 0, nullptr, true, true);
                }
            });
            double t_w2_after_u16 = time_ms([&]() {
                for (int l = 0; l < LAYERS; ++l) {
                    launch_moe_w2_sparse_v10_m4_12_mask<__half, 8, false>(
                        d_w2, s2_tbl, d_nu_arr + l, d_ue_arr + l * 80, d_um_arr + l * 80,
                        d_us_arr + l * 80 * 8, d_urw_arr + l * 80 * 8,
                        d_H_mid, d_out_lat, M, K_lat, N_mid, 0.0f, 4.0f, true, 0, 0, d_h_nz, true, true);
                }
            });
            double t_w2_after_sk8 = time_ms([&]() {
                for (int l = 0; l < LAYERS; ++l) {
                    launch_moe_w2_sparse_v10_m4_12_mask<__half, 8, true>(
                        d_w2, s2_tbl, d_nu_arr + l, d_ue_arr + l * 80, d_um_arr + l * 80,
                        d_us_arr + l * 80 * 8, d_urw_arr + l * 80 * 8,
                        d_H_mid, d_out_lat, M, K_lat, N_mid, 0.0f, 4.0f, true, 0, 8, d_h_nz, true, true);
                }
            });
            // Active W2 bytes across 28L: ~24-29% union-active across cnt=1..4 -> exact bytes read
            double union_act = (M == 4) ? 0.24 : (M == 5 ? 0.27 : 0.32);
            double w2_gb = static_cast<double>(total_u_28l) * (w_exp_bytes * union_act + 25344.0) / 1e9;
            printf("  [1. W2 Sparse]  BEFORE(SK8/bug): %6.3f ms (%5.1f GB/s) | AFTER(FP32+u128): %6.3f ms (%5.1f GB/s) | AFTER(HFMA2+u128): %6.3f ms (%5.1f GB/s, %+.3f ms) | (SK8: %6.3f ms | u16-4w: %6.3f ms | no-mask: %6.3f ms)\n",
                   t_w2_before, w2_gb / (t_w2_before * 1e-3),
                   t_w2_after_fp32, w2_gb / (t_w2_after_fp32 * 1e-3),
                   t_w2_after_hfma2, w2_gb / (t_w2_after_hfma2 * 1e-3),
                   t_w2_after_hfma2 - t_w2_before,
                   t_w2_after_sk8,
                   t_w2_after_u16,
                   t_w2_after_nomask);
        }

        // ---- SUBSYSTEM 2: Router + Latent Down + Dedup & Latent RMSNorm + Up ----
        if (M >= 4) {
            double t_rd_before = time_ms([&]() {
                for (int l = 0; l < LAYERS; ++l) {
                    baseline_pre5a::launch_router_down_pre5a<8>(
                        d_W_gate + l * gate_l, d_W_down + l * down_l, d_S_down + l * sdn_l,
                        d_X_bf16, d_bias + l * N_gate, d_Y_gate, d_Y_down_bf16, d_X_lat_h,
                        d_topk_ids + l * M * TOP_K, d_topk_w + l * M * TOP_K,
                        d_nu_arr + l, d_ue_arr + l * 80, d_um_arr + l * 80,
                        d_us_arr + l * 80 * 8, d_urw_arr + l * 80 * 8,
                        M, N_gate, K_lat, D_model, 3.16f, 0);
                }
            });
            double t_rd_after = time_ms([&]() {
                for (int l = 0; l < LAYERS; ++l) {
                    launch_fused_moe_router_latent_down_and_dedup_v10_mask<false, 8, 4>(
                        d_W_gate + l * gate_l, nullptr, d_W_down + l * down_l, d_S_down + l * sdn_l,
                        d_X_bf16, d_bias + l * N_gate, d_Y_gate, d_Y_down_bf16, d_X_lat_h,
                        d_topk_ids + l * M * TOP_K, d_topk_w + l * M * TOP_K,
                        d_nu_arr + l, d_ue_arr + l * 80, d_um_arr + l * 80,
                        d_us_arr + l * 80 * 8, d_urw_arr + l * 80 * 8,
                        M, N_gate, K_lat, D_model, 3.16f, false, true, 0);
                }
            });
            double t_rd_after_288 = time_ms([&]() {
                for (int l = 0; l < LAYERS; ++l) {
                    moe_v10_fast::launch_pdl_v10f(
                        true, dim3(192u + 96u), dim3(128u), 0u, 0,
                        moe_v10_fast::fused_moe_router_and_latent_down_v10_tc_kernel<false, true, 4, false, false, 3, false>,
                        static_cast<const void*>(d_W_gate + l * gate_l), static_cast<const uint8_t*>(nullptr),
                        d_W_down + l * down_l, d_S_down + l * sdn_l,
                        d_X_bf16, d_bias + l * N_gate, d_Y_gate, d_Y_down_bf16, d_X_lat_h,
                        d_topk_ids + l * M * TOP_K, d_topk_w + l * M * TOP_K, static_cast<int32_t*>(nullptr),
                        192, M, N_gate, K_lat, D_model, 3.16f, 1u);
                    launch_moe_router_topk10_and_dedup_v10_mask<8, 3>(
                        d_Y_gate, d_bias + l * N_gate, d_topk_ids + l * M * TOP_K, d_topk_w + l * M * TOP_K,
                        d_nu_arr + l, d_ue_arr + l * 80, d_um_arr + l * 80,
                        d_us_arr + l * 80 * 8, d_urw_arr + l * 80 * 8,
                        M, N_gate, 3.16f, false, true, 0);
                }
            });
            double rd_gb = LAYERS * (gate_l * 2.0 + down_l + sdn_l) / 1e9;
            printf("  [2A. Rtr+Dn+Dd] BEFORE(224/sep): %6.3f ms (%5.1f GB/s) | AFTER(192+fused+PDL): %6.3f ms (%5.1f GB/s, %+.3f ms) | AFTER(288/6cta): %6.3f ms (%5.1f GB/s, %+.3f ms)\n",
                   t_rd_before, rd_gb / (t_rd_before * 1e-3),
                   t_rd_after,  rd_gb / (t_rd_after  * 1e-3), t_rd_after - t_rd_before,
                   t_rd_after_288, rd_gb / (t_rd_after_288 * 1e-3), t_rd_after_288 - t_rd_before);

            double t_up_nw2 = time_ms([&]() {
                for (int l = 0; l < LAYERS; ++l)
                    launch_fused_lat_rmsnorm_up_fp8_v10<2, 1>(
                        d_W_up + l * up_l, d_S_up + l * sup_l, d_out_lat, d_norm_w + l * K_lat, d_Y_up,
                        M, D_model, K_lat, 1e-5f, false, 0);
            });
            double t_up_nw4 = time_ms([&]() {
                for (int l = 0; l < LAYERS; ++l)
                    launch_fused_lat_rmsnorm_up_fp8_v10<4, 4>(
                        d_W_up + l * up_l, d_S_up + l * sup_l, d_out_lat, d_norm_w + l * K_lat, d_Y_up,
                        M, D_model, K_lat, 1e-5f, true, 0);
            });
            double t_up_nw42 = time_ms([&]() {
                for (int l = 0; l < LAYERS; ++l)
                    launch_fused_lat_rmsnorm_up_fp8_v10<4, 2>(
                        d_W_up + l * up_l, d_S_up + l * sup_l, d_out_lat, d_norm_w + l * K_lat, d_Y_up,
                        M, D_model, K_lat, 1e-5f, true, 0);
            });
            double t_up_nw6 = time_ms([&]() {
                for (int l = 0; l < LAYERS; ++l)
                    launch_fused_lat_rmsnorm_up_fp8_v10<6, 3>(
                        d_W_up + l * up_l, d_S_up + l * sup_l, d_out_lat, d_norm_w + l * K_lat, d_Y_up,
                        M, D_model, K_lat, 1e-5f, true, 0);
            });
            double up_gb = LAYERS * (up_l + sup_l) / 1e9;
            printf("  [2B. LatRMS+Up] NW=2: %6.3f ms (%5.1f GB/s) | NW=4(1x4): %6.3f ms (%5.1f GB/s, %+.3f ms) | NW=4(2x2): %6.3f ms | NW=6(2x3): %6.3f ms\n",
                   t_up_nw2, up_gb / (t_up_nw2 * 1e-3),
                   t_up_nw4, up_gb / (t_up_nw4 * 1e-3), t_up_nw4 - t_up_nw2,
                   t_up_nw42, t_up_nw6);
        }

        // ---- SUBSYSTEM 3: Bit-Plane W1 (Interleaved BEFORE vs Split-Plane AFTER + n_mid_alive) ----
        // Restore clean Gaussian d_X_lat_h & realistic dedup tables (since 2A bench above overwrote them)
        CK(cudaMemcpy(d_X_lat_h, h_X_lat.data(), h_X_lat.size() * sizeof(__half), cudaMemcpyHostToDevice));
        for (int l = 0; l < LAYERS; ++l) {
            const int base_e = (l * 47) % (E_SLAB - pool_per_layer);
            std::vector<int32_t> ids(M * TOP_K);
            std::vector<float>   ws(M * TOP_K, 0.316f);
            for (int m = 0; m < M; ++m) {
                std::vector<int> perm(pool_per_layer);
                std::iota(perm.begin(), perm.end(), 0);
                std::shuffle(perm.begin(), perm.end(), rng);
                for (int k = 0; k < TOP_K; ++k) ids[m * TOP_K + k] = base_e + perm[k];
            }
            CK(cudaMemcpy(d_topk_ids + l * M * TOP_K, ids.data(), M * TOP_K * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_topk_w   + l * M * TOP_K, ws.data(),  M * TOP_K * sizeof(float),   cudaMemcpyHostToDevice));
            build_moe_dedup_kernel<8><<<1, 32>>>(
                d_topk_ids + l * M * TOP_K, d_topk_w + l * M * TOP_K,
                d_nu_arr + l, d_ue_arr + l * 80, d_um_arr + l * 80,
                d_us_arr + l * 80 * 8, d_urw_arr + l * 80 * 8, M);
        }
        CK(cudaDeviceSynchronize());

        // Use c_conf = 0.45f (conformal ~40% P2 skip) AND c_conf = 1.0f (0.0000 KL exact)
        double t_w1_inter = time_ms([&]() {
            for (int l = 0; l < LAYERS; ++l) {
                if (M == 1) {
                    launch_moe_w1_bitplane_v10_t1(
                        d_w1_i_ptrs, d_s1_ptrs, d_topk_ids + l * TOP_K, d_X_lat_h, d_H_mid,
                        TOP_K, N_mid, K_lat, 0.45f, 0.0f, 0.0f, 16.0f, nullptr, nullptr, nullptr, 0,
                        false, nullptr, nullptr, false);
                } else {
                    launch_moe_w1_bitplane_v10_mask(
                        d_w1_i_ptrs, d_s1_ptrs, d_nu_arr + l, d_ue_arr + l * 80, d_um_arr + l * 80,
                        d_us_arr + l * 80 * 8, d_X_lat_h, d_H_mid, M, 8, N_mid, K_lat,
                        0.45f, 0.0f, 0.0f, 16.0f, nullptr, nullptr, nullptr, 0,
                        false, nullptr, nullptr, false);
                }
            }
        });
        double t_w1_split = time_ms([&]() {
            for (int l = 0; l < LAYERS; ++l) {
                if (M == 1) {
                    launch_moe_w1_bitplane_v10_t1(
                        d_w1_s_ptrs, d_s1_ptrs, d_topk_ids + l * TOP_K, d_X_lat_h, d_H_mid,
                        TOP_K, N_mid, K_lat, 0.45f, 0.0f, 0.0f, 16.0f, nullptr, nullptr, nullptr, 0,
                        true, nullptr, d_h_nz, true);
                } else {
                    launch_moe_w1_bitplane_v10_mask(
                        d_w1_s_ptrs, d_s1_ptrs, d_nu_arr + l, d_ue_arr + l * 80, d_um_arr + l * 80,
                        d_us_arr + l * 80 * 8, d_X_lat_h, d_H_mid, M, 8, N_mid, K_lat,
                        0.45f, 0.0f, 0.0f, 16.0f, nullptr, nullptr, nullptr, 0,
                        true, nullptr, d_h_nz, true);
                }
            }
        });
        double t_w1_split_trim = time_ms([&]() {
            for (int l = 0; l < LAYERS; ++l) {
                if (M == 1) {
                    launch_moe_w1_bitplane_v10_t1(
                        d_w1_s_ptrs, d_s1_ptrs, d_topk_ids + l * TOP_K, d_X_lat_h, d_H_mid,
                        TOP_K, N_mid, K_lat, 0.45f, 0.0f, 0.0f, 16.0f, nullptr, nullptr, nullptr, 0,
                        true, d_n_alive_trim, d_h_nz, true);
                } else {
                    launch_moe_w1_bitplane_v10_mask(
                        d_w1_s_ptrs, d_s1_ptrs, d_nu_arr + l, d_ue_arr + l * 80, d_um_arr + l * 80,
                        d_us_arr + l * 80 * 8, d_X_lat_h, d_H_mid, M, 8, N_mid, K_lat,
                        0.45f, 0.0f, 0.0f, 16.0f, nullptr, nullptr, nullptr, 0,
                        true, d_n_alive_trim, d_h_nz, true);
                }
            }
        });
        double w1_gb = static_cast<double>(total_u_28l) * (w_exp_bytes * 0.65 + s1_exp_bytes) / 1e9;
        printf("  [3. BP-W1 c=.45] Interleaved: %6.3f ms (%5.1f GB/s) | Split+Mask+PDL: %6.3f ms (%5.1f GB/s, %+.3f ms) | +n_mid_alive(80%%): %6.3f ms (%+.3f ms)\n",
               t_w1_inter, w1_gb / (t_w1_inter * 1e-3),
               t_w1_split, w1_gb / (t_w1_split * 1e-3), t_w1_split - t_w1_inter,
               t_w1_split_trim, t_w1_split_trim - t_w1_inter);

        // ---- FULL END-TO-END 28-LAYER CHAIN (Rtr+Dn+Dd -> BP-W1 -> W2 -> LatRMS+Up, BEFORE vs AFTER PDL!) ----
        if (M >= 4) {
            // Restore realistic 18% active H_mid/mask? No, run real W1->W2 chain!
            double t_e2e_before = time_ms([&]() {
                for (int l = 0; l < LAYERS; ++l) {
                    baseline_pre5a::launch_router_down_pre5a<8>(
                        d_W_gate + l * gate_l, d_W_down + l * down_l, d_S_down + l * sdn_l,
                        d_X_bf16, d_bias + l * N_gate, d_Y_gate, d_Y_down_bf16, d_X_lat_h,
                        d_topk_ids + l * M * TOP_K, d_topk_w + l * M * TOP_K,
                        d_nu_arr + l, d_ue_arr + l * 80, d_um_arr + l * 80,
                        d_us_arr + l * 80 * 8, d_urw_arr + l * 80 * 8,
                        M, N_gate, K_lat, D_model, 3.16f, 0);
                    launch_moe_w1_bitplane_v10_mask(
                        d_w1_i_ptrs, d_s1_ptrs, d_nu_arr + l, d_ue_arr + l * 80, d_um_arr + l * 80,
                        d_us_arr + l * 80 * 8, d_X_lat_h, d_H_mid, M, 8, N_mid, K_lat,
                        0.45f, 0.0f, 0.0f, 16.0f, nullptr, nullptr, nullptr, 0, false, nullptr, nullptr, false);
                    cudaMemsetAsync(d_out_lat, 0, M * K_lat * sizeof(float));
                    baseline_pre5a::moe_w2_pre5a_kernel<__half, true, 8, 8, true><<<192, 192>>>(
                        d_w2, make_s2_col_s2_view(s2_tbl),
                        d_nu_arr + l, d_ue_arr + l * 80, d_um_arr + l * 80, nullptr, nullptr,
                        d_us_arr + l * 80 * 8, d_urw_arr + l * 80 * 8,
                        d_H_mid, d_out_lat, 8, K_lat, N_mid, 0.0f, 4.0f);
                    launch_fused_lat_rmsnorm_up_fp8_v10<2, 1>(
                        d_W_up + l * up_l, d_S_up + l * sup_l, d_out_lat, d_norm_w + l * K_lat, d_Y_up,
                        M, D_model, K_lat, 1e-5f, false, 0);
                }
            });
            double t_e2e_after = time_ms([&]() {
                for (int l = 0; l < LAYERS; ++l) {
                    launch_fused_moe_router_latent_down_and_dedup_v10_mask<false, 8, 4>(
                        d_W_gate + l * gate_l, nullptr, d_W_down + l * down_l, d_S_down + l * sdn_l,
                        d_X_bf16, d_bias + l * N_gate, d_Y_gate, d_Y_down_bf16, d_X_lat_h,
                        d_topk_ids + l * M * TOP_K, d_topk_w + l * M * TOP_K,
                        d_nu_arr + l, d_ue_arr + l * 80, d_um_arr + l * 80,
                        d_us_arr + l * 80 * 8, d_urw_arr + l * 80 * 8,
                        M, N_gate, K_lat, D_model, 3.16f, false, true, 0);
                    launch_moe_w1_bitplane_v10_mask(
                        d_w1_s_ptrs, d_s1_ptrs, d_nu_arr + l, d_ue_arr + l * 80, d_um_arr + l * 80,
                        d_us_arr + l * 80 * 8, d_X_lat_h, d_H_mid, M, 8, N_mid, K_lat,
                        0.45f, 0.0f, 0.0f, 16.0f, nullptr, nullptr, nullptr, 0, true, d_n_alive_trim, d_h_nz, true);
                    launch_moe_w2_sparse_v10_m4_12_mask<__half, 8, true>(
                        d_w2, s2_tbl, d_nu_arr + l, d_ue_arr + l * 80, d_um_arr + l * 80,
                        d_us_arr + l * 80 * 8, d_urw_arr + l * 80 * 8,
                        d_H_mid, d_out_lat, M, K_lat, N_mid, 0.0f, 4.0f, true, 0, 0, d_h_nz, true, false);
                    launch_fused_lat_rmsnorm_up_fp8_v10<6, 3>(
                        d_W_up + l * up_l, d_S_up + l * sup_l, d_out_lat, d_norm_w + l * K_lat, d_Y_up,
                        M, D_model, K_lat, 1e-5f, true, 0);
                }
            });
            // Measure actual routed U and W1->W2 active% from the E2E run
            std::vector<int32_t> h_nu_e2e(LAYERS);
            std::vector<uint32_t> h_nz_e2e(M * TOP_K * KG);
            CK(cudaMemcpy(h_nu_e2e.data(), d_nu_arr, LAYERS * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_nz_e2e.data(), d_h_nz, h_nz_e2e.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            double e2e_u = 0.0;
            for (int u : h_nu_e2e) e2e_u += u;
            e2e_u /= LAYERS;
            long long nz_cnt = 0;
            for (uint32_t w : h_nz_e2e) nz_cnt += __builtin_popcount(w);
            double act_pct = 100.0 * static_cast<double>(nz_cnt) / static_cast<double>(M * TOP_K * N_mid);
            printf("  [E2E 28L MoE]   BEFORE: %6.3f ms | AFTER(Full Wave 5A + PDL): %6.3f ms (%+.3f ms, %.2fx) [real avg_U=%.1f, W1_act=%.1f%%]\n",
                   t_e2e_before, t_e2e_after, t_e2e_after - t_e2e_before, t_e2e_before / t_e2e_after,
                   e2e_u, act_pct);
        }
    }

    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    free_s2_col_s2(s2_tbl);
    cudaFree(d_w1_inter); cudaFree(d_w1_split); cudaFree(d_s1); cudaFree(d_w2);
    cudaFree(d_alive); cudaFree(d_n_alive_full); cudaFree(d_n_alive_trim);
    cudaFree(d_w1_i_ptrs); cudaFree(d_w1_s_ptrs); cudaFree(d_s1_ptrs);
    cudaFree(d_W_gate); cudaFree(d_W_down); cudaFree(d_S_down);
    cudaFree(d_W_up); cudaFree(d_S_up); cudaFree(d_bias); cudaFree(d_norm_w);
    cudaFree(d_flush); cudaFree(d_X_bf16); cudaFree(d_Y_down_bf16); cudaFree(d_Y_up);
    cudaFree(d_X_lat_h); cudaFree(d_H_mid); cudaFree(d_Y_gate); cudaFree(d_out_lat);
    cudaFree(d_topk_ids); cudaFree(d_topk_w); cudaFree(d_done); cudaFree(d_h_nz);
    cudaFree(d_nu_arr); cudaFree(d_ue_arr); cudaFree(d_um_arr); cudaFree(d_us_arr); cudaFree(d_urw_arr);
}

// Compile-only verification of EVERY existing src/model.cu call signature (zero runtime cost!)
[[maybe_unused]] static void verify_model_cu_backward_compat_signatures() {
    if (true) return;
    cudaStream_t strm = 0;
    const S2ColS2Table tbl{};
    (void)launch_fused_moe_router_and_latent_down_v10<false>(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, 5, 512, 768, 3072, 3.16f, false, true, strm);
    (void)launch_fused_moe_router_and_latent_down_v10<true>(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, 5, 512, 768, 3072, 3.16f, false, true, strm);
    (void)launch_fused_lat_rmsnorm_up_fp8_v10<2>(
        nullptr, nullptr, nullptr, nullptr, nullptr, 5, 3072, 768, 1e-5f, true, strm);
    (void)launch_fused_lat_rmsnorm_up_fp8_v10<>(
        nullptr, nullptr, nullptr, nullptr, nullptr, 5, 3072, 768, 1e-5f, true, strm);
    (void)launch_moe_w2_sparse_v10_m4_12_mask<__half, 4>(
        nullptr, tbl, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        4, 768, 4096, 0.0f, 4.0f, true, strm);
    (void)launch_moe_w2_sparse_v10_m4_12_mask<__half, 5>(
        nullptr, tbl, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        5, 768, 4096, 0.0f, 4.0f, true, strm);
    (void)launch_moe_w2_sparse_v10_m4_12_mask<__half, 6>(
        nullptr, tbl, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        6, 768, 4096, 0.0f, 4.0f, true, strm);
    (void)launch_moe_w2_sparse_v10_m4_12_mask<__half, 8>(
        nullptr, tbl, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        8, 768, 4096, 0.0f, 4.0f, true, strm);
    (void)launch_moe_w2_sparse_v10_m4_12_list<__half>(
        nullptr, tbl, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        12, 16, 768, 4096, 0.0f, 4.0f, true, strm);
    (void)spark_v10::bitplane_w1::launch_moe_w1_bitplane_v10_t1(
        nullptr, nullptr, nullptr, nullptr, nullptr, 10, 4096, 768, 0.45f, 0.0f, 0.0f, 16.0f,
        nullptr, nullptr, nullptr, strm);
    (void)spark_v10::bitplane_w1::launch_moe_w1_bitplane_v10_mask(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        5, 8, 4096, 768, 0.45f, 0.0f, 0.0f, 16.0f, nullptr, nullptr, nullptr, strm);
    (void)spark_v10::bitplane_w1::launch_moe_w1_bitplane_v10_list(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        12, 16, 4096, 768, 0.45f, 0.0f, 0.0f, 16.0f, nullptr, nullptr, nullptr, strm);
}

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s (SM %d.%d, %d SMs, L2 %.1f MiB)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.l2CacheSize / (1024.0 * 1024.0));

    bool ok = true;
    ok &= test_split_bitplane_w1_and_permute();
    ok &= test_sparse_w2_correctness();
    ok &= test_router_dedup_and_lat_up();
    if (!ok) {
        fprintf(stderr, "\n!!! ONE OR MORE CORRECTNESS TESTS FAILED !!!\n");
        return 1;
    }
    benchmark_cold_dram_28l();
    printf("\nALL WAVE 5A TESTS & BENCHMARKS COMPLETE!\n");
    return 0;
}
