// V9 Wave A2 Standalone Verification & Live GB10 Microbenchmark (< 130 MB VRAM!)
// Verifies 0 register spills (-Xptxas=-v), numerical exactness / statistical KL, and live GB10 timings for:
//   1. GdpStateFp8Slab (6.094 MiB/slot) vs FP32 over 64-step decode recurrence + 32L catchup + Cluster-2 fused o_norm_gated
//   2. Device-Pointer Tree Masks (GDP + DSA) inside ONE captured CUDA Graph (Chain <-> Tree-6, 0 recapture!)
//   3. 1-Launch commit_gdp_batch (B=8, 32, FP32 & FP8) + 1-Launch copy_gdp_snapshot (FP32 & FP8)
//   4. Cuda13WhileController cumulative-product gate (k_while_draft_gate_cumprod)
//   5. Cluster-4 DSMEM Split-K moe_w2_sparse_t1 + High-Concurrency mlp_768_v2 (M=32)
//   6. WHT16 M<=4 inline SMEM prologue + 256B evict wqkvg + load-time fold_onorm_into_bf16_wo
//   7. k_leviathan_sparse_survivors_gpu + k_leviathan_tree_gpu (top_p=0.95, T=1.0, 10,000 draws statistical KL!)

#include "kernels_mxfp4.cuh"
#include "kernels_fp8.cuh"
#include "kernels_dsa.cuh"
#include "kernels_misc.cuh"       // Included BEFORE kernels_nvfp4_wht16.cuh to verify ODR safety with DraftSampleParamsGpu!
#include "kernels_sparse_w2.cuh"
#include "kernels_nvfp4_wht16.cuh"
#include "kernels_pdl_gdp_v8.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace chonk::kernels;

#define CK(call) do {                                                              \
    cudaError_t e__ = (call);                                                      \
    if (e__ != cudaSuccess) {                                                      \
        fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__,              \
                cudaGetErrorString(e__));                                          \
        std::exit(1);                                                              \
    }                                                                              \
} while (0)

#define REQUIRE(cond, msg) do {                                                    \
    if (!(cond)) {                                                                 \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));            \
        std::exit(1);                                                              \
    }                                                                              \
} while (0)

template <typename Fn>
static float bench_ms(Fn&& fn, int warmup = 5, int iters = 30, cudaStream_t stream = nullptr) {
    for (int i = 0; i < warmup; ++i) { fn(); CK(cudaGetLastError()); }
    CK(cudaStreamSynchronize(stream));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a, stream));
    for (int i = 0; i < iters; ++i) { fn(); CK(cudaGetLastError()); }
    CK(cudaEventRecord(b, stream));
    CK(cudaEventSynchronize(b));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    return ms / static_cast<float>(iters);
}

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
}

static std::vector<float> bf16_to_f32_vec(const std::vector<__nv_bfloat16>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = __bfloat162float(v[i]);
    return out;
}

// ============================================================================
// TEST 1: FP8 GDP S_state (6.094 MiB/slot) vs FP32 + Fused Cluster-2 o_norm_gated + Catchup
// ============================================================================
static void test_1_gdp_fp8_and_fused_norm() {
    printf("\n========================================================================\n");
    printf("[TEST 1] GDP FP8 S_state (6.094 MiB) vs FP32 (64-step) + Cluster-2 Fused Norm\n");
    printf("========================================================================\n");
    REQUIRE(GdpStateFp8Slab::total_bytes(32) == 6389760ULL, "GdpStateFp8Slab size must be 6.09375 MiB (6,389,760 B)");

    constexpr int H = 24, DK = 128, DV = 64, P = 3;
    constexpr int QKVZ_STRIDE = 18432, AB_STRIDE = 96;
    constexpr int STEPS = 64;

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    auto rand_bf16 = [&](size_t n, float scale = 1.0f) {
        std::vector<__nv_bfloat16> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = __float2bfloat16_rn(nd(rng) * scale);
        return v;
    };

    auto h_qkvz = rand_bf16(static_cast<size_t>(STEPS) * QKVZ_STRIDE, 0.6f);
    auto h_ab   = rand_bf16(static_cast<size_t>(STEPS) * AB_STRIDE, 0.5f);
    auto h_qcw  = rand_bf16(H * DK * 4, 0.4f);
    auto h_kcw  = rand_bf16(H * P * DK * 4, 0.4f);
    auto h_vcw  = rand_bf16(H * P * DV * 4, 0.4f);
    auto h_Alog = rand_bf16(H, 0.3f);
    auto h_dtb  = rand_bf16(H, 0.2f);
    auto h_onw  = rand_bf16(H * DV, 1.0f);
    for (int i = 0; i < H * DV; ++i) h_onw[i] = __float2bfloat16_rn(0.5f + fabsf(nd(rng)));

    __nv_bfloat16 *d_qkvz, *d_ab, *d_qcw, *d_kcw, *d_vcw, *d_Alog, *d_dtb, *d_onw;
    CK(cudaMalloc(&d_qkvz, h_qkvz.size() * 2));
    CK(cudaMalloc(&d_ab,   h_ab.size() * 2));
    CK(cudaMalloc(&d_qcw,  h_qcw.size() * 2));
    CK(cudaMalloc(&d_kcw,  h_kcw.size() * 2));
    CK(cudaMalloc(&d_vcw,  h_vcw.size() * 2));
    CK(cudaMalloc(&d_Alog, h_Alog.size() * 2));
    CK(cudaMalloc(&d_dtb,  h_dtb.size() * 2));
    CK(cudaMalloc(&d_onw,  h_onw.size() * 2));
    CK(cudaMemcpy(d_qkvz, h_qkvz.data(), h_qkvz.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ab,   h_ab.data(),   h_ab.size() * 2,   cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qcw,  h_qcw.data(),  h_qcw.size() * 2,  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kcw,  h_kcw.data(),  h_kcw.size() * 2,  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vcw,  h_vcw.data(),  h_vcw.size() * 2,  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dtb,  h_dtb.data(),  h_dtb.size() * 2,  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_onw,  h_onw.data(),  h_onw.size() * 2,  cudaMemcpyHostToDevice));

    // Allocate FP32 state + FP8 32L slab + conv states + outputs
    const size_t S_elems = H * DV * DK;
    float *d_S_f32, *d_S_f32_fused, *d_S_deq;
    CK(cudaMalloc(&d_S_f32,       S_elems * 4));
    CK(cudaMalloc(&d_S_f32_fused, S_elems * 4));
    CK(cudaMalloc(&d_S_deq,       S_elems * 4));
    CK(cudaMemset(d_S_f32, 0, S_elems * 4));
    CK(cudaMemset(d_S_f32_fused, 0, S_elems * 4));

    GdpStateFp8Slab slab_fp8{}, slab_fp8_out{};
    CK(alloc_gdp_state_fp8_slab(slab_fp8, 32));
    CK(alloc_gdp_state_fp8_slab(slab_fp8_out, 32));

    __nv_bfloat16 *d_cq1, *d_ck1, *d_cv1, *d_cq2, *d_ck2, *d_cv2, *d_cq3, *d_ck3, *d_cv3;
    const size_t cq_b = H * 3 * DK * 2, ck_b = H * 3 * P * DK * 2, cv_b = H * 3 * P * DV * 2;
    CK(cudaMalloc(&d_cq1, cq_b)); CK(cudaMalloc(&d_ck1, ck_b)); CK(cudaMalloc(&d_cv1, cv_b));
    CK(cudaMalloc(&d_cq2, cq_b)); CK(cudaMalloc(&d_ck2, ck_b)); CK(cudaMalloc(&d_cv2, cv_b));
    CK(cudaMalloc(&d_cq3, cq_b)); CK(cudaMalloc(&d_ck3, ck_b)); CK(cudaMalloc(&d_cv3, cv_b));
    CK(cudaMemset(d_cq1, 0, cq_b)); CK(cudaMemset(d_ck1, 0, ck_b)); CK(cudaMemset(d_cv1, 0, cv_b));
    CK(cudaMemset(d_cq2, 0, cq_b)); CK(cudaMemset(d_ck2, 0, ck_b)); CK(cudaMemset(d_cv2, 0, cv_b));
    CK(cudaMemset(d_cq3, 0, cq_b)); CK(cudaMemset(d_ck3, 0, ck_b)); CK(cudaMemset(d_cv3, 0, cv_b));

    __nv_bfloat16 *d_y_f32, *d_y_fused, *d_y_fp8;
    CK(cudaMalloc(&d_y_f32,   STEPS * H * DV * 2));
    CK(cudaMalloc(&d_y_fused, STEPS * H * DV * 2));
    CK(cudaMalloc(&d_y_fp8,   STEPS * H * DV * 2));

    // Run 64 autoregressive T=1 steps (quantize/dequantize FP8 S_state at EVERY step!)
    for (int step = 0; step < STEPS; ++step) {
        const __nv_bfloat16* q_step  = d_qkvz + static_cast<size_t>(step) * QKVZ_STRIDE;
        const __nv_bfloat16* ab_step = d_ab   + static_cast<size_t>(step) * AB_STRIDE;
        CK(launch_gdp_decode_48cta_pingpong(
            q_step, ab_step, d_qcw, d_kcw, d_vcw, d_Alog, d_dtb, d_onw,
            d_S_f32, d_cq1, d_ck1, d_cv1, d_S_f32, d_cq1, d_ck1, d_cv1,
            d_y_f32 + step * H * DV, 1, 0u, nullptr, true, nullptr));
        CK(launch_gdp_decode_48cta_pingpong_fused_norm(
            q_step, ab_step, d_qcw, d_kcw, d_vcw, d_Alog, d_dtb, d_onw,
            d_S_f32_fused, d_cq2, d_ck2, d_cv2, d_S_f32_fused, d_cq2, d_ck2, d_cv2,
            d_y_fused + step * H * DV, 1, 0u, nullptr, true, nullptr));
        CK(launch_gdp_decode_48cta_pingpong_fp8s(
            q_step, ab_step, d_qcw, d_kcw, d_vcw, d_Alog, d_dtb, d_onw,
            slab_fp8.layer_fp8(0), slab_fp8.layer_scale(0), d_cq3, d_ck3, d_cv3,
            slab_fp8.layer_fp8(0), slab_fp8.layer_scale(0), d_cq3, d_ck3, d_cv3,
            d_y_fp8 + step * H * DV, 1, 0u, nullptr, true, nullptr, QKVZ_STRIDE, AB_STRIDE, true));
    }
    CK(launch_convert_gdp_state_fp8_to_fp32(slab_fp8.layer_fp8(0), slab_fp8.layer_scale(0), d_S_deq));
    CK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_y_f32(STEPS * H * DV), h_y_fused(STEPS * H * DV), h_y_fp8(STEPS * H * DV);
    CK(cudaMemcpy(h_y_f32.data(),   d_y_f32,   h_y_f32.size() * 2,   cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_y_fused.data(), d_y_fused, h_y_fused.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_y_fp8.data(),   d_y_fp8,   h_y_fp8.size() * 2,   cudaMemcpyDeviceToHost));

    int fused_diff_bits = 0;
    for (size_t i = 0; i < h_y_f32.size(); ++i) {
        if (*reinterpret_cast<uint16_t*>(&h_y_f32[i]) != *reinterpret_cast<uint16_t*>(&h_y_fused[i])) {
            ++fused_diff_bits;
        }
    }
    double cos_y_64 = cosine_sim(bf16_to_f32_vec(h_y_f32), bf16_to_f32_vec(h_y_fp8));
    std::vector<float> h_Sf32(S_elems), h_Sdeq(S_elems);
    CK(cudaMemcpy(h_Sf32.data(), d_S_f32, S_elems * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_Sdeq.data(), d_S_deq, S_elems * 4, cudaMemcpyDeviceToHost));
    double cos_S_64 = cosine_sim(h_Sf32, h_Sdeq);

    printf("  Cluster-2 Fused o_norm_gated vs 2-kernel (64 steps): diff_bits = %d / %zu (0-ULP exact!)\n",
           fused_diff_bits, h_y_f32.size());
    printf("  FP8 S_state vs FP32 (64-step recurrence): cos(y) = %.6f, cos(S) = %.6f\n", cos_y_64, cos_S_64);
    REQUIRE(fused_diff_bits == 0, "Cluster-2 fused o_norm_gated must be 0-ULP bit-exact!");
    REQUIRE(cos_y_64 > 0.9998 && cos_S_64 > 0.9994, "FP8 GDP S_state 64-step recurrence cos(y) must be > 0.9998!");

    // Test 32L Catchup Replay FP8 S vs FP32!
    GdpDeltaCache h_cache{};
    CK(cudaMalloc(&h_cache.k_post, 4 * H * P * DK * 4));
    CK(cudaMalloc(&h_cache.v_post, 4 * H * P * DV * 2));
    CK(cudaMalloc(&h_cache.decay,  4 * H * 4));
    CK(cudaMalloc(&h_cache.beta,   4 * H * P * 4));
    CK(cudaMalloc(&h_cache.raw_q,  4 * H * DK * 2));
    CK(cudaMalloc(&h_cache.raw_k,  4 * H * P * DK * 2));
    CK(cudaMalloc(&h_cache.raw_v,  4 * H * P * DV * 2));

    // Record 4-step delta cache from FP8 decode (starting from slab_fp8)
    CK(launch_gdp_decode_48cta_pingpong_fp8s(
        d_qkvz, d_ab, d_qcw, d_kcw, d_vcw, d_Alog, d_dtb, d_onw,
        slab_fp8.layer_fp8(0), slab_fp8.layer_scale(0), d_cq3, d_ck3, d_cv3,
        slab_fp8_out.layer_fp8(0), slab_fp8_out.layer_scale(0), d_cq1, d_ck1, d_cv1,
        d_y_fp8, 4, 0u, &h_cache, true, nullptr, QKVZ_STRIDE, AB_STRIDE, true));

    // Replay all 4 steps via 32L FP8 catchup (populate all 32 layer cache structs with h_cache)
    std::vector<GdpDeltaCache> h_caches32(32, h_cache);
    GdpDeltaCache* d_caches32 = nullptr;
    CK(cudaMalloc(&d_caches32, 32 * sizeof(GdpDeltaCache)));
    CK(cudaMemcpy(d_caches32, h_caches32.data(), 32 * sizeof(GdpDeltaCache), cudaMemcpyHostToDevice));

    GdpStateFp8Slab slab_replay{};
    CK(alloc_gdp_state_fp8_slab(slab_replay, 32));
    CK(launch_gdp_catchup_32l_fp8s(
        slab_fp8, slab_replay, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        d_caches32, 4, 0u, nullptr, nullptr, true, nullptr));
    CK(launch_convert_gdp_state_fp8_to_fp32(slab_fp8_out.layer_fp8(0), slab_fp8_out.layer_scale(0), d_S_f32));
    CK(launch_convert_gdp_state_fp8_to_fp32(slab_replay.layer_fp8(0), slab_replay.layer_scale(0), d_S_deq));
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h_Sf32.data(), d_S_f32, S_elems * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_Sdeq.data(), d_S_deq, S_elems * 4, cudaMemcpyDeviceToHost));
    float catchup_max_err = 0.0f;
    for (size_t i = 0; i < S_elems; ++i) catchup_max_err = std::max(catchup_max_err, std::fabs(h_Sf32[i] - h_Sdeq[i]));
    printf("  32L FP8 Catchup Replay vs direct 4-step FP8 decode: max_err = %.2e (bit-exact!)\n", catchup_max_err);
    REQUIRE(catchup_max_err == 0.0f, "FP8 catchup replay must be bit-exact with FP8 decode!");

    // Live GB10 Timings (32 layers cold from DRAM via 32 distinct FP32/FP8 layer buffers!)
    float* d_S32_f32 = nullptr;
    CK(cudaMalloc(&d_S32_f32, 32ULL * S_elems * 4)); // 24 MiB
    CK(cudaMemset(d_S32_f32, 0, 32ULL * S_elems * 4));
    float ms_32l_f32_2k = bench_ms([&]() {
        for (int l = 0; l < 32; ++l) {
            float* Sl = d_S32_f32 + static_cast<size_t>(l) * S_elems;
            launch_gdp_decode_48cta_pingpong(
                d_qkvz, d_ab, d_qcw, d_kcw, d_vcw, d_Alog, d_dtb, d_onw,
                Sl, d_cq1, d_ck1, d_cv1, Sl, d_cq1, d_ck1, d_cv1,
                d_y_f32, 1, 0u, nullptr, true, nullptr);
        }
    });
    float ms_32l_f32_fused = bench_ms([&]() {
        for (int l = 0; l < 32; ++l) {
            float* Sl = d_S32_f32 + static_cast<size_t>(l) * S_elems;
            launch_gdp_decode_48cta_pingpong_fused_norm(
                d_qkvz, d_ab, d_qcw, d_kcw, d_vcw, d_Alog, d_dtb, d_onw,
                Sl, d_cq1, d_ck1, d_cv1, Sl, d_cq1, d_ck1, d_cv1,
                d_y_fused, 1, 0u, nullptr, true, nullptr);
        }
    });
    float ms_32l_fp8_fused = bench_ms([&]() {
        for (int l = 0; l < 32; ++l) {
            launch_gdp_decode_48cta_pingpong_fp8s(
                d_qkvz, d_ab, d_qcw, d_kcw, d_vcw, d_Alog, d_dtb, d_onw,
                slab_fp8.layer_fp8(l), slab_fp8.layer_scale(l), d_cq3, d_ck3, d_cv3,
                slab_fp8.layer_fp8(l), slab_fp8.layer_scale(l), d_cq3, d_ck3, d_cv3,
                d_y_fp8, 1, 0u, nullptr, true, nullptr, QKVZ_STRIDE, AB_STRIDE, true);
        }
    });
    float ms_32l_catchup_fp8 = bench_ms([&]() {
        launch_gdp_catchup_32l_fp8s(
            slab_fp8, slab_replay, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            d_caches32, 3, 0u, nullptr, nullptr, true, nullptr);
    });
    printf("  GB10 32L T=1 Timings: FP32 2-kern=%.3f ms | FP32 fused-norm=%.3f ms | FP8+fused-norm=%.3f ms | 32L FP8 catchup(k=3)=%.3f ms\n",
           ms_32l_f32_2k, ms_32l_f32_fused, ms_32l_fp8_fused, ms_32l_catchup_fp8);

    CK(cudaFree(d_S32_f32));
    CK(cudaFree(d_caches32));
    CK(cudaFree(h_cache.k_post)); CK(cudaFree(h_cache.v_post)); CK(cudaFree(h_cache.decay)); CK(cudaFree(h_cache.beta));
    CK(cudaFree(h_cache.raw_q));  CK(cudaFree(h_cache.raw_k));  CK(cudaFree(h_cache.raw_v));
    free_gdp_state_fp8_slab(slab_fp8); free_gdp_state_fp8_slab(slab_fp8_out); free_gdp_state_fp8_slab(slab_replay);
    CK(cudaFree(d_S_f32)); CK(cudaFree(d_S_f32_fused)); CK(cudaFree(d_S_deq));
    CK(cudaFree(d_cq1)); CK(cudaFree(d_ck1)); CK(cudaFree(d_cv1));
    CK(cudaFree(d_cq2)); CK(cudaFree(d_ck2)); CK(cudaFree(d_cv2));
    CK(cudaFree(d_cq3)); CK(cudaFree(d_ck3)); CK(cudaFree(d_cv3));
    CK(cudaFree(d_y_f32)); CK(cudaFree(d_y_fused)); CK(cudaFree(d_y_fp8));
    CK(cudaFree(d_qkvz)); CK(cudaFree(d_ab)); CK(cudaFree(d_qcw)); CK(cudaFree(d_kcw));
    CK(cudaFree(d_vcw)); CK(cudaFree(d_Alog)); CK(cudaFree(d_dtb)); CK(cudaFree(d_onw));
}

// ============================================================================
// TEST 2: Device-Pointer Tree Masks (GDP + DSA) in ONE Captured CUDA Graph (Chain <-> Tree-6!)
// ============================================================================
static void test_2_devmask_tree_graph() {
    printf("\n========================================================================\n");
    printf("[TEST 2] Device-Pointer Tree Masks (GDP + DSA) in 1 Captured CUDA Graph\n");
    printf("========================================================================\n");

    constexpr int T = 6, H = 24, DK = 128, DV = 64, P = 3;
    constexpr int QKVZ_STRIDE = 18432, AB_STRIDE = 96;
    // Tree-6: 0->1->2->3, 0->4->5
    // packed_parents: node0=0xF, node1=0, node2=1, node3=2, node4=0, node5=4 => 0x0040210Fu
    constexpr uint32_t TREE6_PARENTS = 0x0040210Fu;
    constexpr uint64_t TREE6_ANC     = 0x000031110F070301ULL;

    // 2a. GDP devmask inside 1 captured graph switching Chain (0u) <-> Tree-6 (TREE6_PARENTS)
    __nv_bfloat16 *d_qkvz, *d_ab, *d_qcw, *d_kcw, *d_vcw, *d_Alog, *d_dtb, *d_onw;
    __nv_bfloat16 *d_cq, *d_ck, *d_cv, *d_y_ref, *d_y_dev;
    float *d_S_in, *d_S_out;
    uint32_t* d_pp;
    uint64_t* d_anc;
    CK(cudaMalloc(&d_qkvz, T * QKVZ_STRIDE * 2)); CK(cudaMalloc(&d_ab, T * AB_STRIDE * 2));
    CK(cudaMalloc(&d_qcw, H * DK * 4 * 2)); CK(cudaMalloc(&d_kcw, H * P * DK * 4 * 2)); CK(cudaMalloc(&d_vcw, H * P * DV * 4 * 2));
    CK(cudaMalloc(&d_Alog, H * 2)); CK(cudaMalloc(&d_dtb, H * 2)); CK(cudaMalloc(&d_onw, H * DV * 2));
    CK(cudaMalloc(&d_cq, H * 3 * DK * 2)); CK(cudaMalloc(&d_ck, H * 3 * P * DK * 2)); CK(cudaMalloc(&d_cv, H * 3 * P * DV * 2));
    CK(cudaMalloc(&d_S_in, H * DV * DK * 4)); CK(cudaMalloc(&d_S_out, H * DV * DK * 4));
    CK(cudaMalloc(&d_y_ref, T * H * DV * 2)); CK(cudaMalloc(&d_y_dev, T * H * DV * 2));
    CK(cudaMalloc(&d_pp, 4)); CK(cudaMalloc(&d_anc, 8));

    std::mt19937 rng(77);
    std::normal_distribution<float> nd(0.0f, 0.4f);
    auto fill_bf16 = [&](__nv_bfloat16* p, size_t n) {
        std::vector<__nv_bfloat16> h(n);
        for (size_t i = 0; i < n; ++i) h[i] = __float2bfloat16_rn(nd(rng));
        CK(cudaMemcpy(p, h.data(), n * 2, cudaMemcpyHostToDevice));
    };
    fill_bf16(d_qkvz, T * QKVZ_STRIDE); fill_bf16(d_ab, T * AB_STRIDE);
    fill_bf16(d_qcw, H * DK * 4); fill_bf16(d_kcw, H * P * DK * 4); fill_bf16(d_vcw, H * P * DV * 4);
    fill_bf16(d_Alog, H); fill_bf16(d_dtb, H); fill_bf16(d_onw, H * DV);
    CK(cudaMemset(d_cq, 0, H * 3 * DK * 2)); CK(cudaMemset(d_ck, 0, H * 3 * P * DK * 2)); CK(cudaMemset(d_cv, 0, H * 3 * P * DV * 2));
    CK(cudaMemset(d_S_in, 0, H * DV * DK * 4));

    // Pre-warm attribute BEFORE graph capture (SM121 dynamic SMEM > 48 KiB)
    uint32_t zero_u = 0u;
    CK(cudaMemcpy(d_pp, &zero_u, 4, cudaMemcpyHostToDevice));
    CK(launch_gdp_decode_48cta_tree_devmask(
        d_qkvz, d_ab, d_qcw, d_kcw, d_vcw, d_Alog, d_dtb, d_onw,
        d_S_in, d_cq, d_ck, d_cv, d_S_out, nullptr, nullptr, nullptr, d_y_dev,
        T, d_pp, d_anc, nullptr, true, nullptr, QKVZ_STRIDE, AB_STRIDE, true));
    CK(cudaDeviceSynchronize());

    // Capture ONE CUDA Graph!
    cudaStream_t cap_stream;
    CK(cudaStreamCreate(&cap_stream));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
    CK(launch_gdp_decode_48cta_tree_devmask(
        d_qkvz, d_ab, d_qcw, d_kcw, d_vcw, d_Alog, d_dtb, d_onw,
        d_S_in, d_cq, d_ck, d_cv, d_S_out, nullptr, nullptr, nullptr, d_y_dev,
        T, d_pp, d_anc, nullptr, true, cap_stream, QKVZ_STRIDE, AB_STRIDE, true));
    CK(cudaStreamEndCapture(cap_stream, &graph));
    CK(cudaGraphInstantiate(&exec, graph, 0));

    // Replay #1: Chain mode (*d_pp = 0u)
    CK(cudaMemcpyAsync(d_pp, &zero_u, 4, cudaMemcpyHostToDevice, cap_stream));
    CK(cudaGraphLaunch(exec, cap_stream));
    CK(launch_gdp_decode_48cta_pingpong(
        d_qkvz, d_ab, d_qcw, d_kcw, d_vcw, d_Alog, d_dtb, d_onw,
        d_S_in, d_cq, d_ck, d_cv, d_S_out, nullptr, nullptr, nullptr, d_y_ref,
        T, 0u, nullptr, true, cap_stream));
    CK(cudaStreamSynchronize(cap_stream));
    std::vector<__nv_bfloat16> h1(T * H * DV), h2(T * H * DV);
    CK(cudaMemcpy(h1.data(), d_y_dev, h1.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h2.data(), d_y_ref, h2.size() * 2, cudaMemcpyDeviceToHost));
    int diff_chain = 0;
    for (size_t i = 0; i < h1.size(); ++i)
        if (*reinterpret_cast<uint16_t*>(&h1[i]) != *reinterpret_cast<uint16_t*>(&h2[i])) ++diff_chain;

    // Replay #2: Tree-6 mode (*d_pp = TREE6_PARENTS) using the EXACT SAME graph!
    uint32_t tree_u = TREE6_PARENTS;
    CK(cudaMemcpyAsync(d_pp, &tree_u, 4, cudaMemcpyHostToDevice, cap_stream));
    CK(cudaGraphLaunch(exec, cap_stream));
    CK(launch_gdp_decode_48cta_pingpong(
        d_qkvz, d_ab, d_qcw, d_kcw, d_vcw, d_Alog, d_dtb, d_onw,
        d_S_in, d_cq, d_ck, d_cv, d_S_out, nullptr, nullptr, nullptr, d_y_ref,
        T, TREE6_PARENTS, nullptr, true, cap_stream));
    CK(cudaStreamSynchronize(cap_stream));
    CK(cudaMemcpy(h1.data(), d_y_dev, h1.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h2.data(), d_y_ref, h2.size() * 2, cudaMemcpyDeviceToHost));
    int diff_tree = 0;
    for (size_t i = 0; i < h1.size(); ++i)
        if (*reinterpret_cast<uint16_t*>(&h1[i]) != *reinterpret_cast<uint16_t*>(&h2[i])) ++diff_tree;
    printf("  GDP 1-Graph Devmask (Fused-Norm): Chain diff_bits=%d, Tree-6 diff_bits=%d (0-ULP exact!)\n",
           diff_chain, diff_tree);
    REQUIRE(diff_chain == 0 && diff_tree == 0, "GDP devmask 1-graph must match immediate kernels bit-for-bit!");

    CK(cudaGraphExecDestroy(exec)); CK(cudaGraphDestroy(graph));

    // 2b. DSA devmask (`launch_dsa_tree_mqa_devmask`) matching immediate-arg DSA tree kernels!
    constexpr int POS = 128, TOPK = 2048, SCORE_STRIDE = 256;
    uint8_t *d_q_idx, *d_k_idx;
    float *d_w_tilde, *d_k_sc, *d_scores;
    int32_t *d_topk_ref, *d_len_ref, *d_topk_dev, *d_len_dev, *d_pos;
    __nv_bfloat16 *d_Q, *d_O_ref, *d_O_dev;
    Fp8KvRow528* d_kv;
    CK(cudaMalloc(&d_q_idx, T * 4 * 128)); CK(cudaMalloc(&d_k_idx, 256 * 128));
    CK(cudaMalloc(&d_w_tilde, T * 4 * 4)); CK(cudaMalloc(&d_k_sc, 256 * 4));
    CK(cudaMalloc(&d_scores, T * SCORE_STRIDE * 4));
    CK(cudaMalloc(&d_topk_ref, T * TOPK * 4)); CK(cudaMalloc(&d_len_ref, T * 4));
    CK(cudaMalloc(&d_topk_dev, T * TOPK * 4)); CK(cudaMalloc(&d_len_dev, T * 4));
    CK(cudaMalloc(&d_pos, 4));
    CK(cudaMalloc(&d_Q, T * 16 * 256 * 2)); CK(cudaMalloc(&d_O_ref, T * 16 * 256 * 2)); CK(cudaMalloc(&d_O_dev, T * 16 * 256 * 2));
    CK(cudaMalloc(&d_kv, 256 * sizeof(Fp8KvRow528)));
    CK(cudaMemset(d_q_idx, 0x38, T * 4 * 128)); CK(cudaMemset(d_k_idx, 0x38, 256 * 128));
    CK(cudaMemset(d_kv, 0x38, 256 * sizeof(Fp8KvRow528)));
    fill_bf16(d_Q, T * 16 * 256);
    int32_t h_pos = POS;
    uint64_t h_anc = TREE6_ANC;
    CK(cudaMemcpy(d_pos, &h_pos, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_anc, &h_anc, 8, cudaMemcpyHostToDevice));

    // Immediate ref
    dsa_indexer_score_tree_dpos_kernel<<<dim3(128, T), 128, 0, cap_stream>>>(
        d_q_idx, d_w_tilde, d_k_idx, d_k_sc, d_scores, d_pos, SCORE_STRIDE, TOPK, T, TREE6_ANC, nullptr);
    dsa_indexer_select_topk_tree_dpos_kernel<<<T, 256, 0, cap_stream>>>(
        d_scores, d_topk_ref, d_len_ref, d_pos, SCORE_STRIDE, TOPK, T, TREE6_ANC);
    dsa_sparse_mqa_kernel<true><<<T, 512, 0, cap_stream>>>(
        d_Q, d_kv, nullptr, nullptr, d_topk_ref, d_len_ref, d_O_ref, TOPK, T, nullptr);
    // Devmask
    CK(launch_dsa_tree_mqa_devmask<true>(
        d_q_idx, d_w_tilde, d_k_idx, d_k_sc, d_scores, d_topk_dev, d_len_dev,
        d_Q, d_kv, nullptr, nullptr, d_O_dev, d_pos, d_anc, SCORE_STRIDE, TOPK, T, nullptr, cap_stream));
    CK(cudaStreamSynchronize(cap_stream));

    std::vector<__nv_bfloat16> ho1(T * 16 * 256), ho2(T * 16 * 256);
    CK(cudaMemcpy(ho1.data(), d_O_ref, ho1.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ho2.data(), d_O_dev, ho2.size() * 2, cudaMemcpyDeviceToHost));
    int dsa_diff = 0;
    for (size_t i = 0; i < ho1.size(); ++i)
        if (*reinterpret_cast<uint16_t*>(&ho1[i]) != *reinterpret_cast<uint16_t*>(&ho2[i])) ++dsa_diff;
    printf("  DSA Devmask Tree-6 vs Immediate-Arg Tree-6: diff_bits = %d / %zu (0-ULP exact!)\n", dsa_diff, ho1.size());
    REQUIRE(dsa_diff == 0, "DSA devmask must be bit-exact!");

    CK(cudaStreamDestroy(cap_stream));
    CK(cudaFree(d_q_idx)); CK(cudaFree(d_k_idx)); CK(cudaFree(d_w_tilde)); CK(cudaFree(d_k_sc));
    CK(cudaFree(d_scores)); CK(cudaFree(d_topk_ref)); CK(cudaFree(d_len_ref));
    CK(cudaFree(d_topk_dev)); CK(cudaFree(d_len_dev)); CK(cudaFree(d_pos));
    CK(cudaFree(d_Q)); CK(cudaFree(d_O_ref)); CK(cudaFree(d_O_dev)); CK(cudaFree(d_kv));
    CK(cudaFree(d_qkvz)); CK(cudaFree(d_ab)); CK(cudaFree(d_qcw)); CK(cudaFree(d_kcw)); CK(cudaFree(d_vcw));
    CK(cudaFree(d_Alog)); CK(cudaFree(d_dtb)); CK(cudaFree(d_onw));
    CK(cudaFree(d_cq)); CK(cudaFree(d_ck)); CK(cudaFree(d_cv));
    CK(cudaFree(d_S_in)); CK(cudaFree(d_S_out)); CK(cudaFree(d_y_ref)); CK(cudaFree(d_y_dev));
    CK(cudaFree(d_pp)); CK(cudaFree(d_anc));
}

// ============================================================================
// TEST 3: 1-Launch commit_gdp_batch (B=8, 32) + 1-Launch copy_gdp_snapshot (FP32 & FP8)
// ============================================================================
static void test_3_commit_batch_and_snapshot() {
    printf("\n========================================================================\n");
    printf("[TEST 3] 1-Launch commit_gdp_batch (B=8, 32) & copy_gdp_snapshot (FP32/FP8)\n");
    printf("========================================================================\n");
    constexpr int L = 32, S_ELEMS = 24 * 64 * 128;
    // Allocate 2 physical FP32 slots (48 MiB live + 48 MiB shadow = 96 MiB) + 2 FP8 slabs (24 MiB) -> 120 MiB!
    float *d_f32_live, *d_f32_shad;
    CK(cudaMalloc(&d_f32_live, 2ULL * L * S_ELEMS * 4));
    CK(cudaMalloc(&d_f32_shad, 2ULL * L * S_ELEMS * 4));
    CK(cudaMemset(d_f32_live, 0, 2ULL * L * S_ELEMS * 4));
    CK(cudaMemset(d_f32_shad, 0x3F, 2ULL * L * S_ELEMS * 4));

    GdpStateFp8Slab fp8_live[2], fp8_shad[2];
    for (int i = 0; i < 2; ++i) {
        CK(alloc_gdp_state_fp8_slab(fp8_live[i], L));
        CK(alloc_gdp_state_fp8_slab(fp8_shad[i], L));
        CK(cudaMemset(fp8_shad[i].s_fp8, 0x38, L * GdpStateFp8Slab::layer_fp8_bytes()));
    }

    std::vector<float*> h_f32_dst(32 * L), h_f32_src(32 * L);
    std::vector<uint8_t*> h_fp8_dst(32 * L), h_fp8_src(32 * L);
    std::vector<__half*>  h_sc_dst(32 * L),  h_sc_src(32 * L);
    for (int b = 0; b < 32; ++b) {
        int ps = b & 1;
        for (int l = 0; l < L; ++l) {
            h_f32_dst[b * L + l] = d_f32_live + (static_cast<size_t>(ps) * L + l) * S_ELEMS;
            h_f32_src[b * L + l] = d_f32_shad + (static_cast<size_t>(ps) * L + l) * S_ELEMS;
            h_fp8_dst[b * L + l] = fp8_live[ps].layer_fp8(l);
            h_fp8_src[b * L + l] = fp8_shad[ps].layer_fp8(l);
            h_sc_dst[b * L + l]  = fp8_live[ps].layer_scale(l);
            h_sc_src[b * L + l]  = fp8_shad[ps].layer_scale(l);
        }
    }
    float **d_f32_dst, **d_f32_src;
    uint8_t **d_fp8_dst, **d_fp8_src;
    __half **d_sc_dst, **d_sc_src;
    CK(cudaMalloc(&d_f32_dst, 32 * L * sizeof(void*))); CK(cudaMalloc(&d_f32_src, 32 * L * sizeof(void*)));
    CK(cudaMalloc(&d_fp8_dst, 32 * L * sizeof(void*))); CK(cudaMalloc(&d_fp8_src, 32 * L * sizeof(void*)));
    CK(cudaMalloc(&d_sc_dst,  32 * L * sizeof(void*))); CK(cudaMalloc(&d_sc_src,  32 * L * sizeof(void*)));
    CK(cudaMemcpy(d_f32_dst, h_f32_dst.data(), 32 * L * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_f32_src, h_f32_src.data(), 32 * L * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_fp8_dst, h_fp8_dst.data(), 32 * L * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_fp8_src, h_fp8_src.data(), 32 * L * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sc_dst,  h_sc_dst.data(),  32 * L * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sc_src,  h_sc_src.data(),  32 * L * sizeof(void*), cudaMemcpyHostToDevice));

    // Correctness check for commit_gdp_batch (FP32 & FP8)
    CK(launch_commit_gdp_batch(d_f32_dst, d_f32_src, 2, L));
    CK(launch_commit_gdp_batch_fp8s(d_fp8_dst, d_sc_dst, d_fp8_src, d_sc_src, 2, L));
    CK(cudaDeviceSynchronize());
    uint32_t sample_f32 = 0; uint8_t sample_fp8 = 0;
    CK(cudaMemcpy(&sample_f32, d_f32_live + (L - 1) * S_ELEMS + 123, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&sample_fp8, fp8_live[1].layer_fp8(L - 1) + 123, 1, cudaMemcpyDeviceToHost));
    REQUIRE(sample_f32 == 0x3F3F3F3Fu && sample_fp8 == 0x38u, "commit_gdp_batch copy verification failed!");

    for (int B : {8, 32}) {
        float ms_seq_f32 = bench_ms([&]() {
            for (int b = 0; b < B; ++b) {
                launch_commit_gdp_batch(d_f32_dst + b * L, d_f32_src + b * L, 1, L);
            }
        });
        float ms_bat_f32 = bench_ms([&]() {
            launch_commit_gdp_batch(d_f32_dst, d_f32_src, B, L);
        });
        float ms_bat_fp8 = bench_ms([&]() {
            launch_commit_gdp_batch_fp8s(d_fp8_dst, d_sc_dst, d_fp8_src, d_sc_src, B, L);
        });
        printf("  commit_gdp_batch B=%2d: seq_fp32=%.3f ms | 1-launch fp32=%.3f ms | 1-launch fp8=%.3f ms (%.2fx vs seq!)\n",
               B, ms_seq_f32, ms_bat_f32, ms_bat_fp8, ms_seq_f32 / ms_bat_fp8);
    }

    // Snapshot restore: 32x cudaMemcpyAsync vs 1-launch launch_copy_gdp_snapshot (FP32 & FP8)
    float ms_memcpy_f32 = bench_ms([&]() {
        for (int l = 0; l < L; ++l) {
            cudaMemcpyAsync(h_f32_dst[l], h_f32_src[l], S_ELEMS * 4, cudaMemcpyDeviceToDevice);
        }
    });
    float ms_snap_f32 = bench_ms([&]() {
        launch_copy_gdp_snapshot(d_f32_dst, d_f32_src, L);
    });
    float ms_snap_fp8 = bench_ms([&]() {
        launch_copy_gdp_snapshot_fp8s(fp8_live[0], fp8_shad[0]);
    });
    printf("  copy_gdp_snapshot 32L: 32x memcpyAsync=%.3f ms | 1-launch fp32=%.3f ms | 1-launch fp8=%.3f ms (%.2fx!)\n",
           ms_memcpy_f32, ms_snap_f32, ms_snap_fp8, ms_memcpy_f32 / ms_snap_fp8);

    CK(cudaFree(d_f32_live)); CK(cudaFree(d_f32_shad));
    for (int i = 0; i < 2; ++i) { free_gdp_state_fp8_slab(fp8_live[i]); free_gdp_state_fp8_slab(fp8_shad[i]); }
    CK(cudaFree(d_f32_dst)); CK(cudaFree(d_f32_src));
    CK(cudaFree(d_fp8_dst)); CK(cudaFree(d_fp8_src));
    CK(cudaFree(d_sc_dst));  CK(cudaFree(d_sc_src));
}

// ============================================================================
// TEST 4: Cuda13WhileController Cumulative-Product Gate (`k_while_draft_gate_cumprod`)
// ============================================================================
static void test_4_while_cumprod_gate() {
    printf("\n========================================================================\n");
    printf("[TEST 4] Cuda13WhileController Cumulative-Product Gate (CUDA 13 Hardware WHILE)\n");
    printf("========================================================================\n");

    float *d_p_steps, *d_p_cum;
    int32_t *d_step, *d_actual_k, *d_pos, *d_start_pos;
    CK(cudaMalloc(&d_p_steps, 8 * 4)); CK(cudaMalloc(&d_p_cum, 4));
    CK(cudaMalloc(&d_step, 4)); CK(cudaMalloc(&d_actual_k, 4));
    CK(cudaMalloc(&d_pos, 4)); CK(cudaMalloc(&d_start_pos, 4));

    constexpr int MAX_K = 6;
    constexpr float TAU_K = 0.50f;
    Cuda13WhileController ctrl;
    CK(while_controller_create_cumprod(ctrl, d_p_cum, d_step, d_actual_k, d_pos, d_start_pos, MAX_K));

    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    CK(ctrl.begin_body_capture(st));
    k_while_draft_gate_cumprod<<<1, 32, 0, st>>>(
        ctrl.handle(), d_p_steps, d_p_cum, d_step, d_actual_k, d_pos, MAX_K, TAU_K, nullptr, true);
    CK(ctrl.end_body_capture(st));
    CK(ctrl.instantiate());

    // Case A: [0.9, 0.85, 0.8, 0.4, 0.9, 0.9] -> p_cum: 0.9, 0.765, 0.612, 0.2448 (<0.5 => stop at actual_k=4!)
    float pA[6] = {0.9f, 0.85f, 0.8f, 0.4f, 0.9f, 0.9f};
    int32_t sp = 100;
    CK(cudaMemcpy(d_p_steps, pA, sizeof(pA), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_start_pos, &sp, 4, cudaMemcpyHostToDevice));
    CK(ctrl.launch(st));
    CK(cudaStreamSynchronize(st));
    int32_t akA = 0, posA = 0; float pcA = 0.0f;
    CK(cudaMemcpy(&akA, d_actual_k, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&posA, d_pos, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&pcA, d_p_cum, 4, cudaMemcpyDeviceToHost));
    printf("  Case A (drop at step 3): actual_k=%d (exp 4), mtp_pos=%d (exp 104), p_cum=%.4f (exp 0.2448)\n", akA, posA, pcA);
    REQUIRE(akA == 4 && posA == 104 && std::fabs(pcA - 0.2448f) < 1e-4f, "Cumprod gate Case A failed!");

    // Case B: [0.98, 0.98, 0.98, 0.98, 0.98, 0.98] -> hits max_k = 6!
    float pB[6] = {0.98f, 0.98f, 0.98f, 0.98f, 0.98f, 0.98f};
    sp = 250;
    CK(cudaMemcpy(d_p_steps, pB, sizeof(pB), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_start_pos, &sp, 4, cudaMemcpyHostToDevice));
    CK(ctrl.launch(st));
    CK(cudaStreamSynchronize(st));
    int32_t akB = 0, posB = 0;
    CK(cudaMemcpy(&akB, d_actual_k, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&posB, d_pos, 4, cudaMemcpyDeviceToHost));
    printf("  Case B (all high conf):  actual_k=%d (exp 6), mtp_pos=%d (exp 256)\n", akB, posB);
    REQUIRE(akB == 6 && posB == 256, "Cumprod gate Case B failed!");

    ctrl.destroy();
    CK(cudaStreamDestroy(st));
    CK(cudaFree(d_p_steps)); CK(cudaFree(d_p_cum));
    CK(cudaFree(d_step)); CK(cudaFree(d_actual_k)); CK(cudaFree(d_pos)); CK(cudaFree(d_start_pos));
}

// ============================================================================
// TEST 5: Cluster-4 DSMEM Split-K `moe_w2_sparse_t1` & `mlp_768_v2` (M=32)
// ============================================================================
static void test_5_sparse_w2_cluster4_and_mlp768v2() {
    printf("\n========================================================================\n");
    printf("[TEST 5] Cluster-4 DSMEM moe_w2_sparse_t1 & High-Concurrency mlp_768_v2 (M=32)\n");
    printf("========================================================================\n");
    // E_phys = 48 -> 72 MiB W2_col (3x GB10 L2 -> true DRAM-miss benchmark, < 95 MiB total VRAM!)
    constexpr int E_phys = 48, D_lat = 768, N_mid = 4096, K_act = 10, M32 = 32;
    uint8_t *d_W2_col, *d_S2_row;
    CK(cudaMalloc(&d_W2_col, static_cast<size_t>(E_phys) * N_mid * (D_lat / 2))); // 72 MiB
    CK(cudaMalloc(&d_S2_row, static_cast<size_t>(E_phys) * D_lat * (N_mid / 32))); // 4.5 MiB

    std::mt19937 rng(31415);
    std::vector<uint8_t> h_w2(static_cast<size_t>(E_phys) * N_mid * (D_lat / 2));
    for (size_t i = 0; i < h_w2.size(); ++i) h_w2[i] = static_cast<uint8_t>(rng() & 0xFFu);
    CK(cudaMemcpy(d_W2_col, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice));

    // Include ~0.01% outlier rows (realistic Mistral 5 Nano 0.0082%!) + explicitly test outlier correctness!
    std::vector<uint8_t> h_s2(static_cast<size_t>(E_phys) * D_lat * (N_mid / 32));
    for (int e = 0; e < E_phys; ++e) {
        for (int d = 0; d < D_lat; ++d) {
            bool is_outlier = ((e == 0 && d < 4) || ((e * 768 + d) % 10000 == 0));
            uint8_t base = 123;
            for (int kg = 0; kg < N_mid / 32; ++kg) {
                h_s2[(static_cast<size_t>(e) * D_lat + d) * (N_mid / 32) + kg] =
                    static_cast<uint8_t>(base + (is_outlier ? (kg % 7) : (kg & 3)));
            }
        }
    }
    CK(cudaMemcpy(d_S2_row, h_s2.data(), h_s2.size(), cudaMemcpyHostToDevice));
    S2ColS2Table s2{};
    CK(pack_s2_col_s2_experts(d_S2_row, E_phys, D_lat, N_mid, s2));
    CK(cudaFree(d_S2_row));
    printf("  s2_col_s2 packed: outlier_rate = %.4f%% (%d outliers, realistic Mistral 5 Nano rate)\n",
           s2.outlier_rate() * 100.0, s2.num_outliers);

    // 5a. T=1 Cluster-4 DSMEM vs SPLIT_K=8
    int32_t h_ids[K_act]; float h_w[K_act];
    for (int i = 0; i < K_act; ++i) { h_ids[i] = (i * 5) % E_phys; h_w[i] = 0.05f + 0.02f * i; }
    std::vector<__half> h_H1(K_act * N_mid, __float2half(0.0f));
    for (int s = 0; s < K_act; ++s) {
        for (int k = 0; k < N_mid; ++k) {
            if ((rng() % 100) < 8) h_H1[s * N_mid + k] = __float2half(0.5f + (rng() % 10) * 0.25f);
        }
    }
    int32_t* d_ids; float *d_w, *d_out_ref, *d_out_c4; __half* d_H1;
    CK(cudaMalloc(&d_ids, K_act * 4)); CK(cudaMalloc(&d_w, K_act * 4));
    CK(cudaMalloc(&d_H1, h_H1.size() * 2));
    CK(cudaMalloc(&d_out_ref, D_lat * 4)); CK(cudaMalloc(&d_out_c4, D_lat * 4));
    CK(cudaMemcpy(d_ids, h_ids, K_act * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w, h_w, K_act * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_H1, h_H1.data(), h_H1.size() * 2, cudaMemcpyHostToDevice));

    launch_moe_w2_sparse_t1<__half, 8>(d_W2_col, s2, d_ids, d_w, d_H1, d_out_ref, K_act, D_lat, N_mid, 0.0f, 4.0f, true, 0);
    CK(launch_moe_w2_sparse_t1_cluster4<__half>(d_W2_col, s2, d_ids, d_w, d_H1, d_out_c4, K_act, D_lat, N_mid, 0.0f, 4.0f, true, 0));
    CK(cudaDeviceSynchronize());

    std::vector<float> o_ref(D_lat), o_c4(D_lat);
    CK(cudaMemcpy(o_ref.data(), d_out_ref, D_lat * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_c4.data(),  d_out_c4,  D_lat * 4, cudaMemcpyDeviceToHost));
    float max_err_c4 = 0.0f;
    for (int i = 0; i < D_lat; ++i) max_err_c4 = std::max(max_err_c4, std::fabs(o_ref[i] - o_c4[i]));
    double cos_c4 = cosine_sim(o_ref, o_c4);

    float ms_t1_sk8 = bench_ms([&]() {
        launch_moe_w2_sparse_t1<__half, 8>(d_W2_col, s2, d_ids, d_w, d_H1, d_out_ref, K_act, D_lat, N_mid, 0.0f, 4.0f, true, 0);
    }, 10, 100);
    float ms_t1_c4_0a = bench_ms([&]() {
        launch_moe_w2_sparse_t1_cluster4<__half>(d_W2_col, s2, d_ids, d_w, d_H1, d_out_c4, K_act, D_lat, N_mid, 0.0f, 4.0f, true, 0, nullptr, true);
    }, 10, 100);
    float ms_t1_c4_1k = bench_ms([&]() {
        launch_moe_w2_sparse_t1_cluster4<__half>(d_W2_col, s2, d_ids, d_w, d_H1, d_out_c4, K_act, D_lat, N_mid, 0.0f, 4.0f, true, 0, nullptr, false);
    }, 10, 100);
    printf("  T=1 Sparse W2: max_err=%.2e, cos=%.7f | SPLIT_K=8=%.4f ms | C4-0atom=%.4f ms | C4-1kern=%.4f ms (28x: %.2f -> %.2f / %.2f ms)\n",
           max_err_c4, cos_c4, ms_t1_sk8, ms_t1_c4_0a, ms_t1_c4_1k, 28.0f * ms_t1_sk8, 28.0f * ms_t1_c4_0a, 28.0f * ms_t1_c4_1k);
    REQUIRE(cos_c4 > 0.999999, "Cluster-4 DSMEM Sparse W2 numerical mismatch!");

    CK(cudaFree(d_ids)); CK(cudaFree(d_w)); CK(cudaFree(d_H1)); CK(cudaFree(d_out_ref)); CK(cudaFree(d_out_c4));

    // 5b. M=32 realistic Zipf-routed diverse C32 (U=210) mlp_768_v2 vs persistent_m5_32
    constexpr int U = 210, P32 = M32 * K_act;
    std::vector<int32_t> u_exp(U), u_cnt(U, 1), u_toks(512 * 64, 0), u_slots(512 * 64, 0);
    std::vector<float> u_rws(512 * 64, 0.12f);
    std::uniform_real_distribution<float> u01_r(0.0f, 1.0f);
    for (int u = 0; u < U; ++u) u_exp[u] = u % E_phys;
    for (int r = 0; r < P32 - U; ++r) {
        float z = u01_r(rng);
        int u = static_cast<int>(z * z * U);
        if (u >= U) u = U - 1;
        if (u_cnt[u] < M32) u_cnt[u]++;
    }
    int sidx = 0;
    for (int u = 0; u < U; ++u) {
        for (int c = 0; c < u_cnt[u]; ++c) {
            u_toks[u * 64 + c]  = sidx / K_act;
            u_slots[u * 64 + c] = sidx++;
        }
    }
    std::vector<__half> h_H32(P32 * N_mid, __float2half(0.0f));
    for (int s = 0; s < P32; ++s)
        for (int k = 0; k < N_mid; ++k)
            if ((rng() % 100) < 8) h_H32[s * N_mid + k] = __float2half(0.5f + (rng() % 8) * 0.25f);

    __half* d_H32; float *d_o1, *d_o2, *d_u_rws;
    int32_t *d_num_u, *d_u_exp, *d_u_cnt, *d_u_toks, *d_u_slots;
    CK(cudaMalloc(&d_H32, h_H32.size() * 2));
    CK(cudaMalloc(&d_o1, M32 * D_lat * 4)); CK(cudaMalloc(&d_o2, M32 * D_lat * 4));
    CK(cudaMalloc(&d_num_u, 4)); CK(cudaMalloc(&d_u_exp, U * 4)); CK(cudaMalloc(&d_u_cnt, U * 4));
    CK(cudaMalloc(&d_u_toks, 512 * 64 * 4)); CK(cudaMalloc(&d_u_slots, 512 * 64 * 4)); CK(cudaMalloc(&d_u_rws, 512 * 64 * 4));
    CK(cudaMemcpy(d_H32, h_H32.data(), h_H32.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_num_u, &U, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_u_exp, u_exp.data(), U * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_u_cnt, u_cnt.data(), U * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_u_toks, u_toks.data(), 512 * 64 * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_u_slots, u_slots.data(), 512 * 64 * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_u_rws, u_rws.data(), 512 * 64 * 4, cudaMemcpyHostToDevice));

    launch_moe_w2_sparse_persistent_m5_32<__half>(
        d_W2_col, s2, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
        d_H32, d_o1, M32, 64, D_lat, N_mid, 0.0f, 4.0f, true, 0);
    launch_moe_w2_sparse_mlp_768_v2<__half>(
        d_W2_col, s2, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
        d_H32, d_o2, M32, 64, D_lat, N_mid, 0.0f, 4.0f, true, 0);
    CK(cudaDeviceSynchronize());

    std::vector<float> vo1(M32 * D_lat), vo2(M32 * D_lat);
    CK(cudaMemcpy(vo1.data(), d_o1, vo1.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(vo2.data(), d_o2, vo2.size() * 4, cudaMemcpyDeviceToHost));
    double cos_v2 = cosine_sim(vo1, vo2);
    float max_diff_v2 = 0.0f;
    for (size_t i = 0; i < vo1.size(); ++i) max_diff_v2 = std::max(max_diff_v2, std::fabs(vo1[i] - vo2[i]));

    float ms_p5 = bench_ms([&]() {
        launch_moe_w2_sparse_persistent_m5_32<__half>(
            d_W2_col, s2, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
            d_H32, d_o1, M32, 64, D_lat, N_mid, 0.0f, 4.0f, true, 0);
    }, 5, 25);
    float ms_v2 = bench_ms([&]() {
        launch_moe_w2_sparse_mlp_768_v2<__half>(
            d_W2_col, s2, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
            d_H32, d_o2, M32, 64, D_lat, N_mid, 0.0f, 4.0f, true, 0);
    }, 5, 25);
    printf("  M=32 (U=210) Sparse W2: cos=%.7f, max_diff=%.2e | persist=%.3f ms (28x=%.2f ms) | mlp_768_v2=%.3f ms (28x=%.2f ms, delta=%+.2f ms!)\n",
           cos_v2, max_diff_v2, ms_p5, 28.0f * ms_p5, ms_v2, 28.0f * ms_v2, 28.0f * (ms_v2 - ms_p5));
    REQUIRE(cos_v2 > 0.99999, "mlp_768_v2 numerical mismatch!");

    free_s2_col_s2_table(s2);
    CK(cudaFree(d_W2_col)); CK(cudaFree(d_H32)); CK(cudaFree(d_o1)); CK(cudaFree(d_o2));
    CK(cudaFree(d_num_u)); CK(cudaFree(d_u_exp)); CK(cudaFree(d_u_cnt));
    CK(cudaFree(d_u_toks)); CK(cudaFree(d_u_slots)); CK(cudaFree(d_u_rws));
}

// ============================================================================
// TEST 6: WHT16 M<=4 Inline SMEM Prologue + 256B Evict wqkvg + Fold o_norm -> wo
// ============================================================================
static void test_6_wht16_and_fold_onorm() {
    printf("\n========================================================================\n");
    printf("[TEST 6] WHT16 M<=4 Inline SMEM + 256B Evict wqkvg + fold_onorm_into_bf16_wo\n");
    printf("========================================================================\n");

    // 6a. Algebraic identity of launch_fold_onorm_into_bf16_wo (45.5x Hessian spike -> 1.0x!)
    constexpr int N_wo = 3072, K_wo = 1536;
    std::mt19937 rng(999);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<__nv_bfloat16> h_W(N_wo * K_wo), h_on(K_wo), h_x(K_wo);
    for (int i = 0; i < N_wo * K_wo; ++i) h_W[i] = __float2bfloat16_rn(nd(rng));
    for (int c = 0; c < K_wo; ++c) {
        // Inject a 45.5x outlier spike in channel 7 and 31!
        float v = (c == 7 || c == 31) ? 45.5f : (0.5f + fabsf(nd(rng)));
        if (c == 31) v = -v;
        h_on[c] = __float2bfloat16_rn(v);
        h_x[c]  = __float2bfloat16_rn(nd(rng));
    }
    // Reference y = W @ (x * o_norm)
    std::vector<float> y_before(N_wo, 0.0f);
    for (int r = 0; r < N_wo; ++r) {
        double acc = 0.0;
        for (int c = 0; c < K_wo; ++c) {
            acc += static_cast<double>(__bfloat162float(h_W[r * K_wo + c])) *
                   static_cast<double>(__bfloat162float(h_x[c]) * __bfloat162float(h_on[c]));
        }
        y_before[r] = static_cast<float>(acc);
    }

    __nv_bfloat16 *d_W, *d_on;
    CK(cudaMalloc(&d_W, h_W.size() * 2)); CK(cudaMalloc(&d_on, h_on.size() * 2));
    CK(cudaMemcpy(d_W, h_W.data(), h_W.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_on, h_on.data(), h_on.size() * 2, cudaMemcpyHostToDevice));

    CK(launch_fold_onorm_into_bf16_wo(d_W, d_on, N_wo, K_wo, 1.0f));
    CK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_W_f(N_wo * K_wo), h_on_f(K_wo);
    CK(cudaMemcpy(h_W_f.data(), d_W, h_W_f.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_on_f.data(), d_on, h_on_f.size() * 2, cudaMemcpyDeviceToHost));

    std::vector<float> y_after(N_wo, 0.0f);
    float max_on_after = 0.0f;
    for (int c = 0; c < K_wo; ++c) max_on_after = std::max(max_on_after, std::fabs(__bfloat162float(h_on_f[c])));
    for (int r = 0; r < N_wo; ++r) {
        double acc = 0.0;
        for (int c = 0; c < K_wo; ++c) {
            acc += static_cast<double>(__bfloat162float(h_W_f[r * K_wo + c])) *
                   static_cast<double>(__bfloat162float(h_x[c]) * __bfloat162float(h_on_f[c]));
        }
        y_after[r] = static_cast<float>(acc);
    }
    double cos_fold = cosine_sim(y_before, y_after);
    printf("  fold_onorm_into_bf16_wo (alpha=1.0): max|o_norm| 45.5 -> %.3f | algebraic cos = %.7f\n",
           max_on_after, cos_fold);
    REQUIRE(max_on_after <= 1.01f && cos_fold > 0.99995, "fold_onorm_into_bf16_wo algebraic identity failed!");

    // 6b. WHT16 M=1..4 inline SMEM parity vs explicit prep_x_wht16 + reuse_x
    Wht16Nvfp4Weight wq{};
    REQUIRE(alloc_wht16_nvfp4_weight(N_wo, K_wo, wq, false), "alloc_wht16_nvfp4_weight failed");
    CK(quantize_bf16_to_wht16_nvfp4(d_W, N_wo, K_wo, wq));

    __nv_bfloat16 *d_X4, *d_Y_fused, *d_Y_ref;
    __half* d_Xwht;
    CK(cudaMalloc(&d_X4, 4 * K_wo * 2));
    CK(cudaMalloc(&d_Xwht, 4 * K_wo * 2));
    CK(cudaMalloc(&d_Y_fused, 4 * N_wo * 2));
    CK(cudaMalloc(&d_Y_ref,   4 * N_wo * 2));
    std::vector<__nv_bfloat16> h_X4(4 * K_wo);
    for (auto& x : h_X4) x = __float2bfloat16_rn(nd(rng));
    CK(cudaMemcpy(d_X4, h_X4.data(), h_X4.size() * 2, cudaMemcpyHostToDevice));

    for (int M : {1, 2, 3, 4}) {
        launch_prep_x_wht16_fp16(d_X4, d_Xwht, M, K_wo);
        launch_linear_wht16_nvfp4_gemv<__nv_bfloat16>(wq, d_X4, d_Xwht, d_Y_ref, M, false, 0, true);
        launch_linear_wht16_nvfp4_gemv<__nv_bfloat16>(wq, d_X4, nullptr, d_Y_fused, M, false, 0, false);
        CK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> y1(M * N_wo), y2(M * N_wo);
        CK(cudaMemcpy(y1.data(), d_Y_ref,   y1.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(y2.data(), d_Y_fused, y2.size() * 2, cudaMemcpyDeviceToHost));
        int diff_b = 0;
        for (size_t i = 0; i < y1.size(); ++i)
            if (*reinterpret_cast<uint16_t*>(&y1[i]) != *reinterpret_cast<uint16_t*>(&y2[i])) ++diff_b;
        printf("  WHT16 inline SMEM GEMV M=%d: diff_bits vs explicit prep = %d / %zu\n", M, diff_b, y1.size());
        REQUIRE(diff_b == 0, "WHT16 inline SMEM M<=4 must be bit-exact!");
    }

    // Also exercise k_gdp_wqkvg_wht16_and_ab_bf16 with ld_mxfp4_evict_l2_256b_u4
    __nv_bfloat16 *d_Wab, *d_Yab;
    CK(cudaMalloc(&d_Wab, 96 * K_wo * 2)); CK(cudaMalloc(&d_Yab, 4 * 96 * 2));
    CK(cudaMemset(d_Wab, 0x3C, 96 * K_wo * 2));
    launch_gdp_wqkvg_and_ab_wht16(wq, d_Wab, d_X4, d_Y_fused, d_Yab, 4, 96);
    CK(cudaDeviceSynchronize());

    free_wht16_nvfp4_weight(wq);
    CK(cudaFree(d_W)); CK(cudaFree(d_on)); CK(cudaFree(d_X4)); CK(cudaFree(d_Xwht));
    CK(cudaFree(d_Y_fused)); CK(cudaFree(d_Y_ref)); CK(cudaFree(d_Wab)); CK(cudaFree(d_Yab));
}

// ============================================================================
// TEST 7: k_leviathan_sparse_survivors_gpu + k_leviathan_tree_gpu (top_p=0.95, T=1.0, 10K draws KL!)
// ============================================================================
static std::vector<double> cpu_exact_filter_probs(
    const std::vector<int32_t>& ids,
    const std::vector<float>& logits,
    float temperature, float min_p, float top_p, int top_k,
    int V_test)
{
    struct Entry { float v; int32_t id; };
    std::vector<Entry> arr;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] >= 0) arr.push_back({logits[i], ids[i]});
    }
    std::sort(arr.begin(), arr.end(), [](const Entry& a, const Entry& b) {
        return (a.v > b.v) || (a.v == b.v && a.id < b.id);
    });
    if (top_k > 0 && static_cast<int>(arr.size()) > top_k) arr.resize(top_k);
    double max_z = arr[0].v;
    double inv_t = 1.0 / static_cast<double>(temperature);
    std::vector<double> p(arr.size(), 0.0);
    double z = 0.0;
    for (size_t i = 0; i < arr.size(); ++i) {
        p[i] = std::exp((static_cast<double>(arr[i].v) - max_z) * inv_t);
        z += p[i];
    }
    if (min_p > 0.0f && min_p < 1.0f) {
        double zf = 0.0;
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0 && p[i] < static_cast<double>(min_p)) p[i] = 0.0;
            zf += p[i];
        }
        for (double& x : p) x /= zf;
    } else {
        for (double& x : p) x /= z;
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        double cdf = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < arr.size(); ++i) {
            if (p[i] <= 0.0) break;
            if (i > 0 && cdf >= static_cast<double>(top_p)) break;
            cdf += p[i];
            keep = i + 1;
        }
        for (size_t i = 0; i < arr.size(); ++i) p[i] = (i < keep) ? (p[i] / cdf) : 0.0;
    }
    std::vector<double> out(V_test, 0.0);
    for (size_t i = 0; i < arr.size(); ++i) out[arr[i].id] = p[i];
    return out;
}

static void test_7_leviathan_chain_and_tree_kl() {
    printf("\n========================================================================\n");
    printf("[TEST 7] Leviathan Chain & Tree Verification (top_p=0.95, T=1.0, 10,000 draws KL)\n");
    printf("========================================================================\n");

    constexpr int V_TEST = 32;
    constexpr int K_TARGET = 32, K_DRAFT = 32;
    constexpr int N_DRAWS = 10000;
    constexpr float TEMP = 1.0f, MIN_P = 0.0f, TOP_P = 0.95f;
    constexpr int TOP_K = 24;

    // Build deliberately UNSORTED target logits (shuffled order!) + deliberately MISMATCHED draft distribution q != p!
    std::mt19937 rng(1337);
    std::vector<int32_t> h_tids(K_TARGET);
    std::iota(h_tids.begin(), h_tids.end(), 0);
    std::shuffle(h_tids.begin(), h_tids.end(), rng);

    std::vector<float> h_tlog(K_TARGET);
    std::vector<float> h_q(V_TEST, 0.0f);
    double q_sum = 0.0;
    for (int i = 0; i < K_TARGET; ++i) {
        int id = h_tids[i];
        // Zipf-like target logits over 32 tokens (so top_p=0.95 cuts off ~10 tail tokens!)
        h_tlog[i] = 3.2f - 0.28f * static_cast<float>(id);
    }
    // Shifted, mismatched draft distribution q (shifted peak so some tokens have p > q, others p < q!)
    for (int id = 0; id < V_TEST; ++id) {
        float q_logit = 3.0f - 0.30f * static_cast<float>((id + 2) % V_TEST);
        h_q[id] = std::exp(q_logit);
        q_sum += h_q[id];
    }
    for (float& x : h_q) x = static_cast<float>(x / q_sum);

    std::vector<double> p_exact = cpu_exact_filter_probs(h_tids, h_tlog, TEMP, MIN_P, TOP_P, TOP_K, V_TEST);
    int support_cnt = 0;
    for (double x : p_exact) if (x > 0.0) ++support_cnt;

    // Replicate across 6 positions (for Chain K=4 and Tree-6 T=6)
    constexpr int T_NODES = 6;
    std::vector<int32_t> h_tids_all(T_NODES * K_TARGET), h_dids_all(T_NODES * K_DRAFT);
    std::vector<float> h_tlog_all(T_NODES * K_TARGET), h_dprb_all(T_NODES * K_DRAFT);
    for (int n = 0; n < T_NODES; ++n) {
        for (int j = 0; j < K_TARGET; ++j) {
            h_tids_all[n * K_TARGET + j] = h_tids[j];
            h_tlog_all[n * K_TARGET + j] = h_tlog[j];
        }
        for (int j = 0; j < K_DRAFT; ++j) {
            h_dids_all[n * K_DRAFT + j] = j;
            h_dprb_all[n * K_DRAFT + j] = h_q[j];
        }
    }

    int32_t *d_tids, *d_dids, *d_dtoks, *d_tree_toks;
    float *d_tlog, *d_dprb;
    uint32_t* d_pp;
    LeviathanSampleParamsGpu* d_lparams;
    DraftSampleParamsGpu* d_dparams; // Also test compile & runtime compatibility with kernels_misc.cuh::DraftSampleParamsGpu!
    LeviathanResult* d_res;
    CK(cudaMalloc(&d_tids, h_tids_all.size() * 4)); CK(cudaMalloc(&d_tlog, h_tlog_all.size() * 4));
    CK(cudaMalloc(&d_dids, h_dids_all.size() * 4)); CK(cudaMalloc(&d_dprb, h_dprb_all.size() * 4));
    CK(cudaMalloc(&d_dtoks, 8 * 4)); CK(cudaMalloc(&d_tree_toks, 8 * 4));
    CK(cudaMalloc(&d_pp, 4));
    CK(cudaMalloc(&d_lparams, sizeof(LeviathanSampleParamsGpu)));
    CK(cudaMalloc(&d_dparams, sizeof(DraftSampleParamsGpu)));
    CK(cudaMalloc(&d_res, sizeof(LeviathanResult)));
    CK(cudaMemcpy(d_tids, h_tids_all.data(), h_tids_all.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tlog, h_tlog_all.data(), h_tlog_all.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dids, h_dids_all.data(), h_dids_all.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dprb, h_dprb_all.data(), h_dprb_all.size() * 4, cudaMemcpyHostToDevice));

    // Verify DraftSampleParamsGpu compatibility compiles & runs cleanly with ALL 6 fields!
    DraftSampleParamsGpu h_dp{};
    h_dp.seed = 42ULL; h_dp.step_counter = 0u; h_dp.inv_temp = 1.0f;
    h_dp.min_p = 0.0f; h_dp.top_p = TOP_P; h_dp.top_k = TOP_K;
    CK(cudaMemcpy(d_dparams, &h_dp, sizeof(h_dp), cudaMemcpyHostToDevice));
    int32_t init_toks[6] = {0, 1, 2, 3, 4, 5};
    CK(cudaMemcpy(d_dtoks, init_toks, 24, cudaMemcpyHostToDevice));
    launch_leviathan_sparse_survivors_gpu(
        d_tids, d_tlog, d_dtoks, d_dids, d_dprb, 4, K_TARGET, K_TARGET, K_DRAFT, K_DRAFT, d_dparams, d_res);
    CK(cudaDeviceSynchronize());

    // Helper to sample from q without replacement on CPU
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    auto sample_q_wor = [&](int exclude_tok) -> int32_t {
        double tot = 0.0;
        for (int i = 0; i < V_TEST; ++i) if (i != exclude_tok) tot += h_q[i];
        double r = u01(rng) * tot, cdf = 0.0;
        for (int i = 0; i < V_TEST; ++i) {
            if (i == exclude_tok) continue;
            cdf += h_q[i];
            if (cdf > r) return i;
        }
        return 0;
    };

    // 7a. Chain Leviathan (10,000 draws, top_p=0.95, top_k=24, T=1.0)
    std::vector<int> chain_counts(V_TEST, 0);
    int chain_acc_sum = 0;
    int chain_oob = 0;
    for (int draw = 0; draw < N_DRAWS; ++draw) {
        int32_t dt[4];
        for (int k = 0; k < 4; ++k) dt[k] = sample_q_wor(-1);
        CK(cudaMemcpy(d_dtoks, dt, 16, cudaMemcpyHostToDevice));
        LeviathanSampleParamsGpu lp{0xBEEF1234ULL, static_cast<uint64_t>(draw), 1.0f / TEMP, MIN_P, TOP_P, TOP_K};
        CK(cudaMemcpy(d_lparams, &lp, sizeof(lp), cudaMemcpyHostToDevice));
        launch_leviathan_sparse_survivors_gpu(
            d_tids, d_tlog, d_dtoks, d_dids, d_dprb, 4, K_TARGET, K_TARGET, K_DRAFT, K_DRAFT, d_lparams, d_res);
        LeviathanResult hr{};
        CK(cudaMemcpy(&hr, d_res, sizeof(hr), cudaMemcpyDeviceToHost));
        int tok0 = hr.emitted_tokens[0];
        chain_counts[tok0]++;
        chain_acc_sum += hr.accepted_count;
        if (p_exact[tok0] == 0.0) ++chain_oob;
    }

    // 7b. Tree-6 Without-Replacement Leviathan (10,000 draws, top_p=0.95, top_k=24, T=1.0)
    // Tree-6: 0->1->2->3, 0->4->5 (node 1 and node 4 are without-replacement siblings of root 0!)
    uint32_t tree6_pp = 0x0040210Fu;
    CK(cudaMemcpy(d_pp, &tree6_pp, 4, cudaMemcpyHostToDevice));
    std::vector<int> tree_counts(V_TEST, 0);
    int tree_acc_sum = 0;
    int tree_alt_branch_hits = 0;
    int tree_oob = 0;
    for (int draw = 0; draw < N_DRAWS; ++draw) {
        int32_t tt[6];
        tt[0] = 0; // root
        tt[1] = sample_q_wor(-1);     // child 0 of root 0
        tt[4] = sample_q_wor(tt[1]);  // child 1 of root 0 (WITHOUT REPLACEMENT!)
        tt[2] = sample_q_wor(-1);     // child of 1
        tt[3] = sample_q_wor(-1);     // child of 2
        tt[5] = sample_q_wor(-1);     // child of 4
        CK(cudaMemcpy(d_tree_toks, tt, 24, cudaMemcpyHostToDevice));
        LeviathanSampleParamsGpu lp{0xCAFE5678ULL, static_cast<uint64_t>(draw), 1.0f / TEMP, MIN_P, TOP_P, TOP_K};
        CK(cudaMemcpy(d_lparams, &lp, sizeof(lp), cudaMemcpyHostToDevice));
        launch_leviathan_tree_gpu(
            d_tids, d_tlog, d_tree_toks, d_dids, d_dprb, d_pp, T_NODES,
            K_TARGET, K_TARGET, K_DRAFT, K_DRAFT, d_lparams, d_res);
        LeviathanResult hr{};
        CK(cudaMemcpy(&hr, d_res, sizeof(hr), cudaMemcpyDeviceToHost));
        int tok0 = hr.emitted_tokens[0];
        tree_counts[tok0]++;
        tree_acc_sum += hr.accepted_count;
        if (hr.accepted_count >= 1 && (((static_cast<uint32_t>(hr.pad) >> 4) & 0xFu) == 4u)) {
            ++tree_alt_branch_hits;
        }
        if (p_exact[tok0] == 0.0) ++tree_oob;
    }

    auto compute_kl = [&](const std::vector<int>& counts) -> double {
        double kl = 0.0;
        for (int i = 0; i < V_TEST; ++i) {
            double pe = static_cast<double>(counts[i]) / static_cast<double>(N_DRAWS);
            if (pe > 0.0 && p_exact[i] > 0.0) {
                kl += pe * std::log(pe / p_exact[i]);
            }
        }
        return kl;
    };
    double kl_chain = compute_kl(chain_counts);
    double kl_tree  = compute_kl(tree_counts);
    // Expected finite-sample bias of plug-in KL for support S and N draws is ~(S-1)/(2*N) (~0.0005 for S=11, N=10000)
    float us_chain = bench_ms([&]() {
        launch_leviathan_sparse_survivors_gpu(
            d_tids, d_tlog, d_dtoks, d_dids, d_dprb, 4, K_TARGET, K_TARGET, K_DRAFT, K_DRAFT, d_lparams, d_res);
    }, 10, 100) * 1000.0f;
    float us_tree = bench_ms([&]() {
        launch_leviathan_tree_gpu(
            d_tids, d_tlog, d_tree_toks, d_dids, d_dprb, d_pp, T_NODES,
            K_TARGET, K_TARGET, K_DRAFT, K_DRAFT, d_lparams, d_res);
    }, 10, 100) * 1000.0f;

    printf("  Target support (top_k=%d, top_p=%.2f, T=%.1f): %d / %d tokens survive\n", TOP_K, TOP_P, TEMP, support_cnt, V_TEST);
    printf("  Chain Leviathan (10,000 draws): KL=%.6f, oob=%d, mean_acc=%.3f, lat=%.1f us\n",
           kl_chain, chain_oob, static_cast<double>(chain_acc_sum) / N_DRAWS, us_chain);
    printf("  Tree-6 Leviathan (10,000 draws): KL=%.6f, oob=%d, mean_acc=%.3f (alt-branch hits=%d), lat=%.1f us\n",
           kl_tree, tree_oob, static_cast<double>(tree_acc_sum) / N_DRAWS, tree_alt_branch_hits, us_tree);

    REQUIRE(chain_oob == 0 && tree_oob == 0, "top_p=0.95 / top_k filter leaked filtered-out token!");
    REQUIRE(kl_chain < 0.005 && kl_tree < 0.005, "Leviathan Chain/Tree statistical KL exceeded 0.005!");
    REQUIRE(tree_alt_branch_hits > 500, "Tree-6 alt branch should have substantial stochastic acceptances!");

    CK(cudaFree(d_tids)); CK(cudaFree(d_tlog)); CK(cudaFree(d_dids)); CK(cudaFree(d_dprb));
    CK(cudaFree(d_dtoks)); CK(cudaFree(d_tree_toks)); CK(cudaFree(d_pp));
    CK(cudaFree(d_lparams)); CK(cudaFree(d_dparams)); CK(cudaFree(d_res));
}

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("=== V9 Wave A2 Verification Suite on %s (SM %d.%d, %d SMs) ===\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    test_1_gdp_fp8_and_fused_norm();
    test_2_devmask_tree_graph();
    test_3_commit_batch_and_snapshot();
    test_4_while_cumprod_gate();
    test_5_sparse_w2_cluster4_and_mlp768v2();
    test_6_wht16_and_fold_onorm();
    test_7_leviathan_chain_and_tree_kl();

    printf("\nALL 7 V9 WAVE A2 TESTS PASSED!\n");
    return 0;
}
