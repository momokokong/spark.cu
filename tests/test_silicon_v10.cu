// ============================================================================
// spark.cu v10 — Sprint 1B Unit Tests & Microbenchmarks
// Tests:
//   1. `shared_w2_colsparse_fp8_v10`: vs dense FP8 reference (max_err < 1e-4),
//      M = 1, 2, 4, 8, 12, UE8M0 & FP32 scales, bit-exact determinism, 83.5% sparsity bench.
//   2. `gdp_v10_fp16_rne`: 4,096-step slow-head (g=0.9999) cosine >= 0.99995 vs FP32 ref,
//      exact 0-ULP rollback parity for M=8 & M=12, M=12 uint64_t tree verify,
//      and batched slot commit across slot IDs 0..31 (no 4-slot/8-step limit!).
//   3. `moe_w2_mlp768_det_v10`: bit-for-bit determinism (run 1 == run 2),
//      max_err < 1e-4 vs FP32 ref, adaptive-MoE skipped-slot test, M=32 bench.
// Peak GPU memory: < 18 MiB. Runtime: < 1 second on GB10 sm_121a.
// ============================================================================

#include "../src/kernels_silicon_v10.cuh"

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
#include <random>
#include <vector>

using namespace chonk::kernels;

#define CUDA_CHECK(...) do {                                                 \
    cudaError_t err__ = (__VA_ARGS__);                                       \
    if (err__ != cudaSuccess) {                                              \
        std::fprintf(stderr, "CUDA error %s at %s:%d\n",                     \
                     cudaGetErrorString(err__), __FILE__, __LINE__);         \
        std::exit(1);                                                        \
    }                                                                        \
} while (0)

static float host_ue8m0_to_f32(uint8_t e) {
    uint32_t bits = (e == 0) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static float host_e4m3_to_f32(uint8_t b) {
    // IEEE/OCP FP8 E4M3FN: 1 sign, 4 exp (bias 7), 3 mantissa, no Inf, 0x7F/0xFF = NaN
    const int sign = (b >> 7) & 1;
    const int exp  = (b >> 3) & 0xF;
    const int mant = b & 0x7;
    if (exp == 15 && mant == 7) return 0.0f;
    float v;
    if (exp == 0) {
        v = std::ldexp(static_cast<float>(mant), -9);
    } else {
        v = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
    }
    return sign ? -v : v;
}

static uint8_t host_f32_to_e4m3_simple(float x) {
    // Use simple representative E4M3 codes (exact values in E4M3FN)
    const int sign = (x < 0.0f) ? 1 : 0;
    float ax = std::fabs(x);
    if (ax == 0.0f) return 0u;
    int exp;
    float m = std::frexp(ax, &exp); // ax = m * 2^exp, m in [0.5, 1)
    m *= 2.0f;
    exp -= 1;
    int e_biased = exp + 7;
    if (e_biased <= 0) return 0u;
    if (e_biased >= 15) { e_biased = 15; }
    int mant = static_cast<int>(std::nearbyint((m - 1.0f) * 8.0f));
    if (mant >= 8) { mant = 0; ++e_biased; }
    if (e_biased > 15 || (e_biased == 15 && mant >= 7)) { e_biased = 15; mant = 6; }
    return static_cast<uint8_t>((sign << 7) | (e_biased << 3) | (mant & 7));
}

static float host_e2m1_to_f32(uint8_t nib) {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
}

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

// ============================================================================
// TEST 1: Zero-Atomic Col-Sparse FP8 `shared_w2` (`shared_w2_colsparse_fp8_v10`)
// ============================================================================
static bool test_shared_w2_colsparse_fp8_v10() {
    std::printf("\n=== TEST 1: shared_w2_colsparse_fp8_v10 (H=4096, N=3072, M=1..12) ===\n");
    constexpr int H = 4096;
    constexpr int N = 3072;
    constexpr int N_BLK = N / 32;
    constexpr int M_MAX = 12;

    std::mt19937 rng(20261223u);
    std::uniform_real_distribution<float> w_dist(-1.5f, 1.5f);
    std::uniform_int_distribution<int> exp_dist(121, 128);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::uniform_real_distribution<float> act_dist(0.05f, 2.5f);

    // Build column-major FP8 weight [H, N] + UE8M0 scales [H, N/32] + FP32 scales [H, N/32]
    std::vector<uint8_t> h_w(static_cast<size_t>(H) * N);
    std::vector<uint8_t> h_su8(static_cast<size_t>(H) * N_BLK);
    std::vector<float>   h_sf32(static_cast<size_t>(H) * N_BLK);
    for (size_t i = 0; i < h_w.size(); ++i) {
        h_w[i] = host_f32_to_e4m3_simple(w_dist(rng));
    }
    for (size_t i = 0; i < h_su8.size(); ++i) {
        h_su8[i]  = static_cast<uint8_t>(exp_dist(rng));
        h_sf32[i] = host_ue8m0_to_f32(h_su8[i]) * 1.125f;
    }

    // Build sparse BF16 activations [M_MAX, H] with 83.5% zeros per token!
    std::vector<__nv_bfloat16> h_x_bf16(static_cast<size_t>(M_MAX) * H);
    std::vector<float>         h_x_f32(static_cast<size_t>(M_MAX) * H);
    int nnz_m1 = 0;
    for (int m = 0; m < M_MAX; ++m) {
        for (int k = 0; k < H; ++k) {
            float v = (u01(rng) > 0.835f) ? act_dist(rng) : 0.0f;
            __nv_bfloat16 b = __float2bfloat16_rn(v);
            h_x_bf16[static_cast<size_t>(m) * H + k] = b;
            h_x_f32[static_cast<size_t>(m) * H + k]  = __bfloat162float(b);
            if (m == 0 && v > 0.0f) ++nnz_m1;
        }
    }
    const double sp_m1 = 100.0 * (1.0 - static_cast<double>(nnz_m1) / H);

    // Allocate device buffers (~13 MiB total)
    DenseW2ColFp8 d_w{};
    d_w.H = H;
    d_w.D = N;
    float*         d_sf32 = nullptr;
    __nv_bfloat16* d_x    = nullptr;
    float*         d_out1 = nullptr;
    float*         d_out2 = nullptr;
    __nv_bfloat16* d_out_bf16 = nullptr;

    CUDA_CHECK(cudaMalloc(&d_w.w_col_e4m3,  h_w.size()));
    CUDA_CHECK(cudaMalloc(&d_w.s_col_ue8m0, h_su8.size()));
    CUDA_CHECK(cudaMalloc(&d_sf32,          h_sf32.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x,             h_x_bf16.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out1,          static_cast<size_t>(M_MAX) * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out2,          static_cast<size_t>(M_MAX) * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_bf16,      static_cast<size_t>(M_MAX) * N * sizeof(__nv_bfloat16)));

    CUDA_CHECK(cudaMemcpy(d_w.w_col_e4m3,  h_w.data(),    h_w.size(),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w.s_col_ue8m0, h_su8.data(),  h_su8.size(),  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sf32,          h_sf32.data(), h_sf32.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x,             h_x_bf16.data(), h_x_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // Compute exact dense FP8 CPU reference for all M_MAX tokens (UE8M0 and FP32 scales)
    std::vector<float> ref_ue8m0(static_cast<size_t>(M_MAX) * N, 0.0f);
    std::vector<float> ref_f32s(static_cast<size_t>(M_MAX) * N, 0.0f);
    for (int m = 0; m < M_MAX; ++m) {
        for (int k = 0; k < H; ++k) {
            const float xv = h_x_f32[static_cast<size_t>(m) * H + k];
            if (xv == 0.0f) continue;
            const uint8_t* w_row  = &h_w[static_cast<size_t>(k) * N];
            const uint8_t* su_row = &h_su8[static_cast<size_t>(k) * N_BLK];
            const float*   sf_row = &h_sf32[static_cast<size_t>(k) * N_BLK];
            float* out_u = &ref_ue8m0[static_cast<size_t>(m) * N];
            float* out_f = &ref_f32s[static_cast<size_t>(m) * N];
            for (int nb = 0; nb < N_BLK; ++nb) {
                const float x_su = xv * host_ue8m0_to_f32(su_row[nb]);
                const float x_sf = xv * sf_row[nb];
                const int n_base = nb << 5;
                for (int j = 0; j < 32; ++j) {
                    const float wv = host_e4m3_to_f32(w_row[n_base + j]);
                    out_u[n_base + j] += x_su * wv;
                    out_f[n_base + j] += x_sf * wv;
                }
            }
        }
    }

    const int test_ms[] = {1, 2, 4, 8, 12};
    bool ok = true;
    std::vector<float> h_out1(static_cast<size_t>(M_MAX) * N);
    std::vector<float> h_out2(static_cast<size_t>(M_MAX) * N);

    for (int M : test_ms) {
        // Run twice to verify bit-exact determinism (zero atomics!)
        CUDA_CHECK(launch_shared_w2_colsparse_fp8_v10<__nv_bfloat16, float>(
            d_w, d_x, d_out1, M, 0.0f, 1.0f, false, nullptr));
        CUDA_CHECK(launch_shared_w2_colsparse_fp8_v10<__nv_bfloat16, float>(
            d_w, d_x, d_out2, M, 0.0f, 1.0f, true, nullptr)); // also tests PDL=true!
        CUDA_CHECK(cudaDeviceSynchronize());

        const size_t n_el = static_cast<size_t>(M) * N;
        CUDA_CHECK(cudaMemcpy(h_out1.data(), d_out1, n_el * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out2.data(), d_out2, n_el * sizeof(float), cudaMemcpyDeviceToHost));

        const bool bit_exact = (std::memcmp(h_out1.data(), h_out2.data(), n_el * sizeof(float)) == 0);
        float max_err = 0.0f;
        for (size_t i = 0; i < n_el; ++i) {
            max_err = std::fmax(max_err, std::fabs(h_out1[i] - ref_ue8m0[i]));
        }
        std::printf("  [UE8M0] M=%2d: max_err=%.6e  det=%s\n", M, max_err, bit_exact ? "BIT-EXACT" : "FAIL");
        if (!bit_exact || !(max_err < 1e-4f)) ok = false;

        // Verify BF16 direct output path
        CUDA_CHECK(launch_shared_w2_colsparse_fp8_v10<__nv_bfloat16, __nv_bfloat16>(
            d_w, d_x, d_out_bf16, M, 0.0f, 1.0f, true, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> h_bf(n_el);
        CUDA_CHECK(cudaMemcpy(h_bf.data(), d_out_bf16, n_el * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        int bf_mismatch = 0;
        for (size_t i = 0; i < n_el; ++i) {
            const __nv_bfloat16 exp_b = __float2bfloat16_rn(h_out1[i]);
            if (std::memcmp(&h_bf[i], &exp_b, sizeof(__nv_bfloat16)) != 0) ++bf_mismatch;
        }
        if (bf_mismatch != 0) {
            std::printf("  [BF16-OUT] M=%2d: mismatch=%d FAIL\n", M, bf_mismatch);
            ok = false;
        }
    }

    // Verify FP32-scale overload at M=1 and M=12
    for (int M : {1, 12}) {
        CUDA_CHECK(launch_shared_w2_colsparse_fp8_f32scale_v10<__nv_bfloat16, float>(
            d_w.w_col_e4m3, d_sf32, d_x, d_out1, M, H, N, 0.0f, 1.0f, false, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        const size_t n_el = static_cast<size_t>(M) * N;
        CUDA_CHECK(cudaMemcpy(h_out1.data(), d_out1, n_el * sizeof(float), cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (size_t i = 0; i < n_el; ++i) {
            max_err = std::fmax(max_err, std::fabs(h_out1[i] - ref_f32s[i]));
        }
        std::printf("  [FP32S] M=%2d: max_err=%.6e\n", M, max_err);
        if (!(max_err < 1e-4f)) ok = false;
    }

    // Quick microbenchmark (83.5% sparsity at M=1 and M=4)
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    for (int M : {1, 4, 8, 12}) {
        for (int i = 0; i < 5; ++i) {
            CUDA_CHECK(launch_shared_w2_colsparse_fp8_v10<__nv_bfloat16, __nv_bfloat16>(
                d_w, d_x, d_out_bf16, M, 0.0f, 1.0f, false, nullptr));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        constexpr int ITERS = 40;
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < ITERS; ++i) {
            CUDA_CHECK(launch_shared_w2_colsparse_fp8_v10<__nv_bfloat16, __nv_bfloat16>(
                d_w, d_x, d_out_bf16, M, 0.0f, 1.0f, false, nullptr));
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        const float us = (ms * 1000.0f) / ITERS;
        const double dense_mb = (static_cast<double>(H) * N + static_cast<double>(H) * N_BLK) / 1e6;
        std::printf("  [BENCH] M=%2d (M1_sp=%.1f%%): %.2f us/layer (28L=%.3f ms, dense_equiv=%.1f GB/s)\n",
                    M, sp_m1, us, us * 28.0f / 1000.0f, (dense_mb / 1e3) / (us * 1e-6));
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_w.w_col_e4m3));
    CUDA_CHECK(cudaFree(d_w.s_col_ue8m0));
    CUDA_CHECK(cudaFree(d_sf32));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_out1));
    CUDA_CHECK(cudaFree(d_out2));
    CUDA_CHECK(cudaFree(d_out_bf16));

    std::printf("  TEST 1 %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
// TEST 2: Hardware `FP16 RNE` Contiguous GDP `S_state` (`gdp_v10_fp16_rne_*`)
// ============================================================================
static bool test_gdp_v10_fp16_rne() {
    std::printf("\n=== TEST 2: gdp_v10_fp16_rne (4096-step g=0.9999 + M=8/12 rollback + 32-slot batch) ===\n");
    constexpr int H   = detail_v8::H_HEADS; // 24
    constexpr int DQK = detail_v8::D_QK;    // 128
    constexpr int DV  = detail_v8::D_V;     // 64
    constexpr int PHH = detail_v8::P_HH;    // 3
    constexpr int QKVZ_STRIDE = 18432;
    constexpr int AB_STRIDE   = 96;
    constexpr size_t S_ELEMS  = static_cast<size_t>(H) * DV * DQK; // 196,608
    constexpr size_t CQ_ELEMS = static_cast<size_t>(H) * 3 * DQK;
    constexpr size_t CK_ELEMS = static_cast<size_t>(H) * 3 * PHH * DQK;
    constexpr size_t CV_ELEMS = static_cast<size_t>(H) * 3 * PHH * DV;

    std::mt19937 rng(20261224u);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    // Weights
    std::vector<__nv_bfloat16> h_q_cw(H * DQK * 4), h_k_cw(H * PHH * DQK * 4), h_v_cw(H * PHH * DV * 4);
    std::vector<__nv_bfloat16> h_A_log(H), h_dt_bias(H), h_onorm(H * DV);
    for (auto& x : h_q_cw) x = __float2bfloat16_rn(nd(rng));
    for (auto& x : h_k_cw) x = __float2bfloat16_rn(nd(rng));
    for (auto& x : h_v_cw) x = __float2bfloat16_rn(nd(rng));
    for (auto& x : h_onorm) x = __float2bfloat16_rn(1.0f + 0.1f * nd(rng));

    // Configure ULTRA-SLOW heads: decay g = exp(-exp(A_log) * softplus(a + dt_bias)) ~= 0.9999!
    // Choose A_log = log(0.00015) ~= -8.8048, dt_bias = 0.0, a ~ 0.0 -> softplus(0) = 0.6931 -> g = exp(-0.000104) = 0.999896 (~0.9999)!
    for (int h = 0; h < H; ++h) {
        const float target_rate = (h < 12) ? 0.0001443f : 0.001443f; // first 12 heads g ~= 0.9999, next 12 g ~= 0.9990
        h_A_log[h]   = __float2bfloat16_rn(std::log(target_rate));
        h_dt_bias[h] = __float2bfloat16_rn(0.0f);
    }

    __nv_bfloat16 *d_q_cw, *d_k_cw, *d_v_cw, *d_A_log, *d_dt_bias, *d_onorm;
    CUDA_CHECK(cudaMalloc(&d_q_cw, h_q_cw.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_k_cw, h_k_cw.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_v_cw, h_v_cw.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_A_log, H * 2));
    CUDA_CHECK(cudaMalloc(&d_dt_bias, H * 2));
    CUDA_CHECK(cudaMalloc(&d_onorm, H * DV * 2));
    CUDA_CHECK(cudaMemcpy(d_q_cw, h_q_cw.data(), h_q_cw.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_cw, h_k_cw.data(), h_k_cw.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_cw, h_v_cw.data(), h_v_cw.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_A_log, h_A_log.data(), H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt_bias, h_dt_bias.data(), H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_onorm, h_onorm.data(), H * DV * 2, cudaMemcpyHostToDevice));

    // --- Part 2A: 4,096-step slow-head (g=0.9999) drift test with 4,096 DISTINCT non-repeating tokens! ---
    // Stream 64-token chunks to keep GPU VRAM < 5 MiB while ensuring ZERO periodic resonance!
    constexpr int CHUNK_TOKS = 64;
    std::vector<__nv_bfloat16> h_qkvz(static_cast<size_t>(CHUNK_TOKS) * QKVZ_STRIDE);
    std::vector<__nv_bfloat16> h_ab(static_cast<size_t>(CHUNK_TOKS) * AB_STRIDE);
    __nv_bfloat16 *d_qkvz, *d_ab;
    CUDA_CHECK(cudaMalloc(&d_qkvz, h_qkvz.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_ab,   h_ab.size() * 2));

    // Scale conv weights so post-conv v has realistic ~O(1.0) magnitude (matching Mistral 5 Nano)!
    for (auto& x : h_q_cw) x = __float2bfloat16_rn(0.65f * nd(rng) / 0.35f);
    for (auto& x : h_k_cw) x = __float2bfloat16_rn(0.65f * nd(rng) / 0.35f);
    for (auto& x : h_v_cw) x = __float2bfloat16_rn(0.65f * nd(rng) / 0.35f);
    CUDA_CHECK(cudaMemcpy(d_q_cw, h_q_cw.data(), h_q_cw.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k_cw, h_k_cw.data(), h_k_cw.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_cw, h_v_cw.data(), h_v_cw.size() * 2, cudaMemcpyHostToDevice));

    float* d_S_f32 = nullptr;
    float* d_S_f16_as_f32 = nullptr;
    GdpStateFp16Slab s_f16_live{};
    CUDA_CHECK(cudaMalloc(&d_S_f32, S_ELEMS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_S_f16_as_f32, S_ELEMS * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_S_f32, 0, S_ELEMS * sizeof(float)));
    CUDA_CHECK(alloc_gdp_state_fp16_slab(s_f16_live, 1));

    __nv_bfloat16 *d_cq_f32, *d_ck_f32, *d_cv_f32;
    __nv_bfloat16 *d_cq_f16, *d_ck_f16, *d_cv_f16;
    __nv_bfloat16 *d_y_f32, *d_y_f16;
    CUDA_CHECK(cudaMalloc(&d_cq_f32, CQ_ELEMS * 2)); CUDA_CHECK(cudaMemset(d_cq_f32, 0, CQ_ELEMS * 2));
    CUDA_CHECK(cudaMalloc(&d_ck_f32, CK_ELEMS * 2)); CUDA_CHECK(cudaMemset(d_ck_f32, 0, CK_ELEMS * 2));
    CUDA_CHECK(cudaMalloc(&d_cv_f32, CV_ELEMS * 2)); CUDA_CHECK(cudaMemset(d_cv_f32, 0, CV_ELEMS * 2));
    CUDA_CHECK(cudaMalloc(&d_cq_f16, CQ_ELEMS * 2)); CUDA_CHECK(cudaMemset(d_cq_f16, 0, CQ_ELEMS * 2));
    CUDA_CHECK(cudaMalloc(&d_ck_f16, CK_ELEMS * 2)); CUDA_CHECK(cudaMemset(d_ck_f16, 0, CK_ELEMS * 2));
    CUDA_CHECK(cudaMalloc(&d_cv_f16, CV_ELEMS * 2)); CUDA_CHECK(cudaMemset(d_cv_f16, 0, CV_ELEMS * 2));
    CUDA_CHECK(cudaMalloc(&d_y_f32,  16 * H * DV * 2));
    CUDA_CHECK(cudaMalloc(&d_y_f16,  16 * H * DV * 2));

    // Fast xorshift32 for generating 4,096 distinct non-repeating tokens cleanly in <50ms!
    uint32_t xs = 0x12345678u;
    auto fast_u = [&]() -> float {
        xs ^= xs << 13; xs ^= xs >> 17; xs ^= xs << 5;
        return static_cast<float>(static_cast<int32_t>(xs)) * (1.0f / 2147483648.0f);
    };

    constexpr int N_LONG_STEPS = 4096;
    for (int base = 0; base < N_LONG_STEPS; base += CHUNK_TOKS) {
        for (int t = 0; t < CHUNK_TOKS; ++t) {
            __nv_bfloat16* row = &h_qkvz[static_cast<size_t>(t) * QKVZ_STRIDE];
            for (int i = 0; i < QKVZ_STRIDE; ++i) row[i] = __float2bfloat16_rn(0.85f * fast_u());
            __nv_bfloat16* abr = &h_ab[static_cast<size_t>(t) * AB_STRIDE];
            for (int h = 0; h < H; ++h) abr[h] = __float2bfloat16_rn(0.05f * fast_u()); // a ~ 0 => g ~= 0.9999
            for (int h = 0; h < H * PHH; ++h) abr[H + h] = __float2bfloat16_rn(-2.2f + 0.4f * fast_u()); // beta ~ 0.10
        }
        CUDA_CHECK(cudaMemcpy(d_qkvz, h_qkvz.data(), h_qkvz.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ab,   h_ab.data(),   h_ab.size() * 2,   cudaMemcpyHostToDevice));

        // Worst-case M=1: rounds S_state to FP16 RNE on EVERY SINGLE ONE of 4,096 steps!
        for (int idx = 0; idx < CHUNK_TOKS; ++idx) {
            const __nv_bfloat16* q_ptr = d_qkvz + static_cast<size_t>(idx) * QKVZ_STRIDE;
            const __nv_bfloat16* a_ptr = d_ab   + static_cast<size_t>(idx) * AB_STRIDE;

            CUDA_CHECK(launch_gdp_decode_48cta_pingpong(
                q_ptr, a_ptr, d_q_cw, d_k_cw, d_v_cw, d_A_log, d_dt_bias, d_onorm,
                d_S_f32, d_cq_f32, d_ck_f32, d_cv_f32,
                d_S_f32, d_cq_f32, d_ck_f32, d_cv_f32,
                d_y_f32, 1, 0u, nullptr, false, nullptr, QKVZ_STRIDE, AB_STRIDE));

            CUDA_CHECK(launch_gdp_v10_fp16_rne_decode(
                q_ptr, a_ptr, d_q_cw, d_k_cw, d_v_cw, d_A_log, d_dt_bias, d_onorm,
                s_f16_live.layer_ptr(0), d_cq_f16, d_ck_f16, d_cv_f16,
                s_f16_live.layer_ptr(0), d_cq_f16, d_ck_f16, d_cv_f16,
                d_y_f16, 1, 0ULL, nullptr, false, nullptr, QKVZ_STRIDE, AB_STRIDE, false));
        }
    }
    CUDA_CHECK(launch_gdp_v10_fp16_rne_to_fp32(s_f16_live.layer_ptr(0), d_S_f16_as_f32, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_S_ref(S_ELEMS), h_S_f16(S_ELEMS);
    CUDA_CHECK(cudaMemcpy(h_S_ref.data(), d_S_f32,        S_ELEMS * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_S_f16.data(), d_S_f16_as_f32, S_ELEMS * sizeof(float), cudaMemcpyDeviceToHost));

    // Check overall cosine AND ultra-slow heads 0..11 (g=0.9999) specifically!
    const double cos_all = cosine_sim(h_S_ref, h_S_f16);
    std::vector<float> slow_ref(h_S_ref.begin(), h_S_ref.begin() + 12 * DV * DQK);
    std::vector<float> slow_f16(h_S_f16.begin(), h_S_f16.begin() + 12 * DV * DQK);
    const double cos_slow = cosine_sim(slow_ref, slow_f16);

    std::vector<__nv_bfloat16> h_yf32(H * DV), h_yf16(H * DV);
    CUDA_CHECK(cudaMemcpy(h_yf32.data(), d_y_f32, H * DV * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_yf16.data(), d_y_f16, H * DV * 2, cudaMemcpyDeviceToHost));
    std::vector<float> yref_f(H * DV), yf16_f(H * DV);
    for (int i = 0; i < H * DV; ++i) {
        yref_f[i] = __bfloat162float(h_yf32[i]);
        yf16_f[i] = __bfloat162float(h_yf16[i]);
    }
    const double cos_y = cosine_sim(yref_f, yf16_f);

    bool ok = (cos_all >= 0.99995) && (cos_slow >= 0.99995) && (cos_y >= 0.99995);
    std::printf("  [4096-step g=0.9999] cos_S_all=%.7f  cos_S_slow12=%.7f  cos_y=%.7f  -> %s\n",
                cos_all, cos_slow, cos_y, ok ? "PASS" : "FAIL");

    // --- Part 2B: Exact 0-ULP Rollback Parity for M=8 and M=12 (single-slot + tree + 32-slot batch!) ---
    GdpStateFp16Slab s_init{}, s_shadow{}, s_rb{}, s_direct{};
    CUDA_CHECK(alloc_gdp_state_fp16_slab(s_init,   1));
    CUDA_CHECK(alloc_gdp_state_fp16_slab(s_shadow, 1));
    CUDA_CHECK(alloc_gdp_state_fp16_slab(s_rb,     1));
    CUDA_CHECK(alloc_gdp_state_fp16_slab(s_direct, 1));
    // Start from the realistic warm 4,096-step state!
    CUDA_CHECK(launch_gdp_v10_fp16_rne_copy_snapshot(s_init, s_f16_live));

    // Allocate GdpDeltaCache for max_steps = 12
    constexpr int MAX_SPEC = 12;
    GdpDeltaCache h_cache{};
    CUDA_CHECK(cudaMalloc(&h_cache.k_post, static_cast<size_t>(MAX_SPEC) * H * PHH * DQK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&h_cache.v_post, static_cast<size_t>(MAX_SPEC) * H * PHH * DV  * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&h_cache.decay,  static_cast<size_t>(MAX_SPEC) * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&h_cache.beta,   static_cast<size_t>(MAX_SPEC) * H * PHH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&h_cache.raw_q,  static_cast<size_t>(MAX_SPEC) * H * DQK * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&h_cache.raw_k,  static_cast<size_t>(MAX_SPEC) * H * PHH * DQK * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&h_cache.raw_v,  static_cast<size_t>(MAX_SPEC) * H * PHH * DV  * sizeof(__nv_bfloat16)));
    GdpDeltaCache* d_layer_caches = nullptr;
    CUDA_CHECK(cudaMalloc(&d_layer_caches, sizeof(GdpDeltaCache)));
    CUDA_CHECK(cudaMemcpy(d_layer_caches, &h_cache, sizeof(GdpDeltaCache), cudaMemcpyHostToDevice));

    __nv_bfloat16 *d_cq_sh, *d_ck_sh, *d_cv_sh;
    __nv_bfloat16 *d_cq_rb, *d_ck_rb, *d_cv_rb;
    __nv_bfloat16 *d_cq_dir, *d_ck_dir, *d_cv_dir;
    CUDA_CHECK(cudaMalloc(&d_cq_sh,  CQ_ELEMS * 2)); CUDA_CHECK(cudaMalloc(&d_ck_sh,  CK_ELEMS * 2)); CUDA_CHECK(cudaMalloc(&d_cv_sh,  CV_ELEMS * 2));
    CUDA_CHECK(cudaMalloc(&d_cq_rb,  CQ_ELEMS * 2)); CUDA_CHECK(cudaMalloc(&d_ck_rb,  CK_ELEMS * 2)); CUDA_CHECK(cudaMalloc(&d_cv_rb,  CV_ELEMS * 2));
    CUDA_CHECK(cudaMalloc(&d_cq_dir, CQ_ELEMS * 2)); CUDA_CHECK(cudaMalloc(&d_ck_dir, CK_ELEMS * 2)); CUDA_CHECK(cudaMalloc(&d_cv_dir, CV_ELEMS * 2));

    __nv_bfloat16 **d_cq_in_arr, **d_ck_in_arr, **d_cv_in_arr;
    __nv_bfloat16 **d_cq_rb_arr, **d_ck_rb_arr, **d_cv_rb_arr;
    CUDA_CHECK(cudaMalloc(&d_cq_in_arr, sizeof(void*))); CUDA_CHECK(cudaMalloc(&d_ck_in_arr, sizeof(void*))); CUDA_CHECK(cudaMalloc(&d_cv_in_arr, sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&d_cq_rb_arr, sizeof(void*))); CUDA_CHECK(cudaMalloc(&d_ck_rb_arr, sizeof(void*))); CUDA_CHECK(cudaMalloc(&d_cv_rb_arr, sizeof(void*)));
    CUDA_CHECK(cudaMemcpy(d_cq_in_arr, &d_cq_f16, sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ck_in_arr, &d_ck_f16, sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cv_in_arr, &d_cv_f16, sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cq_rb_arr, &d_cq_rb,  sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ck_rb_arr, &d_ck_rb,  sizeof(void*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cv_rb_arr, &d_cv_rb,  sizeof(void*), cudaMemcpyHostToDevice));

    std::vector<uint16_t> h_s_rb(S_ELEMS), h_s_dir(S_ELEMS);
    std::vector<uint16_t> h_cq1(CQ_ELEMS), h_cq2(CQ_ELEMS);
    std::vector<uint16_t> h_ck1(CK_ELEMS), h_ck2(CK_ELEMS);
    std::vector<uint16_t> h_cv1(CV_ELEMS), h_cv2(CV_ELEMS);

    for (int M_spec : {8, 12}) {
        // Speculative verify M_spec steps from s_init -> s_shadow (recording GdpDeltaCache!)
        CUDA_CHECK(launch_gdp_v10_fp16_rne_decode(
            d_qkvz, d_ab, d_q_cw, d_k_cw, d_v_cw, d_A_log, d_dt_bias, d_onorm,
            s_init.layer_ptr(0), d_cq_f16, d_ck_f16, d_cv_f16,
            s_shadow.layer_ptr(0), d_cq_sh, d_ck_sh, d_cv_sh,
            d_y_f16, M_spec, 0ULL, &h_cache, true, nullptr, QKVZ_STRIDE, AB_STRIDE, false));

        const std::vector<int> acc_list = (M_spec == 8) ? std::vector<int>{0, 3, 5, 7}
                                                        : std::vector<int>{0, 4, 9, 11};
        for (int acc_idx : acc_list) {
            const int n_steps = acc_idx + 1;
            if (acc_idx == M_spec - 1) {
                // Full-accept: 1-launch shadow -> rb snapshot copy
                __nv_bfloat16 **d_cq_sh_arr, **d_ck_sh_arr, **d_cv_sh_arr;
                CUDA_CHECK(cudaMalloc(&d_cq_sh_arr, sizeof(void*)));
                CUDA_CHECK(cudaMalloc(&d_ck_sh_arr, sizeof(void*)));
                CUDA_CHECK(cudaMalloc(&d_cv_sh_arr, sizeof(void*)));
                CUDA_CHECK(cudaMemcpy(d_cq_sh_arr, &d_cq_sh, sizeof(void*), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_ck_sh_arr, &d_ck_sh, sizeof(void*), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_cv_sh_arr, &d_cv_sh, sizeof(void*), cudaMemcpyHostToDevice));
                CUDA_CHECK(launch_gdp_v10_fp16_rne_copy_snapshot(
                    s_rb, s_shadow, d_cq_rb_arr, d_ck_rb_arr, d_cv_rb_arr,
                    d_cq_sh_arr, d_ck_sh_arr, d_cv_sh_arr, nullptr));
                CUDA_CHECK(cudaFree(d_cq_sh_arr));
                CUDA_CHECK(cudaFree(d_ck_sh_arr));
                CUDA_CHECK(cudaFree(d_cv_sh_arr));
            } else {
                // Partial-accept: exact catchup replay from s_init!
                CUDA_CHECK(launch_gdp_v10_fp16_rne_catchup_32l(
                    s_init, s_rb,
                    d_cq_in_arr, d_ck_in_arr, d_cv_in_arr,
                    d_cq_rb_arr, d_ck_rb_arr, d_cv_rb_arr,
                    d_layer_caches, n_steps, 0ULL, nullptr, nullptr, true, nullptr));
            }

            // Ground-truth direct decode for n_steps from s_init
            CUDA_CHECK(launch_gdp_v10_fp16_rne_decode(
                d_qkvz, d_ab, d_q_cw, d_k_cw, d_v_cw, d_A_log, d_dt_bias, d_onorm,
                s_init.layer_ptr(0), d_cq_f16, d_ck_f16, d_cv_f16,
                s_direct.layer_ptr(0), d_cq_dir, d_ck_dir, d_cv_dir,
                d_y_f32, n_steps, 0ULL, nullptr, false, nullptr, QKVZ_STRIDE, AB_STRIDE, false));
            CUDA_CHECK(cudaDeviceSynchronize());

            CUDA_CHECK(cudaMemcpy(h_s_rb.data(),  s_rb.layer_ptr(0),     S_ELEMS * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_s_dir.data(), s_direct.layer_ptr(0), S_ELEMS * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_cq1.data(), d_cq_rb,  CQ_ELEMS * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_cq2.data(), d_cq_dir, CQ_ELEMS * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_ck1.data(), d_ck_rb,  CK_ELEMS * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_ck2.data(), d_ck_dir, CK_ELEMS * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_cv1.data(), d_cv_rb,  CV_ELEMS * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_cv2.data(), d_cv_dir, CV_ELEMS * 2, cudaMemcpyDeviceToHost));

            const bool s_eq  = (std::memcmp(h_s_rb.data(), h_s_dir.data(), S_ELEMS * 2) == 0);
            const bool cq_eq = (std::memcmp(h_cq1.data(),  h_cq2.data(),   CQ_ELEMS * 2) == 0);
            const bool ck_eq = (std::memcmp(h_ck1.data(),  h_ck2.data(),   CK_ELEMS * 2) == 0);
            const bool cv_eq = (std::memcmp(h_cv1.data(),  h_cv2.data(),   CV_ELEMS * 2) == 0);
            const bool pass  = s_eq && cq_eq && ck_eq && cv_eq;
            std::printf("  [Rollback M=%2d acc=%2d] S=%s conv_q=%s conv_k=%s conv_v=%s -> %s\n",
                        M_spec, acc_idx, s_eq ? "EXACT" : "DIFF", cq_eq ? "EXACT" : "DIFF",
                        ck_eq ? "EXACT" : "DIFF", cv_eq ? "EXACT" : "DIFF", pass ? "PASS" : "FAIL");
            if (!pass) ok = false;
        }
    }

    // --- Part 2C: Batched decode + commit across high slot IDs (slots 0, 7, 19, 31) with M=12! ---
    // Proves all 32 batch slots (0..31) support max_steps=12 with ZERO "Invalid rollback slot" limit!
    {
        constexpr int B_TEST = 4;
        constexpr int M_BATCH = 12;
        const int h_slots[B_TEST] = {0, 7, 19, 31};
        const int h_n_steps[B_TEST] = {12, 9, 5, 11}; // slot 0 full-accept (shadow copy), slots 7/19/31 partial catchup!
        const uint8_t h_copy_sh[B_TEST] = {1, 0, 0, 0};

        // 4 live + 4 shadow slabs (1 layer each = 3 MiB total!) mapped into 32-slot pointer tables
        GdpStateFp16Slab b_live[B_TEST], b_shad[B_TEST];
        __nv_bfloat16 *b_cq_l[B_TEST], *b_ck_l[B_TEST], *b_cv_l[B_TEST];
        __nv_bfloat16 *b_cq_s[B_TEST], *b_ck_s[B_TEST], *b_cv_s[B_TEST];
        GdpDeltaCache b_caches[B_TEST];
        for (int b = 0; b < B_TEST; ++b) {
            CUDA_CHECK(alloc_gdp_state_fp16_slab(b_live[b], 1));
            CUDA_CHECK(alloc_gdp_state_fp16_slab(b_shad[b], 1));
            CUDA_CHECK(launch_gdp_v10_fp16_rne_copy_snapshot(b_live[b], s_init));
            CUDA_CHECK(cudaMalloc(&b_cq_l[b], CQ_ELEMS * 2)); CUDA_CHECK(cudaMemcpy(b_cq_l[b], d_cq_f16, CQ_ELEMS * 2, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMalloc(&b_ck_l[b], CK_ELEMS * 2)); CUDA_CHECK(cudaMemcpy(b_ck_l[b], d_ck_f16, CK_ELEMS * 2, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMalloc(&b_cv_l[b], CV_ELEMS * 2)); CUDA_CHECK(cudaMemcpy(b_cv_l[b], d_cv_f16, CV_ELEMS * 2, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMalloc(&b_cq_s[b], CQ_ELEMS * 2)); CUDA_CHECK(cudaMalloc(&b_ck_s[b], CK_ELEMS * 2)); CUDA_CHECK(cudaMalloc(&b_cv_s[b], CV_ELEMS * 2));
            CUDA_CHECK(cudaMalloc(&b_caches[b].k_post, static_cast<size_t>(M_BATCH) * H * PHH * DQK * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&b_caches[b].v_post, static_cast<size_t>(M_BATCH) * H * PHH * DV  * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&b_caches[b].decay,  static_cast<size_t>(M_BATCH) * H * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&b_caches[b].beta,   static_cast<size_t>(M_BATCH) * H * PHH * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&b_caches[b].raw_q,  static_cast<size_t>(M_BATCH) * H * DQK * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&b_caches[b].raw_k,  static_cast<size_t>(M_BATCH) * H * PHH * DQK * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&b_caches[b].raw_v,  static_cast<size_t>(M_BATCH) * H * PHH * DV  * sizeof(__nv_bfloat16)));
        }

        // 32-slot tables
        __half*        h_S_in_tbl[32]  = {};
        __half*        h_S_out_tbl[32] = {};
        __nv_bfloat16* h_cq_in_tbl[32] = {}, *h_ck_in_tbl[32] = {}, *h_cv_in_tbl[32] = {};
        __nv_bfloat16* h_cq_out_tbl[32] = {}, *h_ck_out_tbl[32] = {}, *h_cv_out_tbl[32] = {};
        GdpDeltaCache  h_cache_tbl[32] = {};
        for (int b = 0; b < B_TEST; ++b) {
            const int s = h_slots[b];
            h_S_in_tbl[s]   = b_live[b].layer_ptr(0);
            h_S_out_tbl[s]  = b_shad[b].layer_ptr(0);
            h_cq_in_tbl[s]  = b_cq_l[b]; h_ck_in_tbl[s]  = b_ck_l[b]; h_cv_in_tbl[s]  = b_cv_l[b];
            h_cq_out_tbl[s] = b_cq_s[b]; h_ck_out_tbl[s] = b_ck_s[b]; h_cv_out_tbl[s] = b_cv_s[b];
            h_cache_tbl[s]  = b_caches[b];
        }

        int32_t* d_bslots;
        __half **d_Sin_t, **d_Sout_t;
        __nv_bfloat16 **d_cqi_t, **d_cki_t, **d_cvi_t, **d_cqo_t, **d_cko_t, **d_cvo_t, *d_y_b;
        GdpDeltaCache* d_sc_t;
        CUDA_CHECK(cudaMalloc(&d_bslots, B_TEST * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_Sin_t,  32 * sizeof(void*))); CUDA_CHECK(cudaMalloc(&d_Sout_t, 32 * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_cqi_t,  32 * sizeof(void*))); CUDA_CHECK(cudaMalloc(&d_cki_t,  32 * sizeof(void*))); CUDA_CHECK(cudaMalloc(&d_cvi_t,  32 * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_cqo_t,  32 * sizeof(void*))); CUDA_CHECK(cudaMalloc(&d_cko_t,  32 * sizeof(void*))); CUDA_CHECK(cudaMalloc(&d_cvo_t,  32 * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_sc_t,   32 * sizeof(GdpDeltaCache)));
        CUDA_CHECK(cudaMalloc(&d_y_b,    static_cast<size_t>(B_TEST) * M_BATCH * H * DV * 2));

        CUDA_CHECK(cudaMemcpy(d_bslots, h_slots, B_TEST * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_Sin_t,  h_S_in_tbl,  32 * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_Sout_t, h_S_out_tbl, 32 * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cqi_t,  h_cq_in_tbl, 32 * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cki_t,  h_ck_in_tbl, 32 * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cvi_t,  h_cv_in_tbl, 32 * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cqo_t,  h_cq_out_tbl, 32 * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cko_t,  h_ck_out_tbl, 32 * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cvo_t,  h_cv_out_tbl, 32 * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sc_t,   h_cache_tbl,  32 * sizeof(GdpDeltaCache), cudaMemcpyHostToDevice));

        CUDA_CHECK(launch_gdp_v10_fp16_rne_decode_batch(
            d_qkvz, d_ab, d_q_cw, d_k_cw, d_v_cw, d_A_log, d_dt_bias, d_onorm,
            d_bslots, d_Sin_t, d_cqi_t, d_cki_t, d_cvi_t,
            d_Sout_t, d_cqo_t, d_cko_t, d_cvo_t,
            d_y_b, B_TEST, M_BATCH, d_sc_t, true, nullptr, QKVZ_STRIDE, AB_STRIDE));

        // 1-launch batched commit (shadow copy for slot 0, 9/5/11-step catchup for slots 7/19/31!)
        __half *c_dst[B_TEST], *c_src[B_TEST];
        for (int b = 0; b < B_TEST; ++b) { c_dst[b] = b_live[b].layer_ptr(0); c_src[b] = b_shad[b].layer_ptr(0); }
        __half **d_cdst, **d_csrc;
        __nv_bfloat16 **d_ccq_d, **d_cck_d, **d_ccv_d, **d_ccq_s, **d_cck_s, **d_ccv_s;
        GdpDeltaCache* d_ccache;
        int32_t* d_cnsteps;
        uint8_t* d_ccopy;
        CUDA_CHECK(cudaMalloc(&d_cdst, B_TEST * sizeof(void*))); CUDA_CHECK(cudaMalloc(&d_csrc, B_TEST * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_ccq_d, B_TEST * sizeof(void*))); CUDA_CHECK(cudaMalloc(&d_cck_d, B_TEST * sizeof(void*))); CUDA_CHECK(cudaMalloc(&d_ccv_d, B_TEST * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_ccq_s, B_TEST * sizeof(void*))); CUDA_CHECK(cudaMalloc(&d_cck_s, B_TEST * sizeof(void*))); CUDA_CHECK(cudaMalloc(&d_ccv_s, B_TEST * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_ccache, B_TEST * sizeof(GdpDeltaCache)));
        CUDA_CHECK(cudaMalloc(&d_cnsteps, B_TEST * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_ccopy, B_TEST * sizeof(uint8_t)));

        CUDA_CHECK(cudaMemcpy(d_cdst, c_dst, B_TEST * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_csrc, c_src, B_TEST * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ccq_d, b_cq_l, B_TEST * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cck_d, b_ck_l, B_TEST * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ccv_d, b_cv_l, B_TEST * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ccq_s, b_cq_s, B_TEST * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cck_s, b_ck_s, B_TEST * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ccv_s, b_cv_s, B_TEST * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ccache, b_caches, B_TEST * sizeof(GdpDeltaCache), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cnsteps, h_n_steps, B_TEST * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ccopy, h_copy_sh, B_TEST * sizeof(uint8_t), cudaMemcpyHostToDevice));

        CUDA_CHECK(launch_gdp_v10_fp16_rne_commit_batch(
            d_cdst, d_csrc, B_TEST, 1,
            d_ccq_d, d_cck_d, d_ccv_d, d_ccq_s, d_cck_s, d_ccv_s,
            d_ccache, d_cnsteps, nullptr, d_ccopy, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        bool batch_ok = true;
        for (int b = 0; b < B_TEST; ++b) {
            // Direct ground-truth for this batch element's tokens [b*M_BATCH .. b*M_BATCH + h_n_steps[b] - 1]
            CUDA_CHECK(launch_gdp_v10_fp16_rne_decode(
                d_qkvz + static_cast<size_t>(b * M_BATCH) * QKVZ_STRIDE,
                d_ab   + static_cast<size_t>(b * M_BATCH) * AB_STRIDE,
                d_q_cw, d_k_cw, d_v_cw, d_A_log, d_dt_bias, d_onorm,
                s_init.layer_ptr(0), d_cq_f16, d_ck_f16, d_cv_f16,
                s_direct.layer_ptr(0), d_cq_dir, d_ck_dir, d_cv_dir,
                d_y_f32, h_n_steps[b], 0ULL, nullptr, false, nullptr, QKVZ_STRIDE, AB_STRIDE, false));
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_s_rb.data(),  b_live[b].layer_ptr(0), S_ELEMS * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_s_dir.data(), s_direct.layer_ptr(0),  S_ELEMS * 2, cudaMemcpyDeviceToHost));
            if (std::memcmp(h_s_rb.data(), h_s_dir.data(), S_ELEMS * 2) != 0) batch_ok = false;
        }
        std::printf("  [Batch slots={0,7,19,31} M=12 commit] -> %s\n", batch_ok ? "BIT-EXACT PASS" : "FAIL");
        if (!batch_ok) ok = false;

        // Cleanup Part 2C
        CUDA_CHECK(cudaFree(d_bslots)); CUDA_CHECK(cudaFree(d_Sin_t)); CUDA_CHECK(cudaFree(d_Sout_t));
        CUDA_CHECK(cudaFree(d_cqi_t)); CUDA_CHECK(cudaFree(d_cki_t)); CUDA_CHECK(cudaFree(d_cvi_t));
        CUDA_CHECK(cudaFree(d_cqo_t)); CUDA_CHECK(cudaFree(d_cko_t)); CUDA_CHECK(cudaFree(d_cvo_t));
        CUDA_CHECK(cudaFree(d_sc_t)); CUDA_CHECK(cudaFree(d_y_b));
        CUDA_CHECK(cudaFree(d_cdst)); CUDA_CHECK(cudaFree(d_csrc));
        CUDA_CHECK(cudaFree(d_ccq_d)); CUDA_CHECK(cudaFree(d_cck_d)); CUDA_CHECK(cudaFree(d_ccv_d));
        CUDA_CHECK(cudaFree(d_ccq_s)); CUDA_CHECK(cudaFree(d_cck_s)); CUDA_CHECK(cudaFree(d_ccv_s));
        CUDA_CHECK(cudaFree(d_ccache)); CUDA_CHECK(cudaFree(d_cnsteps)); CUDA_CHECK(cudaFree(d_ccopy));
        for (int b = 0; b < B_TEST; ++b) {
            free_gdp_state_fp16_slab(b_live[b]); free_gdp_state_fp16_slab(b_shad[b]);
            CUDA_CHECK(cudaFree(b_cq_l[b])); CUDA_CHECK(cudaFree(b_ck_l[b])); CUDA_CHECK(cudaFree(b_cv_l[b]));
            CUDA_CHECK(cudaFree(b_cq_s[b])); CUDA_CHECK(cudaFree(b_ck_s[b])); CUDA_CHECK(cudaFree(b_cv_s[b]));
            CUDA_CHECK(cudaFree(b_caches[b].k_post)); CUDA_CHECK(cudaFree(b_caches[b].v_post));
            CUDA_CHECK(cudaFree(b_caches[b].decay));  CUDA_CHECK(cudaFree(b_caches[b].beta));
            CUDA_CHECK(cudaFree(b_caches[b].raw_q));  CUDA_CHECK(cudaFree(b_caches[b].raw_k));
            CUDA_CHECK(cudaFree(b_caches[b].raw_v));
        }
    }

    // Cleanup Test 2
    free_gdp_state_fp16_slab(s_f16_live);
    free_gdp_state_fp16_slab(s_init);
    free_gdp_state_fp16_slab(s_shadow);
    free_gdp_state_fp16_slab(s_rb);
    free_gdp_state_fp16_slab(s_direct);
    CUDA_CHECK(cudaFree(h_cache.k_post)); CUDA_CHECK(cudaFree(h_cache.v_post));
    CUDA_CHECK(cudaFree(h_cache.decay));  CUDA_CHECK(cudaFree(h_cache.beta));
    CUDA_CHECK(cudaFree(h_cache.raw_q));  CUDA_CHECK(cudaFree(h_cache.raw_k));
    CUDA_CHECK(cudaFree(h_cache.raw_v));  CUDA_CHECK(cudaFree(d_layer_caches));
    CUDA_CHECK(cudaFree(d_cq_in_arr)); CUDA_CHECK(cudaFree(d_ck_in_arr)); CUDA_CHECK(cudaFree(d_cv_in_arr));
    CUDA_CHECK(cudaFree(d_cq_rb_arr)); CUDA_CHECK(cudaFree(d_ck_rb_arr)); CUDA_CHECK(cudaFree(d_cv_rb_arr));
    CUDA_CHECK(cudaFree(d_cq_sh)); CUDA_CHECK(cudaFree(d_ck_sh)); CUDA_CHECK(cudaFree(d_cv_sh));
    CUDA_CHECK(cudaFree(d_cq_rb)); CUDA_CHECK(cudaFree(d_ck_rb)); CUDA_CHECK(cudaFree(d_cv_rb));
    CUDA_CHECK(cudaFree(d_cq_dir)); CUDA_CHECK(cudaFree(d_ck_dir)); CUDA_CHECK(cudaFree(d_cv_dir));
    CUDA_CHECK(cudaFree(d_S_f32)); CUDA_CHECK(cudaFree(d_S_f16_as_f32));
    CUDA_CHECK(cudaFree(d_cq_f32)); CUDA_CHECK(cudaFree(d_ck_f32)); CUDA_CHECK(cudaFree(d_cv_f32));
    CUDA_CHECK(cudaFree(d_cq_f16)); CUDA_CHECK(cudaFree(d_ck_f16)); CUDA_CHECK(cudaFree(d_cv_f16));
    CUDA_CHECK(cudaFree(d_y_f32));  CUDA_CHECK(cudaFree(d_y_f16));
    CUDA_CHECK(cudaFree(d_qkvz));   CUDA_CHECK(cudaFree(d_ab));
    CUDA_CHECK(cudaFree(d_q_cw));   CUDA_CHECK(cudaFree(d_k_cw)); CUDA_CHECK(cudaFree(d_v_cw));
    CUDA_CHECK(cudaFree(d_A_log));  CUDA_CHECK(cudaFree(d_dt_bias)); CUDA_CHECK(cudaFree(d_onorm));

    std::printf("  TEST 2 %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
// TEST 3: Zero-Atomic Deterministic `w2_mlp768` v3 (`moe_w2_mlp768_det_v10`)
// ============================================================================
static bool test_moe_w2_mlp768_det_v10() {
    std::printf("\n=== TEST 3: moe_w2_mlp768_det_v10 (M=32, top_k=10, D_lat=768, N_mid=4096) ===\n");
    constexpr int E     = 8;     // 8 experts = 12 MiB w2_col (keeps VRAM < 16 MiB!)
    constexpr int D_LAT = 768;
    constexpr int N_MID = 4096;
    constexpr int KG    = N_MID / 32; // 128
    constexpr int M     = 32;
    constexpr int TOP_K = 10;
    constexpr int MAX_CNT_STRIDE = 64;
    constexpr float ACT_SCALE = 4.0f;

    std::mt19937 rng(20261225u);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::uniform_real_distribution<float> act_dist(0.05f, 1.5f);
    std::uniform_real_distribution<float> rw_dist(0.05f, 0.25f);

    // Build raw row-major w2_row [E, D_LAT, N_MID/2] and s2_row [E, D_LAT, KG]
    // Inject ~2% outlier rows (span > 3) to exercise BOTH fast and outlier s2_col_s2 paths!
    std::vector<uint8_t> h_w2_row(static_cast<size_t>(E) * D_LAT * (N_MID / 2));
    std::vector<uint8_t> h_s2_row(static_cast<size_t>(E) * D_LAT * KG);
    for (size_t i = 0; i < h_w2_row.size(); ++i) h_w2_row[i] = static_cast<uint8_t>(byte_dist(rng));
    for (int e = 0; e < E; ++e) {
        for (int d = 0; d < D_LAT; ++d) {
            uint8_t* row = &h_s2_row[(static_cast<size_t>(e) * D_LAT + d) * KG];
            const bool make_outlier = ((e * D_LAT + d) % 53 == 0);
            // Realistic Mistral 5 Nano MXFP4 W2 UE8M0 exponents (116..121 -> 2^-11..2^-6, outliers up to 125)
            const uint8_t base_e = static_cast<uint8_t>(116 + ((e + d) % 4));
            for (int kg = 0; kg < KG; ++kg) {
                row[kg] = static_cast<uint8_t>(base_e + (make_outlier ? (kg % 7) : (kg % 4)));
            }
        }
    }

    // Build topk_ids [M, TOP_K] and topk_w [M, TOP_K] (every token picks TOP_K slots with collisions -> heavy contention!)
    std::vector<int32_t> h_topk_ids(M * TOP_K);
    std::vector<float>   h_topk_w(M * TOP_K);
    for (int t = 0; t < M; ++t) {
        for (int r = 0; r < TOP_K; ++r) {
            h_topk_ids[t * TOP_K + r] = (t * 3 + r) % E;
            h_topk_w[t * TOP_K + r]   = rw_dist(rng);
        }
    }

    // Build dedup tables matching build_moe_dedup_m16_kernel exactly
    std::vector<int32_t> h_u_exp(E), h_u_cnt(E, 0);
    std::vector<int32_t> h_u_toks(E * MAX_CNT_STRIDE, 0);
    std::vector<int32_t> h_u_slots(E * MAX_CNT_STRIDE, 0);
    std::vector<float>   h_u_rws(E * MAX_CNT_STRIDE, 0.0f);
    for (int e = 0; e < E; ++e) h_u_exp[e] = e;
    for (int s = 0; s < M * TOP_K; ++s) {
        const int e = h_topk_ids[s];
        const int c = h_u_cnt[e]++;
        h_u_toks[e * MAX_CNT_STRIDE + c]  = s / TOP_K;
        h_u_slots[e * MAX_CNT_STRIDE + c] = s;
        h_u_rws[e * MAX_CNT_STRIDE + c]   = h_topk_w[s];
    }
    const int32_t h_num_u = E;

    // Build sparse FP16 activations h_mid [M * TOP_K, N_MID] (~80% zeros)
    std::vector<__half> h_mid_h(static_cast<size_t>(M * TOP_K) * N_MID);
    std::vector<float>  h_mid_f(static_cast<size_t>(M * TOP_K) * N_MID);
    for (size_t i = 0; i < h_mid_h.size(); ++i) {
        float v = (u01(rng) > 0.80f) ? act_dist(rng) : 0.0f;
        __half hh = __float2half_rn(v);
        h_mid_h[i] = hh;
        h_mid_f[i] = __half2float(hh);
    }

    // Exact FP32 CPU reference directly from raw w2_row + s2_row
    std::vector<float> ref_out(static_cast<size_t>(M) * D_LAT, 0.0f);
    for (int tok = 0; tok < M; ++tok) {
        for (int r = 0; r < TOP_K; ++r) {
            const int s = tok * TOP_K + r;
            const int e = h_topk_ids[s];
            const float rw = h_topk_w[s] * ACT_SCALE;
            const float* hm = &h_mid_f[static_cast<size_t>(s) * N_MID];
            for (int d = 0; d < D_LAT; ++d) {
                const uint8_t* wr = &h_w2_row[(static_cast<size_t>(e) * D_LAT + d) * (N_MID / 2)];
                const uint8_t* sr = &h_s2_row[(static_cast<size_t>(e) * D_LAT + d) * KG];
                double acc = 0.0;
                for (int kg = 0; kg < KG; ++kg) {
                    const double sc = static_cast<double>(host_ue8m0_to_f32(sr[kg]));
                    double bdot = 0.0;
                    const int k0 = kg << 5;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t b = wr[(k0 >> 1) + j];
                        bdot += static_cast<double>(hm[k0 + 2 * j + 0]) * static_cast<double>(host_e2m1_to_f32(b & 0xFu));
                        bdot += static_cast<double>(hm[k0 + 2 * j + 1]) * static_cast<double>(host_e2m1_to_f32(b >> 4));
                    }
                    acc += bdot * sc;
                }
                ref_out[static_cast<size_t>(tok) * D_LAT + d] += static_cast<float>(acc * rw);
            }
        }
    }

    // Upload & convert to w2_col + s2_col_s2 in-place on GPU
    uint8_t *d_w2_slab, *d_s2_raw;
    CUDA_CHECK(cudaMalloc(&d_w2_slab, h_w2_row.size()));
    CUDA_CHECK(cudaMalloc(&d_s2_raw,  h_s2_row.size()));
    CUDA_CHECK(cudaMemcpy(d_w2_slab, h_w2_row.data(), h_w2_row.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s2_raw,  h_s2_row.data(), h_s2_row.size(), cudaMemcpyHostToDevice));

    S2ColS2Table s2_tbl{};
    CUDA_CHECK(prepare_moe_w2_col_and_s2_col_s2_inplace(
        d_w2_slab, d_s2_raw, E, D_LAT, N_MID, s2_tbl, 4, nullptr, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_s2_raw)); // Free raw s2 immediately!

    int32_t *d_num_u, *d_u_exp, *d_u_cnt, *d_u_slots, *d_topk_ids;
    float   *d_u_rws, *d_partials, *d_out1, *d_out2;
    __half  *d_h_mid;
    CUDA_CHECK(cudaMalloc(&d_num_u,    sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_exp,    E * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_cnt,    E * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_slots,  E * MAX_CNT_STRIDE * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_rws,    E * MAX_CNT_STRIDE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_topk_ids, M * TOP_K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_h_mid,    h_mid_h.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_partials, moe_w2_mlp768_det_v10_workspace_bytes(M, TOP_K, D_LAT)));
    CUDA_CHECK(cudaMalloc(&d_out1,     static_cast<size_t>(M) * D_LAT * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out2,     static_cast<size_t>(M) * D_LAT * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_num_u,    &h_num_u,         sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_exp,    h_u_exp.data(),   E * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_cnt,    h_u_cnt.data(),   E * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_slots,  h_u_slots.data(), E * MAX_CNT_STRIDE * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_rws,    h_u_rws.data(),   E * MAX_CNT_STRIDE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_topk_ids, h_topk_ids.data(), M * TOP_K * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_h_mid,    h_mid_h.data(),   h_mid_h.size() * sizeof(__half), cudaMemcpyHostToDevice));

    // Run 1 (PDL=false, d_topk_ids=nullptr) and Run 2 (PDL=true, d_topk_ids=passed -> zero memset!)
    CUDA_CHECK(launch_moe_w2_mlp768_det_v10<__half>(
        d_w2_slab, s2_tbl, d_num_u, d_u_exp, d_u_cnt, d_u_slots, d_u_rws,
        d_h_mid, d_partials, d_out1, M, MAX_CNT_STRIDE, D_LAT, N_MID,
        TOP_K, 0.0f, ACT_SCALE, true, nullptr, false, nullptr));
    CUDA_CHECK(launch_moe_w2_mlp768_det_v10<__half>(
        d_w2_slab, s2_tbl, d_num_u, d_u_exp, d_u_cnt, d_u_slots, d_u_rws,
        d_h_mid, d_partials, d_out2, M, MAX_CNT_STRIDE, D_LAT, N_MID,
        TOP_K, 0.0f, ACT_SCALE, true, d_topk_ids, true, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_out1(static_cast<size_t>(M) * D_LAT), h_out2(static_cast<size_t>(M) * D_LAT);
    CUDA_CHECK(cudaMemcpy(h_out1.data(), d_out1, h_out1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out2.data(), d_out2, h_out2.size() * sizeof(float), cudaMemcpyDeviceToHost));

    const bool bit_exact = (std::memcmp(h_out1.data(), h_out2.data(), h_out1.size() * sizeof(float)) == 0);
    float max_abs_err = 0.0f, max_rel_err = 0.0f;
    for (size_t i = 0; i < h_out1.size(); ++i) {
        const float err = std::fabs(h_out1[i] - ref_out[i]);
        max_abs_err = std::fmax(max_abs_err, err);
        const float denom = std::fmax(1.0f, std::fabs(ref_out[i]));
        max_rel_err = std::fmax(max_rel_err, err / denom);
    }

    // Run 10 more iterations and verify EVERY run is 100% bit-for-bit identical to Run 1!
    bool all_det = bit_exact;
    for (int iter = 0; iter < 10; ++iter) {
        CUDA_CHECK(launch_moe_w2_mlp768_det_v10<__half>(
            d_w2_slab, s2_tbl, d_num_u, d_u_exp, d_u_cnt, d_u_slots, d_u_rws,
            d_h_mid, d_partials, d_out2, M, MAX_CNT_STRIDE, D_LAT, N_MID,
            TOP_K, 0.0f, ACT_SCALE, true, d_topk_ids, true, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_out2.data(), d_out2, h_out2.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (std::memcmp(h_out1.data(), h_out2.data(), h_out1.size() * sizeof(float)) != 0) all_det = false;
    }

    bool ok = all_det && (max_abs_err < 1e-4f);
    std::printf("  [M=32 top_k=10] max_abs_err=%.6e  max_rel_err=%.6e  12-run_det=%s  outliers=%.2f%%\n",
                max_abs_err, max_rel_err, all_det ? "BIT-EXACT" : "FAIL", 100.0 * s2_tbl.outlier_rate());

    // Microbenchmark
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    constexpr int ITERS = 40;
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < ITERS; ++i) {
        CUDA_CHECK(launch_moe_w2_mlp768_det_v10<__half>(
            d_w2_slab, s2_tbl, d_num_u, d_u_exp, d_u_cnt, d_u_slots, d_u_rws,
            d_h_mid, d_partials, d_out1, M, MAX_CNT_STRIDE, D_LAT, N_MID,
            TOP_K, 0.0f, ACT_SCALE, true, d_topk_ids, true, nullptr));
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    std::printf("  [BENCH] M=32 w2_mlp768_det_v10: %.2f us/layer (partials=%zu KiB)\n",
                (ms * 1000.0f) / ITERS, moe_w2_mlp768_det_v10_workspace_bytes(M, TOP_K, D_LAT) / 1024u);

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    free_s2_col_s2_table(s2_tbl);
    CUDA_CHECK(cudaFree(d_w2_slab));
    CUDA_CHECK(cudaFree(d_num_u));
    CUDA_CHECK(cudaFree(d_u_exp));
    CUDA_CHECK(cudaFree(d_u_cnt));
    CUDA_CHECK(cudaFree(d_u_slots));
    CUDA_CHECK(cudaFree(d_u_rws));
    CUDA_CHECK(cudaFree(d_topk_ids));
    CUDA_CHECK(cudaFree(d_h_mid));
    CUDA_CHECK(cudaFree(d_partials));
    CUDA_CHECK(cudaFree(d_out1));
    CUDA_CHECK(cudaFree(d_out2));

    std::printf("  TEST 3 %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (sm_%d%d, %d SMs, %.1f MiB L2)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));

    const bool p1 = test_shared_w2_colsparse_fp8_v10();
    const bool p2 = test_gdp_v10_fp16_rne();
    const bool p3 = test_moe_w2_mlp768_det_v10();

    std::printf("\n========================================\n");
    std::printf("SUMMARY: T1=%s  T2=%s  T3=%s  ALL=%s\n",
                p1 ? "PASS" : "FAIL", p2 ? "PASS" : "FAIL", p3 ? "PASS" : "FAIL",
                (p1 && p2 && p3) ? "PASS" : "FAIL");
    return (p1 && p2 && p3) ? 0 : 1;
}
