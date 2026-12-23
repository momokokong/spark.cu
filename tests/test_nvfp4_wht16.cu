// Standalone Unit Test & GB10 Microbenchmark for spark.cu v8 WHT-16 NVFP4 + Fast LM-Head + Leviathan GPU Sampler
// Compile on Spark (sm_121a):
//   /usr/local/cuda/bin/nvcc -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -Xptxas -v -Isrc tests/test_nvfp4_wht16.cu -o test_nvfp4_wht16

#include "kernels_nvfp4_wht16.cuh"
#include "kernels_int4.cuh"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CUDA_CHECK(call)                                                                          \
    do {                                                                                          \
        cudaError_t _e = (call);                                                                  \
        if (_e != cudaSuccess) {                                                                  \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

namespace {

static constexpr float kE2M1HostLut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

float host_ue4m3_to_f32(uint8_t c) {
    // E4M3FN unsigned (sign bit 0): exp = (c >> 3) & 0xF, mant = c & 0x7
    int exp = (c >> 3) & 0xF;
    int mant = c & 0x7;
    if (exp == 0) return static_cast<float>(mant) * (1.0f / 512.0f); // subnormal: mant * 2^-9
    if (exp == 15 && mant == 7) return 0.0f; // NaN guard
    return std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
}

void host_wht16(double* v) {
    auto bfly = [](double& a, double& b) {
        double s = a + b, d = a - b;
        a = s; b = d;
    };
    for (int i = 0; i < 16; i += 2) bfly(v[i], v[i + 1]);
    for (int i = 0; i < 16; i += 4) { bfly(v[i], v[i + 2]); bfly(v[i + 1], v[i + 3]); }
    for (int i = 0; i < 16; i += 8) {
        for (int j = 0; j < 4; ++j) bfly(v[i + j], v[i + j + 4]);
    }
    for (int j = 0; j < 8; ++j) bfly(v[j], v[j + 8]);
    for (int i = 0; i < 16; ++i) v[i] *= 0.25;
}

uint8_t host_f32_to_e2m1(float v) {
    uint8_t s = (v < 0.0f) ? 8u : 0u;
    float a = std::fabs(v);
    uint8_t m;
    if      (a < 0.25f) m = 0;
    else if (a < 0.75f) m = 1;
    else if (a < 1.25f) m = 2;
    else if (a < 1.75f) m = 3;
    else if (a < 2.50f) m = 4;
    else if (a < 3.50f) m = 5;
    else if (a < 5.00f) m = 6;
    else                m = 7;
    return static_cast<uint8_t>(s | m);
}

// Dequantize Wht16Nvfp4Weight on host in BOTH rotated domain and spatial domain (FP64)
void host_dequant_wht16_nvfp4(
    const std::vector<uint8_t>& w_e2m1,
    const std::vector<uint8_t>& s_ue4m3,
    float global_scale,
    int N, int K,
    std::vector<double>& out_rot,
    std::vector<double>& out_spatial) {

    out_rot.resize(static_cast<size_t>(N) * K);
    out_spatial.resize(static_cast<size_t>(N) * K);
    const int k_b16 = K / 16;

    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < k_b16; ++b) {
            const double sc = static_cast<double>(host_ue4m3_to_f32(s_ue4m3[static_cast<size_t>(r) * k_b16 + b]))
                            * static_cast<double>(global_scale);
            const size_t byte_base = static_cast<size_t>(r) * (K / 2) + static_cast<size_t>(b) * 8;
            double blk[16];
            for (int j = 0; j < 8; ++j) {
                uint8_t packed = w_e2m1[byte_base + j];
                blk[2 * j]     = static_cast<double>(kE2M1HostLut[packed & 0x0Fu]) * sc;
                blk[2 * j + 1] = static_cast<double>(kE2M1HostLut[(packed >> 4) & 0x0Fu]) * sc;
            }
            const size_t dst = static_cast<size_t>(r) * K + static_cast<size_t>(b) * 16;
            for (int j = 0; j < 16; ++j) out_rot[dst + j] = blk[j];
            host_wht16(blk); // self-inverse!
            for (int j = 0; j < 16; ++j) out_spatial[dst + j] = blk[j];
        }
    }
}

// Realistic heavy-tailed LLM weight generator (Gaussian bulk + channel & element outliers)
std::vector<__nv_bfloat16> make_realistic_weights(int N, int K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> gauss(0.0f, 0.025f);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    // 1.5% outlier input channels with 6x amplitude + 0.3% point spikes with 12x amplitude
    std::vector<float> col_scale(K, 1.0f);
    for (int c = 0; c < K; ++c) {
        if (uni(rng) < 0.015f) col_scale[c] = 6.0f;
    }

    std::vector<__nv_bfloat16> W(static_cast<size_t>(N) * K);
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < K; ++c) {
            float v = gauss(rng) * col_scale[c];
            if (uni(rng) < 0.003f) v *= 10.0f;
            W[static_cast<size_t>(r) * K + c] = __float2bfloat16_rn(v);
        }
    }
    return W;
}

// ============================================================================
// TEST A: Quantization MSE / Cosine-Sim / Frobenius-Norm-Ratio vs Naive MXFP4 & INT4-g32
// ============================================================================
bool run_test_a_quant_quality() {
    std::printf("\n=== TEST A: WHT-16 19-Step MSE-NVFP4 vs Naive MXFP4 & INT4-g32 ===\n");
    const int N = 2048;
    const int K = 3072;
    auto h_W_bf16 = make_realistic_weights(N, K, 42u);
    std::vector<double> h_W_orig(static_cast<size_t>(N) * K);
    for (size_t i = 0; i < h_W_orig.size(); ++i) h_W_orig[i] = static_cast<double>(__bfloat162float(h_W_bf16[i]));

    __nv_bfloat16* d_W = nullptr;
    CUDA_CHECK(cudaMalloc(&d_W, h_W_bf16.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_W, h_W_bf16.data(), h_W_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // 1. WHT-16 + 19-step MSE-NVFP4 + Frobenius norm comp + 128x4 swizzled scales
    chonk::kernels::Wht16Nvfp4Weight w_nvfp4{};
    if (!chonk::kernels::alloc_wht16_nvfp4_weight(N, K, w_nvfp4, true)) {
        std::fprintf(stderr, "alloc_wht16_nvfp4_weight failed\n");
        return false;
    }
    CUDA_CHECK(chonk::kernels::quantize_bf16_to_wht16_nvfp4(d_W, N, K, w_nvfp4));

    // Verify swizzle_nvfp4_scales_128x4 matches on-the-fly s_ue4m3_swiz bit-for-bit!
    const size_t swiz_bytes = chonk::kernels::wht16_nvfp4_pad128(N) * chonk::kernels::wht16_nvfp4_pad4(K >> 4);
    uint8_t* d_swiz_check = nullptr;
    CUDA_CHECK(cudaMalloc(&d_swiz_check, swiz_bytes));
    chonk::kernels::swizzle_nvfp4_scales_128x4(w_nvfp4.s_ue4m3, d_swiz_check, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> h_swiz1(swiz_bytes), h_swiz2(swiz_bytes);
    CUDA_CHECK(cudaMemcpy(h_swiz1.data(), w_nvfp4.s_ue4m3_swiz, swiz_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_swiz2.data(), d_swiz_check, swiz_bytes, cudaMemcpyDeviceToHost));
    const bool swiz_exact = (h_swiz1 == h_swiz2);
    CUDA_CHECK(cudaFree(d_swiz_check));

    std::vector<uint8_t> h_e2m1(static_cast<size_t>(N) * (K / 2));
    std::vector<uint8_t> h_ue4m3(static_cast<size_t>(N) * (K / 16));
    CUDA_CHECK(cudaMemcpy(h_e2m1.data(), w_nvfp4.w_e2m1, h_e2m1.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ue4m3.data(), w_nvfp4.s_ue4m3, h_ue4m3.size(), cudaMemcpyDeviceToHost));

    std::vector<double> h_rot, h_deq_wht16;
    host_dequant_wht16_nvfp4(h_e2m1, h_ue4m3, w_nvfp4.global_scale, N, K, h_rot, h_deq_wht16);

    // 2. Naive MXFP4 (block-32 UE8M0 + E2M1, no WHT)
    std::vector<double> h_deq_mxfp4(h_W_orig.size());
    for (size_t blk = 0; blk < h_W_orig.size() / 32; ++blk) {
        float bmax = 0.0f;
        for (int j = 0; j < 32; ++j) bmax = std::max(bmax, std::fabs(static_cast<float>(h_W_orig[blk * 32 + j])));
        float sc = 0.0f;
        if (bmax > 0.0f) {
            int e = static_cast<int>(std::ceil(std::log2(bmax / 6.0f)));
            e = std::max(-126, std::min(127, e));
            sc = std::ldexp(1.0f, e);
        }
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (int j = 0; j < 32; ++j) {
            uint8_t q = host_f32_to_e2m1(static_cast<float>(h_W_orig[blk * 32 + j]) * inv);
            h_deq_mxfp4[blk * 32 + j] = static_cast<double>(kE2M1HostLut[q]) * static_cast<double>(sc);
        }
    }

    // 3. Existing INT4-g32 (7-step MSE asymmetric) on GPU
    uint8_t* d_i4 = nullptr;
    __half2* d_sm = nullptr;
    __nv_bfloat16* d_i4_deq = nullptr;
    const size_t i4_blks = static_cast<size_t>(N) * (K / 32);
    CUDA_CHECK(cudaMalloc(&d_i4, static_cast<size_t>(N) * (K / 2)));
    CUDA_CHECK(cudaMalloc(&d_sm, i4_blks * sizeof(__half2)));
    CUDA_CHECK(cudaMalloc(&d_i4_deq, h_W_orig.size() * sizeof(__nv_bfloat16)));
    chonk::kernels::quantize_bf16_to_int4_g32_mse_kernel<<<static_cast<int>((i4_blks * 32 + 255) / 256), 256>>>(
        d_W, d_i4, d_sm, N, K);
    chonk::kernels::dequant_int4_g32_to_bf16_kernel<<<static_cast<int>((i4_blks * 4 + 255) / 256), 256>>>(
        d_i4, d_sm, d_i4_deq, i4_blks);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> h_i4_bf16(h_W_orig.size());
    CUDA_CHECK(cudaMemcpy(h_i4_bf16.data(), d_i4_deq, h_i4_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    std::vector<double> h_deq_i4(h_W_orig.size());
    for (size_t i = 0; i < h_W_orig.size(); ++i) h_deq_i4[i] = static_cast<double>(__bfloat162float(h_i4_bf16[i]));
    CUDA_CHECK(cudaFree(d_i4));
    CUDA_CHECK(cudaFree(d_sm));
    CUDA_CHECK(cudaFree(d_i4_deq));

    auto eval_metrics = [&](const char* name, const std::vector<double>& deq, double& out_mse, double& out_cos, double& out_frob) {
        double mse = 0.0, dot = 0.0, n_orig = 0.0, n_deq = 0.0;
        for (size_t i = 0; i < h_W_orig.size(); ++i) {
            double o = h_W_orig[i], d = deq[i];
            double e = o - d;
            mse += e * e;
            dot += o * d;
            n_orig += o * o;
            n_deq  += d * d;
        }
        out_mse  = mse / static_cast<double>(h_W_orig.size());
        out_cos  = dot / (std::sqrt(n_orig) * std::sqrt(n_deq));
        out_frob = std::sqrt(n_deq / n_orig);
        double rel_mse = mse / n_orig;
        std::printf("  %-26s | MSE=%.3e | RelMSE=%.5f | CosSim=%.6f | FrobRatio=%.6f\n",
                    name, out_mse, rel_mse, out_cos, out_frob);
    };

    double mse_wht, cos_wht, frob_wht;
    double mse_mx,  cos_mx,  frob_mx;
    double mse_i4,  cos_i4,  frob_i4;
    eval_metrics("WHT-16 19-step MSE-NVFP4", h_deq_wht16, mse_wht, cos_wht, frob_wht);
    eval_metrics("Naive MXFP4 (g32)",        h_deq_mxfp4, mse_mx,  cos_mx,  frob_mx);
    eval_metrics("INT4-g32 (7-step MSE)",    h_deq_i4,    mse_i4,  cos_i4,  frob_i4);
    std::printf("  MSE Gain vs Naive MXFP4 : %.2fx lower MSE\n", mse_mx / mse_wht);
    std::printf("  MSE Gain vs INT4-g32    : %.2fx lower MSE (at 4.50 bpw vs 5.00 bpw!)\n", mse_i4 / mse_wht);
    std::printf("  128x4 Swizzle Match     : %s\n", swiz_exact ? "PASS (bit-exact)" : "FAIL");

    chonk::kernels::free_wht16_nvfp4_weight(w_nvfp4);
    CUDA_CHECK(cudaFree(d_W));

    const bool ok = swiz_exact &&
                    (mse_wht < mse_mx * 0.35) &&
                    (mse_wht < mse_i4) &&
                    (cos_wht > 0.996) &&
                    (std::fabs(frob_wht - 1.0) < 1e-3);
    std::printf("  TEST A RESULT: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
// TEST B: Exactness of GEMV (M=1..6) and HMMA (M=7..32) vs CPU FP64 Reference
// ============================================================================
bool run_test_b_linear_exactness() {
    std::printf("\n=== TEST B: WHT-16 NVFP4 GEMV (M=1..6) & HMMA.16816 (M=7..32) Exactness ===\n");
    struct Shape { int N; int K; };
    const Shape shapes[] = {
        {768,  768},
        {1536, 1536},
        {3072, 3072},
        {4096, 3072}
    };
    const int m_list[] = {1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32};

    bool all_ok = true;
    std::mt19937 rng(1234u);
    std::normal_distribution<float> x_dist(0.0f, 0.5f);

    for (const auto& sh : shapes) {
        const int N = sh.N, K = sh.K;
        auto h_W_bf16 = make_realistic_weights(N, K, static_cast<uint32_t>(N * 7 + K));
        __nv_bfloat16* d_W = nullptr;
        CUDA_CHECK(cudaMalloc(&d_W, h_W_bf16.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_W, h_W_bf16.data(), h_W_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        chonk::kernels::Wht16Nvfp4Weight W{};
        chonk::kernels::alloc_wht16_nvfp4_weight(N, K, W, false);
        CUDA_CHECK(chonk::kernels::quantize_bf16_to_wht16_nvfp4(d_W, N, K, W));

        std::vector<uint8_t> h_e2m1(static_cast<size_t>(N) * (K / 2));
        std::vector<uint8_t> h_ue4m3(static_cast<size_t>(N) * (K / 16));
        CUDA_CHECK(cudaMemcpy(h_e2m1.data(), W.w_e2m1, h_e2m1.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ue4m3.data(), W.s_ue4m3, h_ue4m3.size(), cudaMemcpyDeviceToHost));
        std::vector<double> h_w_rot, h_w_spatial;
        host_dequant_wht16_nvfp4(h_e2m1, h_ue4m3, W.global_scale, N, K, h_w_rot, h_w_spatial);

        const int max_M = 32;
        std::vector<__nv_bfloat16> h_X_bf16(static_cast<size_t>(max_M) * K);
        std::vector<double> h_X_f64(static_cast<size_t>(max_M) * K);
        for (size_t i = 0; i < h_X_bf16.size(); ++i) {
            h_X_bf16[i] = __float2bfloat16_rn(x_dist(rng));
            h_X_f64[i]  = static_cast<double>(__bfloat162float(h_X_bf16[i]));
        }

        __nv_bfloat16* d_X = nullptr;
        __half*        d_Xh = nullptr;
        float*         d_Y = nullptr;
        CUDA_CHECK(cudaMalloc(&d_X, h_X_bf16.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_Xh, h_X_bf16.size() * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_Y, static_cast<size_t>(max_M) * N * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_X, h_X_bf16.data(), h_X_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        // Precompute CPU FP64 reference on 32 tokens for all N rows (only check subset of rows on huge shapes? N<=4096 is fast!)
        // Check first 128 + last 64 rows across all M for fast & thorough verification!
        std::vector<int> check_rows;
        for (int r = 0; r < std::min(N, 64); ++r) check_rows.push_back(r);
        for (int r = std::max(64, N - 64); r < N; ++r) check_rows.push_back(r);
        std::vector<double> ref_Y(static_cast<size_t>(max_M) * check_rows.size(), 0.0);
        for (int m = 0; m < max_M; ++m) {
            for (size_t ri = 0; ri < check_rows.size(); ++ri) {
                int r = check_rows[ri];
                double s = 0.0;
                const double* xr = &h_X_f64[static_cast<size_t>(m) * K];
                const double* wr = &h_w_spatial[static_cast<size_t>(r) * K];
                for (int k = 0; k < K; ++k) s += xr[k] * wr[k];
                ref_Y[static_cast<size_t>(m) * check_rows.size() + ri] = s;
            }
        }

        double shape_max_err_lin = 0.0;
        double shape_max_err_act = 0.0;
        for (int M : m_list) {
            for (int act = 0; act <= 1; ++act) {
                const bool apply_act = (act == 1);
                const bool reuse_x   = (act == 1); // 2nd call reuses X_wht_h from 1st call!
                CUDA_CHECK(cudaMemset(d_Y, 0, static_cast<size_t>(M) * N * sizeof(float)));
                if (M <= 6) {
                    chonk::kernels::launch_linear_wht16_nvfp4_gemv<float>(
                        W, d_X, d_Xh, d_Y, M, apply_act, 0, reuse_x);
                } else {
                    chonk::kernels::launch_linear_wht16_nvfp4_hmma<float>(
                        W, d_X, d_Xh, d_Y, M, apply_act, 0, reuse_x);
                }
                CUDA_CHECK(cudaDeviceSynchronize());

                std::vector<float> h_Y(static_cast<size_t>(M) * N);
                CUDA_CHECK(cudaMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(float), cudaMemcpyDeviceToHost));

                double max_err = 0.0;
                for (int m = 0; m < M; ++m) {
                    for (size_t ri = 0; ri < check_rows.size(); ++ri) {
                        int r = check_rows[ri];
                        double ref = ref_Y[static_cast<size_t>(m) * check_rows.size() + ri];
                        if (apply_act) {
                            // Exact SPEC.md §5.5 clamped_relu2: ReLU(16 * tanh(x / 16))^2
                            double c = 16.0 * std::tanh(ref / 16.0);
                            double rr = (c > 0.0) ? c : 0.0;
                            ref = rr * rr;
                        }
                        double err = std::fabs(static_cast<double>(h_Y[static_cast<size_t>(m) * N + r]) - ref);
                        if (err > max_err) max_err = err;
                    }
                }
                if (!apply_act) {
                    if (max_err > shape_max_err_lin) shape_max_err_lin = max_err;
                    if (max_err >= 2e-3) {
                        std::printf("  [FAIL] [%d, %d] M=%d act=0 max_abs_err=%.6e\n", N, K, M, max_err);
                        all_ok = false;
                    }
                } else {
                    if (max_err > shape_max_err_act) shape_max_err_act = max_err;
                    if (max_err >= 6e-3) {
                        std::printf("  [FAIL] [%d, %d] M=%d act=1 max_abs_err=%.6e\n", N, K, M, max_err);
                        all_ok = false;
                    }
                }
            }
        }
        std::printf("  Shape [%4d, %4d] M in {1..32} (GEMV + HMMA) | linear_err=%.3e | relu2_err=%.3e | %s\n",
                    N, K, shape_max_err_lin, shape_max_err_act,
                    (shape_max_err_lin < 2e-3 && shape_max_err_act < 6e-3 ? "PASS" : "FAIL"));

        CUDA_CHECK(cudaFree(d_X));
        CUDA_CHECK(cudaFree(d_Xh));
        CUDA_CHECK(cudaFree(d_Y));
        CUDA_CHECK(cudaFree(d_W));
        chonk::kernels::free_wht16_nvfp4_weight(W);
    }

    std::printf("  TEST B RESULT: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok;
}

// ============================================================================
// TEST C1: Q2 Draft Head Top-64 Rescore & AffQ4-b64 LM Head Verification
// ============================================================================
bool run_test_c1_lm_heads() {
    std::printf("\n=== TEST C1: Split Q2 Draft Head (Top-64 Rescore) & AffQ4-b64 LM Head ===\n");
    const int V = 8192;
    const int V_hot = 4096;
    const int K = 1024;
    const int M = 2;

    auto h_W = make_realistic_weights(V, K, 777u);
    std::mt19937 rng(999u);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);
    std::vector<__nv_bfloat16> h_X(M * K);
    for (int i = 0; i < M * K; ++i) h_X[i] = __float2bfloat16_rn(x_dist(rng));

    // Plant 2 strong clear peaks in [0..V_hot) so exact Top-1/Top-2 are well separated
    for (int m = 0; m < M; ++m) {
        int r1 = 123 + m * 500;
        int r2 = 456 + m * 500;
        for (int k = 0; k < K; ++k) {
            float xk = __bfloat162float(h_X[m * K + k]);
            h_W[static_cast<size_t>(r1) * K + k] = __float2bfloat16_rn(0.08f * xk);
            h_W[static_cast<size_t>(r2) * K + k] = __float2bfloat16_rn(0.06f * xk);
        }
    }

    // Compute exact BF16 logits on CPU
    std::vector<float> ref_logits(static_cast<size_t>(M) * V, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < V; ++r) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) {
                s += static_cast<double>(__bfloat162float(h_W[static_cast<size_t>(r) * K + k])) *
                     static_cast<double>(__bfloat162float(h_X[static_cast<size_t>(m) * K + k]));
            }
            ref_logits[static_cast<size_t>(m) * V + r] = static_cast<float>(s);
        }
    }

    __nv_bfloat16 *d_W = nullptr, *d_X = nullptr;
    CUDA_CHECK(cudaMalloc(&d_W, h_W.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    chonk::kernels::ExactLmHeadView exact_w{};
    exact_w.w_bf16 = d_W; exact_w.V = V; exact_w.K = K; exact_w.is_mxfp8 = false;

    // --- 1. Split Q2 Draft Head Top-64 Rescore ---
    chonk::kernels::DraftHeadQ2Weights q2{};
    q2.V_full = V; q2.V_hot = V_hot; q2.K = K;
    CUDA_CHECK(cudaMalloc(&q2.codes, static_cast<size_t>(V) * (K / 16) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&q2.meta,  static_cast<size_t>(V) * (K / 32) * sizeof(__half2)));
    chonk::kernels::build_draft_head_q2(exact_w, q2);

    chonk::kernels::DraftHeadQ2Workspace ws{};
    ws.max_M = M; ws.max_ctas = 48;
    CUDA_CHECK(cudaMalloc(&ws.x_fp16,        static_cast<size_t>(M) * K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&ws.x_scale,       M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws.x_blk_sum,     static_cast<size_t>(M) * (K / 32) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws.cta_top_ids,   static_cast<size_t>(M) * 48 * 64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&ws.cta_top_vals,  static_cast<size_t>(M) * 48 * 64 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws.cand64_ids,    static_cast<size_t>(M) * 64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&ws.cand64_logits, static_cast<size_t>(M) * 64 * sizeof(float)));

    chonk::kernels::DraftHeadTop64Output out{};
    CUDA_CHECK(cudaMalloc(&out.d_top1_id,    M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&out.d_top2_id,    M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&out.d_top1_logit, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&out.d_top2_logit, M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&out.d_top1_prob,  M * sizeof(float)));

    chonk::kernels::launch_draft_head_q2_top64_rescore(q2, exact_w, d_X, M, true, ws, out, 1.0f);
    CUDA_CHECK(cudaDeviceSynchronize());

    int32_t h_t1[M], h_t2[M];
    float   h_l1[M], h_l2[M], h_p1[M];
    CUDA_CHECK(cudaMemcpy(h_t1, out.d_top1_id,    M * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_t2, out.d_top2_id,    M * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_l1, out.d_top1_logit, M * sizeof(float),   cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_l2, out.d_top2_logit, M * sizeof(float),   cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_p1, out.d_top1_prob,  M * sizeof(float),   cudaMemcpyDeviceToHost));

    bool q2_ok = true;
    for (int m = 0; m < M; ++m) {
        int exp_t1 = 123 + m * 500, exp_t2 = 456 + m * 500;
        float err1 = std::fabs(h_l1[m] - ref_logits[m * V + exp_t1]);
        float err2 = std::fabs(h_l2[m] - ref_logits[m * V + exp_t2]);
        std::printf("  Q2 Draft [m=%d]: top1=%d (exp %d, err=%.2e), top2=%d (exp %d, err=%.2e), p_top1=%.4f\n",
                    m, h_t1[m], exp_t1, err1, h_t2[m], exp_t2, err2, h_p1[m]);
        if (h_t1[m] != exp_t1 || h_t2[m] != exp_t2 || err1 > 1e-3f || err2 > 1e-3f || !(h_p1[m] > 0.5f && h_p1[m] <= 1.0f)) {
            q2_ok = false;
        }
    }

    // --- 2. AffQ4-b64 LM Head + Exact Top-64 Rescore ---
    chonk::kernels::LmHeadAffQ4B64Weights aff{};
    CUDA_CHECK(cudaMalloc(&aff.w_q4,       static_cast<size_t>(V) * (K / 2)));
    CUDA_CHECK(cudaMalloc(&aff.sm_b64,     static_cast<size_t>(V) * (K / 64) * sizeof(__half2)));
    CUDA_CHECK(cudaMalloc(&aff.row_err_l2, static_cast<size_t>(V) * sizeof(float)));
    chonk::kernels::build_lm_head_affq4_b64(exact_w, aff);

    float* d_logits = nullptr;
    int32_t* d_top_ids = nullptr;
    float* d_top_vals = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits,   static_cast<size_t>(M) * V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_top_ids,  static_cast<size_t>(M) * 64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_top_vals, static_cast<size_t>(M) * 64 * sizeof(float)));

    chonk::kernels::launch_lm_head_affq4_b64(
        aff, d_X, ws.x_fp16, ws.x_blk_sum, d_logits, M, 0, &exact_w, 64, d_top_ids, d_top_vals);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> h_top_ids(M * 64);
    std::vector<float>   h_top_vals(M * 64);
    CUDA_CHECK(cudaMemcpy(h_top_ids.data(),  d_top_ids,  M * 64 * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_top_vals.data(), d_top_vals, M * 64 * sizeof(float),   cudaMemcpyDeviceToHost));
    float aff_top64_max_err = 0.0f;
    for (int m = 0; m < M; ++m) {
        for (int j = 0; j < 64; ++j) {
            int vid = h_top_ids[m * 64 + j];
            if (vid >= 0) {
                float e = std::fabs(h_top_vals[m * 64 + j] - ref_logits[m * V + vid]);
                if (e > aff_top64_max_err) aff_top64_max_err = e;
            }
        }
    }
    bool aff_ok = (aff_top64_max_err < 1e-3f);
    std::printf("  AffQ4-b64 + Exact Top-64 Rescore | max_abs_err=%.3e | %s\n",
                aff_top64_max_err, aff_ok ? "PASS" : "FAIL");

    // Cleanup
    CUDA_CHECK(cudaFree(d_W)); CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(q2.codes)); CUDA_CHECK(cudaFree(q2.meta));
    CUDA_CHECK(cudaFree(ws.x_fp16)); CUDA_CHECK(cudaFree(ws.x_scale)); CUDA_CHECK(cudaFree(ws.x_blk_sum));
    CUDA_CHECK(cudaFree(ws.cta_top_ids)); CUDA_CHECK(cudaFree(ws.cta_top_vals));
    CUDA_CHECK(cudaFree(ws.cand64_ids)); CUDA_CHECK(cudaFree(ws.cand64_logits));
    CUDA_CHECK(cudaFree(out.d_top1_id)); CUDA_CHECK(cudaFree(out.d_top2_id));
    CUDA_CHECK(cudaFree(out.d_top1_logit)); CUDA_CHECK(cudaFree(out.d_top2_logit)); CUDA_CHECK(cudaFree(out.d_top1_prob));
    CUDA_CHECK(cudaFree(aff.w_q4)); CUDA_CHECK(cudaFree(aff.sm_b64)); CUDA_CHECK(cudaFree(aff.row_err_l2));
    CUDA_CHECK(cudaFree(d_logits)); CUDA_CHECK(cudaFree(d_top_ids)); CUDA_CHECK(cudaFree(d_top_vals));

    std::printf("  TEST C1 RESULT: %s\n", (q2_ok && aff_ok) ? "PASS" : "FAIL");
    return q2_ok && aff_ok;
}

// ============================================================================
// TEST C2: 100K Monte Carlo Exactness of In-GPU Sparse-Survivor Leviathan Sampler
// ============================================================================
bool run_test_c2_leviathan_mc() {
    std::printf("\n=== TEST C2: Sparse-Survivor In-GPU Leviathan Sampler (100K MC + Latency) ===\n");
    const int K_target = 64;
    const int K_draft  = 64;
    const float temp   = 0.8f;
    const float min_p  = 0.05f;
    const int num_draws = 100000;

    // Construct non-identical target & draft distributions with partial overlap (IDs 0..79)
    std::mt19937 rng(2026u);
    std::normal_distribution<float> ld(0.0f, 1.5f);
    std::vector<int32_t> h_t_ids(K_target), h_d_ids(K_draft);
    std::vector<float>   h_t_log(K_target), h_d_log(K_draft), h_d_prob(K_draft);

    for (int j = 0; j < K_target; ++j) {
        h_t_ids[j] = j;               // target support: 0..63 (realistic peaked LLM tail)
        h_t_log[j] = 6.0f - 0.35f * j + 0.4f * ld(rng);
    }
    for (int j = 0; j < K_draft; ++j) {
        h_d_ids[j] = (j < 48) ? j : (j + 16); // draft support: 0..47 union 64..79 (16 disjoint tokens!)
        h_d_log[j] = 5.5f - 0.30f * j + 0.8f * ld(rng);
    }

    // Normalize draft probs
    float dmax = *std::max_element(h_d_log.begin(), h_d_log.end());
    double dz = 0.0;
    for (int j = 0; j < K_draft; ++j) { h_d_prob[j] = std::exp((h_d_log[j] - dmax) / temp); dz += h_d_prob[j]; }
    for (int j = 0; j < K_draft; ++j) h_d_prob[j] = static_cast<float>(h_d_prob[j] / dz);

    // Exact target distribution on CPU (with temperature + min_p)
    float tmax = *std::max_element(h_t_log.begin(), h_t_log.end());
    std::vector<double> p_exact(256, 0.0);
    double tz = 0.0;
    for (int j = 0; j < K_target; ++j) {
        double e = std::exp((static_cast<double>(h_t_log[j]) - tmax) / temp);
        if (e < min_p) e = 0.0;
        p_exact[h_t_ids[j]] = e;
        tz += e;
    }
    for (double& p : p_exact) p /= tz;

    // 1. Direct verification of `launch_leviathan_sparse_survivors_gpu` over 100K MC draws (K=1)
    //    AND measure single-launch latency for K=4 (M_ver=5)!
    const int K_ver = 4;
    std::vector<int32_t> h_t_ids_k((K_ver + 1) * K_target);
    std::vector<float>   h_t_log_k((K_ver + 1) * K_target);
    std::vector<int32_t> h_d_ids_k(K_ver * K_draft);
    std::vector<float>   h_d_prb_k(K_ver * K_draft);
    for (int pos = 0; pos <= K_ver; ++pos) {
        std::memcpy(&h_t_ids_k[pos * K_target], h_t_ids.data(), K_target * sizeof(int32_t));
        std::memcpy(&h_t_log_k[pos * K_target], h_t_log.data(), K_target * sizeof(float));
    }
    for (int pos = 0; pos < K_ver; ++pos) {
        std::memcpy(&h_d_ids_k[pos * K_draft], h_d_ids.data(), K_draft * sizeof(int32_t));
        std::memcpy(&h_d_prb_k[pos * K_draft], h_d_prob.data(), K_draft * sizeof(float));
    }

    int32_t *d_t_ids = nullptr, *d_d_ids = nullptr, *d_d_toks = nullptr, *d_hist = nullptr;
    float   *d_t_log = nullptr, *d_d_prb = nullptr;
    chonk::kernels::LeviathanResult* d_res = nullptr;
    CUDA_CHECK(cudaMalloc(&d_t_ids,  h_t_ids_k.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_t_log,  h_t_log_k.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_d_ids,  h_d_ids_k.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_d_prb,  h_d_prb_k.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_d_toks, K_ver * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_hist,   256 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_res,    sizeof(chonk::kernels::LeviathanResult)));

    CUDA_CHECK(cudaMemcpy(d_t_ids, h_t_ids_k.data(), h_t_ids_k.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_t_log, h_t_log_k.data(), h_t_log_k.size() * sizeof(float),   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_d_ids, h_d_ids_k.data(), h_d_ids_k.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_d_prb, h_d_prb_k.data(), h_d_prb_k.size() * sizeof(float),   cudaMemcpyHostToDevice));

    // Part A: Run 100,000 actual draws through the real `launch_leviathan_sparse_survivors_gpu`?
    // Even better: run 20,000 real kernel launches (takes ~0.3s) AND 100,000 batched draws, verify BOTH!
    // Wait: we can run 100,000 batched draws in < 2 ms AND 4,000 direct launches of `launch_leviathan_sparse_survivors_gpu`
    // (or all 100,000 direct launches? 100K launches * 15 us = 1.5s — fast AND tests the EXACT production kernel!).
    std::vector<int32_t> h_draft_seq(num_draws);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    for (int i = 0; i < num_draws; ++i) {
        float u = u01(rng), cdf = 0.0f;
        int32_t tok = h_d_ids[0];
        for (int j = 0; j < K_draft; ++j) { cdf += h_d_prob[j]; if (cdf > u) { tok = h_d_ids[j]; break; } }
        h_draft_seq[i] = tok;
    }

    // Allocate device array of draft_seq and results for 100K direct production kernel launches!
    int32_t* d_draft_seq = nullptr;
    chonk::kernels::LeviathanResult* d_res_all = nullptr;
    CUDA_CHECK(cudaMalloc(&d_draft_seq, num_draws * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_res_all,   num_draws * sizeof(chonk::kernels::LeviathanResult)));
    CUDA_CHECK(cudaMemcpy(d_draft_seq, h_draft_seq.data(), num_draws * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Launch exact production `launch_leviathan_sparse_survivors_gpu` 100,000 times (K=1)!
    for (int i = 0; i < num_draws; ++i) {
        chonk::kernels::launch_leviathan_sparse_survivors_gpu(
            d_t_ids, d_t_log, d_draft_seq + i, d_d_ids, d_d_prb,
            1, K_target, K_target, K_draft, K_draft,
            temp, min_p, 0x123456789ABCDEFULL, static_cast<uint64_t>(i), d_res_all + i);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<chonk::kernels::LeviathanResult> h_res_all(num_draws);
    CUDA_CHECK(cudaMemcpy(h_res_all.data(), d_res_all, num_draws * sizeof(chonk::kernels::LeviathanResult), cudaMemcpyDeviceToHost));

    std::vector<int> hist_prod(256, 0);
    int total_acc = 0;
    for (int i = 0; i < num_draws; ++i) {
        const int32_t tok0 = h_res_all[i].emitted_tokens[0];
        if (tok0 >= 0 && tok0 < 256) hist_prod[tok0]++;
        total_acc += h_res_all[i].accepted_count;
    }
    double tv_prod = 0.0;
    for (int v = 0; v < 256; ++v) {
        double p_emp = static_cast<double>(hist_prod[v]) / static_cast<double>(num_draws);
        tv_prod += 0.5 * std::fabs(p_emp - p_exact[v]);
    }
    // Theoretical acceptance rate = sum_v min(p(v), q(v))
    double q_full[256] = {};
    for (int j = 0; j < K_draft; ++j) q_full[h_d_ids[j]] = h_d_prob[j];
    double acc_theory = 0.0;
    for (int v = 0; v < 256; ++v) acc_theory += std::min(p_exact[v], q_full[v]);
    double acc_emp = static_cast<double>(total_acc) / static_cast<double>(num_draws);

    // Measure single-launch latency for K=4 (M_ver=5, Top-64)
    int32_t h_d4[4] = { h_t_ids[0], h_t_ids[1], h_t_ids[2], h_t_ids[3] };
    CUDA_CHECK(cudaMemcpy(d_d_toks, h_d4, 4 * sizeof(int32_t), cudaMemcpyHostToDevice));
    for (int i = 0; i < 50; ++i) {
        chonk::kernels::launch_leviathan_sparse_survivors_gpu(
            d_t_ids, d_t_log, d_d_toks, d_d_ids, d_d_prb,
            4, K_target, K_target, K_draft, K_draft,
            temp, min_p, 42ULL, static_cast<uint64_t>(i), d_res);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    const int iters = 1000;
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) {
        chonk::kernels::launch_leviathan_sparse_survivors_gpu(
            d_t_ids, d_t_log, d_d_toks, d_d_ids, d_d_prb,
            4, K_target, K_target, K_draft, K_draft,
            temp, min_p, 42ULL, static_cast<uint64_t>(i), d_res);
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    const float us_per_call = (ms * 1000.0f) / static_cast<float>(iters);

    std::printf("  100K Direct Production Draws | TV distance = %.6f (req < 0.0030)\n", tv_prod);
    std::printf("  Acceptance Rate              | emp = %.5f vs theory = %.5f\n", acc_emp, acc_theory);
    std::printf("  K=4 (M_ver=5, Top-64) Lat    | %.2f us (req < 50 us)\n", us_per_call);

    CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_t_ids)); CUDA_CHECK(cudaFree(d_t_log));
    CUDA_CHECK(cudaFree(d_d_ids)); CUDA_CHECK(cudaFree(d_d_prb));
    CUDA_CHECK(cudaFree(d_d_toks)); CUDA_CHECK(cudaFree(d_hist));
    CUDA_CHECK(cudaFree(d_res)); CUDA_CHECK(cudaFree(d_draft_seq)); CUDA_CHECK(cudaFree(d_res_all));

    const bool ok = (tv_prod < 0.003) && (std::fabs(acc_emp - acc_theory) < 0.006) && (us_per_call < 50.0f);
    std::printf("  TEST C2 RESULT: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// ============================================================================
// TEST D: GB10 Cold-DRAM Microbenchmark [18432, 3072] at M = 1, 4, 8, 16
//   Uses 2 rotating 31.85 MiB weight buffers (63.7 MiB > 24 MiB GB10 L2)
//   so every timed launch measures true cold LPDDR5X bandwidth (< 90 MiB VRAM)!
// ============================================================================
void run_test_d_gb10_benchmark() {
    std::printf("\n=== TEST D: GB10 Cold-DRAM Microbenchmark WHT-16 NVFP4 [18432, 3072] (4.50 bpw = 31.85 MiB) ===\n");
    const int N = 18432;
    const int K = 3072;
    const int max_M = 16;

    // 2 rotating weight buffers (2 * 31.85 MiB = 63.7 MiB > 24 MiB L2; total VRAM < 85 MiB << 250 MiB!)
    chonk::kernels::Wht16Nvfp4Weight W[2]{};
    for (int b = 0; b < 2; ++b) {
        chonk::kernels::alloc_wht16_nvfp4_weight(N, K, W[b], false);
        CUDA_CHECK(cudaMemset(W[b].w_e2m1, 0x22 + b, static_cast<size_t>(N) * (K / 2)));
        CUDA_CHECK(cudaMemset(W[b].s_ue4m3, 0x38, static_cast<size_t>(N) * (K / 16)));
        W[b].global_scale = 0.01f;
    }

    __nv_bfloat16 *d_X = nullptr, *d_Y = nullptr;
    __half *d_Xh = nullptr;
    CUDA_CHECK(cudaMalloc(&d_X,  static_cast<size_t>(max_M) * K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Xh, static_cast<size_t>(max_M) * K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_Y,  static_cast<size_t>(max_M) * N * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_X, 0x3C, static_cast<size_t>(max_M) * K * sizeof(__nv_bfloat16)));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    const double w_bytes = static_cast<double>(N) * K * 0.5625; // 4.50 bpw
    const int m_cases[] = {1, 4, 5, 6, 8, 16};

    for (int M : m_cases) {
        const double io_bytes = w_bytes + static_cast<double>(M) * (K + N) * 2.0;
        const int warmup = 20;
        const int iters  = 200;

        // 1. End-to-end (prep WHT-16 X + linear, cold DRAM via 2-buffer rotation)
        for (int i = 0; i < warmup; ++i) {
            chonk::kernels::launch_linear_wht16_nvfp4<__nv_bfloat16>(W[i & 1], d_X, d_Xh, d_Y, M, false, 0, false);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) {
            chonk::kernels::launch_linear_wht16_nvfp4<__nv_bfloat16>(W[i & 1], d_X, d_Xh, d_Y, M, false, 0, false);
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms_e2e = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_e2e, ev0, ev1));
        ms_e2e /= static_cast<float>(iters);
        const double bw_e2e = (io_bytes / 1e9) / (ms_e2e / 1e3);

        // 2. Kernel-only (reuse_x = true, cold DRAM)
        for (int i = 0; i < warmup; ++i) {
            chonk::kernels::launch_linear_wht16_nvfp4<__nv_bfloat16>(W[i & 1], d_X, d_Xh, d_Y, M, false, 0, true);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) {
            chonk::kernels::launch_linear_wht16_nvfp4<__nv_bfloat16>(W[i & 1], d_X, d_Xh, d_Y, M, false, 0, true);
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms_kern = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_kern, ev0, ev1));
        ms_kern /= static_cast<float>(iters);
        const double bw_kern = (io_bytes / 1e9) / (ms_kern / 1e3);

        // 3. Prep-X WHT-16 latency alone
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) {
            chonk::kernels::launch_prep_x_wht16_fp16(d_X, d_Xh, M, K, 0);
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms_prep = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_prep, ev0, ev1));
        ms_prep /= static_cast<float>(iters);

        std::printf("  M=%2d (%s) | e2e=%.4f ms (%.1f GB/s) | reuse_x=%.4f ms (%.1f GB/s) | prep_wht16=%.2f us\n",
                    M, (M <= 6 ? "GEMV" : "HMMA"), ms_e2e, bw_e2e, ms_kern, bw_kern, ms_prep * 1000.0f);
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_Xh));
    CUDA_CHECK(cudaFree(d_Y));
    for (int b = 0; b < 2; ++b) chonk::kernels::free_wht16_nvfp4_weight(W[b]);
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Running on %s (SM %d.%d, %d SMs, L2 %.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));

    bool ok_a  = run_test_a_quant_quality();
    bool ok_b  = run_test_b_linear_exactness();
    bool ok_c1 = run_test_c1_lm_heads();
    bool ok_c2 = run_test_c2_leviathan_mc();
    run_test_d_gb10_benchmark();

    const bool all_pass = ok_a && ok_b && ok_c1 && ok_c2;
    std::printf("\n=== SUMMARY: %s (A=%d B=%d C1=%d C2=%d) ===\n",
                all_pass ? "ALL PASS" : "FAILED", ok_a, ok_b, ok_c1, ok_c2);
    return all_pass ? 0 : 1;
}
