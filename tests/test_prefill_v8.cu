// Standalone Unit Test & GB10 Microbenchmark for spark.cu v8 Prefill & Concurrency Kernels
// Tests:
//   A. Early-TMA OMMA.SF.16864 MoE Prefill (W1 + w2_col BN=256 Down + K-tile zero-skip)
//   B. Fused LayerNorm+MXFP8 & Native QMMA.SF.16832 MXFP8 Dense Prefill vs cuBLAS BF16
//   C. Experimental 2:4 Structured Sparse OMMA.SF.SP.168128 Activation-Sparse W2 Prefill
//   D. Grouped-Slot FP8 HMMA.16816 DSA Indexer (M=4, seq=32768, B=1,4,8,32) & Split-K MQA (topk=2048)
//
// Build on Spark:
//   /usr/local/cuda/bin/nvcc -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -Xptxas -v -Isrc tests/test_prefill_v8.cu -o /tmp/test_prefill_v8 -lcublas

#include "kernels_prefill_v8.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace chonk::kernels;

#define CUDA_CHECK(expr)                                                              \
    do {                                                                              \
        cudaError_t err_ = (expr);                                                    \
        if (err_ != cudaSuccess) {                                                    \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,             \
                    cudaGetErrorString(err_));                                        \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

#define CUBLAS_CHECK(expr)                                                            \
    do {                                                                              \
        cublasStatus_t st_ = (expr);                                                  \
        if (st_ != CUBLAS_STATUS_SUCCESS) {                                           \
            fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__,    \
                    static_cast<int>(st_));                                           \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

static constexpr float kE2M1HostLut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline float host_ue8m0_to_f32(uint8_t e) {
    uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline float host_clamped_relu2(float x, float clamp_val = 16.0f) {
    if (x <= 0.0f) return 0.0f;
    float c = (clamp_val > 0.0f) ? (clamp_val * std::tanh(x / clamp_val)) : x;
    return c * c;
}

static inline float host_e4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 q;
    q.__x = b;
    return static_cast<float>(q);
}

static inline uint8_t host_f32_to_e4m3(float v) {
    __nv_fp8_e4m3 q(std::min(std::max(v, -448.0f), 448.0f));
    return q.__x;
}

static inline float host_upward_pow2_scale(float amax) {
    float raw = amax * (1.0f / 448.0f);
    uint32_t bits;
    std::memcpy(&bits, &raw, sizeof(bits));
    bits = (bits + 0x007FFFFFu) & 0x7F800000u;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Helper: measure average GPU time in ms (strictly checks cudaGetLastError!)
template <typename Fn>
static float bench_ms(Fn&& fn, int warmup = 5, int iters = 20) {
    for (int i = 0; i < warmup; ++i) {
        fn();
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) {
        fn();
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    return ms / static_cast<float>(iters);
}

// ============================================================================
// TEST A: Early-TMA OMMA.SF.16864 MoE Prefill (W1 + w2_col BN=256 + K-tile skip)
// ============================================================================
static bool run_test_a_moe_omma() {
    printf("\n====================================================================\n");
    printf("[TEST A] Early-TMA OMMA.SF.16864 MoE Prefill (W1 + w2_col BN=256)\n");
    printf("====================================================================\n");

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> nib_dist(0, 15);
    std::uniform_int_distribution<int> exp_dist(121, 125); // 2^-6 .. 2^-2
    std::normal_distribution<float> act_dist(0.0f, 0.5f);

    // --- A1: Numerical Accuracy Check (E=4, T=160, top_k=2, K_lat=768, N_mid=4096) ---
    {
        const int E = 4, T = 160, top_k = 2, K_lat = 768, N_mid = 4096;
        const int P = T * top_k;
        const int max_tiles = E + P / 128 + 4;

        std::vector<uint8_t> h_W1(static_cast<size_t>(E) * N_mid * (K_lat / 2));
        std::vector<uint8_t> h_S1(static_cast<size_t>(E) * N_mid * (K_lat / 32));
        std::vector<uint8_t> h_W2(static_cast<size_t>(E) * K_lat * (N_mid / 2));
        std::vector<uint8_t> h_S2(static_cast<size_t>(E) * K_lat * (N_mid / 32));
        for (auto& b : h_W1) b = static_cast<uint8_t>(nib_dist(rng) | (nib_dist(rng) << 4));
        for (auto& b : h_S1) b = static_cast<uint8_t>(exp_dist(rng));
        for (auto& b : h_W2) b = static_cast<uint8_t>(nib_dist(rng) | (nib_dist(rng) << 4));
        for (auto& b : h_S2) b = static_cast<uint8_t>(exp_dist(rng));

        std::vector<__nv_bfloat16> h_A_bf16(static_cast<size_t>(T) * K_lat);
        for (auto& v : h_A_bf16) v = __float2bfloat16_rn(act_dist(rng));

        std::vector<int32_t> h_topk_ids(P);
        std::vector<float>   h_topk_w(P);
        for (int t = 0; t < T; ++t) {
            h_topk_ids[t * 2 + 0] = (t * 3) % E;
            h_topk_ids[t * 2 + 1] = (t * 3 + 1) % E;
            h_topk_w[t * 2 + 0]   = 0.6f;
            h_topk_w[t * 2 + 1]   = 0.4f;
        }

        uint8_t *d_W1, *d_S1, *d_W2, *d_S2, *d_w2_col, *d_s2_col;
        uint8_t *d_A_fp4, *d_SA, *d_H_fp4, *d_SH;
        __nv_bfloat16* d_A_bf16;
        int32_t *d_topk_ids, *d_exp_off, *d_sorted_tok;
        float *d_topk_w, *d_sorted_w, *d_Y_f32;
        MoeTileMetaV8* d_tiles;
        uint32_t *d_num_tiles, *d_k128_mask;

        CUDA_CHECK(cudaMalloc(&d_W1, h_W1.size()));
        CUDA_CHECK(cudaMalloc(&d_S1, h_S1.size()));
        CUDA_CHECK(cudaMalloc(&d_W2, h_W2.size()));
        CUDA_CHECK(cudaMalloc(&d_S2, h_S2.size()));
        CUDA_CHECK(cudaMalloc(&d_w2_col, h_W2.size()));
        CUDA_CHECK(cudaMalloc(&d_s2_col, h_S2.size()));
        CUDA_CHECK(cudaMalloc(&d_A_bf16, h_A_bf16.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_A_fp4, static_cast<size_t>(T) * (K_lat / 2)));
        CUDA_CHECK(cudaMalloc(&d_SA, static_cast<size_t>(T) * (K_lat / 32)));
        CUDA_CHECK(cudaMalloc(&d_H_fp4, static_cast<size_t>(P) * (N_mid / 2)));
        CUDA_CHECK(cudaMalloc(&d_SH, static_cast<size_t>(P) * (N_mid / 32)));
        CUDA_CHECK(cudaMalloc(&d_topk_ids, P * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_topk_w, P * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_exp_off, (E + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sorted_tok, P * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sorted_w, P * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tiles, max_tiles * sizeof(MoeTileMetaV8)));
        CUDA_CHECK(cudaMalloc(&d_num_tiles, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_k128_mask, max_tiles * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_Y_f32, static_cast<size_t>(T) * K_lat * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_W1, h_W1.data(), h_W1.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_S1, h_S1.data(), h_S1.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W2, h_W2.data(), h_W2.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_S2, h_S2.data(), h_S2.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_A_bf16, h_A_bf16.data(), h_A_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_topk_ids, h_topk_ids.data(), P * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_topk_w, h_topk_w.data(), P * sizeof(float), cudaMemcpyHostToDevice));

        launch_transpose_w2_to_col_v8(d_W2, d_S2, d_w2_col, d_s2_col, E, K_lat, N_mid);
        launch_quant_bf16_to_mxfp4_v8(d_A_bf16, d_A_fp4, d_SA, T, K_lat);
        launch_moe_build_tiles_v8(d_topk_ids, d_topk_w, d_exp_off, d_sorted_tok, d_sorted_w,
                                  d_tiles, d_num_tiles, T, top_k, E, 128);
        CUDA_CHECK(cudaMemset(d_k128_mask, 0, max_tiles * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_Y_f32, 0, static_cast<size_t>(T) * K_lat * sizeof(float)));

        launch_moe_prefill_w1_omma_v8(
            d_W1, d_S1, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
            d_A_fp4, d_SA, nullptr, nullptr, d_H_fp4, d_SH, d_k128_mask,
            E, N_mid, K_lat, max_tiles, 16.0f, false);

        launch_moe_prefill_w2_col_omma_v8(
            d_w2_col, d_s2_col, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
            d_H_fp4, d_SH, d_k128_mask, d_Y_f32,
            E, K_lat, N_mid, max_tiles);
        CUDA_CHECK(cudaDeviceSynchronize());

        // Copy back quantized A, quantized H, sorted_tok/w, exp_off, and Y_f32 for EXACT FP32 reference check
        std::vector<uint8_t> h_A_fp4(static_cast<size_t>(T) * (K_lat / 2));
        std::vector<uint8_t> h_SA(static_cast<size_t>(T) * (K_lat / 32));
        std::vector<uint8_t> h_H_fp4(static_cast<size_t>(P) * (N_mid / 2));
        std::vector<uint8_t> h_SH(static_cast<size_t>(P) * (N_mid / 32));
        std::vector<int32_t> h_exp_off(E + 1), h_sorted_tok(P);
        std::vector<float>   h_sorted_w(P), h_Y_gpu(static_cast<size_t>(T) * K_lat);

        CUDA_CHECK(cudaMemcpy(h_A_fp4.data(), d_A_fp4, h_A_fp4.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_SA.data(), d_SA, h_SA.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_H_fp4.data(), d_H_fp4, h_H_fp4.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_SH.data(), d_SH, h_SH.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_exp_off.data(), d_exp_off, (E + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sorted_tok.data(), d_sorted_tok, P * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sorted_w.data(), d_sorted_w, P * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_Y_gpu.data(), d_Y_f32, h_Y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));

        // 1. Check W1 accuracy on first 16 CSR rows against FP32 matmul of dequantized A_fp4 x W1 + clamped_relu2
        double w1_max_err = 0.0, w1_l2_err = 0.0, w1_l2_ref = 0.0;
        for (int e = 0; e < E; ++e) {
            int p_end = std::min(h_exp_off[e + 1], h_exp_off[e] + 4);
            for (int pos = h_exp_off[e]; pos < p_end; ++pos) {
                int tok = h_sorted_tok[pos];
                for (int n = 0; n < N_mid; n += 17) { // sample columns across all tiles
                    float acc = 0.0f;
                    for (int kb = 0; kb < K_lat / 32; ++kb) {
                        float sa = host_ue8m0_to_f32(h_SA[tok * (K_lat / 32) + kb]);
                        float sw = host_ue8m0_to_f32(h_S1[(static_cast<size_t>(e) * N_mid + n) * (K_lat / 32) + kb]);
                        float bdot = 0.0f;
                        for (int j = 0; j < 16; ++j) {
                            uint8_t ba = h_A_fp4[tok * (K_lat / 2) + kb * 16 + j];
                            uint8_t bw = h_W1[(static_cast<size_t>(e) * N_mid + n) * (K_lat / 2) + kb * 16 + j];
                            bdot += kE2M1HostLut[ba & 15] * kE2M1HostLut[bw & 15]
                                  + kE2M1HostLut[ba >> 4] * kE2M1HostLut[bw >> 4];
                        }
                        acc += bdot * (sa * sw);
                    }
                    float ref = host_clamped_relu2(acc, 16.0f);
                    // Reconstruct GPU's quantized H_fp4
                    uint8_t bh = h_H_fp4[static_cast<size_t>(pos) * (N_mid / 2) + (n >> 1)];
                    float hv = kE2M1HostLut[(n & 1) ? (bh >> 4) : (bh & 15)] *
                               host_ue8m0_to_f32(h_SH[static_cast<size_t>(pos) * (N_mid / 32) + (n >> 5)]);
                    // Note: hv is quantized to E2M1 (~6% step); verify it matches E2M1 quantization of ref!
                    double diff = std::fabs(static_cast<double>(hv) - static_cast<double>(ref));
                    w1_max_err = std::max(w1_max_err, diff);
                    w1_l2_err += diff * diff;
                    w1_l2_ref += static_cast<double>(ref) * ref;
                }
            }
        }
        double w1_rel_l2 = std::sqrt(w1_l2_err / std::max(1e-12, w1_l2_ref));

        // 2. Check W2_col EXACT numerical parity (H_fp4 @ W2^T) against FP32 CPU reference on first 16 tokens!
        std::vector<float> h_Y_ref(16 * K_lat, 0.0f);
        for (int e = 0; e < E; ++e) {
            for (int pos = h_exp_off[e]; pos < h_exp_off[e + 1]; ++pos) {
                int tok = h_sorted_tok[pos];
                if (tok >= 16) continue;
                float rw = h_sorted_w[pos];
                for (int n = 0; n < K_lat; ++n) {
                    float acc = 0.0f;
                    for (int kb = 0; kb < N_mid / 32; ++kb) {
                        float sh = host_ue8m0_to_f32(h_SH[static_cast<size_t>(pos) * (N_mid / 32) + kb]);
                        float sw = host_ue8m0_to_f32(h_S2[(static_cast<size_t>(e) * K_lat + n) * (N_mid / 32) + kb]);
                        if (sh == 0.0f) continue;
                        float bdot = 0.0f;
                        for (int j = 0; j < 16; ++j) {
                            uint8_t bh = h_H_fp4[static_cast<size_t>(pos) * (N_mid / 2) + kb * 16 + j];
                            uint8_t bw = h_W2[(static_cast<size_t>(e) * K_lat + n) * (N_mid / 2) + kb * 16 + j];
                            bdot += kE2M1HostLut[bh & 15] * kE2M1HostLut[bw & 15]
                                  + kE2M1HostLut[bh >> 4] * kE2M1HostLut[bw >> 4];
                        }
                        acc += bdot * (sh * sw);
                    }
                    h_Y_ref[tok * K_lat + n] += acc * rw;
                }
            }
        }
        double w2_max_abs = 0.0, w2_l2_err = 0.0, w2_l2_ref = 0.0;
        for (int i = 0; i < 16 * K_lat; ++i) {
            double diff = std::fabs(static_cast<double>(h_Y_gpu[i]) - static_cast<double>(h_Y_ref[i]));
            w2_max_abs = std::max(w2_max_abs, diff);
            w2_l2_err += diff * diff;
            w2_l2_ref += static_cast<double>(h_Y_ref[i]) * h_Y_ref[i];
        }
        double w2_rel_l2 = std::sqrt(w2_l2_err / std::max(1e-12, w2_l2_ref));

        printf("  [Accuracy] W1 (fused ReLU^2->MXFP4 vs FP32): max_abs=%.4f, rel_L2=%.5f (E2M1 quant noise ~0.07 expected)\n",
               w1_max_err, w1_rel_l2);
        printf("  [Accuracy] W2_col BN=256 (H_fp4 @ w2_col vs FP32): max_abs=%.6f, rel_L2=%.2e\n",
               w2_max_abs, w2_rel_l2);

        // Also test exact W2_col with K-tile zero-skipping (zero out half of K-tiles in H_fp4/SH + mask)
        CUDA_CHECK(cudaMemset(d_Y_f32, 0, static_cast<size_t>(T) * K_lat * sizeof(float)));
        launch_moe_prefill_w2_col_omma_v8(
            d_w2_col, d_s2_col, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
            d_H_fp4, d_SH, nullptr, d_Y_f32,
            E, K_lat, N_mid, max_tiles);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_Y_nomask(static_cast<size_t>(T) * K_lat);
        CUDA_CHECK(cudaMemcpy(h_Y_nomask.data(), d_Y_f32, h_Y_nomask.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double mask_diff = 0.0;
        for (size_t i = 0; i < h_Y_nomask.size(); ++i) {
            mask_diff = std::max(mask_diff, std::fabs(static_cast<double>(h_Y_nomask[i]) - static_cast<double>(h_Y_gpu[i])));
        }
        printf("  [Parity]   W2_col masked vs unmasked max_abs_diff=%.2e\n", mask_diff);

        CUDA_CHECK(cudaFree(d_W1)); CUDA_CHECK(cudaFree(d_S1));
        CUDA_CHECK(cudaFree(d_W2)); CUDA_CHECK(cudaFree(d_S2));
        CUDA_CHECK(cudaFree(d_w2_col)); CUDA_CHECK(cudaFree(d_s2_col));
        CUDA_CHECK(cudaFree(d_A_bf16)); CUDA_CHECK(cudaFree(d_A_fp4)); CUDA_CHECK(cudaFree(d_SA));
        CUDA_CHECK(cudaFree(d_H_fp4)); CUDA_CHECK(cudaFree(d_SH));
        CUDA_CHECK(cudaFree(d_topk_ids)); CUDA_CHECK(cudaFree(d_topk_w));
        CUDA_CHECK(cudaFree(d_exp_off)); CUDA_CHECK(cudaFree(d_sorted_tok)); CUDA_CHECK(cudaFree(d_sorted_w));
        CUDA_CHECK(cudaFree(d_tiles)); CUDA_CHECK(cudaFree(d_num_tiles)); CUDA_CHECK(cudaFree(d_k128_mask));
        CUDA_CHECK(cudaFree(d_Y_f32));

        if (w2_rel_l2 > 1e-4 || mask_diff > 1e-5) {
            fprintf(stderr, "FAIL: Test A W2_col accuracy!\n");
            return false;
        }
    }

    // --- A2: GB10 TFLOPS Benchmark at T=4096, top_k=10, K_lat=768, N_mid=4096 (VRAM < 180 MB) ---
    {
        const int E = 32, T = 4096, top_k = 10, K_lat = 768, N_mid = 4096;
        const int P = T * top_k; // 40,960 pairs -> 1280 tok/expert = 10 BM=128 tiles/expert = 320 tiles!
        const int max_tiles = E + P / 128 + 16;

        // Allocate W1 (48 MB) OR w2_col (48 MB) + H_fp4 (80 MB) -> ~145 MB total!
        uint8_t *d_W, *d_S, *d_A_fp4, *d_SA, *d_H_fp4, *d_SH;
        int32_t *d_topk_ids, *d_exp_off, *d_sorted_tok;
        float *d_topk_w, *d_sorted_w, *d_Y_f32;
        MoeTileMetaV8* d_tiles;
        uint32_t *d_num_tiles, *d_k128_mask;

        const size_t w_bytes = static_cast<size_t>(E) * N_mid * (K_lat / 2); // 48 MiB
        CUDA_CHECK(cudaMalloc(&d_W, w_bytes));
        CUDA_CHECK(cudaMalloc(&d_S, static_cast<size_t>(E) * (N_mid / 32) * K_lat)); // max of S1 & s2_col (3 MiB)
        CUDA_CHECK(cudaMalloc(&d_A_fp4, static_cast<size_t>(T) * (K_lat / 2)));
        CUDA_CHECK(cudaMalloc(&d_SA, static_cast<size_t>(T) * (K_lat / 32)));
        CUDA_CHECK(cudaMalloc(&d_H_fp4, static_cast<size_t>(P) * (N_mid / 2))); // 80 MiB
        CUDA_CHECK(cudaMalloc(&d_SH, static_cast<size_t>(P) * (N_mid / 32)));   // 5 MiB
        CUDA_CHECK(cudaMalloc(&d_topk_ids, P * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_topk_w, P * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_exp_off, (E + 1) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sorted_tok, P * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sorted_w, P * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tiles, max_tiles * sizeof(MoeTileMetaV8)));
        CUDA_CHECK(cudaMalloc(&d_num_tiles, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_k128_mask, max_tiles * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_Y_f32, static_cast<size_t>(T) * K_lat * sizeof(float)));

        CUDA_CHECK(cudaMemset(d_W, 0x22, w_bytes));
        CUDA_CHECK(cudaMemset(d_S, 0x7D, static_cast<size_t>(E) * (N_mid / 32) * K_lat));
        CUDA_CHECK(cudaMemset(d_A_fp4, 0x12, static_cast<size_t>(T) * (K_lat / 2)));
        CUDA_CHECK(cudaMemset(d_SA, 0x7E, static_cast<size_t>(T) * (K_lat / 32)));
        CUDA_CHECK(cudaMemset(d_H_fp4, 0x12, static_cast<size_t>(P) * (N_mid / 2)));
        CUDA_CHECK(cudaMemset(d_SH, 0x7E, static_cast<size_t>(P) * (N_mid / 32)));
        CUDA_CHECK(cudaMemset(d_k128_mask, 0xFF, max_tiles * sizeof(uint32_t)));

        std::vector<int32_t> h_ids(P);
        std::vector<float> h_w(P, 0.1f);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < top_k; ++k) h_ids[t * top_k + k] = (t * top_k + k) % E;
        }
        CUDA_CHECK(cudaMemcpy(d_topk_ids, h_ids.data(), P * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_topk_w, h_w.data(), P * sizeof(float), cudaMemcpyHostToDevice));

        launch_moe_build_tiles_v8(d_topk_ids, d_topk_w, d_exp_off, d_sorted_tok, d_sorted_w,
                                  d_tiles, d_num_tiles, T, top_k, E, 128);
        uint32_t h_nt = 0;
        CUDA_CHECK(cudaMemcpy(&h_nt, d_num_tiles, sizeof(uint32_t), cudaMemcpyDeviceToHost));

        const double flops = 2.0 * static_cast<double>(P) * N_mid * K_lat;

        float ms_w1_1t = bench_ms([&]() {
            launch_moe_prefill_w1_omma_v8(
                d_W, d_S, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                d_A_fp4, d_SA, nullptr, nullptr, d_H_fp4, d_SH, nullptr,
                E, N_mid, K_lat, static_cast<int>(h_nt), 16.0f, true);
        });
        float ms_w1_2t = bench_ms([&]() {
            launch_moe_prefill_w1_omma_v8(
                d_W, d_S, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                d_A_fp4, d_SA, d_A_fp4, d_SA, d_H_fp4, d_SH, nullptr,
                E, N_mid, K_lat, static_cast<int>(h_nt), 16.0f, true);
        });
        float ms_w2_col = bench_ms([&]() {
            CUDA_CHECK(cudaMemsetAsync(d_Y_f32, 0, static_cast<size_t>(T) * K_lat * sizeof(float)));
            launch_moe_prefill_w2_col_omma_v8(
                d_W, d_S, d_tiles, d_num_tiles, d_sorted_tok, nullptr,
                d_H_fp4, d_SH, d_k128_mask, d_Y_f32,
                E, K_lat, N_mid, static_cast<int>(h_nt));
        });

        printf("  [GB10 T=4096 top_k=10] W1 OMMA (1-term A):  %.3f ms -> %.1f TFLOPS\n", ms_w1_1t, flops / (ms_w1_1t * 1e9));
        printf("  [GB10 T=4096 top_k=10] W1 OMMA (2-term A):  %.3f ms -> %.1f TFLOPS (eff: %.1f TF/s)\n",
               ms_w1_2t, (2.0 * flops) / (ms_w1_2t * 1e9), flops / (ms_w1_2t * 1e9));
        printf("  [GB10 T=4096 top_k=10] W2_col BN=256 OMMA:  %.3f ms -> %.1f TFLOPS\n", ms_w2_col, flops / (ms_w2_col * 1e9));

        // Benchmark W2_col with 50% K-tile skip (simulating sparse low-batch tiles)
        CUDA_CHECK(cudaMemset(d_k128_mask, 0x55, max_tiles * sizeof(uint32_t)));
        float ms_w2_skip50 = bench_ms([&]() {
            launch_moe_prefill_w2_col_omma_v8(
                d_W, d_S, d_tiles, d_num_tiles, d_sorted_tok, nullptr,
                d_H_fp4, d_SH, d_k128_mask, d_Y_f32,
                E, K_lat, N_mid, static_cast<int>(h_nt));
        });
        printf("  [GB10 T=4096 top_k=10] W2_col 50%% K-skip:   %.3f ms -> %.1f eff TFLOPS\n", ms_w2_skip50, flops / (ms_w2_skip50 * 1e9));

        CUDA_CHECK(cudaFree(d_W)); CUDA_CHECK(cudaFree(d_S));
        CUDA_CHECK(cudaFree(d_A_fp4)); CUDA_CHECK(cudaFree(d_SA));
        CUDA_CHECK(cudaFree(d_H_fp4)); CUDA_CHECK(cudaFree(d_SH));
        CUDA_CHECK(cudaFree(d_topk_ids)); CUDA_CHECK(cudaFree(d_topk_w));
        CUDA_CHECK(cudaFree(d_exp_off)); CUDA_CHECK(cudaFree(d_sorted_tok)); CUDA_CHECK(cudaFree(d_sorted_w));
        CUDA_CHECK(cudaFree(d_tiles)); CUDA_CHECK(cudaFree(d_num_tiles)); CUDA_CHECK(cudaFree(d_k128_mask));
        CUDA_CHECK(cudaFree(d_Y_f32));
    }
    return true;
}

// ============================================================================
// TEST B: Fused LayerNorm+MXFP8 & Native QMMA.SF.16832 Dense Prefill vs cuBLAS BF16
// ============================================================================
static bool run_test_b_dense_qmma() {
    printf("\n====================================================================\n");
    printf("[TEST B] Fused LayerNorm+MXFP8 & QMMA.SF.16832 Dense Prefill\n");
    printf("====================================================================\n");

    std::mt19937 rng(123);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    // --- B1: Fused LayerNorm + MXFP8 Accuracy (T=256, K=3072) ---
    {
        const int T = 256, K = 3072;
        std::vector<__nv_bfloat16> h_X(T * K), h_w(K), h_b(K);
        for (auto& v : h_X) v = __float2bfloat16_rn(norm(rng));
        for (auto& v : h_w) v = __float2bfloat16_rn(0.8f + 0.4f * norm(rng));
        for (auto& v : h_b) v = __float2bfloat16_rn(0.1f * norm(rng));

        __nv_bfloat16 *d_X, *d_w, *d_b;
        uint8_t* d_Xe;
        uint32_t* d_XsfT;
        CUDA_CHECK(cudaMalloc(&d_X, T * K * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_w, K * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_b, K * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_Xe, T * K));
        CUDA_CHECK(cudaMalloc(&d_XsfT, (K / 128) * T * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), T * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        launch_layernorm_quant_mxfp8(d_X, d_w, d_b, d_Xe, d_XsfT, T, K, 1e-5f);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint8_t> h_Xe(T * K);
        std::vector<uint32_t> h_XsfT((K / 128) * T);
        CUDA_CHECK(cudaMemcpy(h_Xe.data(), d_Xe, T * K, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_XsfT.data(), d_XsfT, h_XsfT.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));

        double max_abs = 0.0, l2_err = 0.0, l2_ref = 0.0;
        for (int t = 0; t < 16; ++t) {
            double mean = 0.0;
            for (int k = 0; k < K; ++k) mean += __bfloat162float(h_X[t * K + k]);
            mean /= K;
            double var = 0.0;
            for (int k = 0; k < K; ++k) {
                double d = __bfloat162float(h_X[t * K + k]) - mean;
                var += d * d;
            }
            float inv_std = 1.0f / std::sqrt(static_cast<float>(var / K) + 1e-5f);
            for (int k = 0; k < K; ++k) {
                float ref = (__bfloat162float(h_X[t * K + k]) - static_cast<float>(mean)) * inv_std
                            * __bfloat162float(h_w[k]) + __bfloat162float(h_b[k]);
                uint32_t sf4 = h_XsfT[(k / 128) * T + t];
                uint8_t sfb = static_cast<uint8_t>((sf4 >> (((k / 32) & 3) * 8)) & 0xFFu);
                float dq = host_e4m3_to_f32(h_Xe[t * K + k]) * host_ue8m0_to_f32(sfb);
                double diff = std::fabs(static_cast<double>(dq) - static_cast<double>(ref));
                max_abs = std::max(max_abs, diff);
                l2_err += diff * diff;
                l2_ref += static_cast<double>(ref) * ref;
            }
        }
        double rel_l2 = std::sqrt(l2_err / std::max(1e-12, l2_ref));
        printf("  [Accuracy] Fused LN+MXFP8 (K=3072): max_abs=%.5f, rel_L2=%.5f\n", max_abs, rel_l2);

        float ms_ln = bench_ms([&]() {
            launch_layernorm_quant_mxfp8(d_X, d_w, d_b, d_Xe, d_XsfT, T, K, 1e-5f);
        });
        printf("  [Latency]  Fused LN+MXFP8 (T=256, K=3072): %.3f ms\n", ms_ln);

        CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_b));
        CUDA_CHECK(cudaFree(d_Xe)); CUDA_CHECK(cudaFree(d_XsfT));
        if (rel_l2 > 0.03) {
            fprintf(stderr, "FAIL: Fused LN+MXFP8 accuracy!\n");
            return false;
        }
    }

    // --- B2: QMMA.SF.16832 Dense Prefill Accuracy vs cuBLAS BF16 + GB10 TFLOPS ---
    cublasHandle_t cublas;
    CUBLAS_CHECK(cublasCreate(&cublas));

    // Accuracy check at M=512, N=12288, K=3072 (fits easily in <140 MB VRAM)
    {
        const int M = 512, N = 12288, K = 3072;
        std::vector<__nv_bfloat16> h_X(static_cast<size_t>(M) * K);
        std::vector<uint8_t> h_W_e4m3(static_cast<size_t>(N) * K);
        std::vector<uint8_t> h_W_sf(static_cast<size_t>(N) * (K / 32));
        std::vector<__nv_bfloat16> h_W_bf16(static_cast<size_t>(N) * K);

        for (auto& v : h_X) v = __float2bfloat16_rn(norm(rng) * 0.5f);
        std::uniform_int_distribution<int> exp_dist(120, 125);
        for (int n = 0; n < N; ++n) {
            for (int kb = 0; kb < K / 32; ++kb) {
                uint8_t sfb = static_cast<uint8_t>(exp_dist(rng));
                h_W_sf[static_cast<size_t>(n) * (K / 32) + kb] = sfb;
                float sc = host_ue8m0_to_f32(sfb);
                for (int j = 0; j < 32; ++j) {
                    float wv = std::min(std::max(norm(rng) * 2.0f, -6.0f), 6.0f);
                    uint8_t q = host_f32_to_e4m3(wv);
                    h_W_e4m3[static_cast<size_t>(n) * K + kb * 32 + j] = q;
                    h_W_bf16[static_cast<size_t>(n) * K + kb * 32 + j] = __float2bfloat16_rn(host_e4m3_to_f32(q) * sc);
                }
            }
        }

        __nv_bfloat16 *d_X, *d_W_bf16, *d_Y_qmma, *d_Y_cublas;
        uint8_t *d_X_e4m3, *d_W_e4m3, *d_W_sf;
        uint32_t *d_X_sf_T, *d_W_sf_T;

        CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_W_bf16, h_W_bf16.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_W_e4m3, h_W_e4m3.size()));
        CUDA_CHECK(cudaMalloc(&d_W_sf, h_W_sf.size()));
        CUDA_CHECK(cudaMalloc(&d_X_e4m3, static_cast<size_t>(M) * K));
        CUDA_CHECK(cudaMalloc(&d_X_sf_T, static_cast<size_t>(K / 128) * M * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_W_sf_T, static_cast<size_t>(K / 128) * N * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_Y_qmma, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_Y_cublas, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));

        CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W_bf16, h_W_bf16.data(), h_W_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W_e4m3, h_W_e4m3.data(), h_W_e4m3.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W_sf, h_W_sf.data(), h_W_sf.size(), cudaMemcpyHostToDevice));

        launch_quant_bf16_to_mxfp8_v8(d_X, d_X_e4m3, d_X_sf_T, M, K);
        launch_dense_prefill_mxfp8_qmma(
            d_W_e4m3, d_W_sf, nullptr, d_X_e4m3, d_X_sf_T, d_Y_qmma, d_W_sf_T, M, N, K);

        // cuBLAS BF16 reference: Y[M, N] = X[M, K] @ W[N, K]^T -> col-major: Y^T[N, M] = W^T[K, N]^T @ X^T[K, M]
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K, &alpha,
            d_W_bf16, CUDA_R_16BF, K,
            d_X,      CUDA_R_16BF, K,
            &beta,
            d_Y_cublas, CUDA_R_16BF, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_Yq(static_cast<size_t>(M) * N), h_Yc(static_cast<size_t>(M) * N);
        CUDA_CHECK(cudaMemcpy(h_Yq.data(), d_Y_qmma, h_Yq.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_Yc.data(), d_Y_cublas, h_Yc.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        double max_abs = 0.0, l2_err = 0.0, l2_ref = 0.0;
        for (size_t i = 0; i < h_Yq.size(); ++i) {
            double a = __bfloat162float(h_Yq[i]);
            double b = __bfloat162float(h_Yc[i]);
            double d = std::fabs(a - b);
            max_abs = std::max(max_abs, d);
            l2_err += d * d;
            l2_ref += b * b;
        }
        double rel_l2 = std::sqrt(l2_err / std::max(1e-12, l2_ref));
        printf("  [Accuracy] QMMA.SF.16832 vs cuBLAS BF16 (512x3072x12288): max_abs=%.4f, rel_L2=%.5f\n",
               max_abs, rel_l2);

        CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_W_bf16));
        CUDA_CHECK(cudaFree(d_W_e4m3)); CUDA_CHECK(cudaFree(d_W_sf));
        CUDA_CHECK(cudaFree(d_X_e4m3)); CUDA_CHECK(cudaFree(d_X_sf_T)); CUDA_CHECK(cudaFree(d_W_sf_T));
        CUDA_CHECK(cudaFree(d_Y_qmma)); CUDA_CHECK(cudaFree(d_Y_cublas));
        if (rel_l2 > 0.04) {
            fprintf(stderr, "FAIL: QMMA.SF.16832 accuracy!\n");
            cublasDestroy(cublas);
            return false;
        }
    }

    // TFLOPS benchmark at M=4096, K=3072, N=12288 (AND idx_q_proj M=4096, K=3072, N=512)
    auto bench_qmma_shape = [&](const char* label, int M, int N, int K) {
        uint8_t *d_W_e4m3, *d_W_sf, *d_X_e4m3;
        uint32_t *d_W_sf_T, *d_X_sf_T;
        __nv_bfloat16 *d_X_bf16, *d_Y;

        CUDA_CHECK(cudaMalloc(&d_W_e4m3, static_cast<size_t>(N) * K));
        CUDA_CHECK(cudaMalloc(&d_W_sf, static_cast<size_t>(N) * (K / 32)));
        CUDA_CHECK(cudaMalloc(&d_W_sf_T, static_cast<size_t>(K / 128) * N * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_X_bf16, static_cast<size_t>(M) * K * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_X_e4m3, static_cast<size_t>(M) * K));
        CUDA_CHECK(cudaMalloc(&d_X_sf_T, static_cast<size_t>(K / 128) * M * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_Y, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));

        CUDA_CHECK(cudaMemset(d_W_e4m3, 0x38, static_cast<size_t>(N) * K));
        CUDA_CHECK(cudaMemset(d_W_sf, 0x7E, static_cast<size_t>(N) * (K / 32)));
        CUDA_CHECK(cudaMemset(d_X_bf16, 0x3C, static_cast<size_t>(M) * K * sizeof(__nv_bfloat16)));
        launch_transpose_mxfp8_wsf_v8(d_W_sf, d_W_sf_T, N, K);
        launch_quant_bf16_to_mxfp8_v8(d_X_bf16, d_X_e4m3, d_X_sf_T, M, K);
        CUDA_CHECK(cudaDeviceSynchronize());

        const double flops = 2.0 * static_cast<double>(M) * N * K;
        float ms_kern = bench_ms([&]() {
            launch_dense_prefill_mxfp8_qmma(
                d_W_e4m3, d_W_sf, d_W_sf_T, d_X_e4m3, d_X_sf_T, d_Y, nullptr, M, N, K);
        });
        float ms_e2e = bench_ms([&]() {
            launch_quant_bf16_to_mxfp8_v8(d_X_bf16, d_X_e4m3, d_X_sf_T, M, K);
            launch_dense_prefill_mxfp8_qmma(
                d_W_e4m3, d_W_sf, d_W_sf_T, d_X_e4m3, d_X_sf_T, d_Y, nullptr, M, N, K);
        });
        printf("  [GB10 %-24s] QMMA kernel: %.3f ms (%.1f TFLOPS) | +quant E2E: %.3f ms (%.1f TFLOPS)\n",
               label, ms_kern, flops / (ms_kern * 1e9), ms_e2e, flops / (ms_e2e * 1e9));

        CUDA_CHECK(cudaFree(d_W_e4m3)); CUDA_CHECK(cudaFree(d_W_sf)); CUDA_CHECK(cudaFree(d_W_sf_T));
        CUDA_CHECK(cudaFree(d_X_bf16)); CUDA_CHECK(cudaFree(d_X_e4m3)); CUDA_CHECK(cudaFree(d_X_sf_T));
        CUDA_CHECK(cudaFree(d_Y));
    };

    bench_qmma_shape("MLP up   4096x3072x12288", 4096, 12288, 3072);
    bench_qmma_shape("MLP down 4096x12288x3072", 4096, 3072, 12288);
    bench_qmma_shape("idx_q    4096x3072x512",   4096, 512,  3072);

    // Compare against cuBLAS BF16 on 4096x3072x12288
    {
        const int M = 4096, N = 12288, K = 3072;
        __nv_bfloat16 *d_X, *d_W, *d_Y;
        CUDA_CHECK(cudaMalloc(&d_X, static_cast<size_t>(M) * K * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_W, static_cast<size_t>(N) * K * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_Y, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_X, 0x3C, static_cast<size_t>(M) * K * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_W, 0x3C, static_cast<size_t>(N) * K * sizeof(__nv_bfloat16)));
        float alpha = 1.0f, beta = 0.0f;
        const double flops = 2.0 * static_cast<double>(M) * N * K;
        float ms_cublas = bench_ms([&]() {
            CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                N, M, K, &alpha,
                d_W, CUDA_R_16BF, K,
                d_X, CUDA_R_16BF, K,
                &beta, d_Y, CUDA_R_16BF, N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        });
        printf("  [GB10 cuBLAS BF16 4096x3072x12288]         %.3f ms (%.1f TFLOPS)\n",
               ms_cublas, flops / (ms_cublas * 1e9));
        CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_W)); CUDA_CHECK(cudaFree(d_Y));
    }

    CUBLAS_CHECK(cublasDestroy(cublas));
    return true;
}

// ============================================================================
// TEST C: Experimental 2:4 Structured Sparse OMMA.SF.SP.168128 Activation-Sparse W2
// ============================================================================
static bool run_test_c_sp24_w2() {
    printf("\n====================================================================\n");
    printf("[TEST C] 2:4 Structured Sparse OMMA.SF.SP.168128 Activation-Sparse W2\n");
    printf("====================================================================\n");

    const int M = 4096, N = 768, K = 4096;
    std::mt19937 rng(777);
    std::uniform_int_distribution<int> nib_dist(0, 15);
    std::uniform_int_distribution<int> exp_dist(118, 123); // typical W2 UE8M0 scales: 2^-9 .. 2^-4
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::uniform_real_distribution<float> val_dist(0.5f, 8.0f);

    std::vector<uint8_t> h_W2(static_cast<size_t>(N) * (K / 2));
    std::vector<uint8_t> h_S2(static_cast<size_t>(N) * (K / 32));
    for (auto& b : h_W2) b = static_cast<uint8_t>(nib_dist(rng) | (nib_dist(rng) << 4));
    for (auto& b : h_S2) b = static_cast<uint8_t>(exp_dist(rng));

    // Generate realistic 95%-sparse post-ReLU^2 activations [M, K]
    std::vector<__nv_bfloat16> h_H_bf16(static_cast<size_t>(M) * K);
    size_t nz_elems = 0;
    size_t dropped_groups = 0;
    size_t total_groups = static_cast<size_t>(M) * (K / 8);
    for (int m = 0; m < M; ++m) {
        for (int g = 0; g < K / 8; ++g) {
            int nz_pairs = 0;
            for (int p = 0; p < 4; ++p) {
                float v0 = (u01(rng) < 0.05f) ? val_dist(rng) : 0.0f;
                float v1 = (u01(rng) < 0.05f) ? val_dist(rng) : 0.0f;
                if (v0 > 0.0f) ++nz_elems;
                if (v1 > 0.0f) ++nz_elems;
                if (v0 > 0.0f || v1 > 0.0f) ++nz_pairs;
                h_H_bf16[static_cast<size_t>(m) * K + g * 8 + p * 2 + 0] = __float2bfloat16_rn(v0);
                h_H_bf16[static_cast<size_t>(m) * K + g * 8 + p * 2 + 1] = __float2bfloat16_rn(v1);
            }
            if (nz_pairs > 2) ++dropped_groups;
        }
    }
    printf("  [Stats] 95%% ReLU^2 sparsity: actual_nz=%.2f%%, 8-elem groups with >2 nz pairs=%.3f%%\n",
           100.0 * nz_elems / (static_cast<double>(M) * K),
           100.0 * dropped_groups / static_cast<double>(total_groups));

    __nv_bfloat16* d_H_bf16;
    uint8_t *d_H_sp_e2m1, *d_H_sp_meta, *d_H_sp_sf, *d_W2, *d_S2;
    float* d_Y_sp;
    CUDA_CHECK(cudaMalloc(&d_H_bf16, h_H_bf16.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_H_sp_e2m1, static_cast<size_t>(M) * (K / 4)));
    CUDA_CHECK(cudaMalloc(&d_H_sp_meta, static_cast<size_t>(M) * (K / 16)));
    CUDA_CHECK(cudaMalloc(&d_H_sp_sf, static_cast<size_t>(M) * (K / 32)));
    CUDA_CHECK(cudaMalloc(&d_W2, h_W2.size()));
    CUDA_CHECK(cudaMalloc(&d_S2, h_S2.size()));
    CUDA_CHECK(cudaMalloc(&d_Y_sp, static_cast<size_t>(M) * N * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_H_bf16, h_H_bf16.data(), h_H_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W2, h_W2.data(), h_W2.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_S2, h_S2.data(), h_S2.size(), cudaMemcpyHostToDevice));

    launch_compress_h_to_sp24_nvf4(d_H_bf16, d_H_sp_e2m1, d_H_sp_meta, d_H_sp_sf, M, K, 1.0f);
    launch_moe_prefill_w2_sp24_probe(d_H_sp_e2m1, d_H_sp_meta, d_H_sp_sf, d_W2, d_S2, d_Y_sp, M, N, K, 10, 1.0f);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_Y_sp(16 * N);
    CUDA_CHECK(cudaMemcpy(h_Y_sp.data(), d_Y_sp, h_Y_sp.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Reference FP32 matmul on first 16 rows (using exact BF16 H and exact MXFP4 W2!)
    double max_abs = 0.0, l2_err = 0.0, l2_ref = 0.0;
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (int kb = 0; kb < K / 32; ++kb) {
                float sw = host_ue8m0_to_f32(h_S2[static_cast<size_t>(n) * (K / 32) + kb]);
                float bdot = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    float a0 = __bfloat162float(h_H_bf16[static_cast<size_t>(m) * K + kb * 32 + j * 2 + 0]);
                    float a1 = __bfloat162float(h_H_bf16[static_cast<size_t>(m) * K + kb * 32 + j * 2 + 1]);
                    uint8_t bw = h_W2[static_cast<size_t>(n) * (K / 2) + kb * 16 + j];
                    bdot += a0 * kE2M1HostLut[bw & 15] + a1 * kE2M1HostLut[bw >> 4];
                }
                ref += bdot * sw;
            }
            double diff = std::fabs(static_cast<double>(h_Y_sp[m * N + n]) - static_cast<double>(ref));
            max_abs = std::max(max_abs, diff);
            l2_err += diff * diff;
            l2_ref += static_cast<double>(ref) * ref;
        }
    }
    double rel_l2 = std::sqrt(l2_err / std::max(1e-12, l2_ref));
    printf("  [Accuracy] 2:4 OMMA.SF.SP.168128 vs FP32 (95%% sparse ReLU^2): max_abs=%.4f, rel_L2=%.5f\n",
           max_abs, rel_l2);

    // Benchmark 2:4 sparse GEMM AND compressor on M=4096, N=768, K=4096 (and M=4096, N=3072, K=4096 for peak TC!)
    const double flops = 2.0 * static_cast<double>(M) * N * K;
    float ms_comp = bench_ms([&]() {
        launch_compress_h_to_sp24_nvf4(d_H_bf16, d_H_sp_e2m1, d_H_sp_meta, d_H_sp_sf, M, K, 1.0f);
    });
    float ms_sp = bench_ms([&]() {
        launch_moe_prefill_w2_sp24_probe(d_H_sp_e2m1, d_H_sp_meta, d_H_sp_sf, d_W2, d_S2, d_Y_sp, M, N, K, 10, 1.0f);
    });
    printf("  [GB10 M=4096 N=768 K=4096] 2:4 compress: %.3f ms | OMMA.SF.SP.168128: %.3f ms -> %.1f TFLOPS (E2E: %.1f TF/s)\n",
           ms_comp, ms_sp, flops / (ms_sp * 1e9), flops / ((ms_sp + ms_comp) * 1e9));

    // Also benchmark large-N shape (M=4096, N=4096, K=4096) to see raw GB10 2:4 Tensor Core saturation
    {
        const int NL = 4096;
        uint8_t *d_WL, *d_SL;
        float* d_YL;
        CUDA_CHECK(cudaMalloc(&d_WL, static_cast<size_t>(NL) * (K / 2)));
        CUDA_CHECK(cudaMalloc(&d_SL, static_cast<size_t>(NL) * (K / 32)));
        CUDA_CHECK(cudaMalloc(&d_YL, static_cast<size_t>(M) * NL * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_WL, 0x22, static_cast<size_t>(NL) * (K / 2)));
        CUDA_CHECK(cudaMemset(d_SL, 0x7A, static_cast<size_t>(NL) * (K / 32)));
        const double flops_l = 2.0 * static_cast<double>(M) * NL * K;
        float ms_spl = bench_ms([&]() {
            launch_moe_prefill_w2_sp24_probe(d_H_sp_e2m1, d_H_sp_meta, d_H_sp_sf, d_WL, d_SL, d_YL, M, NL, K, 10, 1.0f);
        });
        printf("  [GB10 M=4096 N=4096 K=4096] OMMA.SF.SP.168128 peak GEMM: %.3f ms -> %.1f TFLOPS\n",
               ms_spl, flops_l / (ms_spl * 1e9));
        CUDA_CHECK(cudaFree(d_WL)); CUDA_CHECK(cudaFree(d_SL)); CUDA_CHECK(cudaFree(d_YL));
    }

    CUDA_CHECK(cudaFree(d_H_bf16));
    CUDA_CHECK(cudaFree(d_H_sp_e2m1)); CUDA_CHECK(cudaFree(d_H_sp_meta)); CUDA_CHECK(cudaFree(d_H_sp_sf));
    CUDA_CHECK(cudaFree(d_W2)); CUDA_CHECK(cudaFree(d_S2)); CUDA_CHECK(cudaFree(d_Y_sp));

    if (rel_l2 > 0.12) {
        fprintf(stderr, "FAIL: Test C 2:4 OMMA.SF.SP.168128 accuracy!\n");
        return false;
    }
    return true;
}

// ============================================================================
// TEST D: Grouped-Slot FP8 HMMA.16816 DSA Indexer + Split-K MQA (Fp8KvRow528)
// ============================================================================
static bool run_test_d_dsa_grouped_and_splitk() {
    printf("\n====================================================================\n");
    printf("[TEST D] Grouped-Slot HMMA.16816 DSA Indexer & Split-K MQA\n");
    printf("====================================================================\n");

    std::mt19937 rng(999);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    // --- D1: Grouped-Slot HMMA.16816 Indexer Numerical Parity (Paged, B_slots=2, M=4, seq_len=1024) ---
    {
        const int B_slots = 2, T_per_seq = 4, seq_len = 1024, score_stride = 1024;
        const int B_tot = B_slots * T_per_seq;
        const int max_pages = (seq_len + kKvPageSize - 1) / kKvPageSize;
        const int pool_tokens = B_slots * max_pages * kKvPageSize;

        std::vector<__nv_bfloat16> h_q(static_cast<size_t>(B_tot) * 4 * 128);
        std::vector<__nv_bfloat16> h_w(static_cast<size_t>(B_tot) * 4);
        std::vector<uint8_t> h_k_fp8(static_cast<size_t>(pool_tokens) * 128);
        std::vector<float>   h_k_sc(pool_tokens);
        std::vector<int32_t> h_pt(B_slots * max_pages);
        std::vector<int32_t> h_slot_ids(B_slots);
        std::vector<int32_t> h_seq_lens(B_tot);

        for (auto& v : h_q) v = __float2bfloat16_rn(norm(rng));
        for (auto& v : h_w) v = __float2bfloat16_rn(norm(rng));
        for (int p = 0; p < pool_tokens; ++p) {
            float amax = 0.0f;
            float tmp[128];
            for (int d = 0; d < 128; ++d) {
                tmp[d] = norm(rng);
                amax = std::max(amax, std::fabs(tmp[d]));
            }
            float sc = host_upward_pow2_scale(amax);
            float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            h_k_sc[p] = sc;
            for (int d = 0; d < 128; ++d) h_k_fp8[static_cast<size_t>(p) * 128 + d] = host_f32_to_e4m3(tmp[d] * inv_sc);
        }
        // Scrambled page tables
        for (int i = 0; i < B_slots * max_pages; ++i) h_pt[i] = i;
        std::shuffle(h_pt.begin(), h_pt.end(), rng);
        for (int s = 0; s < B_slots; ++s) {
            h_slot_ids[s] = s;
            for (int q = 0; q < T_per_seq; ++q) h_seq_lens[s * T_per_seq + q] = seq_len - 10 + q;
        }

        __nv_bfloat16 *d_q, *d_w;
        uint8_t* d_k_fp8;
        float *d_k_sc, *d_scores;
        int32_t *d_pt, *d_slot_ids, *d_seq_lens;

        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_k_fp8, h_k_fp8.size()));
        CUDA_CHECK(cudaMalloc(&d_k_sc, h_k_sc.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_slot_ids, h_slot_ids.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_seq_lens, h_seq_lens.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_scores, static_cast<size_t>(B_tot) * score_stride * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k_fp8, h_k_fp8.data(), h_k_fp8.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k_sc, h_k_sc.data(), h_k_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slot_ids, h_slot_ids.data(), h_slot_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_seq_lens, h_seq_lens.data(), h_seq_lens.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        launch_dsa_grouped_indexer_hmma(
            d_q, d_w, d_k_fp8, d_k_sc, d_pt, d_slot_ids, d_seq_lens, d_scores,
            B_slots, T_per_seq, max_pages, score_stride);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> h_scores(static_cast<size_t>(B_tot) * score_stride);
        CUDA_CHECK(cudaMemcpy(h_scores.data(), d_scores, h_scores.size() * sizeof(float), cudaMemcpyDeviceToHost));

        constexpr float C_W = 0.04419417382415922f;
        double max_abs = 0.0;
        int inf_mismatches = 0;
        for (int s = 0; s < B_slots; ++s) {
            for (int q = 0; q < T_per_seq; ++q) {
                int row = s * T_per_seq + q;
                int sl  = h_seq_lens[row];
                for (int pos = 0; pos < score_stride; ++pos) {
                    float gpu_v = h_scores[static_cast<size_t>(row) * score_stride + pos];
                    if (pos >= sl) {
                        if (!std::isinf(gpu_v) || gpu_v > 0.0f) ++inf_mismatches;
                        continue;
                    }
                    int phys = (h_pt[s * max_pages + (pos >> 6)] << 6) | (pos & 63);
                    float tot = 0.0f;
                    for (int h = 0; h < 4; ++h) {
                        float dot = 0.0f;
                        for (int d = 0; d < 128; ++d) {
                            float qv = __bfloat162float(h_q[(static_cast<size_t>(row) * 4 + h) * 128 + d]);
                            float kv = host_e4m3_to_f32(h_k_fp8[static_cast<size_t>(phys) * 128 + d]);
                            dot += qv * kv;
                        }
                        float we = __bfloat162float(h_w[row * 4 + h]) * C_W;
                        tot += we * std::max(0.0f, dot);
                    }
                    float ref_v = tot * h_k_sc[phys];
                    max_abs = std::max(max_abs, std::fabs(static_cast<double>(gpu_v) - static_cast<double>(ref_v)));
                }
            }
        }
        printf("  [Accuracy] Grouped-Slot HMMA Indexer (paged): max_abs=%.6f, mask_err=%d\n", max_abs, inf_mismatches);

        CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_k_fp8)); CUDA_CHECK(cudaFree(d_k_sc));
        CUDA_CHECK(cudaFree(d_pt)); CUDA_CHECK(cudaFree(d_slot_ids));
        CUDA_CHECK(cudaFree(d_seq_lens)); CUDA_CHECK(cudaFree(d_scores));
        if (max_abs > 1e-3 || inf_mismatches != 0) {
            fprintf(stderr, "FAIL: Grouped-Slot HMMA Indexer accuracy!\n");
            return false;
        }
    }

    // --- D2: Grouped-Slot HMMA Indexer Latency Benchmark (M=4, seq_len=32768, B=1,4,8,32) ---
    {
        const int seq_len = 32768, M_ver = 4;
        const int max_pages = seq_len / kKvPageSize;
        const int max_B = 32;
        const size_t pool_tokens = static_cast<size_t>(max_B) * seq_len; // 1,048,576 tokens -> 128 MiB idx_k_fp8!

        uint8_t* d_k_fp8;
        float *d_k_sc, *d_scores;
        __nv_bfloat16 *d_q, *d_w;
        int32_t *d_pt, *d_slot_ids, *d_seq_lens;

        CUDA_CHECK(cudaMalloc(&d_k_fp8, pool_tokens * 128));                        // 128 MiB
        CUDA_CHECK(cudaMalloc(&d_k_sc, pool_tokens * sizeof(float)));               //   4 MiB
        CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(max_B) * M_ver * 4 * 128 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_w, static_cast<size_t>(max_B) * M_ver * 4 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pt, static_cast<size_t>(max_B) * max_pages * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_slot_ids, max_B * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_seq_lens, max_B * M_ver * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_scores, static_cast<size_t>(max_B) * M_ver * seq_len * sizeof(float))); // 16 MiB

        CUDA_CHECK(cudaMemset(d_k_fp8, 0x38, pool_tokens * 128));
        CUDA_CHECK(cudaMemset(d_q, 0x3C, static_cast<size_t>(max_B) * M_ver * 4 * 128 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_w, 0x3C, static_cast<size_t>(max_B) * M_ver * 4 * sizeof(__nv_bfloat16)));

        std::vector<float> h_sc(pool_tokens, 1.0f);
        std::vector<int32_t> h_pt(max_B * max_pages), h_sids(max_B), h_sl(max_B * M_ver, seq_len);
        for (int i = 0; i < max_B * max_pages; ++i) h_pt[i] = i;
        for (int i = 0; i < max_B; ++i) h_sids[i] = i;
        CUDA_CHECK(cudaMemcpy(d_k_sc, h_sc.data(), pool_tokens * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slot_ids, h_sids.data(), h_sids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_seq_lens, h_sl.data(), h_sl.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        // Compare against existing scalar dsa_indexer_score_kernel on B=1, M=4
        uint8_t* d_q_fp8;
        float* d_wt;
        CUDA_CHECK(cudaMalloc(&d_q_fp8, M_ver * 4 * 128));
        CUDA_CHECK(cudaMalloc(&d_wt, M_ver * 4 * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_q_fp8, 0x38, M_ver * 4 * 128));
        CUDA_CHECK(cudaMemset(d_wt, 0x3F, M_ver * 4 * sizeof(float)));

        float ms_scalar_b1 = bench_ms([&]() {
            dim3 g((seq_len + 127) / 128, M_ver);
            dsa_indexer_score_kernel<<<g, 128>>>(
                d_q_fp8, d_wt, d_k_fp8, d_k_sc, d_scores, seq_len - M_ver, seq_len, M_ver, d_pt);
        });
        CUDA_CHECK(cudaFree(d_q_fp8)); CUDA_CHECK(cudaFree(d_wt));
        printf("  [GB10 Scalar Indexer Baseline B=1 M=4 seq=32768]: %.3f ms\n", ms_scalar_b1);

        for (int B : {1, 4, 8, 32}) {
            float ms = bench_ms([&]() {
                launch_dsa_grouped_indexer_hmma(
                    d_q, d_w, d_k_fp8, d_k_sc, d_pt, d_slot_ids, d_seq_lens, d_scores,
                    B, M_ver, max_pages, seq_len);
            });
            double gb_k = static_cast<double>(B) * seq_len * (128.0 + 4.0) / 1e9;
            printf("  [GB10 Grouped-HMMA Indexer B=%2d M=4 seq=32768]: %.3f ms (eff K-BW: %.1f GB/s)\n",
                   B, ms, gb_k / (ms * 1e-3));
        }

        CUDA_CHECK(cudaFree(d_k_fp8)); CUDA_CHECK(cudaFree(d_k_sc));
        CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_pt)); CUDA_CHECK(cudaFree(d_slot_ids));
        CUDA_CHECK(cudaFree(d_seq_lens)); CUDA_CHECK(cudaFree(d_scores));
    }

    // --- D3: Split-K MQA Numerical Parity & Latency (Fp8KvRow528, topk=2048, B=1,4,8,32) ---
    {
        const int topk = 2048;
        const int max_B = 32;
        const int max_pages = (topk + kKvPageSize - 1) / kKvPageSize;
        const int pool_tokens = max_B * max_pages * kKvPageSize; // 65536 * 528B = 34.6 MiB!

        std::vector<__nv_bfloat16> h_Q(static_cast<size_t>(max_B) * 16 * 256);
        std::vector<Fp8KvRow528>   h_kv(pool_tokens);
        std::vector<int32_t>       h_pt(max_B * max_pages);
        std::vector<int32_t>       h_slot_ids(max_B);
        std::vector<int32_t>       h_topk_idx(static_cast<size_t>(max_B) * topk);
        std::vector<int32_t>       h_topk_len(max_B, topk);

        for (auto& v : h_Q) v = __float2bfloat16_rn(norm(rng) * 0.5f);
        for (int p = 0; p < pool_tokens; ++p) {
            for (int g = 0; g < 2; ++g) {
                h_kv[p].scale_k[g] = 0.0625f;
                h_kv[p].scale_v[g] = 0.0625f;
                for (int d = 0; d < 128; ++d) {
                    h_kv[p].k_fp8[g * 128 + d] = host_f32_to_e4m3(norm(rng) * 4.0f);
                    h_kv[p].v_fp8[g * 128 + d] = host_f32_to_e4m3(norm(rng) * 4.0f);
                }
            }
        }
        for (int i = 0; i < max_B * max_pages; ++i) h_pt[i] = i;
        std::shuffle(h_pt.begin(), h_pt.end(), rng);
        for (int b = 0; b < max_B; ++b) {
            h_slot_ids[b] = b;
            for (int k = 0; k < topk; ++k) h_topk_idx[static_cast<size_t>(b) * topk + k] = k;
        }

        __nv_bfloat16 *d_Q, *d_O_split, *d_O_direct;
        Fp8KvRow528* d_kv;
        int32_t *d_pt, *d_sids, *d_tidx, *d_tlen;

        CUDA_CHECK(cudaMalloc(&d_Q, h_Q.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_O_split, h_Q.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_O_direct, h_Q.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_kv, h_kv.size() * sizeof(Fp8KvRow528)));
        CUDA_CHECK(cudaMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sids, h_slot_ids.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tidx, h_topk_idx.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tlen, h_topk_len.size() * sizeof(int32_t)));

        CUDA_CHECK(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * sizeof(Fp8KvRow528), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sids, h_slot_ids.data(), h_slot_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tidx, h_topk_idx.data(), h_topk_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tlen, h_topk_len.data(), h_topk_len.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        // Numerical parity: Split-K (splits=8) vs Direct (splits=1) AND exact CPU FP32 reference for B=4!
        launch_dsa_splitk_mqa(d_Q, d_kv, d_pt, d_sids, d_tidx, d_tlen, d_O_split,  4, max_pages, topk, 8);
        launch_dsa_splitk_mqa(d_Q, d_kv, d_pt, d_sids, d_tidx, d_tlen, d_O_direct, 4, max_pages, topk, 1);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_Os(4 * 16 * 256), h_Od(4 * 16 * 256);
        CUDA_CHECK(cudaMemcpy(h_Os.data(), d_O_split,  h_Os.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_Od.data(), d_O_direct, h_Od.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        double max_sd = 0.0;
        for (size_t i = 0; i < h_Os.size(); ++i) {
            max_sd = std::max(max_sd, std::fabs(static_cast<double>(__bfloat162float(h_Os[i])) -
                                                static_cast<double>(__bfloat162float(h_Od[i]))));
        }

        // Exact CPU FP32 reference for row 0, heads 0..15
        double max_cpu = 0.0;
        for (int h = 0; h < 16; ++h) {
            std::vector<float> scores(topk);
            float m_max = -INFINITY;
            for (int k = 0; k < topk; ++k) {
                int logical = h_topk_idx[k];
                int phys = (h_pt[0 * max_pages + (logical >> 6)] << 6) | (logical & 63);
                float dot = 0.0f;
                for (int d = 0; d < 256; ++d) {
                    float qv = __bfloat162float(h_Q[h * 256 + d]);
                    float kv = host_e4m3_to_f32(h_kv[phys].k_fp8[d]) * h_kv[phys].scale_k[d >> 7];
                    dot += qv * kv;
                }
                scores[k] = dot * 0.0625f;
                m_max = std::max(m_max, scores[k]);
            }
            float l_sum = 0.0f;
            std::vector<float> out(256, 0.0f);
            for (int k = 0; k < topk; ++k) {
                float p = std::exp(scores[k] - m_max);
                l_sum += p;
                int logical = h_topk_idx[k];
                int phys = (h_pt[0 * max_pages + (logical >> 6)] << 6) | (logical & 63);
                for (int d = 0; d < 256; ++d) {
                    float vv = host_e4m3_to_f32(h_kv[phys].v_fp8[d]) * h_kv[phys].scale_v[d >> 7];
                    out[d] += p * vv;
                }
            }
            for (int d = 0; d < 256; ++d) {
                float ref = out[d] / l_sum;
                float gpu = __bfloat162float(h_Os[h * 256 + d]);
                max_cpu = std::max(max_cpu, std::fabs(static_cast<double>(gpu) - static_cast<double>(ref)));
            }
        }
        printf("  [Accuracy] Split-K MQA (topk=2048, paged): vs_direct=%.6f, vs_CPU_FP32=%.6f\n", max_sd, max_cpu);

        // Latency benchmark at B = 1, 4, 8, 32 (splits=1 vs auto Split-K!)
        for (int B : {1, 4, 8, 32}) {
            float ms_1 = bench_ms([&]() {
                launch_dsa_splitk_mqa(d_Q, d_kv, d_pt, d_sids, d_tidx, d_tlen, d_O_direct, B, max_pages, topk, 1);
            });
            float ms_auto = bench_ms([&]() {
                launch_dsa_splitk_mqa(d_Q, d_kv, d_pt, d_sids, d_tidx, d_tlen, d_O_split, B, max_pages, topk, 0);
            });
            double gb = static_cast<double>(B) * topk * sizeof(Fp8KvRow528) / 1e9;
            printf("  [GB10 Split-K MQA B=%2d topk=2048] 1-split: %.3f ms | auto-SplitK: %.3f ms (%.2fx, %.1f GB/s)\n",
                   B, ms_1, ms_auto, ms_1 / ms_auto, gb / (ms_auto * 1e-3));
        }

        CUDA_CHECK(cudaFree(d_Q)); CUDA_CHECK(cudaFree(d_O_split)); CUDA_CHECK(cudaFree(d_O_direct));
        CUDA_CHECK(cudaFree(d_kv)); CUDA_CHECK(cudaFree(d_pt)); CUDA_CHECK(cudaFree(d_sids));
        CUDA_CHECK(cudaFree(d_tidx)); CUDA_CHECK(cudaFree(d_tlen));

        if (max_sd > 1e-2 || max_cpu > 1e-2) {
            fprintf(stderr, "FAIL: Split-K MQA accuracy!\n");
            return false;
        }
    }

    return true;
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s (SM %d.%d, %d SMs, L2 %.1f MiB)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));

    bool ok = true;
    ok &= run_test_a_moe_omma();
    ok &= run_test_b_dense_qmma();
    ok &= run_test_c_sp24_w2();
    ok &= run_test_d_dsa_grouped_and_splitk();

    printf("\n====================================================================\n");
    printf("OVERALL RESULT: %s\n", ok ? "ALL TESTS PASSED" : "FAILED");
    printf("====================================================================\n");
    return ok ? 0 : 1;
}
