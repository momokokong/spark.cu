// Standalone GB10 (sm_121a) Chonk-Spark V2 Prefill Accuracy Verifier & T=7680 Benchmark
//
// Build on DGX Spark (GB10 sm_121a):
//   nvcc -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -Isrc \
//        -Xcompiler -Wall,-Wextra,-pthread \
//        tests/bench_prefill_v2.cu -lcublas -lcublasLt -o build/bench_prefill_v2
// Run:
//   ./build/bench_prefill_v2

#include "prefill_fp8.cuh"
#include "kernels_sm121_prefill.cuh"
#include "kernels_gdp.cuh"
#include "kernels_dsa.cuh"
#include "kernels_mxfp4.cuh"
#include "kernels_int4.cuh"
#include "kernels_fp8.cuh"

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace chonk::kernels;

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(err));                             \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        cublasStatus_t st = (call);                                            \
        if (st != CUBLAS_STATUS_SUCCESS) {                                     \
            std::fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__,  \
                         __LINE__, static_cast<int>(st));                      \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

// Deterministic fast PRNG (xorshift32 -> approximate Gaussian via Irwin-Hall)
struct Rng {
    uint32_t s = 0x13579BDFu;
    uint32_t next_u32() {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        return s;
    }
    float uniform() {
        return (static_cast<float>(next_u32() & 0xFFFFFFu) / 16777216.0f) * 2.0f - 1.0f;
    }
    float normal(float stddev = 1.0f) {
        float sum = 0.0f;
        for (int i = 0; i < 6; ++i) sum += uniform();
        return sum * (stddev * 0.70710678f);
    }
};

struct ErrStats {
    double cos_sim = 0.0;
    double max_abs = 0.0;
    double rel_l2  = 0.0;
};

static ErrStats compute_stats_f32(const std::vector<float>& ref, const std::vector<float>& got) {
    double dot = 0.0, nr = 0.0, ng = 0.0, diff2 = 0.0, max_a = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double r = static_cast<double>(ref[i]);
        double g = static_cast<double>(got[i]);
        double d = std::abs(r - g);
        dot   += r * g;
        nr    += r * r;
        ng    += g * g;
        diff2 += d * d;
        if (d > max_a) max_a = d;
    }
    ErrStats st;
    st.cos_sim = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 1.0;
    st.max_abs = max_a;
    st.rel_l2  = (nr > 0.0) ? std::sqrt(diff2 / nr) : 0.0;
    return st;
}

static ErrStats compute_stats_bf16(const std::vector<__nv_bfloat16>& ref, const std::vector<__nv_bfloat16>& got) {
    std::vector<float> rf(ref.size()), gf(got.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        rf[i] = __bfloat162float(ref[i]);
        gf[i] = __bfloat162float(got[i]);
    }
    return compute_stats_f32(rf, gf);
}

template <typename Fn>
static float time_ms(Fn&& fn, int warmup = 3, int iters = 10, cudaStream_t stream = 0) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(e1, stream));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    return ms / static_cast<float>(iters);
}

// ============================================================================
// TEST 1: FP8 cublasLtMatmul Engine (Accuracy across all 5 weight dtypes + T=7680 timing)
// ============================================================================
static bool run_test_fp8_gemm(cublasHandle_t cublas, CublasLtFp8Context& fp8_ctx) {
    std::printf("\n====================================================================\n");
    std::printf("TEST 1: FP8 cublasLtMatmul Engine (Accuracy + T=7680 Benchmarks)\n");
    std::printf("====================================================================\n");

    bool all_ok = true;
    Rng rng{0x10101010u};

    // --- 1a. Numerical accuracy vs exact BF16 cublasGemmEx ---
    {
        const int M = 256, N = 4096, K = 3072;
        const size_t x_elems = static_cast<size_t>(M) * K;
        const size_t w_elems = static_cast<size_t>(N) * K;
        const size_t y_elems = static_cast<size_t>(M) * N;
        const size_t w_blocks = w_elems >> 5;

        std::vector<__nv_bfloat16> hX(x_elems), hW(w_elems);
        for (size_t i = 0; i < x_elems; ++i) hX[i] = __float2bfloat16_rn(rng.normal(0.5f));
        for (size_t i = 0; i < w_elems; ++i) hW[i] = __float2bfloat16_rn(rng.normal(0.05f));

        __nv_bfloat16 *dX = nullptr, *dW_bf16 = nullptr, *dW_deq = nullptr, *dY_ref = nullptr, *dY_fp8 = nullptr;
        uint8_t *dW_mxfp8 = nullptr, *dS_mxfp8 = nullptr;
        uint8_t *dW_int4 = nullptr, *dW_mxfp4 = nullptr, *dS_mxfp4 = nullptr;
        __half2 *dSM_int4 = nullptr;
        uint4   *dW_w3 = nullptr;

        CUDA_CHECK(cudaMalloc(&dX, x_elems * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dW_bf16, w_elems * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dW_deq, w_elems * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dY_ref, y_elems * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dY_fp8, y_elems * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dW_mxfp8, w_elems));
        CUDA_CHECK(cudaMalloc(&dS_mxfp8, w_blocks));
        CUDA_CHECK(cudaMalloc(&dW_int4, w_elems / 2));
        CUDA_CHECK(cudaMalloc(&dSM_int4, w_blocks * sizeof(__half2)));
        CUDA_CHECK(cudaMalloc(&dW_w3, w_blocks * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&dW_mxfp4, w_elems / 2));
        CUDA_CHECK(cudaMalloc(&dS_mxfp4, w_blocks));

        CUDA_CHECK(cudaMemcpy(dX, hX.data(), x_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dW_bf16, hW.data(), w_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        // Quantize weights into all formats
        quantize_bf16_online_to_mxfp8_kernel<<<static_cast<int>((w_blocks + 7) / 8), 256>>>(dW_bf16, dW_mxfp8, dS_mxfp8, N, K);
        quantize_bf16_to_int4_g32_mse_kernel<<<static_cast<int>((w_blocks + 7) / 8), 256>>>(dW_bf16, dW_int4, dSM_int4, N, K);
        quantize_bf16_to_w3_g32_mse_kernel<<<static_cast<int>((w_blocks + 7) / 8), 256>>>(dW_bf16, dW_w3, N, K);
        quantize_bf16_to_mxfp4_kernel<<<static_cast<int>((w_blocks + 7) / 8), 256>>>(dW_bf16, dW_mxfp4, dS_mxfp4, N, K);
        CUDA_CHECK(cudaDeviceSynchronize());

        auto run_bf16_ref = [&](const __nv_bfloat16* W_ptr) {
            const float alpha = 1.0f, beta = 0.0f;
            CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                W_ptr, CUDA_R_16BF, K, dX, CUDA_R_16BF, K, &beta,
                dY_ref, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        };

        std::vector<__nv_bfloat16> hY_ref(y_elems), hY_fp8(y_elems);
        auto check = [&](const char* label) {
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(hY_ref.data(), dY_ref, y_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hY_fp8.data(), dY_fp8, y_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            ErrStats st = compute_stats_bf16(hY_ref, hY_fp8);
            bool ok = (st.cos_sim > 0.999);
            std::printf("  [VERIFY %-10s] M=%d N=%d K=%d | cos=%.6f relL2=%.4f maxAbs=%.4f -> %s\n",
                        label, M, N, K, st.cos_sim, st.rel_l2, st.max_abs, ok ? "PASS" : "FAIL");
            all_ok = all_ok && ok;
        };

        // BF16 -> FP8
        run_bf16_ref(dW_bf16);
        CUBLAS_CHECK(fp8_ctx.gemm_bf16_to_bf16(dW_bf16, dX, dY_fp8, M, N, K, 0));
        check("BF16->FP8");

        // MXFP8 -> FP8
        dequant_fp8_ue8m0_to_bf16_kernel<<<static_cast<int>((w_blocks * 4 + 255) / 256), 256>>>(dW_mxfp8, dS_mxfp8, dW_deq, w_blocks);
        run_bf16_ref(dW_deq);
        CUBLAS_CHECK(fp8_ctx.gemm_mxfp8_to_bf16(dW_mxfp8, dS_mxfp8, dX, dY_fp8, M, N, K, 0));
        check("MXFP8->FP8");

        // INT4-g32 -> FP8
        dequant_int4_g32_to_bf16_kernel<<<static_cast<int>((w_blocks * 4 + 255) / 256), 256>>>(dW_int4, dSM_int4, dW_deq, w_blocks);
        run_bf16_ref(dW_deq);
        CUBLAS_CHECK(fp8_ctx.gemm_int4_g32_to_bf16(dW_int4, dSM_int4, dX, dY_fp8, M, N, K, 0));
        check("INT4->FP8");

        // W3-g32 -> FP8
        dequant_w3_g32_to_bf16_kernel<<<static_cast<int>((w_blocks * 4 + 255) / 256), 256>>>(dW_w3, dW_deq, w_blocks);
        run_bf16_ref(dW_deq);
        CUBLAS_CHECK(fp8_ctx.gemm_w3_g32_to_bf16(dW_w3, dX, dY_fp8, M, N, K, 0));
        check("W3->FP8");

        // MXFP4 -> FP8
        dequant_mxfp4_ue8m0_to_bf16_kernel<<<static_cast<int>((w_blocks * 16 + 255) / 256), 256>>>(dW_mxfp4, dS_mxfp4, dW_deq, w_blocks);
        run_bf16_ref(dW_deq);
        CUBLAS_CHECK(fp8_ctx.gemm_mxfp4_to_bf16(dW_mxfp4, dS_mxfp4, dX, dY_fp8, M, N, K, 0));
        check("MXFP4->FP8");

        cudaFree(dX); cudaFree(dW_bf16); cudaFree(dW_deq); cudaFree(dY_ref); cudaFree(dY_fp8);
        cudaFree(dW_mxfp8); cudaFree(dS_mxfp8); cudaFree(dW_int4); cudaFree(dSM_int4);
        cudaFree(dW_w3); cudaFree(dW_mxfp4); cudaFree(dS_mxfp4);
    }

    // --- 1b. T=7680 Full NemoChonk Projection Suite Timing ---
    {
        const int T = 7680;
        struct GemmBench { const char* name; int N; int K; int layers; int kind; };
        // kind: 0 = W3-g32 (GDP ultra), 1 = MXFP8 (Shared/Dense/DSA)
        GemmBench suite[] = {
            {"GDP wqkv_gate (W3)",  18432,  3072, 32, 0},
            {"GDP wo (W3)",          3072,  1536, 32, 0},
            {"MoE shared_w1 (FP8)",  4096,  3072, 28, 1},
            {"MoE shared_w2 (FP8)",  3072,  4096, 28, 1},
            {"Dense w1 (FP8)",      12288,  3072,  4, 1},
            {"Dense w2 (FP8)",       3072, 12288,  4, 1},
            {"DSA wqkv (FP8)",       4608,  3072,  8, 1},
            {"DSA wo (FP8)",         3072,  4096,  8, 1},
        };

        const size_t max_w = 18432ULL * 3072ULL;
        const size_t max_x = static_cast<size_t>(T) * 12288ULL;
        const size_t max_y = static_cast<size_t>(T) * 18432ULL;

        __nv_bfloat16 *dX = nullptr, *dY = nullptr, *dW_bf16 = nullptr;
        uint8_t *dW_fp8 = nullptr, *dS_fp8 = nullptr;
        uint4   *dW_w3 = nullptr;
        CUDA_CHECK(cudaMalloc(&dX, max_x * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dY, max_y * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dW_bf16, max_w * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dW_fp8, max_w));
        CUDA_CHECK(cudaMalloc(&dS_fp8, max_w / 32));
        CUDA_CHECK(cudaMalloc(&dW_w3, (max_w / 32) * sizeof(uint4)));
        CUDA_CHECK(cudaMemset(dX, 0x3C, max_x * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(dW_fp8, 0x38, max_w));
        CUDA_CHECK(cudaMemset(dS_fp8, 124, max_w / 32));
        CUDA_CHECK(cudaMemset(dW_w3, 0x11, (max_w / 32) * sizeof(uint4)));

        std::printf("\n  [T=7680 BENCH] %-20s | %9s | %9s | %7s | %8s | %10s\n",
                    "Layer Shape", "BF16 (ms)", "FP8 (ms)", "Speedup", "FP8 TFLOP", "Layers Tot");
        std::printf("  ----------------------------------------------------------------------------\n");

        double tot_bf16_594 = 0.0, tot_fp8_594 = 0.0;
        for (const auto& b : suite) {
            const size_t blks = (static_cast<size_t>(b.N) * b.K) >> 5;
            const float alpha = 1.0f, beta = 0.0f;
            float ms_bf16 = time_ms([&]() {
                if (b.kind == 0) {
                    dequant_w3_g32_to_bf16_kernel<<<static_cast<int>((blks * 4 + 255) / 256), 256>>>(dW_w3, dW_bf16, blks);
                } else {
                    dequant_fp8_ue8m0_to_bf16_kernel<<<static_cast<int>((blks * 4 + 255) / 256), 256>>>(dW_fp8, dS_fp8, dW_bf16, blks);
                }
                CUBLAS_CHECK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N, b.N, T, b.K, &alpha,
                    dW_bf16, CUDA_R_16BF, b.K, dX, CUDA_R_16BF, b.K, &beta,
                    dY, CUDA_R_16BF, b.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }, 2, 6);

            float ms_fp8 = time_ms([&]() {
                if (b.kind == 0) {
                    CUBLAS_CHECK(fp8_ctx.gemm_w3_g32_to_bf16(dW_w3, dX, dY, T, b.N, b.K, 0));
                } else {
                    CUBLAS_CHECK(fp8_ctx.gemm_mxfp8_to_bf16(dW_fp8, dS_fp8, dX, dY, T, b.N, b.K, 0));
                }
            }, 2, 6);

            double tflops = (2.0 * T * b.N * b.K) / (ms_fp8 * 1e9);
            double tot_f = ms_fp8 * b.layers;
            if (b.layers != 8) { // GDP + Shared + Dense bucket
                tot_bf16_594 += ms_bf16 * b.layers;
                tot_fp8_594  += ms_fp8 * b.layers;
            }
            std::printf("  [T=7680 BENCH] %-20s | %7.3fms | %7.3fms |  %5.2fx |  %6.1f TF | %6.1f ms (%dx)\n",
                        b.name, ms_bf16, ms_fp8, ms_bf16 / ms_fp8, tflops, tot_f, b.layers);
        }
        std::printf("  => GDP+Shared+Dense Bucket: BF16=%.1f ms -> FP8=%.1f ms (SAVED %.1f ms!)\n",
                    tot_bf16_594, tot_fp8_594, tot_bf16_594 - tot_fp8_594);

        cudaFree(dX); cudaFree(dY); cudaFree(dW_bf16);
        cudaFree(dW_fp8); cudaFree(dS_fp8); cudaFree(dW_w3);
    }

    return all_ok;
}

// ============================================================================
// TEST 2: SM121a MoE Prefill Turbo (W4A4 vs W4A8 Accuracy + T=7680 512-Expert Timing)
// ============================================================================
static bool run_test_moe_sm121() {
    std::printf("\n====================================================================\n");
    std::printf("TEST 2: SM121a MoE Prefill Turbo (W4A4 + 3-Stage W4A8 Verify & T=7680)\n");
    std::printf("====================================================================\n");

    bool all_ok = true;
    Rng rng{0x20202020u};

    // --- 2a. Exact CPU Reference Verification on BOTH <32,64> (T=128) and <64,128> (T=1024) ---
    auto verify_moe = [&](int T, int E, int TOP_K, int N_mid, int K_lat, const char* tag) {
        const size_t w1_per_e = static_cast<size_t>(N_mid) * (K_lat / 2);
        const size_t s1_per_e = static_cast<size_t>(N_mid) * (K_lat / 32);
        const size_t w2_per_e = static_cast<size_t>(K_lat) * (N_mid / 2);
        const size_t s2_per_e = static_cast<size_t>(K_lat) * (N_mid / 32);

        std::vector<__nv_bfloat16> hLat(static_cast<size_t>(T) * K_lat);
        for (auto& v : hLat) v = __float2bfloat16_rn(rng.normal(0.5f));

        std::vector<int32_t> hTopkIds(T * TOP_K);
        std::vector<float>   hTopkW(T * TOP_K);
        for (int t = 0; t < T; ++t) {
            int base_e = static_cast<int>(rng.next_u32() % E);
            for (int k = 0; k < TOP_K; ++k) {
                hTopkIds[t * TOP_K + k] = (base_e + k * 3) % E;
                hTopkW[t * TOP_K + k]   = 0.05f + 0.02f * static_cast<float>(k);
            }
        }

        // Generate MXFP4 expert weights with well-behaved scales (121..125 -> 2^-6..2^-2)
        std::vector<uint8_t> hW1(E * w1_per_e), hS1(E * s1_per_e);
        std::vector<uint8_t> hW2(E * w2_per_e), hS2(E * s2_per_e);
        for (auto& b : hW1) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (auto& s : hS1) s = static_cast<uint8_t>(121 + (rng.next_u32() % 4));
        for (auto& b : hW2) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (auto& s : hS2) s = static_cast<uint8_t>(120 + (rng.next_u32() % 4));

        // Allocate device slabs & pointer tables
        uint8_t *dW1, *dS1, *dW2, *dS2;
        const uint8_t **dW1_ptrs, **dS1_ptrs, **dW2_ptrs, **dS2_ptrs;
        CUDA_CHECK(cudaMalloc(&dW1, hW1.size())); CUDA_CHECK(cudaMemcpy(dW1, hW1.data(), hW1.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dS1, hS1.size())); CUDA_CHECK(cudaMemcpy(dS1, hS1.data(), hS1.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dW2, hW2.size())); CUDA_CHECK(cudaMemcpy(dW2, hW2.data(), hW2.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dS2, hS2.size())); CUDA_CHECK(cudaMemcpy(dS2, hS2.data(), hS2.size(), cudaMemcpyHostToDevice));

        std::vector<const uint8_t*> hpW1(E), hpS1(E), hpW2(E), hpS2(E);
        for (int e = 0; e < E; ++e) {
            hpW1[e] = dW1 + e * w1_per_e; hpS1[e] = dS1 + e * s1_per_e;
            hpW2[e] = dW2 + e * w2_per_e; hpS2[e] = dS2 + e * s2_per_e;
        }
        CUDA_CHECK(cudaMalloc(&dW1_ptrs, E * sizeof(uint8_t*))); CUDA_CHECK(cudaMemcpy(dW1_ptrs, hpW1.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dS1_ptrs, E * sizeof(uint8_t*))); CUDA_CHECK(cudaMemcpy(dS1_ptrs, hpS1.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dW2_ptrs, E * sizeof(uint8_t*))); CUDA_CHECK(cudaMemcpy(dW2_ptrs, hpW2.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dS2_ptrs, E * sizeof(uint8_t*))); CUDA_CHECK(cudaMemcpy(dS2_ptrs, hpS2.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));

        __nv_bfloat16* dLatBf16 = nullptr;
        float *dLatF32 = nullptr, *dHMidRef = nullptr, *dOutRef = nullptr, *dOutW4A8 = nullptr, *dOutW4A4 = nullptr;
        int32_t *dTopkIds = nullptr, *dOff = nullptr, *dToks = nullptr, *dSlots = nullptr;
        float *dTopkW = nullptr, *dPfW = nullptr;
        uint8_t *dA = nullptr, *dSA = nullptr, *dH = nullptr, *dSH = nullptr;

        CUDA_CHECK(cudaMalloc(&dLatBf16, hLat.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(dLatBf16, hLat.data(), hLat.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dLatF32, hLat.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dHMidRef, static_cast<size_t>(T) * TOP_K * N_mid * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dOutRef,  hLat.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dOutW4A8, hLat.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dOutW4A4, hLat.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dTopkIds, T * TOP_K * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dTopkW,   T * TOP_K * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dTopkIds, hTopkIds.data(), T * TOP_K * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dTopkW,   hTopkW.data(),   T * TOP_K * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dOff,   513 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dToks,  T * TOP_K * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dSlots, T * TOP_K * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dPfW,   T * TOP_K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dA,  static_cast<size_t>(T) * K_lat));
        CUDA_CHECK(cudaMalloc(&dSA, static_cast<size_t>(T) * (K_lat / 32)));
        CUDA_CHECK(cudaMalloc(&dH,  static_cast<size_t>(T) * TOP_K * N_mid));
        CUDA_CHECK(cudaMalloc(&dSH, static_cast<size_t>(T) * TOP_K * (N_mid / 32)));

        // Exact FP32 reference using existing moe_mxfp4_w1_act_f32_kernel + moe_mxfp4_w2_atomic_f32_kernel
        {
            std::vector<float> hLatF32(hLat.size());
            for (size_t i = 0; i < hLat.size(); ++i) hLatF32[i] = __bfloat162float(hLat[i]);
            CUDA_CHECK(cudaMemcpy(dLatF32, hLatF32.data(), hLatF32.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(dOutRef, 0, hLat.size() * sizeof(float)));
            dim3 g1((N_mid + 15) / 16, T * TOP_K);
            dim3 g2((K_lat + 3) / 4,   T * TOP_K);
            moe_mxfp4_w1_act_f32_kernel<10, 8, 128><<<g1, 128>>>(dW1_ptrs, dS1_ptrs, dTopkIds, dLatF32, dHMidRef, T, N_mid, K_lat);
            moe_mxfp4_w2_atomic_f32_kernel<10, 128><<<g2, 128>>>(dW2_ptrs, dS2_ptrs, dTopkIds, dTopkW, dHMidRef, dOutRef, K_lat, N_mid);
        }

        // Run W4A8 (3-stage) & W4A4 (3-stage)
        launch_moe_sm121_prefill(
            dW1_ptrs, dS1_ptrs, dW2_ptrs, dS2_ptrs,
            dTopkIds, dTopkW, dOff, dToks, dSlots, dPfW,
            dLatBf16, dA, dSA, dH, dSH, dOutW4A8,
            T, E, TOP_K, N_mid, K_lat, /*use_w4a4=*/false, 0);

        launch_moe_sm121_prefill(
            dW1_ptrs, dS1_ptrs, dW2_ptrs, dS2_ptrs,
            dTopkIds, dTopkW, dOff, dToks, dSlots, dPfW,
            dLatBf16, dA, dSA, dH, dSH, dOutW4A4,
            T, E, TOP_K, N_mid, K_lat, /*use_w4a4=*/true, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> hRef(hLat.size()), hW4A8(hLat.size()), hW4A4(hLat.size());
        CUDA_CHECK(cudaMemcpy(hRef.data(),  dOutRef,  hLat.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hW4A8.data(), dOutW4A8, hLat.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hW4A4.data(), dOutW4A4, hLat.size() * sizeof(float), cudaMemcpyDeviceToHost));

        ErrStats st8 = compute_stats_f32(hRef, hW4A8);
        ErrStats st4 = compute_stats_f32(hRef, hW4A4);
        bool ok8 = (st8.cos_sim > 0.995);
        bool ok4 = (st4.cos_sim > 0.96); // W4A4 quantizes both A and H_mid to 4-bit E2M1!
        std::printf("  [VERIFY MoE W4A8 %-7s] T=%4d | cos=%.6f relL2=%.4f maxAbs=%.4f -> %s\n",
                    tag, T, st8.cos_sim, st8.rel_l2, st8.max_abs, ok8 ? "PASS" : "FAIL");
        std::printf("  [VERIFY MoE W4A4 %-7s] T=%4d | cos=%.6f relL2=%.4f maxAbs=%.4f -> %s\n",
                    tag, T, st4.cos_sim, st4.rel_l2, st4.max_abs, ok4 ? "PASS" : "FAIL");
        all_ok = all_ok && ok8 && ok4;

        cudaFree(dW1); cudaFree(dS1); cudaFree(dW2); cudaFree(dS2);
        cudaFree(dW1_ptrs); cudaFree(dS1_ptrs); cudaFree(dW2_ptrs); cudaFree(dS2_ptrs);
        cudaFree(dLatBf16); cudaFree(dLatF32); cudaFree(dHMidRef);
        cudaFree(dOutRef); cudaFree(dOutW4A8); cudaFree(dOutW4A4);
        cudaFree(dTopkIds); cudaFree(dTopkW); cudaFree(dOff); cudaFree(dToks); cudaFree(dSlots); cudaFree(dPfW);
        cudaFree(dA); cudaFree(dSA); cudaFree(dH); cudaFree(dSH);
    };

    verify_moe(128,  32, 10, 512, 256, "BM32x64");
    verify_moe(1024, 32, 10, 512, 256, "BM64x128");

    // --- 2b. Full-Scale NemoChonk T=7680, E=512, TOP_K=10, N_mid=4096, K_lat=768 Benchmark ---
    {
        const int T = 7680, E = 512, TOP_K = 10, N_mid = 4096, K_lat = 768;
        const size_t w1_per_e = static_cast<size_t>(N_mid) * (K_lat / 2);
        const size_t s1_per_e = static_cast<size_t>(N_mid) * (K_lat / 32);
        const size_t w2_per_e = static_cast<size_t>(K_lat) * (N_mid / 2);
        const size_t s2_per_e = static_cast<size_t>(K_lat) * (N_mid / 32);

        uint8_t *dW1, *dS1, *dW2, *dS2;
        CUDA_CHECK(cudaMalloc(&dW1, static_cast<size_t>(E) * w1_per_e));
        CUDA_CHECK(cudaMalloc(&dS1, static_cast<size_t>(E) * s1_per_e));
        CUDA_CHECK(cudaMalloc(&dW2, static_cast<size_t>(E) * w2_per_e));
        CUDA_CHECK(cudaMalloc(&dS2, static_cast<size_t>(E) * s2_per_e));
        CUDA_CHECK(cudaMemset(dW1, 0x22, static_cast<size_t>(E) * w1_per_e));
        CUDA_CHECK(cudaMemset(dS1, 123,  static_cast<size_t>(E) * s1_per_e));
        CUDA_CHECK(cudaMemset(dW2, 0x22, static_cast<size_t>(E) * w2_per_e));
        CUDA_CHECK(cudaMemset(dS2, 123,  static_cast<size_t>(E) * s2_per_e));

        std::vector<const uint8_t*> hpW1(E), hpS1(E), hpW2(E), hpS2(E);
        for (int e = 0; e < E; ++e) {
            hpW1[e] = dW1 + e * w1_per_e; hpS1[e] = dS1 + e * s1_per_e;
            hpW2[e] = dW2 + e * w2_per_e; hpS2[e] = dS2 + e * s2_per_e;
        }
        const uint8_t **dW1_ptrs, **dS1_ptrs, **dW2_ptrs, **dS2_ptrs;
        CUDA_CHECK(cudaMalloc(&dW1_ptrs, E * sizeof(uint8_t*))); CUDA_CHECK(cudaMemcpy(dW1_ptrs, hpW1.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dS1_ptrs, E * sizeof(uint8_t*))); CUDA_CHECK(cudaMemcpy(dS1_ptrs, hpS1.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dW2_ptrs, E * sizeof(uint8_t*))); CUDA_CHECK(cudaMemcpy(dW2_ptrs, hpW2.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dS2_ptrs, E * sizeof(uint8_t*))); CUDA_CHECK(cudaMemcpy(dS2_ptrs, hpS2.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));

        std::vector<int32_t> hIds(T * TOP_K);
        std::vector<float>   hW(T * TOP_K, 0.1f);
        for (int i = 0; i < T * TOP_K; ++i) hIds[i] = static_cast<int32_t>(rng.next_u32() % E);

        __nv_bfloat16* dLatBf16 = nullptr;
        float *dOutF32 = nullptr, *dTopkW = nullptr, *dPfW = nullptr;
        int32_t *dTopkIds = nullptr, *dOff = nullptr, *dToks = nullptr, *dSlots = nullptr;
        uint8_t *dA = nullptr, *dSA = nullptr, *dH = nullptr, *dSH = nullptr;

        CUDA_CHECK(cudaMalloc(&dLatBf16, static_cast<size_t>(T) * K_lat * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(dLatBf16, 0x3F, static_cast<size_t>(T) * K_lat * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dOutF32, static_cast<size_t>(T) * K_lat * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dTopkIds, T * TOP_K * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dTopkW,   T * TOP_K * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dTopkIds, hIds.data(), T * TOP_K * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dTopkW,   hW.data(),   T * TOP_K * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dOff,   513 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dToks,  T * TOP_K * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dSlots, T * TOP_K * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dPfW,   T * TOP_K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dA,  static_cast<size_t>(T) * K_lat));
        CUDA_CHECK(cudaMalloc(&dSA, static_cast<size_t>(T) * (K_lat / 32)));
        CUDA_CHECK(cudaMalloc(&dH,  static_cast<size_t>(T) * TOP_K * N_mid));
        CUDA_CHECK(cudaMalloc(&dSH, static_cast<size_t>(T) * TOP_K * (N_mid / 32)));

        float ms_w4a8 = time_ms([&]() {
            launch_moe_sm121_prefill(
                dW1_ptrs, dS1_ptrs, dW2_ptrs, dS2_ptrs,
                dTopkIds, dTopkW, dOff, dToks, dSlots, dPfW,
                dLatBf16, dA, dSA, dH, dSH, dOutF32,
                T, E, TOP_K, N_mid, K_lat, false, 0);
        }, 2, 5);

        float ms_w4a4 = time_ms([&]() {
            launch_moe_sm121_prefill(
                dW1_ptrs, dS1_ptrs, dW2_ptrs, dS2_ptrs,
                dTopkIds, dTopkW, dOff, dToks, dSlots, dPfW,
                dLatBf16, dA, dSA, dH, dSH, dOutF32,
                T, E, TOP_K, N_mid, K_lat, true, 0);
        }, 2, 5);

        const double flops_per_layer = 4.0 * T * TOP_K * N_mid * K_lat;
        std::printf("\n  [T=7680 MoE 512E] 3-Stage W4A8: %.2f ms/L (28x = %.1f ms, %.1f TFLOPS)\n",
                    ms_w4a8, ms_w4a8 * 28.0, flops_per_layer / (ms_w4a8 * 1e9));
        std::printf("  [T=7680 MoE 512E] 3-Stage W4A4: %.2f ms/L (28x = %.1f ms, %.1f TFLOPS, %.2fx vs W4A8!)\n",
                    ms_w4a4, ms_w4a4 * 28.0, flops_per_layer / (ms_w4a4 * 1e9), ms_w4a8 / ms_w4a4);

        cudaFree(dW1); cudaFree(dS1); cudaFree(dW2); cudaFree(dS2);
        cudaFree(dW1_ptrs); cudaFree(dS1_ptrs); cudaFree(dW2_ptrs); cudaFree(dS2_ptrs);
        cudaFree(dLatBf16); cudaFree(dOutF32); cudaFree(dTopkIds); cudaFree(dTopkW);
        cudaFree(dOff); cudaFree(dToks); cudaFree(dSlots); cudaFree(dPfW);
        cudaFree(dA); cudaFree(dSA); cudaFree(dH); cudaFree(dSH);
    }

    return all_ok;
}

// ============================================================================
// TEST 3: DSA First-2048 Dense Flash-MQA Split + Native FP8 Indexer
// ============================================================================
static bool run_test_dsa_split() {
    std::printf("\n====================================================================\n");
    std::printf("TEST 3: DSA First-2048 Dense Flash-MQA + Native FP8 TC Indexer\n");
    std::printf("====================================================================\n");

    bool all_ok = true;
    Rng rng{0x30303030u};

    // --- 3a. Verify Native FP8 m16n8k32 Indexer vs Scalar FP32 Reference ---
    {
        const int T = 256, pos_start = 2048, stride = 4096;
        const int max_s = pos_start + T;
        std::vector<uint8_t> hQ(T * 4 * 128), hK(max_s * 128);
        std::vector<float>   hW(T * 4), hKs(max_s);
        for (auto& b : hQ) {
            uint8_t sign = (rng.next_u32() & 1) << 7;
            uint8_t exp  = static_cast<uint8_t>(4 + (rng.next_u32() % 6));
            uint8_t man  = static_cast<uint8_t>(rng.next_u32() & 7);
            b = sign | (exp << 3) | man;
        }
        for (auto& b : hK) {
            uint8_t sign = (rng.next_u32() & 1) << 7;
            uint8_t exp  = static_cast<uint8_t>(4 + (rng.next_u32() % 6));
            uint8_t man  = static_cast<uint8_t>(rng.next_u32() & 7);
            b = sign | (exp << 3) | man;
        }
        for (auto& v : hW)  v = rng.normal(0.25f);
        for (auto& v : hKs) v = 0.0625f * static_cast<float>(1 + (rng.next_u32() % 4));

        uint8_t *dQ, *dK;
        float *dW, *dKs, *dRef, *dTc;
        CUDA_CHECK(cudaMalloc(&dQ, hQ.size())); CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), hQ.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dK, hK.size())); CUDA_CHECK(cudaMemcpy(dK, hK.data(), hK.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dW, hW.size() * sizeof(float))); CUDA_CHECK(cudaMemcpy(dW, hW.data(), hW.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dKs, hKs.size() * sizeof(float))); CUDA_CHECK(cudaMemcpy(dKs, hKs.data(), hKs.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dRef, static_cast<size_t>(T) * stride * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dTc,  static_cast<size_t>(T) * stride * sizeof(float)));
        CUDA_CHECK(cudaMemset(dRef, 0, static_cast<size_t>(T) * stride * sizeof(float)));
        CUDA_CHECK(cudaMemset(dTc,  0, static_cast<size_t>(T) * stride * sizeof(float)));

        dsa_indexer_score_kernel<<<dim3((max_s + 127) / 128, T), 128>>>(dQ, dW, dK, dKs, dRef, pos_start, stride, T);
        dsa_indexer_score_tc_prefill_kernel<16><<<dim3((max_s + 63) / 64, (T + 15) / 16), 128>>>(dQ, dW, dK, dKs, dTc, pos_start, stride, T);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> hRef(static_cast<size_t>(T) * stride), hTc(static_cast<size_t>(T) * stride);
        CUDA_CHECK(cudaMemcpy(hRef.data(), dRef, hRef.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hTc.data(),  dTc,  hTc.size() * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<float> vRef, vTc;
        for (int t = 0; t < T; ++t) {
            for (int s = 0; s <= pos_start + t; ++s) {
                vRef.push_back(hRef[static_cast<size_t>(t) * stride + s]);
                vTc.push_back(hTc[static_cast<size_t>(t) * stride + s]);
            }
        }
        ErrStats st = compute_stats_f32(vRef, vTc);
        bool ok = (st.cos_sim > 0.999999 && st.rel_l2 < 1e-4);
        std::printf("  [VERIFY FP8 Indexer] T=%d pos=%d | cos=%.8f relL2=%.2e maxAbs=%.2e -> %s\n",
                    T, pos_start, st.cos_sim, st.rel_l2, st.max_abs, ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;

        cudaFree(dQ); cudaFree(dK); cudaFree(dW); cudaFree(dKs); cudaFree(dRef); cudaFree(dTc);
    }

    // --- 3b. Verify Dense Flash-MQA (FP8 KV + BF16 KV, non-mult-of-4 T=131, pos_start=0 & 64) ---
    for (int pos_start : {0, 64}) {
        const int T = 131; // deliberately non-multiple of 4 & 32!
        const int total_kv = pos_start + T;
        std::vector<__nv_bfloat16> hQ(T * 16 * 256), hK(total_kv * 256), hV(total_kv * 256);
        for (auto& v : hQ) v = __float2bfloat16_rn(rng.normal(0.5f));
        for (auto& v : hK) v = __float2bfloat16_rn(rng.normal(0.5f));
        for (auto& v : hV) v = __float2bfloat16_rn(rng.normal(0.5f));

        __nv_bfloat16 *dQ, *dK, *dV, *dO_ref, *dO_dense;
        Fp8KvRow528* dKvFp8;
        int32_t *dIdx, *dLens;
        CUDA_CHECK(cudaMalloc(&dQ, hQ.size() * sizeof(__nv_bfloat16))); CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), hQ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dK, hK.size() * sizeof(__nv_bfloat16))); CUDA_CHECK(cudaMemcpy(dK, hK.data(), hK.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dV, hV.size() * sizeof(__nv_bfloat16))); CUDA_CHECK(cudaMemcpy(dV, hV.data(), hV.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dKvFp8, total_kv * sizeof(Fp8KvRow528)));
        CUDA_CHECK(cudaMalloc(&dO_ref,   hQ.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dO_dense, hQ.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dIdx, static_cast<size_t>(T) * 2048 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dLens, T * sizeof(int32_t)));

        dsa_kv_write_fp8_kernel<<<total_kv, 128>>>(dK, dV, dKvFp8, 0, total_kv);
        // Build causal dense indices 0..pos_start+t for exact scalar reference
        std::vector<int32_t> hIdx(static_cast<size_t>(T) * 2048, 0), hLens(T);
        for (int t = 0; t < T; ++t) {
            hLens[t] = pos_start + t + 1;
            for (int s = 0; s < hLens[t]; ++s) hIdx[static_cast<size_t>(t) * 2048 + s] = s;
        }
        CUDA_CHECK(cudaMemcpy(dIdx, hIdx.data(), hIdx.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dLens, hLens.data(), hLens.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        // FP8 KV check
        dsa_sparse_mqa_kernel<true><<<T, 512>>>(dQ, dKvFp8, nullptr, nullptr, dIdx, dLens, dO_ref, 2048, T);
        launch_dsa_dense_mqa_tc16_prefill<true>(dQ, dKvFp8, nullptr, nullptr, dO_dense, pos_start, T, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> hO_ref(hQ.size()), hO_dense(hQ.size());
        CUDA_CHECK(cudaMemcpy(hO_ref.data(), dO_ref, hQ.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hO_dense.data(), dO_dense, hQ.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        ErrStats st_fp8 = compute_stats_bf16(hO_ref, hO_dense);
        bool ok_fp8 = (st_fp8.cos_sim > 0.9999);
        std::printf("  [VERIFY DenseMQA FP8 ] T=%d pos=%2d | cos=%.6f relL2=%.5f maxAbs=%.4f -> %s\n",
                    T, pos_start, st_fp8.cos_sim, st_fp8.rel_l2, st_fp8.max_abs, ok_fp8 ? "PASS" : "FAIL");
        all_ok = all_ok && ok_fp8;

        // BF16 KV check
        dsa_sparse_mqa_kernel<false><<<T, 512>>>(dQ, nullptr, dK, dV, dIdx, dLens, dO_ref, 2048, T);
        launch_dsa_dense_mqa_tc16_prefill<false>(dQ, nullptr, dK, dV, dO_dense, pos_start, T, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hO_ref.data(), dO_ref, hQ.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hO_dense.data(), dO_dense, hQ.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        ErrStats st_bf = compute_stats_bf16(hO_ref, hO_dense);
        bool ok_bf = (st_bf.cos_sim > 0.9999);
        std::printf("  [VERIFY DenseMQA BF16] T=%d pos=%2d | cos=%.6f relL2=%.5f maxAbs=%.4f -> %s\n",
                    T, pos_start, st_bf.cos_sim, st_bf.rel_l2, st_bf.max_abs, ok_bf ? "PASS" : "FAIL");
        all_ok = all_ok && ok_bf;

        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dKvFp8);
        cudaFree(dO_ref); cudaFree(dO_dense); cudaFree(dIdx); cudaFree(dLens);
    }

    // --- 3c. T=7680 DSA Attention+Indexer Timing (Full Sparse vs First-2048 Dense Split) ---
    {
        const int T = 7680, TOPK = 2048, STRIDE = 8192;
        __nv_bfloat16 *dQ, *dO;
        Fp8KvRow528* dKvFp8;
        uint8_t *dIdxQ, *dIdxK;
        float *dW, *dKs, *dScores;
        int32_t *dTopk, *dLens;

        CUDA_CHECK(cudaMalloc(&dQ, static_cast<size_t>(T) * 16 * 256 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dO, static_cast<size_t>(T) * 16 * 256 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dKvFp8, T * sizeof(Fp8KvRow528)));
        CUDA_CHECK(cudaMalloc(&dIdxQ, static_cast<size_t>(T) * 512));
        CUDA_CHECK(cudaMalloc(&dIdxK, static_cast<size_t>(T) * 128));
        CUDA_CHECK(cudaMalloc(&dW, static_cast<size_t>(T) * 4 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dKs, static_cast<size_t>(T) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dScores, static_cast<size_t>(T) * STRIDE * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dTopk, static_cast<size_t>(T) * TOPK * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dLens, static_cast<size_t>(T) * sizeof(int32_t)));

        CUDA_CHECK(cudaMemset(dQ, 0x3C, static_cast<size_t>(T) * 16 * 256 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(dKvFp8, 0x38, T * sizeof(Fp8KvRow528)));
        CUDA_CHECK(cudaMemset(dIdxQ, 0x38, static_cast<size_t>(T) * 512));
        CUDA_CHECK(cudaMemset(dIdxK, 0x38, static_cast<size_t>(T) * 128));
        std::vector<float> hOne(T * 4, 0.1f);
        CUDA_CHECK(cudaMemcpy(dW, hOne.data(), T * 4 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dKs, hOne.data(), T * sizeof(float), cudaMemcpyHostToDevice));

        float ms_full = time_ms([&]() {
            dsa_indexer_score_tc_prefill_kernel<16><<<dim3((T + 63) / 64, (T + 15) / 16), 128>>>(
                dIdxQ, dW, dIdxK, dKs, dScores, 0, STRIDE, T);
            dsa_indexer_select_topk_kernel<<<T, 256>>>(dScores, dTopk, dLens, 0, STRIDE, TOPK, T);
            dsa_sparse_mqa_tc16_prefill_kernel<true><<<T, 128>>>(
                dQ, dKvFp8, nullptr, nullptr, dTopk, dLens, dO, TOPK, T);
        }, 2, 5);

        const int T_dense = 2048;
        const int T_sparse = T - T_dense;
        float ms_split = time_ms([&]() {
            launch_dsa_dense_mqa_tc16_prefill<true>(dQ, dKvFp8, nullptr, nullptr, dO, 0, T_dense, 0);
            dsa_indexer_score_tc_prefill_kernel<16><<<dim3((T + 63) / 64, (T_sparse + 15) / 16), 128>>>(
                dIdxQ + static_cast<size_t>(T_dense) * 512,
                dW + static_cast<size_t>(T_dense) * 4,
                dIdxK, dKs,
                dScores + static_cast<size_t>(T_dense) * STRIDE,
                T_dense, STRIDE, T_sparse);
            dsa_indexer_select_topk_kernel<<<T_sparse, 256>>>(
                dScores + static_cast<size_t>(T_dense) * STRIDE,
                dTopk + static_cast<size_t>(T_dense) * TOPK,
                dLens + T_dense, T_dense, STRIDE, TOPK, T_sparse);
            dsa_sparse_mqa_tc16_prefill_kernel<true><<<T_sparse, 128>>>(
                dQ + static_cast<size_t>(T_dense) * 4096,
                dKvFp8, nullptr, nullptr,
                dTopk + static_cast<size_t>(T_dense) * TOPK,
                dLens + T_dense,
                dO + static_cast<size_t>(T_dense) * 4096,
                TOPK, T_sparse);
        }, 2, 5);

        std::printf("\n  [T=7680 DSA Idx+MQA] Full Sparse (FP8-Idx): %.2f ms/L (8x = %.1f ms)\n", ms_full, ms_full * 8.0);
        std::printf("  [T=7680 DSA Idx+MQA] First-2048 DenseSplit: %.2f ms/L (8x = %.1f ms, %.2fx faster!)\n",
                    ms_split, ms_split * 8.0, ms_full / ms_split);

        cudaFree(dQ); cudaFree(dO); cudaFree(dKvFp8);
        cudaFree(dIdxQ); cudaFree(dIdxK); cudaFree(dW); cudaFree(dKs);
        cudaFree(dScores); cudaFree(dTopk); cudaFree(dLens);
    }

    return all_ok;
}

// ============================================================================
// TEST 4: Chunk-WY GDP V2 Fused Prep + Overlapped Scan
// ============================================================================
static bool run_test_gdp_v2() {
    std::printf("\n====================================================================\n");
    std::printf("TEST 4: Chunk-WY GDP V2 (Fused Conv1d+WY+TC + Reg-S Overlapped Scan)\n");
    std::printf("====================================================================\n");

    bool all_ok = true;
    Rng rng{0x40404040u};

    auto alloc_ws = [](GdpChunkWorkspace& ws, int T) {
        ws.max_T = T;
        size_t chunks = static_cast<size_t>((T + 15) / 16);
        size_t BT = static_cast<size_t>(T);
        CUDA_CHECK(cudaMalloc(&ws.Q_conv, BT * 3072 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&ws.K_conv, BT * 9216 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&ws.V_conv, BT * 4608 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&ws.O_raw,  BT * 1536 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&ws.W_wy,   chunks * 24 * 48 * 128 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&ws.U_wy,   chunks * 24 * 48 * 64  * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&ws.K_end,  chunks * 24 * 48 * 128 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&ws.Q_sc,   chunks * 24 * 16 * 128 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&ws.P_intra,chunks * 24 * 16 * 48  * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&ws.chunk_decay, chunks * 24 * sizeof(float)));
    };
    auto free_ws = [](GdpChunkWorkspace& ws) {
        cudaFree(ws.Q_conv); cudaFree(ws.K_conv); cudaFree(ws.V_conv); cudaFree(ws.O_raw);
        cudaFree(ws.W_wy); cudaFree(ws.U_wy); cudaFree(ws.K_end);
        cudaFree(ws.Q_sc); cudaFree(ws.P_intra); cudaFree(ws.chunk_decay);
    };

    // --- 4a. Verify against exact sequential gdp_fused_recurrence_kernel (T=256 AND non-mult-16 T=137) ---
    for (int T : {256, 137}) {
        std::vector<__nv_bfloat16> hQkvz(static_cast<size_t>(T) * 18432);
        std::vector<__nv_bfloat16> hAb(static_cast<size_t>(T) * 96);
        std::vector<__nv_bfloat16> hQcw(3072 * 4), hKcw(9216 * 4), hVcw(4608 * 4);
        std::vector<__nv_bfloat16> hAlog(24), hDt(24), hOnorm(1536);
        std::vector<float>         hS0(24 * 64 * 128);
        std::vector<__nv_bfloat16> hCq0(24 * 3 * 128), hCk0(24 * 3 * 384), hCv0(24 * 3 * 192);

        for (auto& v : hQkvz) v = __float2bfloat16_rn(rng.normal(0.4f));
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < 24; ++h) hAb[t * 96 + h] = __float2bfloat16_rn(rng.normal(0.5f) - 2.0f);
            for (int j = 0; j < 72; ++j) hAb[t * 96 + 24 + j] = __float2bfloat16_rn(rng.normal(0.8f));
        }
        for (auto& v : hQcw) v = __float2bfloat16_rn(rng.normal(0.3f));
        for (auto& v : hKcw) v = __float2bfloat16_rn(rng.normal(0.3f));
        for (auto& v : hVcw) v = __float2bfloat16_rn(rng.normal(0.3f));
        for (auto& v : hAlog)  v = __float2bfloat16_rn(-2.0f + rng.uniform() * 0.5f);
        for (auto& v : hDt)    v = __float2bfloat16_rn(-1.0f + rng.uniform() * 0.5f);
        for (auto& v : hOnorm) v = __float2bfloat16_rn(1.0f + rng.normal(0.1f));
        for (auto& v : hS0)    v = rng.normal(0.1f);
        for (auto& v : hCq0)   v = __float2bfloat16_rn(rng.normal(0.3f));
        for (auto& v : hCk0)   v = __float2bfloat16_rn(rng.normal(0.3f));
        for (auto& v : hCv0)   v = __float2bfloat16_rn(rng.normal(0.3f));

        __nv_bfloat16 *dQkvz, *dAb, *dQcw, *dKcw, *dVcw, *dAlog, *dDt, *dOnorm;
        __nv_bfloat16 *dCq_ref, *dCk_ref, *dCv_ref, *dY_ref;
        __nv_bfloat16 *dCq_v2,  *dCk_v2,  *dCv_v2,  *dY_v2;
        float *dS_ref, *dS_v2;

        auto alloc_copy = [](auto*& dp, const auto& hv) {
            CUDA_CHECK(cudaMalloc(&dp, hv.size() * sizeof(hv[0])));
            CUDA_CHECK(cudaMemcpy(dp, hv.data(), hv.size() * sizeof(hv[0]), cudaMemcpyHostToDevice));
        };
        alloc_copy(dQkvz, hQkvz); alloc_copy(dAb, hAb);
        alloc_copy(dQcw, hQcw); alloc_copy(dKcw, hKcw); alloc_copy(dVcw, hVcw);
        alloc_copy(dAlog, hAlog); alloc_copy(dDt, hDt); alloc_copy(dOnorm, hOnorm);
        alloc_copy(dS_ref, hS0); alloc_copy(dCq_ref, hCq0); alloc_copy(dCk_ref, hCk0); alloc_copy(dCv_ref, hCv0);
        alloc_copy(dS_v2,  hS0); alloc_copy(dCq_v2,  hCq0); alloc_copy(dCk_v2,  hCk0); alloc_copy(dCv_v2,  hCv0);
        CUDA_CHECK(cudaMalloc(&dY_ref, static_cast<size_t>(T) * 1536 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dY_v2,  static_cast<size_t>(T) * 1536 * sizeof(__nv_bfloat16)));

        // Exact sequential reference
        gdp_fused_recurrence_kernel<<<24, 256>>>(
            dQkvz + 0, dQkvz + 3072, dQkvz + 12288, dQkvz + 16896,
            dAb + 0, dAb + 24,
            dQcw, dKcw, dVcw, dAlog, dDt, dOnorm,
            dS_ref, dCq_ref, dCk_ref, dCv_ref, dY_ref,
            nullptr, nullptr, nullptr, nullptr, T, 18432, 96);

        // V2 Fused Chunk-WY
        GdpChunkWorkspace ws{};
        alloc_ws(ws, T);
        launch_gdp_chunk_wy_prefill_v2(
            dQkvz, dAb, dQcw, dKcw, dVcw, dAlog, dDt, dOnorm,
            dS_v2, dCq_v2, dCk_v2, dCv_v2, ws, dY_v2, T, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hY_ref(T * 1536), hY_v2(T * 1536);
        std::vector<float> hS_ref(hS0.size()), hS_v2(hS0.size());
        CUDA_CHECK(cudaMemcpy(hY_ref.data(), dY_ref, hY_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hY_v2.data(),  dY_v2,  hY_v2.size()  * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hS_ref.data(), dS_ref, hS_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hS_v2.data(),  dS_v2,  hS_v2.size()  * sizeof(float), cudaMemcpyDeviceToHost));

        ErrStats stY = compute_stats_bf16(hY_ref, hY_v2);
        ErrStats stS = compute_stats_f32(hS_ref, hS_v2);
        bool ok = (stY.cos_sim > 0.9999 && stS.cos_sim > 0.9999);
        std::printf("  [VERIFY GDP V2] T=%3d | Y cos=%.6f relL2=%.5f | S cos=%.6f relL2=%.5f -> %s\n",
                    T, stY.cos_sim, stY.rel_l2, stS.cos_sim, stS.rel_l2, ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;

        free_ws(ws);
        cudaFree(dQkvz); cudaFree(dAb); cudaFree(dQcw); cudaFree(dKcw); cudaFree(dVcw);
        cudaFree(dAlog); cudaFree(dDt); cudaFree(dOnorm);
        cudaFree(dS_ref); cudaFree(dCq_ref); cudaFree(dCk_ref); cudaFree(dCv_ref); cudaFree(dY_ref);
        cudaFree(dS_v2);  cudaFree(dCq_v2);  cudaFree(dCk_v2);  cudaFree(dCv_v2);  cudaFree(dY_v2);
    }

    // --- 4b. T=7680 Chunk-WY Timing (5-kernel Legacy vs 4-kernel V2 Fused) ---
    {
        const int T = 7680;
        const int num_chunks = (T + 15) / 16;
        __nv_bfloat16 *dQkvz, *dAb, *dQcw, *dKcw, *dVcw, *dAlog, *dDt, *dOnorm;
        __nv_bfloat16 *dCq, *dCk, *dCv, *dY;
        float *dS;

        CUDA_CHECK(cudaMalloc(&dQkvz, static_cast<size_t>(T) * 18432 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dAb,   static_cast<size_t>(T) * 96 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dQcw,  3072 * 4 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dKcw,  9216 * 4 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dVcw,  4608 * 4 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dAlog, 24 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dDt,   24 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dOnorm, 1536 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dS,    24 * 64 * 128 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dCq,   24 * 3 * 128 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dCk,   24 * 3 * 384 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dCv,   24 * 3 * 192 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dY,    static_cast<size_t>(T) * 1536 * sizeof(__nv_bfloat16)));

        CUDA_CHECK(cudaMemset(dQkvz, 0x3C, static_cast<size_t>(T) * 18432 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(dAb,   0xBC, static_cast<size_t>(T) * 96 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(dQcw,  0x3C, 3072 * 4 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(dKcw,  0x3C, 9216 * 4 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(dVcw,  0x3C, 4608 * 4 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(dAlog, 0xC0, 24 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(dDt,   0xBF, 24 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(dOnorm, 0x3F, 1536 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(dS, 0, 24 * 64 * 128 * sizeof(float)));
        CUDA_CHECK(cudaMemset(dCq, 0, 24 * 3 * 128 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(dCk, 0, 24 * 3 * 384 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(dCv, 0, 24 * 3 * 192 * sizeof(__nv_bfloat16)));

        GdpChunkWorkspace ws{};
        alloc_ws(ws, T);

        float ms_legacy = time_ms([&]() {
            gdp_conv1d_silu_prefill_kernel<<<dim3(66, (T + 63) / 64), 256>>>(
                dQkvz, dQcw, dKcw, dVcw, dCq, dCk, dCv, ws.Q_conv, ws.K_conv, ws.V_conv, T);
            gdp_conv1d_update_state_kernel<<<66, 256>>>(dQkvz, dCq, dCk, dCv, T);
            gdp_chunk_wy_prep_kernel<<<dim3(num_chunks, 24), 128>>>(
                ws.Q_conv, ws.K_conv, ws.V_conv, dAb, dAlog, dDt, ws, T);
            gdp_chunk_scan_out_kernel<<<dim3(2, 24), 128>>>(ws, dS, ws.O_raw, T, num_chunks);
            gdp_rmsnorm_gated_prefill_kernel<<<dim3(3, T), 256>>>(ws.O_raw, dQkvz, dOnorm, dY, T);
        }, 2, 5);

        float ms_v2 = time_ms([&]() {
            launch_gdp_chunk_wy_prefill_v2(
                dQkvz, dAb, dQcw, dKcw, dVcw, dAlog, dDt, dOnorm,
                dS, dCq, dCk, dCv, ws, dY, T, 0);
        }, 2, 5);

        std::printf("\n  [T=7680 GDP Chunk-WY] 5-Kernel (TC-Upgraded): %.2f ms/L (32x = %.1f ms)\n", ms_legacy, ms_legacy * 32.0);
        std::printf("  [T=7680 GDP Chunk-WY] 4-Kernel V2 Fused     : %.2f ms/L (32x = %.1f ms, %.2fx vs 5-k!)\n",
                    ms_v2, ms_v2 * 32.0, ms_legacy / ms_v2);

        free_ws(ws);
        cudaFree(dQkvz); cudaFree(dAb); cudaFree(dQcw); cudaFree(dKcw); cudaFree(dVcw);
        cudaFree(dAlog); cudaFree(dDt); cudaFree(dOnorm);
        cudaFree(dS); cudaFree(dCq); cudaFree(dCk); cudaFree(dCv); cudaFree(dY);
    }

    return all_ok;
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Chonk-Spark V2 Prefill Turbo Verifier & T=7680 Benchmark ===\n");
    std::printf("GPU: %s (SM %d.%d, %d SMs, %.1f GiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    cublasHandle_t cublas = nullptr;
    CUBLAS_CHECK(cublasCreate(&cublas));

    CublasLtFp8Context fp8_ctx;
    if (!fp8_ctx.init()) {
        std::fprintf(stderr, "Failed to initialize CublasLtFp8Context!\n");
        return 1;
    }

    bool ok1 = run_test_fp8_gemm(cublas, fp8_ctx);
    bool ok2 = run_test_moe_sm121();
    bool ok3 = run_test_dsa_split();
    bool ok4 = run_test_gdp_v2();

    fp8_ctx.destroy();
    CUBLAS_CHECK(cublasDestroy(cublas));

    bool all = ok1 && ok2 && ok3 && ok4;
    std::printf("\n====================================================================\n");
    std::printf("OVERALL V2 PREFILL VERIFICATION: %s\n", all ? "ALL PASS!" : "FAILED!");
    std::printf("====================================================================\n");
    return all ? 0 : 1;
}
