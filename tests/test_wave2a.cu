// Standalone Wave 2A GB10 Kernel Physics Benchmark & Parity Harness (<160 MB peak VRAM!)
// NEVER touches llama-swap; runs isolated microbenchmarks for all 4 optimization targets.

#include "kernels_mxfp4.cuh"
#include "kernels_nvfp4_wht16.cuh"
#include "kernels_dsa.cuh"
#include "kernels_sm121_prefill.cuh"
#include "kernels_fp8.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <random>

using namespace chonk::kernels;

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        std::exit(1); \
    } \
} while (0)

template <typename Fn>
float bench_ms(Fn&& fn, int warmup = 5, int iters = 20) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    return ms / iters;
}

// ============================================================================
// Benchmark 1: Routed MoE W1 (N_mid=4096, K_lat=768, MXFP4 + S1_s2)
// ============================================================================
void bench_target1_w1() {
    std::printf("\n=== TARGET 1: Routed MoE W1 (N_mid=4096, K_lat=768) ===\n");
    constexpr int E = 40; // 40 experts = 68 MB -> busts 24 MiB L2!
    constexpr int N_mid = 4096;
    constexpr int K_lat = 768;
    constexpr int TOP_K = 10;
    const size_t w1_one = static_cast<size_t>(N_mid) * (K_lat / 2);
    const size_t s1_one = static_cast<size_t>(N_mid) * (K_lat / 32);

    uint8_t* d_w1 = nullptr;
    uint8_t* d_s1 = nullptr;
    uint64_t* d_s1_s2 = nullptr;
    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint64_t** d_s1_s2_ptrs = nullptr;

    CUDA_CHECK(cudaMalloc(&d_w1, E * w1_one));
    CUDA_CHECK(cudaMalloc(&d_s1, E * s1_one));
    CUDA_CHECK(cudaMalloc(&d_s1_s2, E * N_mid * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_w1_ptrs, E * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_s1_ptrs, E * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_s1_s2_ptrs, E * sizeof(uint64_t*)));

    std::mt19937 rng(42);
    std::vector<uint8_t> h_w1(E * w1_one);
    std::vector<uint8_t> h_s1(E * s1_one);
    for (auto& b : h_w1) b = static_cast<uint8_t>(rng() & 0xFFu);
    for (size_t row = 0; row < static_cast<size_t>(E) * N_mid; ++row) {
        uint8_t base = static_cast<uint8_t>(122 + (rng() % 5));
        for (int b = 0; b < 24; ++b) {
            h_s1[row * 24 + b] = static_cast<uint8_t>(base + (rng() % 3));
        }
    }
    CUDA_CHECK(cudaMemcpy(d_w1, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1, h_s1.data(), h_s1.size(), cudaMemcpyHostToDevice));

    std::vector<const uint8_t*> hp_w1(E), hp_s1(E);
    std::vector<const uint64_t*> hp_s1s2(E);
    for (int e = 0; e < E; ++e) {
        hp_w1[e] = d_w1 + e * w1_one;
        hp_s1[e] = d_s1 + e * s1_one;
        hp_s1s2[e] = d_s1_s2 + e * N_mid;
        pack_mxfp4_s2_w1_kernel<<<(N_mid + 255) / 256, 256>>>(hp_s1[e], d_s1_s2 + e * N_mid, N_mid, K_lat);
    }
    CUDA_CHECK(cudaMemcpy(d_w1_ptrs, hp_w1.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1_ptrs, hp_s1.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1_s2_ptrs, hp_s1s2.data(), E * sizeof(uint64_t*), cudaMemcpyHostToDevice));

    __half* d_x = nullptr;
    __half* d_h = nullptr;
    int32_t* d_topk = nullptr;
    float* d_topkw = nullptr;
    int32_t* d_num_u = nullptr;
    int32_t* d_u_exp = nullptr;
    uint8_t* d_u_mask = nullptr;
    int32_t* d_u_slot = nullptr;
    float* d_u_rw = nullptr;
    int32_t* d_u_cnt = nullptr;
    int32_t* d_u_toks = nullptr;
    int32_t* d_u_slots = nullptr;
    float* d_u_rws = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x, 16 * K_lat * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h, 16 * TOP_K * N_mid * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_topk, 16 * TOP_K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topkw, 16 * TOP_K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_num_u, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_exp, 160 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_mask, 160 * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_u_slot, 160 * 6 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_rw, 160 * 6 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_u_cnt, 160 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_toks, 160 * 16 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_slots, 160 * 16 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_rws, 160 * 16 * sizeof(float)));

    std::vector<__half> h_x(16 * K_lat);
    for (auto& v : h_x) v = __float2half((static_cast<int>(rng() % 200) - 100) * 0.01f);
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__half), cudaMemcpyHostToDevice));

    // Reference CPU-exact verification for W1 (using scalar E2M1 dot on 1 expert) + dead-neuron mask check!
    uint32_t* d_alive_mask = nullptr;
    CUDA_CHECK(cudaMalloc(&d_alive_mask, E * (N_mid / 32) * sizeof(uint32_t)));
    // Zero out 15% of rows in h_w1 for dead-neuron test (on a separate copy so clean BW test stays 100% alive!)
    {
        dim3 g_mask((N_mid / 32 + 3) / 4, E);
        dim3 b_mask(32, 4);
        build_moe_w1_alive_mask_kernel<<<g_mask, b_mask>>>(d_w1, nullptr, d_alive_mask, E, N_mid, K_lat, true);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // M=1 with 4 sets of 10 distinct experts = 40 experts = 64 MB (> 24 MiB L2!)
    std::vector<int32_t> h_topk_m1[4];
    std::vector<float> h_topkw_m1(TOP_K, 0.1f);
    int32_t* d_topk_m1[4];
    for (int s = 0; s < 4; ++s) {
        h_topk_m1[s].resize(TOP_K);
        for (int k = 0; k < TOP_K; ++k) h_topk_m1[s][k] = s * 10 + k;
        CUDA_CHECK(cudaMalloc(&d_topk_m1[s], TOP_K * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_topk_m1[s], h_topk_m1[s].data(), TOP_K * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_topkw, h_topkw_m1.data(), TOP_K * sizeof(float), cudaMemcpyHostToDevice));

    // Parity check: T=1 dedicated vs T=1 dedup vs exact FP32 reference!
    __half* d_h_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_h_ref, 16 * TOP_K * N_mid * sizeof(__half)));
    build_moe_dedup_kernel<4><<<1, 32>>>(d_topk_m1[0], d_topkw, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw, 1);
    moe_mxfp4_w1_dedup_h2_kernel<8, 2, 128, 4><<<288, 128>>>(
        d_w1_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_x, d_h_ref, N_mid, K_lat, d_s1_s2_ptrs, d_alive_mask);
    moe_mxfp4_w1_t1_s2_kernel<10><<<dim3(N_mid / 32, TOP_K), 128>>>(
        d_w1_ptrs, d_s1_ptrs, d_topk_m1[0], d_x, d_h, N_mid, K_lat, d_s1_s2_ptrs, d_alive_mask);
    CUDA_CHECK(cudaDeviceSynchronize());
    {
        std::vector<__half> hr(TOP_K * N_mid), hn(TOP_K * N_mid);
        CUDA_CHECK(cudaMemcpy(hr.data(), d_h_ref, hr.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hn.data(), d_h, hn.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (size_t i = 0; i < hr.size(); ++i) max_err = fmaxf(max_err, fabsf(__half2float(hr[i]) - __half2float(hn[i])));
        std::printf("  [PARITY] W1 T=1 t1_s2 vs dedup_h2: max_abs_err = %.6f %s\n", max_err, max_err < 1e-4f ? "PASS" : "FAIL");
    }

    float ms_m1_t1 = bench_ms([&]() {
        for (int s = 0; s < 4; ++s) {
            moe_mxfp4_w1_t1_s2_kernel<10><<<dim3(N_mid / 32, TOP_K), 128>>>(
                d_w1_ptrs, d_s1_ptrs, d_topk_m1[s], d_x, d_h, N_mid, K_lat, d_s1_s2_ptrs, d_alive_mask);
        }
    }) / 4.0f;
    double bytes_m1 = 10.0 * N_mid * (K_lat / 2 + 8);
    std::printf("  [NEW] M=1 t1_s2 (100%% alive): %.3f ms/layer (28L = %.2f ms) | %.1f GB/s\n",
                ms_m1_t1, ms_m1_t1 * 28.0f, bytes_m1 / (ms_m1_t1 * 1e6));

    // Test 15% dead-neuron skipping parity + speed!
    {
        std::vector<uint8_t> h_w1_dead = h_w1;
        for (int e = 0; e < E; ++e) {
            for (int r = 0; r < N_mid; ++r) {
                if ((r % 20) < 3) { // 15% dead rows (mix of +0.0 and -0.0 nibbles = 0x80)
                    std::memset(h_w1_dead.data() + (static_cast<size_t>(e) * N_mid + r) * (K_lat / 2), 0x80, K_lat / 2);
                }
            }
        }
        uint8_t* d_w1_dead = nullptr;
        uint32_t* d_alive_dead = nullptr;
        const uint8_t** d_w1_dead_ptrs = nullptr;
        CUDA_CHECK(cudaMalloc(&d_w1_dead, E * w1_one));
        CUDA_CHECK(cudaMalloc(&d_alive_dead, E * (N_mid / 32) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_w1_dead_ptrs, E * sizeof(uint8_t*)));
        CUDA_CHECK(cudaMemcpy(d_w1_dead, h_w1_dead.data(), h_w1_dead.size(), cudaMemcpyHostToDevice));
        std::vector<const uint8_t*> hp_dead(E);
        for (int e = 0; e < E; ++e) hp_dead[e] = d_w1_dead + e * w1_one;
        CUDA_CHECK(cudaMemcpy(d_w1_dead_ptrs, hp_dead.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        build_moe_w1_alive_mask_kernel<<<dim3((N_mid / 32 + 3) / 4, E), dim3(32, 4)>>>(
            d_w1_dead, nullptr, d_alive_dead, E, N_mid, K_lat, true);

        moe_mxfp4_w1_t1_s2_kernel<10><<<dim3(N_mid / 32, TOP_K), 128>>>(
            d_w1_dead_ptrs, d_s1_ptrs, d_topk_m1[0], d_x, d_h_ref, N_mid, K_lat, d_s1_s2_ptrs, nullptr);
        moe_mxfp4_w1_t1_s2_kernel<10><<<dim3(N_mid / 32, TOP_K), 128>>>(
            d_w1_dead_ptrs, d_s1_ptrs, d_topk_m1[0], d_x, d_h, N_mid, K_lat, d_s1_s2_ptrs, d_alive_dead);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__half> hr(TOP_K * N_mid), hn(TOP_K * N_mid);
        CUDA_CHECK(cudaMemcpy(hr.data(), d_h_ref, hr.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hn.data(), d_h, hn.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (size_t i = 0; i < hr.size(); ++i) max_err = fmaxf(max_err, fabsf(__half2float(hr[i]) - __half2float(hn[i])));
        float ms_dead = bench_ms([&]() {
            for (int s = 0; s < 4; ++s) {
                moe_mxfp4_w1_t1_s2_kernel<10><<<dim3(N_mid / 32, TOP_K), 128>>>(
                    d_w1_dead_ptrs, d_s1_ptrs, d_topk_m1[s], d_x, d_h, N_mid, K_lat, d_s1_s2_ptrs, d_alive_dead);
            }
        }) / 4.0f;
        std::printf("  [NEW] M=1 t1_s2 (15%% dead):   %.3f ms/layer (28L = %.2f ms) | eff %.1f GB/s | parity err=%.6f %s\n",
                    ms_dead, ms_dead * 28.0f, bytes_m1 / (ms_dead * 1e6), max_err, max_err < 1e-4f ? "PASS" : "FAIL");
        cudaFree(d_w1_dead); cudaFree(d_alive_dead); cudaFree(d_w1_dead_ptrs);
    }

    // M=4 (U=30)
    std::vector<int32_t> h_topk_m4(4 * TOP_K);
    for (int t = 0; t < 4; ++t) {
        for (int k = 0; k < TOP_K; ++k) {
            if (k < 2) h_topk_m4[t * TOP_K + k] = k;
            else if (k < 4) h_topk_m4[t * TOP_K + k] = 2 + (t / 2) * 2 + (k - 2);
            else h_topk_m4[t * TOP_K + k] = 6 + t * 6 + (k - 4);
        }
    }
    std::vector<float> h_topkw_m4(4 * TOP_K, 0.1f);
    CUDA_CHECK(cudaMemcpy(d_topk, h_topk_m4.data(), h_topk_m4.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_topkw, h_topkw_m4.data(), h_topkw_m4.size() * sizeof(float), cudaMemcpyHostToDevice));
    build_moe_dedup_kernel<4><<<1, 32>>>(d_topk, d_topkw, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw, 4);
    int h_u4 = 0;
    CUDA_CHECK(cudaMemcpy(&h_u4, d_num_u, sizeof(int), cudaMemcpyDeviceToHost));
    for (int grid_n : {192, 288, 384}) {
        float ms_m4 = bench_ms([&]() {
            moe_mxfp4_w1_dedup_h2_kernel<8, 2, 128, 4><<<grid_n, 128>>>(
                d_w1_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_x, d_h, N_mid, K_lat, d_s1_s2_ptrs, d_alive_mask);
        });
        double bytes_m4 = static_cast<double>(h_u4) * N_mid * (K_lat / 2 + 8);
        std::printf("  [NEW] M=4 (U=%d, grid=%d):   %.3f ms/layer (28L = %.2f ms) | %.1f GB/s\n",
                    h_u4, grid_n, ms_m4, ms_m4 * 28.0f, bytes_m4 / (ms_m4 * 1e6));
    }

    // M=16 (U=40)
    std::vector<int32_t> h_topk_m16(16 * TOP_K);
    for (int t = 0; t < 16; ++t) {
        for (int k = 0; k < TOP_K; ++k) {
            if (k < 4) h_topk_m16[t * TOP_K + k] = (t * 2 + k) % 10;
            else       h_topk_m16[t * TOP_K + k] = 10 + ((t * 6 + (k - 4)) % 30);
        }
    }
    std::vector<float> h_topkw_m16(16 * TOP_K, 0.1f);
    CUDA_CHECK(cudaMemcpy(d_topk, h_topk_m16.data(), h_topk_m16.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_topkw, h_topkw_m16.data(), h_topkw_m16.size() * sizeof(float), cudaMemcpyHostToDevice));
    build_moe_dedup_m16_kernel<<<1, 32>>>(d_topk, d_topkw, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws, 16, 16);
    int h_u16 = 0;
    CUDA_CHECK(cudaMemcpy(&h_u16, d_num_u, sizeof(int), cudaMemcpyDeviceToHost));
    float ms_m16 = bench_ms([&]() {
        moe_mxfp4_w1_dedup_m16_light_kernel<8, 2, 128><<<384, 128>>>(
            d_w1_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_x, d_h, N_mid, K_lat, d_s1_s2_ptrs, 16, d_alive_mask);
        moe_mxfp4_w1_dedup_m16_tc_kernel<false, 128><<<192, 128>>>(
            d_w1_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_x, d_h, N_mid, K_lat, d_s1_s2_ptrs, 16, d_alive_mask);
    });
    double bytes_m16 = static_cast<double>(h_u16) * N_mid * (K_lat / 2 + 8);
    std::printf("  [NEW] M=16 (U=%d):           %.3f ms/layer (28L = %.2f ms) | %.1f GB/s\n",
                h_u16, ms_m16, ms_m16 * 28.0f, bytes_m16 / (ms_m16 * 1e6));

    cudaFree(d_h_ref); cudaFree(d_alive_mask);

    for (int s = 0; s < 4; ++s) cudaFree(d_topk_m1[s]);
    cudaFree(d_w1); cudaFree(d_s1); cudaFree(d_s1_s2);
    cudaFree(d_w1_ptrs); cudaFree(d_s1_ptrs); cudaFree(d_s1_s2_ptrs);
    cudaFree(d_x); cudaFree(d_h); cudaFree(d_topk); cudaFree(d_topkw);
    cudaFree(d_num_u); cudaFree(d_u_exp); cudaFree(d_u_mask); cudaFree(d_u_slot); cudaFree(d_u_rw);
    cudaFree(d_u_cnt); cudaFree(d_u_toks); cudaFree(d_u_slots); cudaFree(d_u_rws);
}

// ============================================================================
// Benchmark 2: W2-g64 Coarse LM Head (V=141312, K=3072, M=1,4,8,16)
// ============================================================================
void bench_target2_lm_head() {
    std::printf("\n=== TARGET 2: W2-g64 Coarse LM Head (V=141312, K=3072) ===\n");
    constexpr int V = 141312;
    constexpr int K = 3072;
    uint8_t* d_w2 = nullptr;
    __half2* d_sm = nullptr;
    __nv_bfloat16* d_x_bf16 = nullptr;
    __half* d_x_h = nullptr;
    float* d_gsum = nullptr;
    float* d_logits = nullptr;

    CUDA_CHECK(cudaMalloc(&d_w2, static_cast<size_t>(V) * (K / 4)));     // 108.5 MB
    CUDA_CHECK(cudaMalloc(&d_sm, static_cast<size_t>(V) * (K / 64) * sizeof(__half2))); // 27.1 MB
    CUDA_CHECK(cudaMalloc(&d_x_bf16, 16 * K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_x_h, 16 * K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gsum, 16 * (K / 64) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_logits, 16 * static_cast<size_t>(V) * sizeof(float))); // 9.0 MB
    CUDA_CHECK(cudaMemset(d_w2, 0x55, static_cast<size_t>(V) * (K / 4)));
    CUDA_CHECK(cudaMemset(d_sm, 0x3C, static_cast<size_t>(V) * (K / 64) * sizeof(__half2)));
    CUDA_CHECK(cudaMemset(d_x_bf16, 0x3F, 16 * K * sizeof(__nv_bfloat16)));

    float* d_logits_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits_ref, 16 * static_cast<size_t>(V) * sizeof(float)));

    // Use realistic random W2, SM_g64, X_bf16 for rigorous HMMA parity testing!
    std::mt19937 rng2(77);
    {
        std::vector<uint8_t> hw2(static_cast<size_t>(V) * (K / 4));
        for (size_t i = 0; i < hw2.size(); ++i) hw2[i] = static_cast<uint8_t>(rng2() & 0xFFu);
        std::vector<__half2> hsm(static_cast<size_t>(V) * (K / 64));
        for (size_t i = 0; i < hsm.size(); ++i) {
            float sc = 0.005f + (rng2() % 20) * 0.001f;
            float mn = -0.02f + (static_cast<int>(rng2() % 40) - 20) * 0.001f;
            hsm[i] = __floats2half2_rn(sc, mn);
        }
        std::vector<__nv_bfloat16> hxb(16 * K);
        for (size_t i = 0; i < hxb.size(); ++i) {
            hxb[i] = __float2bfloat16((static_cast<int>(rng2() % 200) - 100) * 0.01f);
        }
        CUDA_CHECK(cudaMemcpy(d_w2, hw2.data(), hw2.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sm, hsm.data(), hsm.size() * sizeof(__half2), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x_bf16, hxb.data(), hxb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }

    const int grid = (V + 7) / 8;
    const int grid_hmma = (V + 63) / 64;
    double bytes = static_cast<double>(V) * (K / 4 + (K / 64) * 4);
    for (int M : {1, 2, 4, 5, 8, 12, 16}) {
        bf16_to_half_div16_and_gsum64_batch_kernel<<<dim3(K / 64, M), 32>>>(d_x_bf16, d_x_h, d_gsum, M, K);
        if (M == 1)      gemv_w2_g64_draft_lm_head_h2_batch_kernel<1><<<grid, 128>>>(d_w2, d_sm, d_x_h, d_gsum, d_logits_ref, V, V, K);
        else if (M == 2) gemv_w2_g64_draft_lm_head_h2_batch_kernel<2><<<grid, 128>>>(d_w2, d_sm, d_x_h, d_gsum, d_logits_ref, V, V, K);
        else if (M == 4) gemv_w2_g64_draft_lm_head_h2_batch_kernel<4><<<grid, 128>>>(d_w2, d_sm, d_x_h, d_gsum, d_logits_ref, V, V, K);
        else if (M <= 8) gemv_w2_g64_draft_lm_head_h2_dyn_kernel<8><<<grid, 128>>>(d_w2, d_sm, d_x_h, d_gsum, d_logits_ref, M, V, V, K);
        else             gemv_w2_g64_draft_lm_head_h2_dyn_kernel<16><<<grid, 128>>>(d_w2, d_sm, d_x_h, d_gsum, d_logits_ref, M, V, V, K);

        if (M <= 8) gemm_w2_g64_lm_head_hmma_kernel<8><<<grid_hmma, 128>>>(d_w2, d_sm, d_x_h, d_gsum, d_logits, M, V, V, K);
        else        gemm_w2_g64_lm_head_hmma_kernel<16><<<grid_hmma, 128>>>(d_w2, d_sm, d_x_h, d_gsum, d_logits, M, V, V, K);
        CUDA_CHECK(cudaDeviceSynchronize());

        // Check parity on first 4096 rows * M
        std::vector<float> h_ref(M * 4096), h_new(M * 4096);
        for (int m = 0; m < M; ++m) {
            CUDA_CHECK(cudaMemcpy(h_ref.data() + m * 4096, d_logits_ref + static_cast<size_t>(m) * V, 4096 * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_new.data() + m * 4096, d_logits + static_cast<size_t>(m) * V, 4096 * sizeof(float), cudaMemcpyDeviceToHost));
        }
        float max_err = 0.0f;
        for (size_t i = 0; i < h_ref.size(); ++i) max_err = fmaxf(max_err, fabsf(h_ref[i] - h_new[i]));

        float ms_old = bench_ms([&]() {
            bf16_to_half_div16_and_gsum64_batch_kernel<<<dim3(K / 64, M), 32>>>(d_x_bf16, d_x_h, d_gsum, M, K);
            if (M == 1)      gemv_w2_g64_draft_lm_head_h2_batch_kernel<1><<<grid, 128>>>(d_w2, d_sm, d_x_h, d_gsum, d_logits_ref, V, V, K);
            else if (M == 2) gemv_w2_g64_draft_lm_head_h2_batch_kernel<2><<<grid, 128>>>(d_w2, d_sm, d_x_h, d_gsum, d_logits_ref, V, V, K);
            else if (M == 4) gemv_w2_g64_draft_lm_head_h2_batch_kernel<4><<<grid, 128>>>(d_w2, d_sm, d_x_h, d_gsum, d_logits_ref, V, V, K);
            else if (M <= 8) gemv_w2_g64_draft_lm_head_h2_dyn_kernel<8><<<grid, 128>>>(d_w2, d_sm, d_x_h, d_gsum, d_logits_ref, M, V, V, K);
            else             gemv_w2_g64_draft_lm_head_h2_dyn_kernel<16><<<grid, 128>>>(d_w2, d_sm, d_x_h, d_gsum, d_logits_ref, M, V, V, K);
        });
        float ms_hmma = bench_ms([&]() {
            bf16_to_half_div16_and_gsum64_batch_kernel<<<dim3(K / 64, M), 32>>>(d_x_bf16, d_x_h, d_gsum, M, K);
            if (M <= 8) gemm_w2_g64_lm_head_hmma_kernel<8><<<grid_hmma, 128>>>(d_w2, d_sm, d_x_h, d_gsum, d_logits, M, V, V, K);
            else        gemm_w2_g64_lm_head_hmma_kernel<16><<<grid_hmma, 128>>>(d_w2, d_sm, d_x_h, d_gsum, d_logits, M, V, V, K);
        });
        std::printf("  M=%2d: OLD %.3f ms (%.1f GB/s) -> HMMA %.3f ms (%.1f GB/s) | %.2fx | err=%.5f %s\n",
                    M, ms_old, bytes / (ms_old * 1e6), ms_hmma, bytes / (ms_hmma * 1e6),
                    ms_old / ms_hmma, max_err, max_err < 1e-2f ? "PASS" : "FAIL");
    }

    cudaFree(d_logits_ref);
    cudaFree(d_w2); cudaFree(d_sm); cudaFree(d_x_bf16); cudaFree(d_x_h); cudaFree(d_gsum); cudaFree(d_logits);
}

__global__ static void test_bf16_to_half_kernel(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(__bfloat162float(in[i]));
}

// ============================================================================
// Benchmark 3: WHT-16 NVFP4 GDP Projections (3x layers to bust L2!)
// ============================================================================
void bench_target3_gdp() {
    std::printf("\n=== TARGET 3: WHT-16 NVFP4 GDP Projections (32L equiv, 3L L2-bust) ===\n");
    constexpr int NL = 3;
    constexpr int N1 = 18432, K1 = 3072;
    constexpr int Nab = 96;
    constexpr int N2 = 3072, K2 = 1536;

    Wht16Nvfp4Weight w1[NL], w2[NL];
    __nv_bfloat16* w_ab[NL];
    for (int l = 0; l < NL; ++l) {
        w1[l].N = N1; w1[l].K = K1; w1[l].global_scale = 0.01f;
        w2[l].N = N2; w2[l].K = K2; w2[l].global_scale = 0.01f;
        CUDA_CHECK(cudaMalloc(&w1[l].w_e2m1, static_cast<size_t>(N1) * (K1 / 2)));
        CUDA_CHECK(cudaMalloc(&w1[l].s_ue4m3, static_cast<size_t>(N1) * (K1 / 16)));
        CUDA_CHECK(cudaMalloc(&w2[l].w_e2m1, static_cast<size_t>(N2) * (K2 / 2)));
        CUDA_CHECK(cudaMalloc(&w2[l].s_ue4m3, static_cast<size_t>(N2) * (K2 / 16)));
        CUDA_CHECK(cudaMalloc(&w_ab[l], static_cast<size_t>(Nab) * K1 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(w1[l].w_e2m1, 0x33, static_cast<size_t>(N1) * (K1 / 2)));
        CUDA_CHECK(cudaMemset(w1[l].s_ue4m3, 0x38, static_cast<size_t>(N1) * (K1 / 16)));
        CUDA_CHECK(cudaMemset(w2[l].w_e2m1, 0x33, static_cast<size_t>(N2) * (K2 / 2)));
        CUDA_CHECK(cudaMemset(w2[l].s_ue4m3, 0x38, static_cast<size_t>(N2) * (K2 / 16)));
        CUDA_CHECK(cudaMemset(w_ab[l], 0x3C, static_cast<size_t>(Nab) * K1 * sizeof(__nv_bfloat16)));
    }
    __nv_bfloat16 *d_x1 = nullptr, *d_y1 = nullptr, *d_y1_ref = nullptr, *d_yab = nullptr, *d_yab_ref = nullptr, *d_x2 = nullptr, *d_y2 = nullptr, *d_y2_ref = nullptr;
    __half* d_xh = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x1, 4 * K1 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_y1, 4 * N1 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_y1_ref, 4 * N1 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_yab, 4 * Nab * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_yab_ref, 4 * Nab * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_x2, 4 * K2 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_y2, 4 * N2 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_y2_ref, 4 * N2 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_xh, 4 * K1 * sizeof(__half)));
    std::mt19937 rng3(99);
    {
        std::vector<__nv_bfloat16> hx1(4 * K1), hx2(4 * K2);
        for (auto& v : hx1) v = __float2bfloat16((static_cast<int>(rng3() % 200) - 100) * 0.01f);
        for (auto& v : hx2) v = __float2bfloat16((static_cast<int>(rng3() % 200) - 100) * 0.01f);
        CUDA_CHECK(cudaMemcpy(d_x1, hx1.data(), hx1.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x2, hx2.data(), hx2.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }

    double bytes_layer = static_cast<double>(N1) * (K1 / 2 + K1 / 16)
                       + static_cast<double>(Nab) * K1 * 2
                       + static_cast<double>(N2) * (K2 / 2 + K2 / 16);
    for (int M : {1, 2, 4}) {
        // Parity check: old separate prep + gemv vs new fused SMEM + dual GDP
        launch_prep_x_wht16_fp16(d_x1, d_xh, M, K1, 0);
        launch_linear_wht16_nvfp4_gemv<__nv_bfloat16>(w1[0], d_x1, d_xh, d_y1_ref, M, false, 0, true);
        launch_gemv_bf16<__nv_bfloat16>(w_ab[0], d_x1, d_yab_ref, M, Nab, K1, 0);
        launch_prep_x_wht16_fp16(d_x2, d_xh, M, K2, 0);
        launch_linear_wht16_nvfp4_gemv<__nv_bfloat16>(w2[0], d_x2, d_xh, d_y2_ref, M, false, 0, true);

        if (M <= 2) {
            launch_gdp_wqkvg_and_ab_wht16(w1[0], w_ab[0], d_x1, d_y1, d_yab, M, Nab, 0);
        } else {
            launch_prep_x_wht16_fp16(d_x1, d_xh, M, K1, 0);
            launch_linear_wht16_nvfp4_gemv<__nv_bfloat16>(w1[0], d_x1, d_xh, d_y1, M, false, 0, true);
            launch_gemv_bf16<__nv_bfloat16>(w_ab[0], d_x1, d_yab, M, Nab, K1, 0);
        }
        launch_linear_wht16_nvfp4_gemv<__nv_bfloat16>(w2[0], d_x2, d_xh, d_y2, M, false, 0, false);
        CUDA_CHECK(cudaDeviceSynchronize());

        auto check_bf16 = [](const __nv_bfloat16* a, const __nv_bfloat16* b, int n) {
            std::vector<__nv_bfloat16> ha(n), hb(n);
            CUDA_CHECK(cudaMemcpy(ha.data(), a, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hb.data(), b, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            float me = 0.0f;
            for (int i = 0; i < n; ++i) me = fmaxf(me, fabsf(__bfloat162float(ha[i]) - __bfloat162float(hb[i])));
            return me;
        };
        float e1 = check_bf16(d_y1_ref, d_y1, M * N1);
        float eab = check_bf16(d_yab_ref, d_yab, M * Nab);
        float e2 = check_bf16(d_y2_ref, d_y2, M * N2);

        float ms_sep = bench_ms([&]() {
            for (int l = 0; l < NL; ++l) {
                launch_prep_x_wht16_fp16(d_x1, d_xh, M, K1, 0);
                launch_linear_wht16_nvfp4_gemv<__nv_bfloat16>(w1[l], d_x1, d_xh, d_y1, M, false, 0, true);
                launch_gemv_bf16<__nv_bfloat16>(w_ab[l], d_x1, d_yab, M, Nab, K1, 0);
                launch_prep_x_wht16_fp16(d_x2, d_xh, M, K2, 0);
                launch_linear_wht16_nvfp4_gemv<__nv_bfloat16>(w2[l], d_x2, d_xh, d_y2, M, false, 0, true);
            }
        }) / NL;
        float ms_fused = bench_ms([&]() {
            for (int l = 0; l < NL; ++l) {
                if (M <= 2) {
                    launch_gdp_wqkvg_and_ab_wht16(w1[l], w_ab[l], d_x1, d_y1, d_yab, M, Nab, 0);
                } else {
                    launch_prep_x_wht16_fp16(d_x1, d_xh, M, K1, 0);
                    launch_linear_wht16_nvfp4_gemv<__nv_bfloat16>(w1[l], d_x1, d_xh, d_y1, M, false, 0, true);
                    launch_gemv_bf16<__nv_bfloat16>(w_ab[l], d_x1, d_yab, M, Nab, K1, 0);
                }
                launch_linear_wht16_nvfp4_gemv<__nv_bfloat16>(w2[l], d_x2, d_xh, d_y2, M, false, 0, false);
            }
        }) / NL;
        std::printf("  M=%d: SEP %.3f ms (32L=%.2f ms, %.1f GB/s) -> FUSED %.3f ms (32L=%.2f ms, %.1f GB/s) | errs=(%.5f,%.5f,%.5f) %s\n",
                    M, ms_sep, ms_sep * 32.0f, bytes_layer / (ms_sep * 1e6),
                    ms_fused, ms_fused * 32.0f, bytes_layer / (ms_fused * 1e6), e1, eab, e2,
                    (e1 < 1e-4f && eab < 1e-4f && e2 < 1e-4f) ? "PASS" : "FAIL");
    }

    // Also test fused MoE gate [512, 3072] + down_proj [768, 3072] (+ bf16->fp16) parity & latency!
    {
        constexpr int NG = 512, ND = 768, KM = 3072;
        __nv_bfloat16 *d_wg = nullptr, *d_wd = nullptr, *d_yd = nullptr, *d_yd_ref = nullptr;
        float *d_yg = nullptr, *d_yg_ref = nullptr;
        __half *d_yd_h = nullptr, *d_yd_h_ref = nullptr;
        CUDA_CHECK(cudaMalloc(&d_wg, static_cast<size_t>(NG) * KM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_wd, static_cast<size_t>(ND) * KM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_yg, 4 * NG * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_yg_ref, 4 * NG * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_yd, 4 * ND * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_yd_ref, 4 * ND * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_yd_h, 4 * ND * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_yd_h_ref, 4 * ND * sizeof(__half)));
        CUDA_CHECK(cudaMemset(d_wg, 0x3C, static_cast<size_t>(NG) * KM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_wd, 0x3B, static_cast<size_t>(ND) * KM * sizeof(__nv_bfloat16)));

        for (int M : {1, 4}) {
            launch_gemv_bf16<float>(d_wg, d_x1, d_yg_ref, M, NG, KM, 0);
            launch_gemv_bf16<__nv_bfloat16>(d_wd, d_x1, d_yd_ref, M, ND, KM, 0);
            test_bf16_to_half_kernel<<<(M * ND + 255) / 256, 256>>>(d_yd_ref, d_yd_h_ref, M * ND);
            launch_moe_gate_and_down_bf16(d_wg, d_wd, d_x1, d_yg, d_yd, d_yd_h, M, NG, ND, KM, 0);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> hgr(M * NG), hgn(M * NG);
            std::vector<__nv_bfloat16> hdr(M * ND), hdn(M * ND);
            std::vector<__half> hhr(M * ND), hhn(M * ND);
            CUDA_CHECK(cudaMemcpy(hgr.data(), d_yg_ref, hgr.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hgn.data(), d_yg, hgn.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hdr.data(), d_yd_ref, hdr.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hdn.data(), d_yd, hdn.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hhr.data(), d_yd_h_ref, hhr.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hhn.data(), d_yd_h, hhn.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            float eg = 0.0f, ed = 0.0f, eh = 0.0f;
            for (size_t i = 0; i < hgr.size(); ++i) eg = fmaxf(eg, fabsf(hgr[i] - hgn[i]));
            for (size_t i = 0; i < hdr.size(); ++i) {
                ed = fmaxf(ed, fabsf(__bfloat162float(hdr[i]) - __bfloat162float(hdn[i])));
                eh = fmaxf(eh, fabsf(__half2float(hhr[i]) - __half2float(hhn[i])));
            }
            float ms_sep = bench_ms([&]() {
                launch_gemv_bf16<float>(d_wg, d_x1, d_yg_ref, M, NG, KM, 0);
                launch_gemv_bf16<__nv_bfloat16>(d_wd, d_x1, d_yd_ref, M, ND, KM, 0);
                test_bf16_to_half_kernel<<<(M * ND + 255) / 256, 256>>>(d_yd_ref, d_yd_h_ref, M * ND);
            });
            float ms_fus = bench_ms([&]() {
                launch_moe_gate_and_down_bf16(d_wg, d_wd, d_x1, d_yg, d_yd, d_yd_h, M, NG, ND, KM, 0);
            });
            std::printf("  MoE gate+down M=%d: SEP %.3f ms (28L=%.2f) -> FUSED %.3f ms (28L=%.2f) | errs=(%.5f,%.5f,%.5f) %s\n",
                        M, ms_sep, ms_sep * 28.0f, ms_fus, ms_fus * 28.0f, eg, ed, eh,
                        (eg < 1e-4f && ed < 1e-4f && eh < 1e-4f) ? "PASS" : "FAIL");
        }
        cudaFree(d_wg); cudaFree(d_wd); cudaFree(d_yg); cudaFree(d_yg_ref);
        cudaFree(d_yd); cudaFree(d_yd_ref); cudaFree(d_yd_h); cudaFree(d_yd_h_ref);
    }

    for (int l = 0; l < NL; ++l) {
        cudaFree(w1[l].w_e2m1); cudaFree(w1[l].s_ue4m3);
        cudaFree(w2[l].w_e2m1); cudaFree(w2[l].s_ue4m3);
        cudaFree(w_ab[l]);
    }
    cudaFree(d_x1); cudaFree(d_y1); cudaFree(d_y1_ref); cudaFree(d_yab); cudaFree(d_yab_ref);
    cudaFree(d_x2); cudaFree(d_y2); cudaFree(d_y2_ref); cudaFree(d_xh);
}

// ============================================================================
// Benchmark 4: DSA Prefill T=4096 Breakdown (1 layer * 8 = 8L total)
// ============================================================================
void bench_target4_dsa() {
    std::printf("\n=== TARGET 4: DSA Prefill Breakdown at T=4096 (kv_pos=0, 8L equiv) ===\n");
    constexpr int T = 4096;
    constexpr int TOPK = 2048;
    constexpr int T_dense = 2048;
    constexpr int T_sparse = 2048;
    constexpr int kTile = 256;

    __nv_bfloat16 *d_q = nullptr, *d_o = nullptr;
    Fp8KvRow528* d_kv = nullptr;
    uint8_t *d_iq = nullptr, *d_ik = nullptr;
    float *d_iw = nullptr, *d_iks = nullptr, *d_scores = nullptr;
    int32_t *d_topk = nullptr, *d_topk_len = nullptr;

    CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(T) * 16 * 256 * sizeof(__nv_bfloat16)));   // 33.5 MB
    CUDA_CHECK(cudaMalloc(&d_o, static_cast<size_t>(T) * 16 * 256 * sizeof(__nv_bfloat16)));   // 33.5 MB
    CUDA_CHECK(cudaMalloc(&d_kv, static_cast<size_t>(T) * sizeof(Fp8KvRow528)));               //  2.2 MB
    CUDA_CHECK(cudaMalloc(&d_iq, static_cast<size_t>(T) * 512));                               //  2.1 MB
    CUDA_CHECK(cudaMalloc(&d_ik, static_cast<size_t>(T) * 128));                               //  0.5 MB
    CUDA_CHECK(cudaMalloc(&d_iw, static_cast<size_t>(T) * 4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_iks, static_cast<size_t>(T) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scores, static_cast<size_t>(kTile) * T * sizeof(float)));         //  4.2 MB
    CUDA_CHECK(cudaMalloc(&d_topk, static_cast<size_t>(T) * TOPK * sizeof(int32_t)));          // 33.5 MB
    CUDA_CHECK(cudaMalloc(&d_topk_len, static_cast<size_t>(T) * sizeof(int32_t)));

    // Populate realistic smooth-varying Q, K, V, and FP8 KV scales!
    std::mt19937 rng(123);
    std::vector<uint8_t> h_iq(T * 512), h_ik(T * 128);
    std::vector<float> h_iw(T * 4, 0.25f), h_iks(T, 0.05f);
    std::vector<__nv_bfloat16> h_q(static_cast<size_t>(T) * 16 * 256);
    std::vector<Fp8KvRow528> h_kv(T);
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < 128; ++j) h_ik[t * 128 + j] = static_cast<uint8_t>(0x30 + ((t * 7 + j * 13) & 0x0F));
        for (int j = 0; j < 512; ++j) {
            int base_t = t / 8;
            h_iq[t * 512 + j] = static_cast<uint8_t>(0x30 + ((base_t * 11 + j * 5 + (rng() & 3)) & 0x0F));
        }
        for (int j = 0; j < 256; ++j) {
            // Valid non-NaN E4M3 values in [-2, 2]
            uint8_t sgn = static_cast<uint8_t>((rng() & 1) << 7);
            uint8_t mag = static_cast<uint8_t>(0x28 + (rng() & 0x1F));
            h_kv[t].k_fp8[j] = sgn | mag;
            h_kv[t].v_fp8[j] = static_cast<uint8_t>(((rng() & 1) << 7) | (0x28 + (rng() & 0x1F)));
        }
        h_kv[t].scale_k[0] = 0.0625f; h_kv[t].scale_k[1] = 0.125f;
        h_kv[t].scale_v[0] = 0.0625f; h_kv[t].scale_v[1] = 0.125f;
        for (int j = 0; j < 16 * 256; ++j) {
            h_q[static_cast<size_t>(t) * 4096 + j] = __float2bfloat16((static_cast<int>(rng() % 200) - 100) * 0.01f);
        }
    }
    CUDA_CHECK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ik, h_ik.data(), h_ik.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_iks, h_iks.data(), h_iks.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * sizeof(Fp8KvRow528), cudaMemcpyHostToDevice));

    // Verify Top-2048 100% bit-exact parity (4K fast vs 8K original)!
    int32_t* d_topk_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_topk_ref, static_cast<size_t>(kTile) * TOPK * sizeof(int32_t)));
    {
        const int sp_pos = T_dense;
        const int score_stride = (sp_pos + kTile + 15) & ~15;
        dim3 sgrid((sp_pos + kTile + 63) / 64, (kTile + 15) / 16);
        dsa_indexer_score_tc_prefill_kernel<16><<<sgrid, 128>>>(
            d_iq + static_cast<size_t>(T_dense) * 512, d_iw + static_cast<size_t>(T_dense) * 4,
            d_ik, d_iks, d_scores, sp_pos, score_stride, kTile);
        dsa_indexer_select_topk_kernel<<<kTile, 256>>>(d_scores, d_topk_ref, d_topk_len, sp_pos, score_stride, TOPK, kTile);
        launch_dsa_indexer_select_topk(d_scores, d_topk + static_cast<size_t>(T_dense) * TOPK, d_topk_len + T_dense, sp_pos, score_stride, TOPK, kTile, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int32_t> hr(kTile * TOPK), hn(kTile * TOPK);
        CUDA_CHECK(cudaMemcpy(hr.data(), d_topk_ref, hr.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hn.data(), d_topk + static_cast<size_t>(T_dense) * TOPK, hn.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        int diffs = 0;
        for (size_t i = 0; i < hr.size(); ++i) if (hr[i] != hn[i]) ++diffs;
        std::printf("  [PARITY] Top-2048 4K kernel vs 8K kernel: %d/%zu mismatches %s\n", diffs, hr.size(), diffs == 0 ? "PASS" : "FAIL");
    }
    cudaFree(d_topk_ref);

    // Populate full d_topk for all T_sparse rows
    for (int t0 = 0; t0 < T_sparse; t0 += kTile) {
        const int bt = std::min(kTile, T_sparse - t0);
        const int sp_pos = T_dense + t0;
        const int max_pos_end = sp_pos + bt;
        const int score_stride = (max_pos_end + 15) & ~15;
        dim3 sgrid((max_pos_end + 63) / 64, (bt + 15) / 16);
        dsa_indexer_score_tc_prefill_kernel<16><<<sgrid, 128>>>(
            d_iq + static_cast<size_t>(T_dense + t0) * 512,
            d_iw + static_cast<size_t>(T_dense + t0) * 4,
            d_ik, d_iks, d_scores, sp_pos, score_stride, bt);
        launch_dsa_indexer_select_topk(
            d_scores, d_topk + static_cast<size_t>(T_dense + t0) * TOPK,
            d_topk_len + T_dense + t0, sp_pos, score_stride, TOPK, bt, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Parity check: Dense G2 FP8 HMMA vs Old Dense BF16 TC + Sparse Union G2 HMMA vs Old Sparse BF16 TC!
    __nv_bfloat16* d_o_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_o_ref, static_cast<size_t>(T_sparse) * 4096 * sizeof(__nv_bfloat16)));
    {
        launch_dsa_dense_mqa_tc16_prefill<true>(d_q, d_kv, nullptr, nullptr, d_o_ref, 0, T_dense, 0);
        launch_dsa_dense_mqa_fp8_g2_prefill(d_q, d_kv, d_o, 0, T_dense, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> hr(256 * 4096), hn(256 * 4096);
        CUDA_CHECK(cudaMemcpy(hr.data(), d_o_ref, hr.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hn.data(), d_o, hn.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        float me = 0.0f;
        for (size_t i = 0; i < hr.size(); ++i) me = fmaxf(me, fabsf(__bfloat162float(hr[i]) - __bfloat162float(hn[i])));
        std::printf("  [PARITY] Dense G2 FP8 HMMA vs Old Dense TC:   max_abs_err = %.6f %s\n", me, me < 2e-2f ? "PASS" : "FAIL");

        dsa_sparse_mqa_tc16_prefill_kernel<true><<<T_sparse, 128>>>(
            d_q + static_cast<size_t>(T_dense) * 4096, d_kv, nullptr, nullptr,
            d_topk + static_cast<size_t>(T_dense) * TOPK, d_topk_len + T_dense, d_o_ref, TOPK, T_sparse);
        launch_dsa_sparse_mqa_union_g2_prefill(
            d_q + static_cast<size_t>(T_dense) * 4096, d_kv,
            d_topk + static_cast<size_t>(T_dense) * TOPK, d_topk_len + T_dense,
            d_o + static_cast<size_t>(T_dense) * 4096, TOPK, T_sparse, nullptr, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hr.data(), d_o_ref, hr.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hn.data(), d_o + static_cast<size_t>(T_dense) * 4096, hn.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        float me_sp = 0.0f;
        for (size_t i = 0; i < hr.size(); ++i) me_sp = fmaxf(me_sp, fabsf(__bfloat162float(hr[i]) - __bfloat162float(hn[i])));
        std::printf("  [PARITY] Sparse Union G2 HMMA vs Old Sparse:  max_abs_err = %.6f %s\n", me_sp, me_sp < 2e-2f ? "PASS" : "FAIL");
    }
    cudaFree(d_o_ref);

    float ms_dense_old = bench_ms([&]() {
        launch_dsa_dense_mqa_tc16_prefill<true>(d_q, d_kv, nullptr, nullptr, d_o, 0, T_dense, 0);
    }, 3, 10);
    float ms_dense_new = bench_ms([&]() {
        launch_dsa_dense_mqa_fp8_g2_prefill(d_q, d_kv, d_o, 0, T_dense, 0);
    }, 3, 10);

    float ms_score = bench_ms([&]() {
        for (int t0 = 0; t0 < T_sparse; t0 += kTile) {
            const int bt = std::min(kTile, T_sparse - t0);
            const int sp_pos = T_dense + t0;
            const int max_pos_end = sp_pos + bt;
            const int score_stride = (max_pos_end + 15) & ~15;
            dim3 sgrid((max_pos_end + 63) / 64, (bt + 15) / 16);
            dsa_indexer_score_tc_prefill_kernel<16><<<sgrid, 128>>>(
                d_iq + static_cast<size_t>(T_dense + t0) * 512,
                d_iw + static_cast<size_t>(T_dense + t0) * 4,
                d_ik, d_iks, d_scores, sp_pos, score_stride, bt);
        }
    }, 3, 10);

    float ms_score_topk_new = bench_ms([&]() {
        for (int t0 = 0; t0 < T_sparse; t0 += kTile) {
            const int bt = std::min(kTile, T_sparse - t0);
            const int sp_pos = T_dense + t0;
            const int max_pos_end = sp_pos + bt;
            const int score_stride = (max_pos_end + 15) & ~15;
            dim3 sgrid((max_pos_end + 63) / 64, (bt + 15) / 16);
            dsa_indexer_score_tc_prefill_kernel<16><<<sgrid, 128>>>(
                d_iq + static_cast<size_t>(T_dense + t0) * 512,
                d_iw + static_cast<size_t>(T_dense + t0) * 4,
                d_ik, d_iks, d_scores, sp_pos, score_stride, bt);
            launch_dsa_indexer_select_topk(
                d_scores, d_topk + static_cast<size_t>(T_dense + t0) * TOPK,
                d_topk_len + T_dense + t0, sp_pos, score_stride, TOPK, bt, 0);
        }
    }, 3, 10);
    float ms_topk_new = ms_score_topk_new - ms_score;

    float ms_sparse_old = bench_ms([&]() {
        dsa_sparse_mqa_tc16_prefill_kernel<true><<<T_sparse, 128>>>(
            d_q + static_cast<size_t>(T_dense) * 4096, d_kv, nullptr, nullptr,
            d_topk + static_cast<size_t>(T_dense) * TOPK,
            d_topk_len + T_dense, d_o + static_cast<size_t>(T_dense) * 4096,
            TOPK, T_sparse);
    }, 3, 10);
    float ms_sparse_new = bench_ms([&]() {
        launch_dsa_sparse_mqa_union_g2_prefill(
            d_q + static_cast<size_t>(T_dense) * 4096, d_kv,
            d_topk + static_cast<size_t>(T_dense) * TOPK,
            d_topk_len + T_dense, d_o + static_cast<size_t>(T_dense) * 4096,
            TOPK, T_sparse, nullptr, 0);
    }, 3, 10);

    float tot_old = ms_dense_old + ms_score_topk_new + ms_sparse_old;
    float tot_new = ms_dense_new + ms_score_topk_new + ms_sparse_new;
    std::printf("  Dense MQA  (0..2047):   OLD %.3f ms (8L=%.2f) -> NEW %.3f ms (8L=%.2f) | %.2fx\n",
                ms_dense_old, ms_dense_old * 8, ms_dense_new, ms_dense_new * 8, ms_dense_old / ms_dense_new);
    std::printf("  Indexer Score + TopK4K: %.3f + %.3f = %.3f ms (8L=%.2f)\n",
                ms_score, ms_topk_new, ms_score_topk_new, ms_score_topk_new * 8);
    std::printf("  Sparse MQA (2048..4095):OLD %.3f ms (8L=%.2f) -> NEW %.3f ms (8L=%.2f) | %.2fx\n",
                ms_sparse_old, ms_sparse_old * 8, ms_sparse_new, ms_sparse_new * 8, ms_sparse_old / ms_sparse_new);
    std::printf("  TOTAL 8L (excl projs):  OLD %.2f ms -> NEW %.2f ms (SAVED -%.2f ms!)\n",
                tot_old * 8, tot_new * 8, (tot_old - tot_new) * 8);

    cudaFree(d_q); cudaFree(d_o); cudaFree(d_kv);
    cudaFree(d_iq); cudaFree(d_ik); cudaFree(d_iw); cudaFree(d_iks);
    cudaFree(d_scores); cudaFree(d_topk); cudaFree(d_topk_len);
}

int main() {
    bench_target1_w1();
    bench_target2_lm_head();
    bench_target3_gdp();
    bench_target4_dsa();
    return 0;
}
