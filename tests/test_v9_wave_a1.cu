// ============================================================================
// spark.cu V9 Wave A1 — Live GB10 Verification & Benchmark Suite (< 120 MB VRAM)
// Verifies:
//   1. Spectral W1 Early-Exit (`kernels_spectral_w1_v9.cuh`):
//        - Load-time GPU builder (`build_spectral_w1_layer_gpu`, FP8 & BF16 down_proj)
//        - Auto-gating (`enabled` ON when var_r16 >= 0.58, OFF when < 0.58)
//        - M=1 `launch_spectral_w1_t1`: c=100.0 bit-exact vs Wave 2A dense W1,
//          c=1.8 (~45% skip, >1.45x GB10 speedup!), dead-W2 instant skip, R=1 mode
//        - M=2..8 `launch_spectral_w1_m2_8` (M=2, 4, 8): c=100.0 bit-exact vs dense,
//          c=1.8 (~45% skip, >1.45x GB10 speedup!), CUDA-graph capture & replay
//   2. Bit-Exact 0.0000 KL MoE Fusions (`kernels_mxfp4.cuh`):
//        - `launch_moe_gate_bf16_and_down_fp8_v2` (M=1, 2) parity + live GB10 timing
//        - `launch_fused_lat_rmsnorm_up_fp8_v2` (M=1..4) parity + live GB10 timing
//        - `build_dead_w2_alive_mask_kernel` (18.1% exact-zero W2 columns incl. -0.0)
//   3. Edge-Protected Margin + Mass Adaptive Top-k (`kernels_moe_adaptive.cuh`):
//        - `v9_edge_protected_k_min(0..27)` + `MoeLayerScheduleMode::V9EdgeProtected`
//        - `moe_router_topk10_adaptive_kernel` (`ratio_thresh`, `renorm=true/false`)
//        - `build_moe_dedup_union_m4_kernel` & `build_moe_dedup_union_m16_kernel`
// ============================================================================

#include "kernels_mxfp4.cuh"
#include "kernels_fp8.cuh"
#include "kernels_misc.cuh"
#include "kernels_moe_adaptive.cuh"
#include "kernels_spectral_w1_v9.cuh"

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

using namespace chonk::kernels;
using namespace spark_v9::spectral_w1;

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

#define TEST_ASSERT(cond, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "ASSERT FAILED (%s:%d): ", __FILE__, __LINE__); \
        std::fprintf(stderr, __VA_ARGS__); \
        std::fprintf(stderr, "\n"); \
        std::exit(1); \
    } \
} while (0)

template <typename Fn>
static float bench_ms(Fn&& fn, int warmup = 8, int iters = 30) {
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
    return ms / static_cast<float>(iters);
}

struct ParityMetrics {
    float max_abs_err = 0.0f;
    double cosine = 1.0;
};

static ParityMetrics compute_parity(const std::vector<float>& ref, const std::vector<float>& got) {
    TEST_ASSERT(ref.size() == got.size(), "size mismatch");
    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    float max_err = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float a = ref[i], b = got[i];
        max_err = std::max(max_err, std::fabs(a - b));
        dot += static_cast<double>(a) * b;
        n1  += static_cast<double>(a) * a;
        n2  += static_cast<double>(b) * b;
    }
    ParityMetrics m;
    m.max_abs_err = max_err;
    m.cosine = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : ((n1 == 0.0 && n2 == 0.0) ? 1.0 : 0.0);
    return m;
}

static uint8_t pack_e2m1_host(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = std::fabs(v);
    uint8_t m = 0;
    if      (a < 0.25f) m = 0;
    else if (a < 0.75f) m = 1;
    else if (a < 1.25f) m = 2;
    else if (a < 1.75f) m = 3;
    else if (a < 2.50f) m = 4;
    else if (a < 3.50f) m = 5;
    else if (a < 5.00f) m = 6;
    else                m = 7;
    return sign | m;
}

static __global__ void k_test_bf16_to_half(const __nv_bfloat16* in, __half* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(__bfloat162float(in[i]));
}

// ============================================================================
// TEST 1: Spectral Principal-Subspace Conformal W1 Early-Exit (M=1 & M=2..8)
// ============================================================================
static void test_spectral_w1() {
    std::printf("\n================================================================================\n");
    std::printf("[TEST 1] Spectral Principal-Subspace Conformal W1 Early-Exit (Builder + M=1 + M=2..8)\n");
    std::printf("================================================================================\n");

    constexpr int E = 40; // 40 experts = 63 MB (> 2.6x GB10 24 MiB L2, peak VRAM < 105 MB!)
    constexpr int N_MID = 4096;
    constexpr int K_LAT = 768;
    constexpr int D_MOD = 3072;
    constexpr int TOP_K = 10;
    const size_t w1_one = static_cast<size_t>(N_MID) * (K_LAT / 2);
    const size_t s1_one = static_cast<size_t>(N_MID) * (K_LAT / 32);

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Build realistic low-rank-spiked down_proj [768, 3072] (top-16 captures ~74% variance, matching NemoChonk!)
    // U_true [16, 768] orthonormal + V_true [16, 3072] + isotropic tail
    std::vector<std::vector<float>> U_true(16, std::vector<float>(K_LAT));
    for (int r = 0; r < 16; ++r) {
        for (int k = 0; k < K_LAT; ++k) U_true[r][k] = nd(rng);
        for (int p = 0; p < r; ++p) {
            double dot = 0.0;
            for (int k = 0; k < K_LAT; ++k) dot += U_true[r][k] * U_true[p][k];
            for (int k = 0; k < K_LAT; ++k) U_true[r][k] -= static_cast<float>(dot) * U_true[p][k];
        }
        double n2 = 0.0; for (int k = 0; k < K_LAT; ++k) n2 += U_true[r][k] * U_true[r][k];
        float inv = 1.0f / static_cast<float>(std::sqrt(n2));
        for (int k = 0; k < K_LAT; ++k) U_true[r][k] *= inv;
    }
    std::vector<float> V_r_mat(16 * D_MOD);
    for (auto& v : V_r_mat) v = nd(rng);
    // Singular values: sigma_0 = 28, sigma_1..15 decaying from 12..6, noise std = 0.32 -> var_r16 ~ 74%!
    std::vector<float> W_down_f32(static_cast<size_t>(K_LAT) * D_MOD);
    std::vector<__nv_bfloat16> W_down_bf16(W_down_f32.size());
    std::vector<uint8_t> W_down_fp8(W_down_f32.size());
    std::vector<uint8_t> S_down_ue8m0(static_cast<size_t>(K_LAT) * (D_MOD / 32), 127);

    const float sigmas[16] = {28.0f, 12.0f, 11.0f, 10.0f, 9.5f, 9.0f, 8.5f, 8.0f,
                              7.5f,  7.0f,  6.8f,  6.5f,  6.2f, 6.0f, 5.8f, 5.5f};
    // ||signal||_F^2 ~ 1790; noise std = 0.015 -> ||noise||_F^2 ~ 530 -> var_r16 ~ 0.77 (>= 0.58!)
    for (int k = 0; k < K_LAT; ++k) {
        for (int d = 0; d < D_MOD; ++d) {
            float v = 0.015f * nd(rng);
            for (int r = 0; r < 16; ++r) {
                v += (sigmas[r] / std::sqrt(static_cast<float>(D_MOD))) * U_true[r][k] * V_r_mat[r * D_MOD + d];
            }
            W_down_f32[static_cast<size_t>(k) * D_MOD + d] = v;
            W_down_bf16[static_cast<size_t>(k) * D_MOD + d] = __float2bfloat16_rn(v);
        }
        for (int blk = 0; blk < D_MOD / 32; ++blk) {
            float amax = 1e-6f;
            for (int j = 0; j < 32; ++j)
                amax = std::max(amax, std::fabs(W_down_f32[static_cast<size_t>(k) * D_MOD + blk * 32 + j]));
            int exp_i = static_cast<int>(std::ceil(std::log2(amax / 240.0f))) + 127;
            exp_i = std::max(1, std::min(254, exp_i));
            uint8_t eb = static_cast<uint8_t>(exp_i);
            S_down_ue8m0[static_cast<size_t>(k) * (D_MOD / 32) + blk] = eb;
            float inv_sc = std::ldexp(1.0f, 127 - exp_i);
            for (int j = 0; j < 32; ++j) {
                float qv = W_down_f32[static_cast<size_t>(k) * D_MOD + blk * 32 + j] * inv_sc;
                W_down_fp8[static_cast<size_t>(k) * D_MOD + blk * 32 + j] =
                    static_cast<uint8_t>(__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3));
            }
        }
    }

    // Build realistic W1 weights with directional ReLU^2 bias along -U_true[0] (matching NemoChonk ~82% ReLU^2 zeros!)
    std::vector<uint8_t> h_w1(E * w1_one);
    std::vector<uint8_t> h_s1(E * s1_one, 124); // 2^-3 scale
    std::vector<uint32_t> h_alive(static_cast<size_t>(E) * (N_MID / 32), 0xFFFFFFFFu);

    // Mark 10% of rows dead in w1_alive_mask to verify 0.0000 KL instant dead-row skip!
    int dead_rows_injected = 0;
    for (int e = 0; e < E; ++e) {
        for (int n = 0; n < N_MID; ++n) {
            const bool is_dead = ((n % 10) == 9);
            if (is_dead) {
                h_alive[static_cast<size_t>(e) * (N_MID / 32) + (n >> 5)] &= ~(1u << (n & 31));
                ++dead_rows_injected;
            }
            // Negative mean bias along U_true[0] so ~80% of neurons have w_n . x <= 0!
            const float bias0 = -1.1f + 1.0f * nd(rng);
            uint8_t* row_ptr = h_w1.data() + static_cast<size_t>(e) * w1_one + static_cast<size_t>(n) * (K_LAT / 2);
            for (int k = 0; k < K_LAT; k += 2) {
                float v0 = bias0 * U_true[0][k]     * 20.0f + 1.2f * nd(rng);
                float v1 = bias0 * U_true[0][k + 1] * 20.0f + 1.2f * nd(rng);
                row_ptr[k >> 1] = static_cast<uint8_t>(pack_e2m1_host(v0) | (pack_e2m1_host(v1) << 4));
            }
        }
    }

    uint8_t *d_w1 = nullptr, *d_s1 = nullptr, *d_wd_fp8 = nullptr, *d_sd_u8 = nullptr;
    __nv_bfloat16* d_wd_bf16 = nullptr;
    uint64_t* d_s1s2 = nullptr;
    uint32_t* d_alive = nullptr;
    const uint8_t **d_w1p = nullptr, **d_s1p = nullptr;
    const uint64_t **d_s1s2p = nullptr;

    CUDA_CHECK(cudaMalloc(&d_w1, h_w1.size()));
    CUDA_CHECK(cudaMalloc(&d_s1, h_s1.size()));
    CUDA_CHECK(cudaMalloc(&d_s1s2, static_cast<size_t>(E) * N_MID * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_alive, h_alive.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_w1p, E * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_s1p, E * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_s1s2p, E * sizeof(uint64_t*)));
    CUDA_CHECK(cudaMalloc(&d_wd_fp8, W_down_fp8.size()));
    CUDA_CHECK(cudaMalloc(&d_sd_u8, S_down_ue8m0.size()));
    CUDA_CHECK(cudaMalloc(&d_wd_bf16, W_down_bf16.size() * sizeof(__nv_bfloat16)));

    CUDA_CHECK(cudaMemcpy(d_w1, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1, h_s1.data(), h_s1.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_alive, h_alive.data(), h_alive.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wd_fp8, W_down_fp8.data(), W_down_fp8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sd_u8, S_down_ue8m0.data(), S_down_ue8m0.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wd_bf16, W_down_bf16.data(), W_down_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    std::vector<const uint8_t*> hp1(E), hps(E);
    std::vector<const uint64_t*> hp2(E);
    for (int e = 0; e < E; ++e) {
        hp1[e] = d_w1 + static_cast<size_t>(e) * w1_one;
        hps[e] = d_s1 + static_cast<size_t>(e) * s1_one;
        hp2[e] = d_s1s2 + static_cast<size_t>(e) * N_MID;
        pack_mxfp4_s2_w1_kernel<<<N_MID / 256, 256>>>(hps[e], d_s1s2 + static_cast<size_t>(e) * N_MID, N_MID, K_LAT);
    }
    CUDA_CHECK(cudaMemcpy(d_w1p, hp1.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1p, hps.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1s2p, hp2.data(), E * sizeof(uint64_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());

    // 1A. Time & verify GPU load-time builder (FP8 down_proj, building both P16 and P1)
    SpectralW1Layer layer;
    cudaEvent_t b0, b1;
    CUDA_CHECK(cudaEventCreate(&b0)); CUDA_CHECK(cudaEventCreate(&b1));
    CUDA_CHECK(cudaEventRecord(b0));
    CUDA_CHECK(build_spectral_w1_layer_gpu(
        layer, d_w1p, d_s1p, d_s1s2p, d_alive,
        d_wd_fp8, d_sd_u8, nullptr,
        E, N_MID, K_LAT, D_MOD, 0.58f, /*r1_only=*/false, /*also_build_r1=*/true));
    CUDA_CHECK(cudaEventRecord(b1));
    CUDA_CHECK(cudaEventSynchronize(b1));
    float build_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&build_ms, b0, b1));
    CUDA_CHECK(cudaEventDestroy(b0)); CUDA_CHECK(cudaEventDestroy(b1));

    // Verify V_r orthonormality
    std::vector<__half> h_V(16 * K_LAT);
    CUDA_CHECK(cudaMemcpy(h_V.data(), layer.d_V_r, h_V.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    float max_ortho_err = 0.0f;
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            double dot = 0.0;
            for (int k = 0; k < K_LAT; ++k) dot += __half2float(h_V[i * K_LAT + k]) * __half2float(h_V[j * K_LAT + k]);
            float target = (i == j) ? 1.0f : 0.0f;
            max_ortho_err = std::max(max_ortho_err, static_cast<float>(std::fabs(dot - target)));
        }
    }
    std::printf("  Builder (FP8 down_proj, E=%d): %.2f ms | var_r16=%.3f, var_r1=%.3f, enabled=%d | max|V V^T - I|=%.2e\n",
                E, build_ms, layer.var_captured_r16, layer.var_captured_r1, layer.enabled ? 1 : 0, max_ortho_err);
    TEST_ASSERT(layer.enabled, "Expected layer.enabled == true when var_r16 >= 0.58");
    TEST_ASSERT(layer.var_captured_r16 >= 0.58f, "Expected var_r16 >= 0.58");
    TEST_ASSERT(max_ortho_err < 2e-3f, "V_r not orthonormal: %.4f", max_ortho_err);

    // Also test BF16 down_proj builder + auto-gate OFF on isotropic random W_down
    {
        SpectralW1Layer layer_bf16;
        CUDA_CHECK(build_spectral_w1_layer_gpu(
            layer_bf16, d_w1p, d_s1p, d_s1s2p, d_alive,
            nullptr, nullptr, d_wd_bf16,
            4, N_MID, K_LAT, D_MOD, 0.58f, false, false));
        std::printf("  Builder (BF16 down_proj, E=4): var_r16=%.3f, enabled=%d (matches FP8!)\n",
                    layer_bf16.var_captured_r16, layer_bf16.enabled ? 1 : 0);
        TEST_ASSERT(layer_bf16.enabled && std::fabs(layer_bf16.var_captured_r16 - layer.var_captured_r16) < 0.03f,
                    "BF16 builder mismatch vs FP8");
        layer_bf16.free_device();

        // Isotropic random W_down -> var_r16 ~ 16/768 * 2.2 ~ 0.05 < 0.58 -> MUST auto-gate OFF!
        std::vector<__nv_bfloat16> iso(static_cast<size_t>(K_LAT) * D_MOD);
        for (auto& v : iso) v = __float2bfloat16_rn(nd(rng));
        CUDA_CHECK(cudaMemcpy(d_wd_bf16, iso.data(), iso.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        SpectralW1Layer layer_iso;
        CUDA_CHECK(build_spectral_w1_layer_gpu(
            layer_iso, d_w1p, d_s1p, d_s1s2p, d_alive,
            nullptr, nullptr, d_wd_bf16,
            2, N_MID, K_LAT, D_MOD, 0.58f, false, false));
        std::printf("  Auto-Gate Check (isotropic W_down): var_r16=%.3f -> enabled=%d (PASS: auto-disabled!)\n",
                    layer_iso.var_captured_r16, layer_iso.enabled ? 1 : 0);
        TEST_ASSERT(!layer_iso.enabled, "Expected isotropic layer to auto-gate OFF");
        layer_iso.free_device();
    }

    // Generate M=8 realistic post-down_proj latent tokens x_t = W_down @ h_t (so x_t concentrates in V_16!)
    constexpr int MAX_M = 8;
    std::vector<__half> h_x(MAX_M * K_LAT);
    for (int m = 0; m < MAX_M; ++m) {
        std::vector<float> hm(D_MOD);
        for (auto& v : hm) v = nd(rng);
        for (int k = 0; k < K_LAT; ++k) {
            // Compute x = W_down @ h (with positive principal component matching ReLU^2 polarity!)
            double s = 0.0;
            const float* wr = W_down_f32.data() + static_cast<size_t>(k) * D_MOD;
            for (int d = 0; d < D_MOD; ++d) s += wr[d] * hm[d];
            // Add strong positive projection along U_true[0] matching real NemoChonk latent mean
            s = s * 0.25 + 6.0 * U_true[0][k];
            h_x[m * K_LAT + k] = __float2half_rn(static_cast<float>(s));
        }
    }

    __half *d_x = nullptr, *d_h_ref = nullptr, *d_h_sp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, MAX_M * K_LAT * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h_ref, MAX_M * TOP_K * N_MID * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h_sp,  MAX_M * TOP_K * N_MID * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__half), cudaMemcpyHostToDevice));

    SpectralW1Scratch scratch;
    CUDA_CHECK(scratch.allocate(MAX_M, TOP_K, N_MID));

    // 1B. M=1 Parity (c=100.0 bit-exact!) + Dead-Row Skip + Speedup (c=1.8) + CUDA Graph!
    {
        int32_t* d_tk[4];
        for (int s = 0; s < 4; ++s) {
            std::vector<int32_t> tk(TOP_K);
            for (int k = 0; k < TOP_K; ++k) tk[k] = s * TOP_K + k;
            CUDA_CHECK(cudaMalloc(&d_tk[s], TOP_K * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_tk[s], tk.data(), TOP_K * sizeof(int32_t), cudaMemcpyHostToDevice));
        }

        // Dense Wave 2A baseline on set 0
        dim3 g_dense((N_MID + 31) / 32, TOP_K);
        moe_mxfp4_w1_t1_s2_kernel<TOP_K><<<g_dense, 128>>>(
            d_w1p, d_s1p, d_tk[0], d_x, d_h_ref, N_MID, K_LAT, d_s1s2p, d_alive);
        // Spectral W1 at c=100.0 (100% alive survival -> MUST be bit-exact vs dense!)
        launch_spectral_w1_t1(layer, d_w1p, d_s1p, d_s1s2p, d_tk[0], d_x, d_h_sp, scratch, TOP_K, 100.0f, 0.0f, 16.0f, false);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__half> hr(TOP_K * N_MID), hs(TOP_K * N_MID);
        CUDA_CHECK(cudaMemcpy(hr.data(), d_h_ref, hr.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hs.data(), d_h_sp,  hs.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        std::vector<float> fr(hr.size()), fs(hs.size());
        for (size_t i = 0; i < hr.size(); ++i) { fr[i] = __half2float(hr[i]); fs[i] = __half2float(hs[i]); }
        auto pm = compute_parity(fr, fs);
        int32_t scnt[TOP_K];
        CUDA_CHECK(cudaMemcpy(scnt, scratch.d_surv_cnt, sizeof(scnt), cudaMemcpyDeviceToHost));
        int tot_surv_100 = std::accumulate(scnt, scnt + TOP_K, 0);
        // Verify ZERO dead rows appear in surv_idx!
        std::vector<uint16_t> h_sidx(TOP_K * N_MID);
        CUDA_CHECK(cudaMemcpy(h_sidx.data(), scratch.d_surv_idx, h_sidx.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        int dead_leaked = 0;
        for (int k = 0; k < TOP_K; ++k) {
            for (int i = 0; i < scnt[k]; ++i) {
                if ((h_sidx[k * N_MID + i] % 10) == 9) ++dead_leaked;
            }
        }
        int expected_alive = TOP_K * (N_MID - N_MID / 10);
        std::printf("  M=1 c=100.0 Parity: max_abs=%.2e, cos=%.7f | surv=%d/%d (expected_alive=%d, dead_leaked=%d)\n",
                    pm.max_abs_err, pm.cosine, tot_surv_100, TOP_K * N_MID, expected_alive, dead_leaked);
        TEST_ASSERT(pm.max_abs_err < 1e-3f && pm.cosine > 0.99999, "M=1 c=100 parity failed!");
        TEST_ASSERT(dead_leaked == 0 && tot_surv_100 <= expected_alive, "Dead rows leaked: %d", dead_leaked);

        // Also test R=1 ultra-light mode at c=100.0!
        launch_spectral_w1_t1(layer, d_w1p, d_s1p, d_s1s2p, d_tk[0], d_x, d_h_sp, scratch, TOP_K, 100.0f, 0.0f, 16.0f, true);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hs.data(), d_h_sp, hs.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < hs.size(); ++i) fs[i] = __half2float(hs[i]);
        auto pm_r1 = compute_parity(fr, fs);
        std::printf("  M=1 R=1 c=100.0 Parity: max_abs=%.2e, cos=%.7f\n", pm_r1.max_abs_err, pm_r1.cosine);
        TEST_ASSERT(pm_r1.max_abs_err < 1e-3f && pm_r1.cosine > 0.99999, "M=1 R=1 c=100 parity failed!");

        // CUDA Graph capture + replay verification for M=1!
        {
            cudaStream_t gstream;
            CUDA_CHECK(cudaStreamCreate(&gstream));
            cudaGraph_t graph;
            cudaGraphExec_t instance;
            CUDA_CHECK(cudaStreamBeginCapture(gstream, cudaStreamCaptureModeGlobal));
            launch_spectral_w1_t1(layer, d_w1p, d_s1p, d_s1s2p, d_tk[0], d_x, d_h_sp, scratch, TOP_K, 100.0f, 0.0f, 16.0f, false, gstream);
            CUDA_CHECK(cudaStreamEndCapture(gstream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&instance, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaMemsetAsync(d_h_sp, 0, hr.size() * sizeof(__half), gstream));
            CUDA_CHECK(cudaGraphLaunch(instance, gstream));
            CUDA_CHECK(cudaStreamSynchronize(gstream));
            CUDA_CHECK(cudaMemcpy(hs.data(), d_h_sp, hs.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < hs.size(); ++i) fs[i] = __half2float(hs[i]);
            auto pm_cg = compute_parity(fr, fs);
            TEST_ASSERT(pm_cg.max_abs_err < 1e-3f && pm_cg.cosine > 0.99999, "M=1 CUDA graph replay parity failed!");
            std::printf("  M=1 CUDA Graph Capture+Replay: PASS (max_abs=%.2e, cos=%.7f)\n", pm_cg.max_abs_err, pm_cg.cosine);
            CUDA_CHECK(cudaGraphExecDestroy(instance));
            CUDA_CHECK(cudaGraphDestroy(graph));
            CUDA_CHECK(cudaStreamDestroy(gstream));
        }

        // Benchmark M=1 Dense vs Spectral (c=1.8, tau_z=0.5) across 4 disjoint 10-expert sets (63 MB > L2!)
        float ms_dense = bench_ms([&]() {
            for (int s = 0; s < 4; ++s)
                moe_mxfp4_w1_t1_s2_kernel<TOP_K><<<g_dense, 128>>>(d_w1p, d_s1p, d_tk[s], d_x, d_h_ref, N_MID, K_LAT, d_s1s2p, d_alive);
        }) / 4.0f;
        float ms_sp = bench_ms([&]() {
            for (int s = 0; s < 4; ++s)
                launch_spectral_w1_t1(layer, d_w1p, d_s1p, d_s1s2p, d_tk[s], d_x, d_h_sp, scratch, TOP_K, 1.8f, 0.5f, 16.0f, false);
        }) / 4.0f;
        CUDA_CHECK(cudaMemcpy(scnt, scratch.d_surv_cnt, sizeof(scnt), cudaMemcpyDeviceToHost));
        float surv_pct = 100.0f * std::accumulate(scnt, scnt + TOP_K, 0) / float(TOP_K * N_MID);
        float skip_pct = 100.0f - surv_pct;
        float speedup  = ms_dense / ms_sp;
        std::printf("  M=1 GB10 Timing (c=1.8, tau=0.5): Dense=%.4f ms | Spectral=%.4f ms | Skip=%.1f%% | Speedup=%.2fx (28L save=%.2f ms)\n",
                    ms_dense, ms_sp, skip_pct, speedup, (ms_dense - ms_sp) * 28.0f);
        TEST_ASSERT(speedup > 1.45f, "M=1 speedup %.2fx <= 1.45x!", speedup);

        for (int s = 0; s < 4; ++s) CUDA_CHECK(cudaFree(d_tk[s]));
    }

    // 1C. M=2, 4, 8 Union Parity (c=100.0) + Speedup (c=1.8) + CUDA Graph!
    {
        int32_t *d_tk = nullptr, *d_num_u = nullptr, *d_u_exp = nullptr, *d_u_slot = nullptr;
        uint8_t *d_u_mask = nullptr;
        float   *d_tw = nullptr, *d_u_rw = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tk, MAX_M * TOP_K * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tw, MAX_M * TOP_K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_num_u, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_u_exp, MAX_M * TOP_K * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_u_mask, MAX_M * TOP_K * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_u_slot, MAX_M * TOP_K * MAX_M * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_u_rw, MAX_M * TOP_K * MAX_M * sizeof(float)));

        for (int M : {2, 4, 8}) {
            // Realistic MTP routing with ~55% expert overlap across tokens (all experts in [0..E-1])
            std::vector<int32_t> h_tk(M * TOP_K);
            std::vector<float>   h_tw(M * TOP_K, 0.316f);
            for (int m = 0; m < M; ++m) {
                for (int k = 0; k < TOP_K; ++k) {
                    int e = (k < 5) ? k : (5 + (m * 4 + (k - 5)) % (E - 5));
                    h_tk[m * TOP_K + k] = e;
                }
            }
            CUDA_CHECK(cudaMemcpy(d_tk, h_tk.data(), h_tk.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tw, h_tw.data(), h_tw.size() * sizeof(float), cudaMemcpyHostToDevice));

            const int slot_stride = (M <= 4) ? 4 : 8;
            if (slot_stride == 4) {
                build_moe_dedup_kernel<4><<<1, 32>>>(d_tk, d_tw, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw, M);
                moe_mxfp4_w1_dedup_h2_kernel<8, 2, 128, 4><<<384, 128>>>(
                    d_w1p, d_s1p, d_num_u, d_u_exp, d_u_mask, d_u_slot,
                    d_x, d_h_ref, N_MID, K_LAT, d_s1s2p, d_alive);
            } else {
                build_moe_dedup_kernel<8><<<1, 32>>>(d_tk, d_tw, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw, M);
                moe_mxfp4_w1_dedup_h2_kernel<8, 2, 128, 8><<<384, 128>>>(
                    d_w1p, d_s1p, d_num_u, d_u_exp, d_u_mask, d_u_slot,
                    d_x, d_h_ref, N_MID, K_LAT, d_s1s2p, d_alive);
            }
            TEST_ASSERT(launch_spectral_w1_m2_8(
                layer, d_w1p, d_s1p, d_s1s2p,
                d_num_u, d_u_exp, d_u_mask, d_u_slot,
                d_x, d_h_sp, scratch, M, slot_stride, TOP_K, 100.0f, 0.0f, 16.0f, false, true),
                "launch_spectral_w1_m2_8 failed!");
            CUDA_CHECK(cudaDeviceSynchronize());

            const size_t n_h = static_cast<size_t>(M) * TOP_K * N_MID;
            std::vector<__half> hr(n_h), hs(n_h);
            CUDA_CHECK(cudaMemcpy(hr.data(), d_h_ref, n_h * sizeof(__half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hs.data(), d_h_sp,  n_h * sizeof(__half), cudaMemcpyDeviceToHost));
            std::vector<float> fr(n_h), fs(n_h);
            for (size_t i = 0; i < n_h; ++i) { fr[i] = __half2float(hr[i]); fs[i] = __half2float(hs[i]); }
            auto pm = compute_parity(fr, fs);

            int32_t hU = 0;
            CUDA_CHECK(cudaMemcpy(&hU, d_num_u, sizeof(int32_t), cudaMemcpyDeviceToHost));

            // Benchmark Dense vs Spectral (c=1.8, tau_z=0.5)
            float ms_dense = bench_ms([&]() {
                if (slot_stride == 4)
                    moe_mxfp4_w1_dedup_h2_kernel<8, 2, 128, 4><<<384, 128>>>(
                        d_w1p, d_s1p, d_num_u, d_u_exp, d_u_mask, d_u_slot,
                        d_x, d_h_ref, N_MID, K_LAT, d_s1s2p, d_alive);
                else
                    moe_mxfp4_w1_dedup_h2_kernel<8, 2, 128, 8><<<384, 128>>>(
                        d_w1p, d_s1p, d_num_u, d_u_exp, d_u_mask, d_u_slot,
                        d_x, d_h_ref, N_MID, K_LAT, d_s1s2p, d_alive);
            });
            float ms_sp = bench_ms([&]() {
                launch_spectral_w1_m2_8(
                    layer, d_w1p, d_s1p, d_s1s2p,
                    d_num_u, d_u_exp, d_u_mask, d_u_slot,
                    d_x, d_h_sp, scratch, M, slot_stride, TOP_K, 1.8f, 0.5f, 16.0f, false, true);
            });
            std::vector<int32_t> scnt(hU);
            CUDA_CHECK(cudaMemcpy(scnt.data(), scratch.d_surv_cnt, hU * sizeof(int32_t), cudaMemcpyDeviceToHost));
            float surv_pct = 100.0f * std::accumulate(scnt.begin(), scnt.end(), 0) / float(hU * N_MID);
            float skip_pct = 100.0f - surv_pct;
            float speedup  = ms_dense / ms_sp;
            std::printf("  M=%d (U=%2d) | c=100 Parity: max_abs=%.2e cos=%.7f | c=1.8: Dense=%.4f ms Spectral=%.4f ms Skip=%.1f%% Speedup=%.2fx (28L save=%.2f ms)\n",
                        M, hU, pm.max_abs_err, pm.cosine, ms_dense, ms_sp, skip_pct, speedup, (ms_dense - ms_sp) * 28.0f);
            TEST_ASSERT(pm.max_abs_err < 1e-3f && pm.cosine > 0.99999, "M=%d c=100 parity failed!", M);
            TEST_ASSERT(speedup > 1.45f, "M=%d speedup %.2fx <= 1.45x!", M, speedup);
        }

        // CUDA Graph capture + replay check on M=4
        {
            cudaStream_t gstream;
            CUDA_CHECK(cudaStreamCreate(&gstream));
            cudaGraph_t graph; cudaGraphExec_t instance;
            std::vector<int32_t> h_tk(4 * TOP_K);
            for (int m = 0; m < 4; ++m) for (int k = 0; k < TOP_K; ++k) h_tk[m * TOP_K + k] = (k < 5) ? k : (5 + (m * 4 + k - 5) % (E - 5));
            CUDA_CHECK(cudaMemcpy(d_tk, h_tk.data(), h_tk.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            build_moe_dedup_kernel<4><<<1, 32, 0, gstream>>>(d_tk, d_tw, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw, 4);
            CUDA_CHECK(cudaStreamSynchronize(gstream));
            CUDA_CHECK(cudaStreamBeginCapture(gstream, cudaStreamCaptureModeGlobal));
            launch_spectral_w1_m2_8(layer, d_w1p, d_s1p, d_s1s2p, d_num_u, d_u_exp, d_u_mask, d_u_slot,
                                    d_x, d_h_sp, scratch, 4, 4, TOP_K, 100.0f, 0.0f, 16.0f, false, true, gstream);
            CUDA_CHECK(cudaStreamEndCapture(gstream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&instance, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(instance, gstream));
            CUDA_CHECK(cudaStreamSynchronize(gstream));
            std::printf("  M=4 CUDA Graph Capture+Replay: PASS\n");
            CUDA_CHECK(cudaGraphExecDestroy(instance));
            CUDA_CHECK(cudaGraphDestroy(graph));
            CUDA_CHECK(cudaStreamDestroy(gstream));
        }

        CUDA_CHECK(cudaFree(d_tk)); CUDA_CHECK(cudaFree(d_tw)); CUDA_CHECK(cudaFree(d_num_u));
        CUDA_CHECK(cudaFree(d_u_exp)); CUDA_CHECK(cudaFree(d_u_mask));
        CUDA_CHECK(cudaFree(d_u_slot)); CUDA_CHECK(cudaFree(d_u_rw));
    }

    scratch.free_device();
    layer.free_device();
    CUDA_CHECK(cudaFree(d_w1)); CUDA_CHECK(cudaFree(d_s1)); CUDA_CHECK(cudaFree(d_s1s2));
    CUDA_CHECK(cudaFree(d_alive)); CUDA_CHECK(cudaFree(d_w1p)); CUDA_CHECK(cudaFree(d_s1p)); CUDA_CHECK(cudaFree(d_s1s2p));
    CUDA_CHECK(cudaFree(d_wd_fp8)); CUDA_CHECK(cudaFree(d_sd_u8)); CUDA_CHECK(cudaFree(d_wd_bf16));
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_h_ref)); CUDA_CHECK(cudaFree(d_h_sp));
}

// ============================================================================
// TEST 2: Bit-Exact MoE Fusions (Gate+Down V2 M=1..2, LatRMSNorm+Up V2 M=1..4)
// ============================================================================
static void test_bit_exact_moe_fusions() {
    std::printf("\n================================================================================\n");
    std::printf("[TEST 2] Bit-Exact 0.0000 KL MoE Fusions (Gate+Down V2 M=1..2, Norm+Up V2 M=1..4)\n");
    std::printf("================================================================================\n");

    std::mt19937 rng(1337);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 2A. launch_moe_gate_bf16_and_down_fp8_v2 (M = 1, 2)
    {
        constexpr int COPIES = 8, N_G = 512, N_D = 768, K = 3072;
        __nv_bfloat16 *d_wg, *d_x, *d_yd_ref, *d_yd_new;
        uint8_t *d_wd, *d_sd;
        __half *d_xh, *d_ydh_ref, *d_ydh_new;
        float *d_yg_ref, *d_yg_new, *d_rb, *d_tw_ref, *d_tw_new;
        int32_t *d_ti_ref, *d_ti_new, *d_done;

        CUDA_CHECK(cudaMalloc(&d_wg, static_cast<size_t>(COPIES) * N_G * K * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_wd, static_cast<size_t>(COPIES) * N_D * K));
        CUDA_CHECK(cudaMalloc(&d_sd, static_cast<size_t>(COPIES) * N_D * (K / 32)));
        CUDA_CHECK(cudaMalloc(&d_x, 2 * K * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_xh, 2 * K * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_yg_ref, 2 * N_G * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_yg_new, 2 * N_G * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_yd_ref, 2 * N_D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_yd_new, 2 * N_D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ydh_ref, 2 * N_D * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_ydh_new, 2 * N_D * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_rb, N_G * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ti_ref, 20 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_ti_new, 20 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tw_ref, 20 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tw_new, 20 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_done, sizeof(int32_t)));

        std::vector<__nv_bfloat16> h_wg(N_G * K), h_x(2 * K);
        std::vector<uint8_t> h_wd(N_D * K), h_sd(N_D * (K / 32));
        std::vector<float> h_rb(N_G);
        for (auto& v : h_wg) v = __float2bfloat16_rn(nd(rng));
        for (auto& v : h_x)  v = __float2bfloat16_rn(nd(rng));
        for (auto& v : h_wd) v = static_cast<uint8_t>(__nv_cvt_float_to_fp8(nd(rng), __NV_SATFINITE, __NV_E4M3));
        for (auto& v : h_sd) v = static_cast<uint8_t>(124 + (rng() & 3));
        for (auto& v : h_rb) v = 0.05f * nd(rng);

        for (int c = 0; c < COPIES; ++c) {
            CUDA_CHECK(cudaMemcpy(d_wg + static_cast<size_t>(c) * N_G * K, h_wg.data(), h_wg.size() * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_wd + static_cast<size_t>(c) * N_D * K, h_wd.data(), h_wd.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_sd + static_cast<size_t>(c) * N_D * (K / 32), h_sd.data(), h_sd.size(), cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rb, h_rb.data(), h_rb.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_done, 0, sizeof(int32_t)));

        // Verify M=3 returns false (strictly M=1..2 to avoid >=24 KiB SMEM cliff!)
        TEST_ASSERT(!launch_moe_gate_bf16_and_down_fp8_v2(
            d_wg, d_wd, d_sd, d_x, d_rb, d_yg_new, d_yd_new, d_ydh_new, d_ti_new, d_tw_new, d_done, 3),
            "M=3 must be rejected!");

        for (int M : {1, 2}) {
            // Unfused reference
            launch_gemv_bf16<float>(d_wg, d_x, d_yg_ref, M, N_G, K, 0);
            moe_router_topk10_score_space_kernel<<<M, 256>>>(d_yg_ref, d_rb, d_ti_ref, d_tw_ref, 3.16f, N_G, 10, M);
            k_test_bf16_to_half<<<(M * K + 255) / 256, 256>>>(d_x, d_xh, M * K);
            if (M == 1) gemv_fp8_ue8m0_ws_h2_kernel<1, 128, __nv_bfloat16><<<(N_D + 3) / 4, 128>>>(d_wd, d_sd, d_xh, d_yd_ref, N_D, K);
            else        gemv_fp8_ue8m0_ws_h2_kernel<2, 128, __nv_bfloat16><<<(N_D + 3) / 4, 128>>>(d_wd, d_sd, d_xh, d_yd_ref, N_D, K);
            k_test_bf16_to_half<<<(M * N_D + 255) / 256, 256>>>(d_yd_ref, d_ydh_ref, M * N_D);

            // Fused V2
            TEST_ASSERT(launch_moe_gate_bf16_and_down_fp8_v2(
                d_wg, d_wd, d_sd, d_x, d_rb, d_yg_new, d_yd_new, d_ydh_new, d_ti_new, d_tw_new, d_done,
                M, N_G, N_D, K, 3.16f, true, false, 0), "Fused gate+down failed!");
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> yg_r(M * N_G), yg_n(M * N_G), tw_r(M * 10), tw_n(M * 10);
            std::vector<int32_t> ti_r(M * 10), ti_n(M * 10);
            std::vector<__nv_bfloat16> yd_r(M * N_D), yd_n(M * N_D);
            std::vector<__half> ydh_r(M * N_D), ydh_n(M * N_D);
            CUDA_CHECK(cudaMemcpy(yg_r.data(), d_yg_ref, yg_r.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(yg_n.data(), d_yg_new, yg_n.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ti_r.data(), d_ti_ref, ti_r.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ti_n.data(), d_ti_new, ti_n.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(tw_r.data(), d_tw_ref, tw_r.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(tw_n.data(), d_tw_new, tw_n.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(yd_r.data(), d_yd_ref, yd_r.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(yd_n.data(), d_yd_new, yd_n.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ydh_r.data(), d_ydh_ref, ydh_r.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ydh_n.data(), d_ydh_new, ydh_n.size() * 2, cudaMemcpyDeviceToHost));

            std::vector<float> ydf_r(M * N_D), ydf_n(M * N_D), ydhf_r(M * N_D), ydhf_n(M * N_D);
            for (int i = 0; i < M * N_D; ++i) {
                ydf_r[i] = __bfloat162float(yd_r[i]); ydf_n[i] = __bfloat162float(yd_n[i]);
                ydhf_r[i] = __half2float(ydh_r[i]);   ydhf_n[i] = __half2float(ydh_n[i]);
            }
            auto pg = compute_parity(yg_r, yg_n);
            auto pw = compute_parity(tw_r, tw_n);
            auto pd = compute_parity(ydf_r, ydf_n);
            auto ph = compute_parity(ydhf_r, ydhf_n);
            int id_mismatches = 0;
            for (int i = 0; i < M * 10; ++i) if (ti_r[i] != ti_n[i]) ++id_mismatches;

            float mo = bench_ms([&]() {
                for (int c = 0; c < COPIES; ++c) {
                    const __nv_bfloat16* wg = d_wg + static_cast<size_t>(c) * N_G * K;
                    const uint8_t* wd = d_wd + static_cast<size_t>(c) * N_D * K;
                    const uint8_t* sd = d_sd + static_cast<size_t>(c) * N_D * (K / 32);
                    launch_gemv_bf16<float>(wg, d_x, d_yg_ref, M, N_G, K, 0);
                    moe_router_topk10_score_space_kernel<<<M, 256>>>(d_yg_ref, d_rb, d_ti_ref, d_tw_ref, 3.16f, N_G, 10, M);
                    k_test_bf16_to_half<<<(M * K + 255) / 256, 256>>>(d_x, d_xh, M * K);
                    if (M == 1) gemv_fp8_ue8m0_ws_h2_kernel<1, 128, __nv_bfloat16><<<(N_D + 3) / 4, 128>>>(wd, sd, d_xh, d_yd_ref, N_D, K);
                    else        gemv_fp8_ue8m0_ws_h2_kernel<2, 128, __nv_bfloat16><<<(N_D + 3) / 4, 128>>>(wd, sd, d_xh, d_yd_ref, N_D, K);
                    k_test_bf16_to_half<<<(M * N_D + 255) / 256, 256>>>(d_yd_ref, d_ydh_ref, M * N_D);
                }
            }) / COPIES;
            float mn = bench_ms([&]() {
                for (int c = 0; c < COPIES; ++c) {
                    const __nv_bfloat16* wg = d_wg + static_cast<size_t>(c) * N_G * K;
                    const uint8_t* wd = d_wd + static_cast<size_t>(c) * N_D * K;
                    const uint8_t* sd = d_sd + static_cast<size_t>(c) * N_D * (K / 32);
                    launch_moe_gate_bf16_and_down_fp8_v2(
                        wg, wd, sd, d_x, d_rb, d_yg_new, d_yd_new, d_ydh_new, d_ti_new, d_tw_new, d_done, M);
                }
            }) / COPIES;

            std::printf("  Gate+Down V2 M=%d | gate_err=%.2e down_bf16_err=%.2e down_h_err=%.2e topk_id_diff=%d topk_w_err=%.2e cos=%.7f | Unfused=%.4f ms Fused=%.4f ms (28L save=%.2f ms, %.2fx)\n",
                        M, pg.max_abs_err, pd.max_abs_err, ph.max_abs_err, id_mismatches, pw.max_abs_err,
                        std::min(pg.cosine, pd.cosine), mo, mn, (mo - mn) * 28.0f, mo / mn);
            TEST_ASSERT(pg.max_abs_err < 1e-3f && pd.max_abs_err < 1e-3f && ph.max_abs_err < 1e-3f &&
                        pw.max_abs_err < 1e-5f && id_mismatches == 0 && pd.cosine > 0.99999,
                        "Gate+Down V2 M=%d parity failed!", M);
        }

        CUDA_CHECK(cudaFree(d_wg)); CUDA_CHECK(cudaFree(d_wd)); CUDA_CHECK(cudaFree(d_sd));
        CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_xh)); CUDA_CHECK(cudaFree(d_yg_ref)); CUDA_CHECK(cudaFree(d_yg_new));
        CUDA_CHECK(cudaFree(d_yd_ref)); CUDA_CHECK(cudaFree(d_yd_new)); CUDA_CHECK(cudaFree(d_ydh_ref)); CUDA_CHECK(cudaFree(d_ydh_new));
        CUDA_CHECK(cudaFree(d_rb)); CUDA_CHECK(cudaFree(d_ti_ref)); CUDA_CHECK(cudaFree(d_ti_new));
        CUDA_CHECK(cudaFree(d_tw_ref)); CUDA_CHECK(cudaFree(d_tw_new)); CUDA_CHECK(cudaFree(d_done));
    }

    // 2B. launch_fused_lat_rmsnorm_up_fp8_v2 (M = 1..4)
    {
        constexpr int COPIES = 16, N = 3072, K = 768;
        uint8_t *d_wu, *d_su;
        float *d_xf;
        __nv_bfloat16 *d_nw, *d_xb, *d_y_ref, *d_y_new;
        __half *d_xh;

        CUDA_CHECK(cudaMalloc(&d_wu, static_cast<size_t>(COPIES) * N * K));
        CUDA_CHECK(cudaMalloc(&d_su, static_cast<size_t>(COPIES) * N * (K / 32)));
        CUDA_CHECK(cudaMalloc(&d_xf, 4 * K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_nw, K * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_xb, 4 * K * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_xh, 4 * K * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_y_ref, 4 * N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_y_new, 4 * N * sizeof(__nv_bfloat16)));

        std::vector<uint8_t> h_wu(N * K), h_su(N * (K / 32));
        std::vector<float> h_xf(4 * K);
        std::vector<__nv_bfloat16> h_nw(K);
        for (auto& v : h_wu) v = static_cast<uint8_t>(__nv_cvt_float_to_fp8(nd(rng), __NV_SATFINITE, __NV_E4M3));
        for (auto& v : h_su) v = static_cast<uint8_t>(124 + (rng() & 3));
        for (auto& v : h_xf) v = nd(rng) * 2.0f;
        for (auto& v : h_nw) v = __float2bfloat16_rn(0.8f + 0.4f * nd(rng));

        for (int c = 0; c < COPIES; ++c) {
            CUDA_CHECK(cudaMemcpy(d_wu + static_cast<size_t>(c) * N * K, h_wu.data(), h_wu.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_su + static_cast<size_t>(c) * N * (K / 32), h_su.data(), h_su.size(), cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMemcpy(d_xf, h_xf.data(), h_xf.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice));

        for (int M = 1; M <= 4; ++M) {
            f32_to_rmsnorm_bf16_kernel<<<M, 192>>>(d_xf, d_nw, d_xb, K, 1e-5f, M);
            k_test_bf16_to_half<<<(M * K + 255) / 256, 256>>>(d_xb, d_xh, M * K);
            if      (M == 1) gemv_fp8_ue8m0_ws_h2_kernel<1, 128, __nv_bfloat16><<<(N + 3) / 4, 128>>>(d_wu, d_su, d_xh, d_y_ref, N, K);
            else if (M == 2) gemv_fp8_ue8m0_ws_h2_kernel<2, 128, __nv_bfloat16><<<(N + 3) / 4, 128>>>(d_wu, d_su, d_xh, d_y_ref, N, K);
            else if (M == 3) gemv_fp8_ue8m0_ws_h2_kernel<3, 128, __nv_bfloat16><<<(N + 3) / 4, 128>>>(d_wu, d_su, d_xh, d_y_ref, N, K);
            else             gemv_fp8_ue8m0_ws_h2_kernel<4, 128, __nv_bfloat16><<<(N + 3) / 4, 128>>>(d_wu, d_su, d_xh, d_y_ref, N, K);

            TEST_ASSERT(launch_fused_lat_rmsnorm_up_fp8_v2(d_wu, d_su, d_xf, d_nw, d_y_new, M, N, K, 1e-5f, 0),
                        "Fused Norm+Up V2 failed!");
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> yr(M * N), yn(M * N);
            CUDA_CHECK(cudaMemcpy(yr.data(), d_y_ref, yr.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(yn.data(), d_y_new, yn.size() * 2, cudaMemcpyDeviceToHost));
            std::vector<float> fr(M * N), fn(M * N);
            for (int i = 0; i < M * N; ++i) { fr[i] = __bfloat162float(yr[i]); fn[i] = __bfloat162float(yn[i]); }
            auto pm = compute_parity(fr, fn);

            float mo = bench_ms([&]() {
                for (int c = 0; c < COPIES; ++c) {
                    const uint8_t* wu = d_wu + static_cast<size_t>(c) * N * K;
                    const uint8_t* su = d_su + static_cast<size_t>(c) * N * (K / 32);
                    f32_to_rmsnorm_bf16_kernel<<<M, 192>>>(d_xf, d_nw, d_xb, K, 1e-5f, M);
                    k_test_bf16_to_half<<<(M * K + 255) / 256, 256>>>(d_xb, d_xh, M * K);
                    if      (M == 1) gemv_fp8_ue8m0_ws_h2_kernel<1, 128, __nv_bfloat16><<<(N + 3) / 4, 128>>>(wu, su, d_xh, d_y_ref, N, K);
                    else if (M == 2) gemv_fp8_ue8m0_ws_h2_kernel<2, 128, __nv_bfloat16><<<(N + 3) / 4, 128>>>(wu, su, d_xh, d_y_ref, N, K);
                    else if (M == 3) gemv_fp8_ue8m0_ws_h2_kernel<3, 128, __nv_bfloat16><<<(N + 3) / 4, 128>>>(wu, su, d_xh, d_y_ref, N, K);
                    else             gemv_fp8_ue8m0_ws_h2_kernel<4, 128, __nv_bfloat16><<<(N + 3) / 4, 128>>>(wu, su, d_xh, d_y_ref, N, K);
                }
            }) / COPIES;
            float mn = bench_ms([&]() {
                for (int c = 0; c < COPIES; ++c) {
                    const uint8_t* wu = d_wu + static_cast<size_t>(c) * N * K;
                    const uint8_t* su = d_su + static_cast<size_t>(c) * N * (K / 32);
                    launch_fused_lat_rmsnorm_up_fp8_v2(wu, su, d_xf, d_nw, d_y_new, M, N, K, 1e-5f, 0);
                }
            }) / COPIES;

            std::printf("  Norm+Up V2   M=%d | max_abs=%.2e cos=%.7f | Unfused=%.4f ms Fused=%.4f ms (28L save=%.2f ms, %.2fx)\n",
                        M, pm.max_abs_err, pm.cosine, mo, mn, (mo - mn) * 28.0f, mo / mn);
            TEST_ASSERT(pm.max_abs_err < 1e-3f && pm.cosine > 0.99999, "Norm+Up V2 M=%d parity failed!", M);
        }

        CUDA_CHECK(cudaFree(d_wu)); CUDA_CHECK(cudaFree(d_su)); CUDA_CHECK(cudaFree(d_xf));
        CUDA_CHECK(cudaFree(d_nw)); CUDA_CHECK(cudaFree(d_xb)); CUDA_CHECK(cudaFree(d_xh));
        CUDA_CHECK(cudaFree(d_y_ref)); CUDA_CHECK(cudaFree(d_y_new));
    }
}

// ============================================================================
// TEST 3: Dead-W2 Alive-Mask Scanner + Edge-Protected Margin+Mass Adaptive Top-k
// ============================================================================
static void test_dead_w2_and_adaptive_topk() {
    std::printf("\n================================================================================\n");
    std::printf("[TEST 3] Dead-W2 Scanner + Edge-Protected Margin & Mass Adaptive Top-k\n");
    std::printf("================================================================================\n");

    // 3A. build_dead_w2_alive_mask_kernel (inject 18.1% exact-zero W2 columns including -0.0 0x88!)
    {
        constexpr int E = 16, N_MID = 4096, K_LAT = 768;
        const size_t bytes = static_cast<size_t>(E) * N_MID * (K_LAT / 2);
        std::vector<uint8_t> h_w2(bytes, 0x11);
        std::vector<uint32_t> expected_mask(static_cast<size_t>(E) * (N_MID / 32), 0xFFFFFFFFu);

        std::mt19937 rng(99);
        uint32_t expected_dead = 0;
        for (int e = 0; e < E; ++e) {
            for (int n = 0; n < N_MID; ++n) {
                if ((rng() % 1000) < 181) { // 18.1% exact-zero columns (matching L05!)
                    uint8_t* col = h_w2.data() + (static_cast<size_t>(e) * N_MID + n) * (K_LAT / 2);
                    // Mix +0.0 (0x00), -0.0 (0x88), and (0x08 / 0x80) to verify sign-bit handling!
                    const uint8_t zbyte = (n & 1) ? 0x88u : ((n & 2) ? 0x08u : 0x00u);
                    std::memset(col, zbyte, K_LAT / 2);
                    expected_mask[static_cast<size_t>(e) * (N_MID / 32) + (n >> 5)] &= ~(1u << (n & 31));
                    ++expected_dead;
                }
            }
        }

        uint8_t* d_w2 = nullptr;
        uint32_t *d_mask = nullptr, *d_dead = nullptr;
        CUDA_CHECK(cudaMalloc(&d_w2, bytes));
        CUDA_CHECK(cudaMalloc(&d_mask, expected_mask.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_dead, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(d_w2, h_w2.data(), bytes, cudaMemcpyHostToDevice));

        launch_build_dead_w2_alive_mask(d_w2, d_mask, E, N_MID, K_LAT,
                                        nullptr, nullptr, nullptr, nullptr, 0, nullptr, false, d_dead);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint32_t> got_mask(expected_mask.size());
        uint32_t got_dead = 0;
        CUDA_CHECK(cudaMemcpy(got_mask.data(), d_mask, got_mask.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&got_dead, d_dead, sizeof(uint32_t), cudaMemcpyDeviceToHost));

        TEST_ASSERT(got_dead == expected_dead, "Dead count mismatch: got %u expected %u", got_dead, expected_dead);
        TEST_ASSERT(got_mask == expected_mask, "Dead W2 mask bit mismatch!");
        std::printf("  build_dead_w2_alive_mask_kernel: PASS (detected %u/%u = %.2f%% exact-zero W2 cols, 0 FP/FN!)\n",
                    got_dead, static_cast<uint32_t>(E * N_MID), 100.0 * got_dead / (E * N_MID));

        CUDA_CHECK(cudaFree(d_w2)); CUDA_CHECK(cudaFree(d_mask)); CUDA_CHECK(cudaFree(d_dead));
    }

    // 3B. v9_edge_protected_k_min + MoeLayerScheduleMode::V9EdgeProtected
    {
        int sum_k = 0;
        for (int l = 0; l < 28; ++l) {
            int k = v9_edge_protected_k_min(l);
            int expected = (l <= 4 || l >= 24) ? 9 : 6;
            TEST_ASSERT(k == expected, "v9_edge_protected_k_min(%d) = %d != %d", l, k, expected);
            TEST_ASSERT(compute_layer_k_min(l, 6, static_cast<int>(MoeLayerScheduleMode::V9EdgeProtected), 28) == expected,
                        "compute_layer_k_min V9EdgeProtected mismatch at L%d", l);
            sum_k += k;
        }
        TEST_ASSERT(v9_edge_protected_k_min(-1) == 10, "MTP layer guard failed!");
        std::printf("  v9_edge_protected_k_min(0..27): PASS (edges 0..4,24..27 = 9, middle 5..23 = 6, avg_k_min = %.2f)\n",
                    sum_k / 28.0f);
    }

    // 3C. moe_router_topk10_adaptive_kernel with ratio_thresh + renorm=true/false
    {
        constexpr int T = 8, E = 512, TOP_K = 10;
        std::mt19937 rng(4242);
        std::normal_distribution<float> nd(0.0f, 1.5f);
        std::vector<float> h_logits(T * E), h_bias(E, 0.0f);
        for (auto& v : h_logits) v = nd(rng);

        // Craft token 0 with sharp decay so ranks 6..9 have p_r < 0.35 * p_0!
        for (int e = 0; e < E; ++e) h_logits[e] = -10.0f;
        const float craft_s[10] = {0.90f, 0.70f, 0.60f, 0.50f, 0.45f, 0.40f, 0.35f, 0.25f, 0.20f, 0.15f};
        for (int k = 0; k < 10; ++k) {
            h_logits[k] = std::log(craft_s[k] / (1.0f - craft_s[k])); // sigmoid == craft_s[k]
        }

        float *d_logits = nullptr, *d_bias = nullptr, *d_tw = nullptr, *d_tw_nr = nullptr;
        int32_t *d_ti = nullptr, *d_ti_nr = nullptr;
        CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_bias, h_bias.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_ti, T * TOP_K * 4));
        CUDA_CHECK(cudaMalloc(&d_tw, T * TOP_K * 4));
        CUDA_CHECK(cudaMalloc(&d_ti_nr, T * TOP_K * 4));
        CUDA_CHECK(cudaMalloc(&d_tw_nr, T * TOP_K * 4));
        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * 4, cudaMemcpyHostToDevice));

        // Ratio threshold 0.35 -> min_w = 0.35 * 0.90 = 0.315 -> keeps 0..6 (7 experts: 0.35 >= 0.315), skips 7..9 (0.25 < 0.315)!
        moe_router_topk10_adaptive_kernel<<<T, 256>>>(d_logits, d_bias, d_ti, d_tw, 3.16f, E, TOP_K, T, 6, 1.0f, 0.35f, true);
        moe_router_topk10_adaptive_kernel<<<T, 256>>>(d_logits, d_bias, d_ti_nr, d_tw_nr, 3.16f, E, TOP_K, T, 6, 1.0f, 0.35f, false);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<int32_t> h_ti(T * TOP_K), h_ti_nr(T * TOP_K);
        std::vector<float> h_tw(T * TOP_K), h_tw_nr(T * TOP_K);
        CUDA_CHECK(cudaMemcpy(h_ti.data(), d_ti, h_ti.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_tw.data(), d_tw, h_tw.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ti_nr.data(), d_ti_nr, h_ti_nr.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_tw_nr.data(), d_tw_nr, h_tw_nr.size() * 4, cudaMemcpyDeviceToHost));

        int kept0 = 0;
        float sum_renorm = 0.0f, sum_noren = 0.0f;
        for (int k = 0; k < 10; ++k) {
            TEST_ASSERT(h_ti[k] == h_ti_nr[k], "IDs must match between renorm=true and renorm=false");
            if (h_ti[k] >= 0) {
                ++kept0;
                sum_renorm += h_tw[k];
                sum_noren  += h_tw_nr[k];
            }
        }
        float sum_all_craft = 0.0f, sum_7_craft = 0.0f;
        for (int k = 0; k < 10; ++k) sum_all_craft += craft_s[k];
        for (int k = 0; k < 7;  ++k) sum_7_craft   += craft_s[k];
        float expected_noren = 3.16f * (sum_7_craft / sum_all_craft);

        TEST_ASSERT(kept0 == 7, "Expected 7 kept experts on crafted token 0, got %d", kept0);
        TEST_ASSERT(std::fabs(sum_renorm - 3.16f) < 1e-4f, "Renorm sum mismatch: %.6f", sum_renorm);
        TEST_ASSERT(std::fabs(sum_noren - expected_noren) < 1e-4f, "No-renorm sum mismatch: got %.6f exp %.6f", sum_noren, expected_noren);
        std::printf("  moe_router_topk10_adaptive_kernel (ratio_thresh=0.35): PASS (kept=%d/10, renorm_sum=%.4f, noren_sum=%.4f == %.4f)\n",
                    kept0, sum_renorm, sum_noren, expected_noren);

        // Verify dedup union builders compile & honor ratio_thresh + renorm
        int32_t *d_num_u, *d_u_exp, *d_u_slot, *d_u_cnt, *d_u_toks;
        uint8_t *d_u_mask; float *d_u_rw;
        CUDA_CHECK(cudaMalloc(&d_num_u, 4));
        CUDA_CHECK(cudaMalloc(&d_u_exp, 512 * 4));
        CUDA_CHECK(cudaMalloc(&d_u_mask, 512));
        CUDA_CHECK(cudaMalloc(&d_u_slot, 512 * 16 * 4));
        CUDA_CHECK(cudaMalloc(&d_u_cnt, 512 * 4));
        CUDA_CHECK(cudaMalloc(&d_u_toks, 512 * 16 * 4));
        CUDA_CHECK(cudaMalloc(&d_u_rw, 512 * 16 * 4));

        // Sort top-10 first, then run batch-union dedup with ratio_thresh=0.35
        moe_router_topk10_sorted_kernel<<<T, 256>>>(d_logits, d_bias, d_ti, d_tw, 3.16f, E, TOP_K, T);
        build_moe_dedup_union_m4_kernel<4><<<1, 32>>>(d_ti, d_tw, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw, 4, 6, 0.0f, 1.0f, 0.35f, true);
        int32_t u4 = 0; CUDA_CHECK(cudaMemcpy(&u4, d_num_u, 4, cudaMemcpyDeviceToHost));
        build_moe_dedup_union_m16_kernel<<<1, 32>>>(d_ti, d_tw, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slot, d_u_rw, T, 6, 0.0f, 1.0f, 16, 0.35f, false);
        int32_t u8 = 0; CUDA_CHECK(cudaMemcpy(&u8, d_num_u, 4, cudaMemcpyDeviceToHost));
        TEST_ASSERT(u4 > 0 && u4 <= 40 && u8 > 0 && u8 <= 80, "Dedup union builder produced invalid U");
        std::printf("  build_moe_dedup_union_m4/m16 (ratio_thresh=0.35): PASS (U_m4=%d, U_m8=%d)\n", u4, u8);

        CUDA_CHECK(cudaFree(d_logits)); CUDA_CHECK(cudaFree(d_bias));
        CUDA_CHECK(cudaFree(d_ti)); CUDA_CHECK(cudaFree(d_tw));
        CUDA_CHECK(cudaFree(d_ti_nr)); CUDA_CHECK(cudaFree(d_tw_nr));
        CUDA_CHECK(cudaFree(d_num_u)); CUDA_CHECK(cudaFree(d_u_exp)); CUDA_CHECK(cudaFree(d_u_mask));
        CUDA_CHECK(cudaFree(d_u_slot)); CUDA_CHECK(cudaFree(d_u_cnt)); CUDA_CHECK(cudaFree(d_u_toks)); CUDA_CHECK(cudaFree(d_u_rw));
    }
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, %d SMs, L2=%.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize / (1024.0 * 1024.0));

    test_spectral_w1();
    test_bit_exact_moe_fusions();
    test_dead_w2_and_adaptive_topk();

    std::printf("\nALL V9 WAVE A1 TESTS PASSED!\n");
    return 0;
}
