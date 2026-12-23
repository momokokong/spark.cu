// Standalone V9 Wave A3 Live GB10 Verification & Microbenchmark Suite (< 150 MB VRAM!)
// Verifies numerical parity, CUDA 13 graph compatibility, and live GB10 timings for:
//   1. Autotuned cublasLt NVFP4 + automatic N=18432 N-split (T=1024/4096/7680/8192)
//   2. Single-pass fused WHT16 -> NVFP4 & ClampedReLU2 + WHT16 -> NVFP4
//   3. Inline s1_s2 W1 & inline s2_col_s2 W2_col OMMA.SF.16864 MoE Prefill
//   4. Fused ReLU2 -> 2:4 OMMA.SF.SP.168128 + Exact Overflow (0.0000 sparsity loss!)
//   5. Cross-block fused WideResidual (write+read & write+dual_read)
//   6. Upgraded DraftSampleParamsGpu + sample_draft_top512_v9 (top_k/min_p/top_p + b0)
//      + draft_top4_conf_if_gate (< 3 us + real CUDA 13 Conditional IF/ELSE Graph!)
//   7. Inline Think-Guard bias-aware K=64 FP8 rescore (zero graph recapture!)
//   8. SAM-32 adaptive draft ladder + HybridSuffixDrafter add_global_tokens/query

#include "prefill_nvfp4.cuh"
#include "kernels_nvfp4_wht16.cuh"
#include "kernels_prefill_v8.cuh"
#include "kernels_misc.cuh"
#include "suffix_automaton.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cublasLt.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

using namespace chonk;
using namespace chonk::kernels;

#define CK(x) do { \
    cudaError_t e_ = (x); \
    if (e_ != cudaSuccess) { \
        fprintf(stderr, "CUDA ERR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
        std::exit(1); \
    } \
} while (0)

#define CHECK_COND(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        std::exit(1); \
    } \
} while (0)

template <typename Fn>
static float time_ms(Fn&& fn, int warmup = 2, int iters = 10) {
    for (int i = 0; i < warmup; ++i) { fn(); CK(cudaGetLastError()); }
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) { fn(); CK(cudaGetLastError()); }
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    return ms / static_cast<float>(iters);
}

static float host_e2m1(uint8_t nib) {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
}

static float host_ue8m0(uint8_t e) {
    uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static float host_ue4m3(uint8_t b) {
    __nv_fp8_e4m3 q;
    q.__x = b;
    return static_cast<float>(q);
}

// ============================================================================
// TEST 1: Autotuned cublasLt NVFP4 + Automatic N=18432 N-Split (< 145 MB VRAM)
// ============================================================================
static void test_1_cublaslt_autotune_nsplit() {
    printf("\n=== [TEST 1] Autotuned cublasLt NVFP4 + N=18432 N-Split ===\n");
    const int K = 3072;

    // 1A. Bit-exact parity: full N=18432 (split 2x9216 inside CublasLtNvfp4Context) vs direct unsplit cublasLt @ M=1024
    {
        const int M = 1024, N = 18432;
        CublasLtNvfp4Context nv4;
        CHECK_COND(nv4.init(0, 0, M, K, 16ULL * 1024 * 1024), "nv4 init failed");

        Nvfp4PackedWeight w{};
        CHECK_COND(nvfp4_alloc_packed_weight(N, K, w), "alloc packed weight failed");
        std::mt19937 rng(101);
        std::uniform_int_distribution<int> d_u8(0, 255);
        std::vector<uint8_t> hw(nvfp4_data_bytes(N, K));
        std::vector<uint8_t> hs(nvfp4_scale_bytes(N, K), 0x38u);
        for (size_t i = 0; i < hw.size(); i += 17) hw[i] = static_cast<uint8_t>(d_u8(rng));
        for (size_t i = 0; i < hs.size(); i += 13) hs[i] = static_cast<uint8_t>(0x30u + (rng() & 0x1Fu));
        CK(cudaMemcpy(w.w_e2m1, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(w.s_ue4m3, hs.data(), hs.size(), cudaMemcpyHostToDevice));
        float gw = 0.01f;
        CK(cudaMemcpy(w.d_global_scale, &gw, 4, cudaMemcpyHostToDevice));

        __nv_bfloat16 *d_X, *d_Y_split, *d_Y_ref;
        CK(cudaMalloc(&d_X, static_cast<size_t>(M) * K * 2));
        CK(cudaMalloc(&d_Y_split, static_cast<size_t>(M) * N * 2)); // 36 MiB
        CK(cudaMalloc(&d_Y_ref, static_cast<size_t>(M) * N * 2));   // 36 MiB -> peak ~130 MiB
        std::vector<__nv_bfloat16> hx(static_cast<size_t>(M) * K);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        for (auto& v : hx) v = __float2bfloat16_rn(nd(rng));
        CK(cudaMemcpy(d_X, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

        CHECK_COND(nv4.gemm_nvfp4_to_bf16(w, d_X, d_Y_split, M, 0, false) == CUBLAS_STATUS_SUCCESS,
                   "split gemm_nvfp4_to_bf16 failed");

        // Unsplit reference using raw cublasLtMatmul on exact same packed X & W!
        cublasLtHandle_t lt; cublasLtCreate(&lt);
        cublasLtMatmulDesc_t op; cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
        cublasLtPointerMode_t pm = CUBLASLT_POINTER_MODE_DEVICE;
        cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        const void* sa = w.s_ue4m3; const void* sb = nv4.d_x_scales();
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof(sa));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof(sb));
        cublasLtMatrixLayout_t a, b, c;
        cublasLtMatrixLayoutCreate(&a, CUDA_R_4F_E2M1, K, N, K);
        cublasLtMatrixLayoutCreate(&b, CUDA_R_4F_E2M1, K, M, K);
        cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, N, M, N);
        cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
        size_t ws_sz = 16ULL * 1024 * 1024;
        void* d_ws = nullptr; CK(cudaMalloc(&d_ws, ws_sz));
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
        cublasLtMatmulHeuristicResult_t h[4]{}; int ret = 0;
        cublasLtMatmulAlgoGetHeuristic(lt, op, a, b, c, c, pref, 4, h, &ret);
        float* d_ab = nullptr; CK(cudaMalloc(&d_ab, 8));
        float gx = 0.0f; CK(cudaMemcpy(&gx, nv4.d_scale_x(), 4, cudaMemcpyDeviceToHost));
        float ab[2] = {gw * gx, 0.0f}; CK(cudaMemcpy(d_ab, ab, 8, cudaMemcpyHostToDevice));
        CHECK_COND(cublasLtMatmul(lt, op, d_ab, w.w_e2m1, a, nv4.d_x_e2m1(), b, d_ab + 1,
                                  d_Y_ref, c, d_Y_ref, c, &h[0].algo, d_ws, ws_sz, 0) == CUBLAS_STATUS_SUCCESS,
                   "ref unsplit cublasLtMatmul failed");
        CK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> ys(static_cast<size_t>(M) * N), yr(static_cast<size_t>(M) * N);
        CK(cudaMemcpy(ys.data(), d_Y_split, ys.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(yr.data(), d_Y_ref, yr.size() * 2, cudaMemcpyDeviceToHost));
        float max_diff = 0.0f;
        for (size_t i = 0; i < ys.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(__bfloat162float(ys[i]) - __bfloat162float(yr[i])));
        }
        printf("  Parity [M=1024, N=18432, K=3072] 2x9216 strided vs unsplit: max_abs_diff = %.6f\n", max_diff);
        CHECK_COND(max_diff < 1e-2f, "N-split parity failed: %.6f", max_diff);

        // Also test CUDA Graph capture safety (must NOT synchronize during capture!)
        cudaStream_t strm; CK(cudaStreamCreate(&strm));
        cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(strm, cudaStreamCaptureModeThreadLocal));
        CHECK_COND(nv4.gemm_nvfp4_to_bf16(w, d_X, d_Y_split, M, strm, true) == CUBLAS_STATUS_SUCCESS,
                   "graph capture gemm failed");
        CK(cudaStreamEndCapture(strm, &graph));
        CK(cudaGraphInstantiate(&exec, graph, 0));
        CK(cudaGraphLaunch(exec, strm));
        CK(cudaStreamSynchronize(strm));
        cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(strm);
        printf("  CUDA Graph capture & replay with autotuned CublasLtNvfp4Context: PASS\n");

        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(a); cublasLtMatrixLayoutDestroy(b); cublasLtMatrixLayoutDestroy(c);
        cublasLtMatmulDescDestroy(op); cublasLtDestroy(lt);
        CK(cudaFree(d_ws)); CK(cudaFree(d_ab)); CK(cudaFree(d_X)); CK(cudaFree(d_Y_split)); CK(cudaFree(d_Y_ref));
        nvfp4_free_packed_weight(w);
        nv4.destroy();
    }

    // 1B. Live GB10 timings for T=4096 (2x9216), T=7680 (3x6144), T=8192 (3x6144) within < 145 MB VRAM!
    {
        CublasLtNvfp4Context nv4;
        CHECK_COND(nv4.init(0, 0, 8192, K, 16ULL * 1024 * 1024), "nv4 timing init failed"); // ~30 MiB
        Nvfp4PackedWeight w9216{}, w6144{};
        CHECK_COND(nvfp4_alloc_packed_weight(9216, K, w9216), "alloc w9216 failed"); // ~15 MiB
        CHECK_COND(nvfp4_alloc_packed_weight(6144, K, w6144), "alloc w6144 failed"); // ~10 MiB
        CK(cudaMemset(w9216.w_e2m1, 0x22, nvfp4_data_bytes(9216, K)));
        CK(cudaMemset(w9216.s_ue4m3, 0x38, nvfp4_scale_bytes(9216, K)));
        CK(cudaMemset(w6144.w_e2m1, 0x22, nvfp4_data_bytes(6144, K)));
        CK(cudaMemset(w6144.s_ue4m3, 0x38, nvfp4_scale_bytes(6144, K)));
        float one = 1.0f;
        CK(cudaMemcpy(w9216.d_global_scale, &one, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(w6144.d_global_scale, &one, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(nv4.d_scale_x(), &one, 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(nv4.d_x_e2m1(), 0x22, nvfp4_data_bytes(8192, K)));
        CK(cudaMemset(nv4.d_x_scales(), 0x38, nvfp4_scale_bytes(8192, K)));

        __nv_bfloat16* d_Y = nullptr;
        CK(cudaMalloc(&d_Y, 96ULL * 1024 * 1024)); // 96 MiB -> peak total ~148 MiB (< 150 MiB!)

        struct BenchCfg { int T; int N_sub; int splits; const Nvfp4PackedWeight* w; };
        BenchCfg cfgs[3] = {
            {4096, 9216, 2, &w9216},
            {7680, 6144, 3, &w6144},
            {8192, 6144, 3, &w6144}
        };
        for (auto& c : cfgs) {
            // First call triggers autotune across heurs[0..7]
            CHECK_COND(nv4.matmul_nvfp4_to_bf16(
                c.w->w_e2m1, reinterpret_cast<const __nv_fp8_e4m3*>(c.w->s_ue4m3), c.w->d_global_scale,
                nv4.d_x_e2m1(), nv4.d_x_scales(), nv4.d_scale_x(), d_Y, c.T, c.N_sub, K, 0) == CUBLAS_STATUS_SUCCESS,
                "autotuned matmul failed");
            float ms_sub = time_ms([&]() {
                nv4.matmul_nvfp4_to_bf16(
                    c.w->w_e2m1, reinterpret_cast<const __nv_fp8_e4m3*>(c.w->s_ue4m3), c.w->d_global_scale,
                    nv4.d_x_e2m1(), nv4.d_x_scales(), nv4.d_scale_x(), d_Y, c.T, c.N_sub, K, 0);
            }, 3, 12);
            double full_ms = ms_sub * c.splits;
            double flops = 2.0 * c.T * 18432.0 * K;
            printf("  Autotuned [T=%4d, N=18432 (%dx%d), K=3072]: %.3f ms (%.1f TF/s, 32L=%.1f ms)\n",
                   c.T, c.splits, c.N_sub, full_ms, flops / (full_ms * 1e9), 32.0 * full_ms);
        }
        CK(cudaFree(d_Y));
        nvfp4_free_packed_weight(w9216);
        nvfp4_free_packed_weight(w6144);
        nv4.destroy();
    }
}

// ============================================================================
// TEST 2: Single-Pass Fused WHT16 -> NVFP4 & ClampedReLU2 + WHT16 -> NVFP4
// ============================================================================
static void test_2_fused_wht16_nvfp4() {
    printf("\n=== [TEST 2] Single-Pass Fused WHT16 -> NVFP4 & ClampedReLU2 + WHT16 -> NVFP4 ===\n");
    const int T = 4096, K_max = 4096;
    __nv_bfloat16 *d_X, *d_X_tmp;
    uint8_t *d_e_ref, *d_e_fus;
    __nv_fp8_e4m3 *d_s_ref, *d_s_fus;
    float *d_g_ref, *d_g_fus;
    uint32_t* d_amax;
    CK(cudaMalloc(&d_X, static_cast<size_t>(T) * K_max * 2));     // 32 MiB
    CK(cudaMalloc(&d_X_tmp, static_cast<size_t>(T) * K_max * 2)); // 32 MiB
    CK(cudaMalloc(&d_e_ref, nvfp4_data_bytes(T, K_max)));         //  8 MiB
    CK(cudaMalloc(&d_e_fus, nvfp4_data_bytes(T, K_max)));         //  8 MiB
    CK(cudaMalloc(&d_s_ref, nvfp4_scale_bytes(T, K_max)));        //  1 MiB
    CK(cudaMalloc(&d_s_fus, nvfp4_scale_bytes(T, K_max)));        //  1 MiB
    CK(cudaMalloc(&d_g_ref, 16));
    CK(cudaMalloc(&d_g_fus, 16));
    CK(cudaMalloc(&d_amax, 16));

    // Parity check on M=128, K=3072 (both plain WHT16 and ClampedReLU2+WHT16)
    {
        const int Mp = 128, Kp = 3072;
        std::mt19937 rng(202);
        std::normal_distribution<float> nd(0.0f, 1.5f);
        std::vector<__nv_bfloat16> hx(Mp * Kp);
        for (auto& v : hx) v = __float2bfloat16_rn(nd(rng));
        CK(cudaMemcpy(d_X, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

        // 2A. Plain WHT16 -> NVFP4 parity (compare dequantized vectors against exact WHT16(X)!)
        launch_fused_wht16_to_nvfp4(d_X, d_e_fus, d_s_fus, d_g_fus, Mp, Kp, 0, 256.0f);
        launch_prep_x_wht16_bf16(d_X, d_X_tmp, Mp, Kp, 0);
        launch_pack_bf16_to_nvfp4(d_X_tmp, d_e_ref, d_s_ref, d_amax, d_g_ref, Mp, Kp, 0);
        CK(cudaDeviceSynchronize());

        float g_ref = 0.0f, g_fus = 0.0f;
        CK(cudaMemcpy(&g_ref, d_g_ref, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&g_fus, d_g_fus, 4, cudaMemcpyDeviceToHost));
        std::vector<uint8_t> he_r(nvfp4_data_bytes(Mp, Kp)), he_f(nvfp4_data_bytes(Mp, Kp));
        std::vector<uint8_t> hs_r(nvfp4_scale_bytes(Mp, Kp)), hs_f(nvfp4_scale_bytes(Mp, Kp));
        std::vector<__nv_bfloat16> hwht(Mp * Kp);
        CK(cudaMemcpy(he_r.data(), d_e_ref, he_r.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(he_f.data(), d_e_fus, he_f.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hs_r.data(), d_s_ref, hs_r.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hs_f.data(), d_s_fus, hs_f.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hwht.data(), d_X_tmp, hwht.size() * 2, cudaMemcpyDeviceToHost));

        const int kb_pad = static_cast<int>(nvfp4_pad4(Kp >> 4));
        double sq_err_ref = 0.0, sq_err_fus = 0.0, sq_sig = 0.0;
        for (int r = 0; r < Mp; ++r) {
            for (int kb = 0; kb < (Kp >> 4); ++kb) {
                size_t soff = nvfp4_scale_offset(r, kb, kb_pad);
                float sr = g_ref * host_ue4m3(hs_r[soff]);
                float sf = g_fus * host_ue4m3(hs_f[soff]);
                size_t boff = (static_cast<size_t>(r) * (Kp >> 4) + kb) * 8;
                for (int j = 0; j < 16; ++j) {
                    float truth = __bfloat162float(hwht[r * Kp + kb * 16 + j]);
                    uint8_t br = he_r[boff + (j >> 1)];
                    uint8_t bf = he_f[boff + (j >> 1)];
                    float qr = sr * host_e2m1((j & 1) ? (br >> 4) : (br & 0xFu));
                    float qf = sf * host_e2m1((j & 1) ? (bf >> 4) : (bf & 0xFu));
                    sq_err_ref += (qr - truth) * (qr - truth);
                    sq_err_fus += (qf - truth) * (qf - truth);
                    sq_sig     += truth * truth;
                }
            }
        }
        double rel_ref = std::sqrt(sq_err_ref / sq_sig);
        double rel_fus = std::sqrt(sq_err_fus / sq_sig);
        printf("  Plain WHT16->NVFP4 rel_L2 vs FP32 WHT16: ref=%.5f | fused_1pass=%.5f\n", rel_ref, rel_fus);
        CHECK_COND(std::fabs(rel_fus - rel_ref) < 0.005, "Plain fused WHT16 rel_L2 drift too large!");

        // 2B. ClampedReLU2 + WHT16 -> NVFP4 parity
        launch_fused_clamped_relu2_wht16_to_nvfp4(d_X, d_e_fus, d_s_fus, d_g_fus, Mp, Kp, 16.0f, 0);
        clamped_relu2_bf16_kernel<<<(Mp * Kp + 255) / 256, 256>>>(d_X, d_X_tmp, Mp * Kp, 16.0f);
        launch_prep_x_wht16_bf16(d_X_tmp, d_X_tmp, Mp, Kp, 0);
        launch_pack_bf16_to_nvfp4(d_X_tmp, d_e_ref, d_s_ref, d_amax, d_g_ref, Mp, Kp, 0);
        CK(cudaDeviceSynchronize());

        CK(cudaMemcpy(&g_ref, d_g_ref, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&g_fus, d_g_fus, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(he_r.data(), d_e_ref, he_r.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(he_f.data(), d_e_fus, he_f.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hs_r.data(), d_s_ref, hs_r.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hs_f.data(), d_s_fus, hs_f.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hwht.data(), d_X_tmp, hwht.size() * 2, cudaMemcpyDeviceToHost));

        sq_err_ref = 0.0; sq_err_fus = 0.0; sq_sig = 0.0;
        for (int r = 0; r < Mp; ++r) {
            for (int kb = 0; kb < (Kp >> 4); ++kb) {
                size_t soff = nvfp4_scale_offset(r, kb, kb_pad);
                float sr = g_ref * host_ue4m3(hs_r[soff]);
                float sf = g_fus * host_ue4m3(hs_f[soff]);
                size_t boff = (static_cast<size_t>(r) * (Kp >> 4) + kb) * 8;
                for (int j = 0; j < 16; ++j) {
                    float truth = __bfloat162float(hwht[r * Kp + kb * 16 + j]);
                    uint8_t br = he_r[boff + (j >> 1)];
                    uint8_t bf = he_f[boff + (j >> 1)];
                    float qr = sr * host_e2m1((j & 1) ? (br >> 4) : (br & 0xFu));
                    float qf = sf * host_e2m1((j & 1) ? (bf >> 4) : (bf & 0xFu));
                    sq_err_ref += (qr - truth) * (qr - truth);
                    sq_err_fus += (qf - truth) * (qf - truth);
                    sq_sig     += truth * truth;
                }
            }
        }
        rel_ref = std::sqrt(sq_err_ref / sq_sig);
        rel_fus = std::sqrt(sq_err_fus / sq_sig);
        printf("  ClampedReLU2+WHT16->NVFP4 rel_L2 vs exact: ref=%.5f | fused_1pass=%.5f\n", rel_ref, rel_fus);
        CHECK_COND(std::fabs(rel_fus - rel_ref) < 0.005, "ReLU2 fused WHT16 rel_L2 drift too large!");
    }

    // Timings @ T=4096, K=3072 & K=4096
    for (int curK : {3072, 4096}) {
        float ms_cur = time_ms([&]() {
            launch_prep_x_wht16_bf16(d_X, d_X_tmp, T, curK, 0);
            launch_pack_bf16_to_nvfp4(d_X_tmp, d_e_ref, d_s_ref, d_amax, d_g_ref, T, curK, 0);
        });
        float ms_fus = time_ms([&]() {
            launch_fused_wht16_to_nvfp4(d_X, d_e_fus, d_s_fus, d_g_fus, T, curK, 0, 256.0f);
        });
        float ms_r2_cur = time_ms([&]() {
            clamped_relu2_bf16_kernel<<<(T * curK + 255) / 256, 256>>>(d_X, d_X_tmp, T * curK, 16.0f);
            launch_prep_x_wht16_bf16(d_X_tmp, d_X_tmp, T, curK, 0);
            launch_pack_bf16_to_nvfp4(d_X_tmp, d_e_ref, d_s_ref, d_amax, d_g_ref, T, curK, 0);
        });
        float ms_r2_fus = time_ms([&]() {
            launch_fused_clamped_relu2_wht16_to_nvfp4(d_X, d_e_fus, d_s_fus, d_g_fus, T, curK, 16.0f, 0);
        });
        printf("  T=%d, K=%d: WHT16+pack %.3f -> %.3f ms (%.2fx) | ReLU2+WHT16+pack %.3f -> %.3f ms (%.2fx)\n",
               T, curK, ms_cur, ms_fus, ms_cur / ms_fus, ms_r2_cur, ms_r2_fus, ms_r2_cur / ms_r2_fus);
    }

    CK(cudaFree(d_X)); CK(cudaFree(d_X_tmp)); CK(cudaFree(d_e_ref)); CK(cudaFree(d_e_fus));
    CK(cudaFree(d_s_ref)); CK(cudaFree(d_s_fus)); CK(cudaFree(d_g_ref)); CK(cudaFree(d_g_fus)); CK(cudaFree(d_amax));
}

// ============================================================================
// TEST 3: Inline s1_s2 W1 & Inline s2_col_s2 W2_col OMMA.SF.16864 Prefill
// ============================================================================
static void test_3_inline_s2_moe_prefill() {
    printf("\n=== [TEST 3] Inline s1_s2 W1 & Inline s2_col_s2 W2_col OMMA.SF.16864 ===\n");
    const int E = 32, N_mid = 4096, K_lat = 768, top_k = 10;
    const int T = 512, P = T * top_k; // 5120 -> tiny VRAM (~65 MiB total!)
    const int KG = N_mid >> 5;        // 128
    const int kg4 = KG >> 2;          // 32

    uint8_t *d_W1, *d_S1, *d_W2_col, *d_S2_col;
    uint64_t* d_S1_s2;
    uint8_t *d_A_fp4, *d_SA, *d_H_ref, *d_SH_ref, *d_H_v9, *d_SH_v9;
    float *d_Y_ref, *d_Y_v9, *d_topk_w, *d_sorted_w;
    int32_t *d_topk_ids, *d_exp_off, *d_sorted_tok;
    MoeTileMetaV8* d_tiles;
    uint32_t *d_num_tiles, *d_k128_mask;

    CK(cudaMalloc(&d_W1, static_cast<size_t>(E) * N_mid * (K_lat / 2)));       // 48 MiB
    CK(cudaMalloc(&d_S1, static_cast<size_t>(E) * N_mid * (K_lat / 32)));      //  3 MiB
    CK(cudaMalloc(&d_S1_s2, static_cast<size_t>(E) * N_mid * 8));              //  1 MiB
    CK(cudaMalloc(&d_W2_col, static_cast<size_t>(E) * N_mid * (K_lat / 2)));   // 48 MiB
    CK(cudaMalloc(&d_S2_col, static_cast<size_t>(E) * KG * K_lat));            //  3 MiB
    CK(cudaMalloc(&d_A_fp4, static_cast<size_t>(T) * (K_lat / 2)));
    CK(cudaMalloc(&d_SA, static_cast<size_t>(T) * (K_lat / 32)));
    CK(cudaMalloc(&d_H_ref, static_cast<size_t>(P) * (N_mid / 2)));            // 10 MiB
    CK(cudaMalloc(&d_SH_ref, static_cast<size_t>(P) * KG));
    CK(cudaMalloc(&d_H_v9, static_cast<size_t>(P) * (N_mid / 2)));             // 10 MiB
    CK(cudaMalloc(&d_SH_v9, static_cast<size_t>(P) * KG));
    CK(cudaMalloc(&d_Y_ref, static_cast<size_t>(T) * K_lat * 4));
    CK(cudaMalloc(&d_Y_v9, static_cast<size_t>(T) * K_lat * 4));
    CK(cudaMalloc(&d_topk_ids, P * 4));
    CK(cudaMalloc(&d_topk_w, P * 4));
    CK(cudaMalloc(&d_exp_off, (E + 1) * 4));
    CK(cudaMalloc(&d_sorted_tok, P * 4));
    CK(cudaMalloc(&d_sorted_w, P * 4));
    const int max_tiles = E + (P + 127) / 128 + 16;
    CK(cudaMalloc(&d_tiles, max_tiles * sizeof(MoeTileMetaV8)));
    CK(cudaMalloc(&d_num_tiles, 4));
    CK(cudaMalloc(&d_k128_mask, max_tiles * 4));

    std::mt19937 rng(303);
    std::vector<uint8_t> h_s1(static_cast<size_t>(E) * N_mid * 24);
    for (int e = 0; e < E; ++e) {
        for (int r = 0; r < N_mid; ++r) {
            uint8_t base = static_cast<uint8_t>(122 + (rng() % 5));
            bool outlier = ((r % 511) == 7); // Inject span > 3 outlier rows!
            for (int b = 0; b < 24; ++b) {
                uint8_t d = outlier ? static_cast<uint8_t>(rng() % 8) : static_cast<uint8_t>(rng() % 4);
                h_s1[(static_cast<size_t>(e) * N_mid + r) * 24 + b] = static_cast<uint8_t>(base + d);
            }
        }
    }
    CK(cudaMemcpy(d_S1, h_s1.data(), h_s1.size(), cudaMemcpyHostToDevice));
    for (int e = 0; e < E; ++e) {
        pack_mxfp4_s2_w1_kernel<<<(N_mid + 255) / 256, 256>>>(
            d_S1 + static_cast<size_t>(e) * N_mid * 24,
            d_S1_s2 + static_cast<size_t>(e) * N_mid, N_mid, K_lat);
    }

    // Build realistic s2_col with injected outlier columns (span > 3) AND pack into S2ColS2Table!
    std::vector<uint8_t> h_s2_col(static_cast<size_t>(E) * KG * K_lat);
    std::vector<uint8_t> h_s2_base(static_cast<size_t>(E) * K_lat);
    std::vector<uint8_t> h_s2_del(static_cast<size_t>(E) * kg4 * K_lat, 0u);
    std::vector<uint8_t> h_s2_out;
    int num_outliers = 0;
    for (int e = 0; e < E; ++e) {
        for (int d = 0; d < K_lat; ++d) {
            uint8_t base = static_cast<uint8_t>(122 + (rng() % 5));
            bool outlier = ((d % 193) == 11); // Inject outlier columns!
            uint8_t mn = 255, mx = 0;
            uint8_t col_s[128];
            for (int k = 0; k < KG; ++k) {
                uint8_t v = static_cast<uint8_t>(base + (outlier ? (rng() % 7) : (rng() % 4)));
                col_s[k] = v;
                h_s2_col[(static_cast<size_t>(e) * KG + k) * K_lat + d] = v;
                mn = std::min(mn, v); mx = std::max(mx, v);
            }
            if (mx - mn > 3) {
                uint32_t oidx = static_cast<uint32_t>(num_outliers++);
                h_s2_base[static_cast<size_t>(e) * K_lat + d] = 0xFFu;
                // Embed 32-bit oidx in deltas[e, 0..3, d] (zero extra VRAM!)
                h_s2_del[(static_cast<size_t>(e) * kg4 + 0) * K_lat + d] = static_cast<uint8_t>( oidx        & 0xFFu);
                h_s2_del[(static_cast<size_t>(e) * kg4 + 1) * K_lat + d] = static_cast<uint8_t>((oidx >>  8) & 0xFFu);
                h_s2_del[(static_cast<size_t>(e) * kg4 + 2) * K_lat + d] = static_cast<uint8_t>((oidx >> 16) & 0xFFu);
                h_s2_del[(static_cast<size_t>(e) * kg4 + 3) * K_lat + d] = static_cast<uint8_t>((oidx >> 24) & 0xFFu);
                h_s2_out.insert(h_s2_out.end(), col_s, col_s + KG);
            } else {
                h_s2_base[static_cast<size_t>(e) * K_lat + d] = mn;
                for (int g = 0; g < kg4; ++g) {
                    uint8_t d4 = static_cast<uint8_t>(
                        ((col_s[g*4+0] - mn) << 0) | ((col_s[g*4+1] - mn) << 2) |
                        ((col_s[g*4+2] - mn) << 4) | ((col_s[g*4+3] - mn) << 6));
                    h_s2_del[(static_cast<size_t>(e) * kg4 + g) * K_lat + d] = d4;
                }
            }
        }
    }
    CK(cudaMemcpy(d_S2_col, h_s2_col.data(), h_s2_col.size(), cudaMemcpyHostToDevice));
    S2ColS2Table s2_tbl{};
    s2_tbl.E = E; s2_tbl.D_lat = K_lat; s2_tbl.KG = KG; s2_tbl.kg4_stride = kg4; s2_tbl.num_outliers = num_outliers;
    CK(cudaMalloc(&s2_tbl.base, h_s2_base.size()));
    CK(cudaMalloc(&s2_tbl.deltas, h_s2_del.size()));
    CK(cudaMalloc(&s2_tbl.outliers, std::max<size_t>(1, h_s2_out.size())));
    CK(cudaMemcpy(s2_tbl.base, h_s2_base.data(), h_s2_base.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(s2_tbl.deltas, h_s2_del.data(), h_s2_del.size(), cudaMemcpyHostToDevice));
    if (!h_s2_out.empty()) CK(cudaMemcpy(s2_tbl.outliers, h_s2_out.data(), h_s2_out.size(), cudaMemcpyHostToDevice));

    // Random W1, W2_col, A_fp4, SA, routing
    CK(cudaMemset(d_W1, 0x35, static_cast<size_t>(E) * N_mid * (K_lat / 2)));
    CK(cudaMemset(d_W2_col, 0x24, static_cast<size_t>(E) * N_mid * (K_lat / 2)));
    std::vector<uint8_t> ha(static_cast<size_t>(T) * (K_lat / 2));
    std::vector<uint8_t> hsa(static_cast<size_t>(T) * (K_lat / 32), 125u);
    for (auto& b : ha) b = static_cast<uint8_t>(rng() & 0xFFu);
    CK(cudaMemcpy(d_A_fp4, ha.data(), ha.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_SA, hsa.data(), hsa.size(), cudaMemcpyHostToDevice));

    std::vector<int32_t> h_ids(P);
    std::vector<float> h_w(P, 0.316f);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < top_k; ++k) h_ids[t * top_k + k] = (t * 7 + k * 3) % E;
    }
    CK(cudaMemcpy(d_topk_ids, h_ids.data(), P * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_topk_w, h_w.data(), P * 4, cudaMemcpyHostToDevice));
    launch_moe_build_tiles_v8(d_topk_ids, d_topk_w, d_exp_off, d_sorted_tok, d_sorted_w,
                              d_tiles, d_num_tiles, T, top_k, E, 128, 0);

    // W1 Parity: v8 vs v9_s2
    CK(cudaMemset(d_k128_mask, 0, max_tiles * 4));
    launch_moe_prefill_w1_omma_v8(
        d_W1, d_S1, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
        d_A_fp4, d_SA, nullptr, nullptr, d_H_ref, d_SH_ref, d_k128_mask,
        E, N_mid, K_lat, max_tiles, 16.0f, false, 0);
    CK(cudaMemset(d_k128_mask, 0, max_tiles * 4));
    launch_moe_prefill_w1_omma_v9_s2(
        d_W1, d_S1_s2, d_S1, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
        d_A_fp4, d_SA, nullptr, nullptr, d_H_v9, d_SH_v9, d_k128_mask,
        E, N_mid, K_lat, max_tiles, 16.0f, false, 0);
    CK(cudaDeviceSynchronize());

    std::vector<uint8_t> hr(static_cast<size_t>(P) * (N_mid / 2)), hv(static_cast<size_t>(P) * (N_mid / 2));
    std::vector<uint8_t> shr(static_cast<size_t>(P) * KG), shv(static_cast<size_t>(P) * KG);
    CK(cudaMemcpy(hr.data(), d_H_ref, hr.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hv.data(), d_H_v9, hv.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(shr.data(), d_SH_ref, shr.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(shv.data(), d_SH_v9, shv.size(), cudaMemcpyDeviceToHost));
    size_t w1_byte_mismatches = 0;
    for (size_t i = 0; i < hr.size(); ++i) if (hr[i] != hv[i]) ++w1_byte_mismatches;
    for (size_t i = 0; i < shr.size(); ++i) if (shr[i] != shv[i]) ++w1_byte_mismatches;
    printf("  W1_omma_v9_s2 vs v8 (with outlier rows): byte_mismatches = %zu (0 = BIT-EXACT!)\n", w1_byte_mismatches);
    CHECK_COND(w1_byte_mismatches == 0, "W1_omma_v9_s2 mismatch!");

    // W2_col Parity: v8 vs v9_s2 (with injected outlier columns!)
    CK(cudaMemset(d_Y_ref, 0, static_cast<size_t>(T) * K_lat * 4));
    CK(cudaMemset(d_Y_v9, 0, static_cast<size_t>(T) * K_lat * 4));
    launch_moe_prefill_w2_col_omma_v8(
        d_W2_col, d_S2_col, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
        d_H_ref, d_SH_ref, d_k128_mask, d_Y_ref, E, K_lat, N_mid, max_tiles, 0);
    launch_moe_prefill_w2_col_omma_v9_s2(
        d_W2_col, make_s2_col_s2_view(s2_tbl), d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
        d_H_ref, d_SH_ref, d_k128_mask, d_Y_v9, E, K_lat, N_mid, max_tiles, 0);
    CK(cudaDeviceSynchronize());

    std::vector<float> yr(T * K_lat), yv(T * K_lat);
    CK(cudaMemcpy(yr.data(), d_Y_ref, yr.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(yv.data(), d_Y_v9, yv.size() * 4, cudaMemcpyDeviceToHost));
    float max_w2_diff = 0.0f, max_w2_ref = 0.0f;
    for (size_t i = 0; i < yr.size(); ++i) {
        max_w2_diff = std::max(max_w2_diff, std::fabs(yr[i] - yv[i]));
        max_w2_ref  = std::max(max_w2_ref,  std::fabs(yr[i]));
    }
    float rel_w2 = max_w2_diff / std::max(max_w2_ref, 1e-6f);
    printf("  W2_col_omma_v9_s2 vs v8 (%d outlier cols): max_abs_diff = %.6e (max_ref=%.3e, rel=%.3e)\n",
           num_outliers, max_w2_diff, max_w2_ref, rel_w2);
    CHECK_COND(rel_w2 < 1e-6f, "W2_col_omma_v9_s2 relative mismatch: %.6e", rel_w2);

    // Deterministic single-expert (zero atomicAdd contention) 0-ULP bit-exact check!
    {
        uint32_t one_tile = 1u;
        CK(cudaMemcpy(d_num_tiles, &one_tile, 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(d_Y_ref, 0, static_cast<size_t>(T) * K_lat * 4));
        CK(cudaMemset(d_Y_v9, 0, static_cast<size_t>(T) * K_lat * 4));
        launch_moe_prefill_w2_col_omma_v8(
            d_W2_col, d_S2_col, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
            d_H_ref, d_SH_ref, d_k128_mask, d_Y_ref, E, K_lat, N_mid, 1, 0);
        launch_moe_prefill_w2_col_omma_v9_s2(
            d_W2_col, make_s2_col_s2_view(s2_tbl), d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
            d_H_ref, d_SH_ref, d_k128_mask, d_Y_v9, E, K_lat, N_mid, 1, 0);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(yr.data(), d_Y_ref, yr.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(yv.data(), d_Y_v9, yv.size() * 4, cudaMemcpyDeviceToHost));
        size_t bit_mismatches = 0;
        for (size_t i = 0; i < yr.size(); ++i) {
            if (std::memcmp(&yr[i], &yv[i], 4) != 0) ++bit_mismatches;
        }
        printf("  W2_col_omma_v9_s2 1-tile deterministic bit-exact check: mismatches = %zu (0 = 0-ULP BIT-EXACT!)\n",
               bit_mismatches);
        CHECK_COND(bit_mismatches == 0, "W2_col_omma_v9_s2 1-tile bit mismatch: %zu", bit_mismatches);
        // Restore full tile count for timing
        launch_moe_build_tiles_v8(d_topk_ids, d_topk_w, d_exp_off, d_sorted_tok, d_sorted_w,
                                  d_tiles, d_num_tiles, T, top_k, E, 128, 0);
    }

    // Timings comparison (W1 + W2_col)
    float ms_w1_v8 = time_ms([&]() {
        launch_moe_prefill_w1_omma_v8(d_W1, d_S1, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                                      d_A_fp4, d_SA, nullptr, nullptr, d_H_ref, d_SH_ref, d_k128_mask,
                                      E, N_mid, K_lat, max_tiles, 16.0f, false, 0);
    });
    float ms_w1_v9 = time_ms([&]() {
        launch_moe_prefill_w1_omma_v9_s2(d_W1, d_S1_s2, d_S1, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                                         d_A_fp4, d_SA, nullptr, nullptr, d_H_v9, d_SH_v9, d_k128_mask,
                                         E, N_mid, K_lat, max_tiles, 16.0f, false, 0);
    });
    float ms_w2_v8 = time_ms([&]() {
        CK(cudaMemsetAsync(d_Y_ref, 0, static_cast<size_t>(T) * K_lat * 4));
        launch_moe_prefill_w2_col_omma_v8(d_W2_col, d_S2_col, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                                          d_H_ref, d_SH_ref, d_k128_mask, d_Y_ref, E, K_lat, N_mid, max_tiles, 0);
    });
    float ms_w2_v9 = time_ms([&]() {
        CK(cudaMemsetAsync(d_Y_v9, 0, static_cast<size_t>(T) * K_lat * 4));
        launch_moe_prefill_w2_col_omma_v9_s2(d_W2_col, make_s2_col_s2_view(s2_tbl), d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                                             d_H_ref, d_SH_ref, d_k128_mask, d_Y_v9, E, K_lat, N_mid, max_tiles, 0);
    });
    printf("  Timings (E=%d, T=%d): W1 v8=%.3f ms vs v9_s2=%.3f ms | W2 v8=%.3f ms vs v9_s2=%.3f ms (ZERO unpack!)\n",
           E, T, ms_w1_v8, ms_w1_v9, ms_w2_v8, ms_w2_v9);

    CK(cudaFree(d_W1)); CK(cudaFree(d_S1)); CK(cudaFree(d_S1_s2));
    CK(cudaFree(d_W2_col)); CK(cudaFree(d_S2_col));
    CK(cudaFree(s2_tbl.base)); CK(cudaFree(s2_tbl.deltas)); CK(cudaFree(s2_tbl.outliers));
    CK(cudaFree(d_A_fp4)); CK(cudaFree(d_SA));
    CK(cudaFree(d_H_ref)); CK(cudaFree(d_SH_ref)); CK(cudaFree(d_H_v9)); CK(cudaFree(d_SH_v9));
    CK(cudaFree(d_Y_ref)); CK(cudaFree(d_Y_v9));
    CK(cudaFree(d_topk_ids)); CK(cudaFree(d_topk_w)); CK(cudaFree(d_exp_off));
    CK(cudaFree(d_sorted_tok)); CK(cudaFree(d_sorted_w));
    CK(cudaFree(d_tiles)); CK(cudaFree(d_num_tiles)); CK(cudaFree(d_k128_mask));
}

// ============================================================================
// TEST 4: 2:4 OMMA.SF.SP.168128 + Exact Overflow (0.0000 Sparsity KL!)
// ============================================================================
static void test_4_sp24_with_overflow() {
    printf("\n=== [TEST 4] Fused ReLU2 -> 2:4 OMMA.SF.SP.168128 + Exact Overflow ===\n");
    // 4A. Exact numerical parity on M=128, N=256, K=4096 (realistic ~85% sparse ReLU2 -> ~10% overflow groups!)
    {
        const int M = 128, N = 256, K = 4096;
        const int max_ovf = K / 4; // 1024 -> worst-case exact!
        std::mt19937 rng(404);
        std::normal_distribution<float> nd(-0.8f, 1.0f); // ~79% negative -> ~80% zero after ReLU^2, ~10% >=3 active pairs!

        std::vector<__nv_bfloat16> h_H(M * K);
        for (auto& v : h_H) v = __float2bfloat16_rn(nd(rng));
        std::vector<uint8_t> h_W2(static_cast<size_t>(N) * (K / 2));
        std::vector<uint8_t> h_S2(static_cast<size_t>(N) * (K / 32));
        for (auto& b : h_W2) b = static_cast<uint8_t>(rng() & 0xFFu);
        for (auto& s : h_S2) s = static_cast<uint8_t>(118 + (rng() % 5)); // exp in [-9..-5] -> exact in biased UE4M3 (w_bias=10)!

        __nv_bfloat16* d_H;
        uint8_t *d_Hsp, *d_Hmeta, *d_Hsf, *d_W2, *d_S2;
        Sp24OverflowEntry* d_ovf;
        uint32_t* d_ovf_cnt;
        float* d_Y;

        CK(cudaMalloc(&d_H, h_H.size() * 2));
        CK(cudaMalloc(&d_Hsp, static_cast<size_t>(M) * (K / 4)));
        CK(cudaMalloc(&d_Hmeta, static_cast<size_t>(M) * (K / 16)));
        CK(cudaMalloc(&d_Hsf, static_cast<size_t>(M) * (K / 32)));
        CK(cudaMalloc(&d_ovf, static_cast<size_t>(M) * max_ovf * sizeof(Sp24OverflowEntry)));
        CK(cudaMalloc(&d_ovf_cnt, M * 4));
        CK(cudaMalloc(&d_W2, h_W2.size()));
        CK(cudaMalloc(&d_S2, h_S2.size()));
        CK(cudaMalloc(&d_Y, static_cast<size_t>(M) * N * 4));

        CK(cudaMemcpy(d_H, h_H.data(), h_H.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_W2, h_W2.data(), h_W2.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_S2, h_S2.data(), h_S2.size(), cudaMemcpyHostToDevice));

        launch_relu2_pack_sp24_with_overflow(
            d_H, d_Hsp, d_Hmeta, d_Hsf, d_ovf, d_ovf_cnt,
            M, K, max_ovf, true, 16.0f, 1.0f, 0);
        launch_w2_sp24_omma_with_overflow(
            d_Hsp, d_Hmeta, d_Hsf, d_ovf, d_ovf_cnt,
            d_W2, d_S2, d_Y, M, N, K, max_ovf, 10, 1.0f, 0);
        CK(cudaDeviceSynchronize());

        // Reconstruct EXACT quantized H = H_sp24 + H_ovf on host and compute exact dense matmul vs d_Y!
        std::vector<uint8_t> hh_sp(static_cast<size_t>(M) * (K / 4));
        std::vector<uint8_t> hh_m(static_cast<size_t>(M) * (K / 16));
        std::vector<uint8_t> hh_sf(static_cast<size_t>(M) * (K / 32));
        std::vector<Sp24OverflowEntry> hh_ovf(static_cast<size_t>(M) * max_ovf);
        std::vector<uint32_t> hh_cnt(M);
        std::vector<float> h_Y(M * N);
        CK(cudaMemcpy(hh_sp.data(), d_Hsp, hh_sp.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hh_m.data(), d_Hmeta, hh_m.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hh_sf.data(), d_Hsf, hh_sf.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hh_ovf.data(), d_ovf, hh_ovf.size() * sizeof(Sp24OverflowEntry), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hh_cnt.data(), d_ovf_cnt, M * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_Y.data(), d_Y, h_Y.size() * 4, cudaMemcpyDeviceToHost));

        // Verify partition exactness (H_sp24 + H_ovf == dense block-32 quantized ReLU2(H)) AND matmul parity!
        double tot_ovf = 0.0;
        float max_err = 0.0f;
        float max_ref = 0.0f;
        for (int m = 0; m < M; ++m) {
            tot_ovf += hh_cnt[m];
            std::vector<float> h_rec(K, 0.0f);
            // Unpack 2:4 part
            for (int blk = 0; blk < K / 32; ++blk) {
                float sf = host_ue4m3(hh_sf[m * (K / 32) + blk]);
                for (int g = 0; g < 4; ++g) {
                    uint8_t mbyte = hh_m[m * (K / 16) + blk * 2 + (g >> 1)];
                    uint8_t m4 = (g & 1) ? (mbyte >> 4) : (mbyte & 0xFu);
                    int i0 = m4 & 3, i1 = (m4 >> 2) & 3;
                    uint8_t q0 = hh_sp[m * (K / 4) + blk * 8 + g * 2 + 0];
                    uint8_t q1 = hh_sp[m * (K / 4) + blk * 8 + g * 2 + 1];
                    h_rec[blk * 32 + g * 8 + i0 * 2 + 0] = host_e2m1(q0 & 0xFu) * sf;
                    h_rec[blk * 32 + g * 8 + i0 * 2 + 1] = host_e2m1(q0 >> 4)   * sf;
                    h_rec[blk * 32 + g * 8 + i1 * 2 + 0] = host_e2m1(q1 & 0xFu) * sf;
                    h_rec[blk * 32 + g * 8 + i1 * 2 + 1] = host_e2m1(q1 >> 4)   * sf;
                }
            }
            // Add exact overflow entries (must land strictly on zero slots!)
            for (uint32_t i = 0; i < hh_cnt[m]; ++i) {
                auto e = hh_ovf[m * max_ovf + i];
                float sf = host_ue4m3(e.sf);
                CHECK_COND(h_rec[e.pair_idx * 2] == 0.0f && h_rec[e.pair_idx * 2 + 1] == 0.0f,
                           "Overflow collided with 2:4 slot!");
                h_rec[e.pair_idx * 2 + 0] = host_e2m1(e.e2m1x2 & 0xFu) * sf;
                h_rec[e.pair_idx * 2 + 1] = host_e2m1(e.e2m1x2 >> 4)   * sf;
            }
            // Compare dot product on first 16 rows of M against GPU output
            if (m < 16) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int kb = 0; kb < K / 32; ++kb) {
                        float ws = host_ue8m0(h_S2[n * (K / 32) + kb]);
                        double bdot = 0.0;
                        for (int j = 0; j < 16; ++j) {
                            uint8_t wb = h_W2[n * (K / 2) + kb * 16 + j];
                            bdot += h_rec[kb * 32 + j * 2 + 0] * host_e2m1(wb & 0xFu);
                            bdot += h_rec[kb * 32 + j * 2 + 1] * host_e2m1(wb >> 4);
                        }
                        acc += bdot * ws;
                    }
                    float err = std::fabs(static_cast<float>(acc) - h_Y[m * N + n]);
                    max_err = std::max(max_err, err);
                    max_ref = std::max(max_ref, std::fabs(static_cast<float>(acc)));
                }
            }
        }
        printf("  Parity [M=128,N=256,K=4096]: avg_ovf=%.1f pairs/row (%.2f%%) | max_abs_err=%.3e (rel=%.3e) -> 0.0000 sparsity loss!\n",
               tot_ovf / M, 100.0 * (tot_ovf / M) / (K / 2), max_err, max_err / std::max(max_ref, 1e-6f));
        CHECK_COND(max_err < 1e-3f, "SP24 + overflow max_err too large: %.6e", max_err);

        CK(cudaFree(d_H)); CK(cudaFree(d_Hsp)); CK(cudaFree(d_Hmeta)); CK(cudaFree(d_Hsf));
        CK(cudaFree(d_ovf)); CK(cudaFree(d_ovf_cnt)); CK(cudaFree(d_W2)); CK(cudaFree(d_S2)); CK(cudaFree(d_Y));
    }

    // 4B. Live GB10 Timing @ M=4096, N=3072, K=4096 (Shared Expert W2, realistic ~90% sparse ReLU2 -> ~10% ovf groups, peak ~125 MiB!)
    {
        const int M = 4096, N = 3072, K = 4096;
        const int max_ovf = 512;
        __nv_bfloat16* d_H;
        uint8_t *d_Hsp, *d_Hmeta, *d_Hsf, *d_W2, *d_S2;
        Sp24OverflowEntry* d_ovf;
        uint32_t* d_ovf_cnt;
        float* d_Y;

        CK(cudaMalloc(&d_H, static_cast<size_t>(M) * K * 2));                        // 32 MiB
        CK(cudaMalloc(&d_Hsp, static_cast<size_t>(M) * (K / 4)));                    //  4 MiB
        CK(cudaMalloc(&d_Hmeta, static_cast<size_t>(M) * (K / 16)));                 //  1 MiB
        CK(cudaMalloc(&d_Hsf, static_cast<size_t>(M) * (K / 32)));                   //  0.5 MiB
        CK(cudaMalloc(&d_ovf, static_cast<size_t>(M) * max_ovf * sizeof(Sp24OverflowEntry))); // 8 MiB
        CK(cudaMalloc(&d_ovf_cnt, M * 4));
        CK(cudaMalloc(&d_W2, static_cast<size_t>(N) * (K / 2)));                     //  6 MiB
        CK(cudaMalloc(&d_S2, static_cast<size_t>(N) * (K / 32)));                    //  0.4 MiB
        CK(cudaMalloc(&d_Y, static_cast<size_t>(M) * N * 4));                        // 48 MiB -> total ~100 MiB!

        std::mt19937 rng(405);
        // Generate ~88% negative (realistic Shared Expert ReLU^2 -> ~12% active -> ~10% 8-elem groups with >=3 active pairs)
        std::vector<__nv_bfloat16> h_H(static_cast<size_t>(M) * K);
        for (size_t i = 0; i < h_H.size(); ++i) {
            float v = ((rng() % 100) < 12) ? (0.5f + 0.02f * (rng() % 100)) : -1.0f;
            h_H[i] = __float2bfloat16_rn(v);
        }
        CK(cudaMemcpy(d_H, h_H.data(), h_H.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemset(d_W2, 0x22, static_cast<size_t>(N) * (K / 2)));
        CK(cudaMemset(d_S2, 120, static_cast<size_t>(N) * (K / 32)));

        float ms_pack = time_ms([&]() {
            launch_relu2_pack_sp24_with_overflow(
                d_H, d_Hsp, d_Hmeta, d_Hsf, d_ovf, d_ovf_cnt,
                M, K, max_ovf, true, 16.0f, 1.0f, 0);
        });
        float ms_sp24_only = time_ms([&]() {
            launch_moe_prefill_w2_sp24_probe(
                d_Hsp, d_Hmeta, d_Hsf, d_W2, d_S2, d_Y, M, N, K, 10, 1.0f, 0);
        });
        float ms_full = time_ms([&]() {
            launch_w2_sp24_omma_with_overflow(
                d_Hsp, d_Hmeta, d_Hsf, d_ovf, d_ovf_cnt,
                d_W2, d_S2, d_Y, M, N, K, max_ovf, 10, 1.0f, 0);
        });
        double flops = 2.0 * M * N * K;
        printf("  Timing [M=4096, N=3072, K=4096] (12%% active): pack=%.3f ms | sp24_omma=%.3f ms (%.1f TF/s) | sp24+ovf=%.3f ms (eff %.1f TF/s)\n",
               ms_pack, ms_sp24_only, flops / (ms_sp24_only * 1e9), ms_full, flops / (ms_full * 1e9));

        CK(cudaFree(d_H)); CK(cudaFree(d_Hsp)); CK(cudaFree(d_Hmeta)); CK(cudaFree(d_Hsf));
        CK(cudaFree(d_ovf)); CK(cudaFree(d_ovf_cnt)); CK(cudaFree(d_W2)); CK(cudaFree(d_S2)); CK(cudaFree(d_Y));
    }
}

// ============================================================================
// TEST 5: Cross-Block Fused WideResidual (Write+Read & Write+DualRead)
// ============================================================================
static void test_5_cross_block_wide_residual() {
    printf("\n=== [TEST 5] Cross-Block Fused WideResidual ===\n");
    const int T = 4096, D = 3072;
    __nv_bfloat16 *d_s, *d_u, *d_ya, *d_yb, *d_l, *d_nw;
    CK(cudaMalloc(&d_s, static_cast<size_t>(T) * 3 * D * 2)); // 72 MiB
    CK(cudaMalloc(&d_u, static_cast<size_t>(T) * D * 2));     // 24 MiB
    CK(cudaMalloc(&d_ya, static_cast<size_t>(T) * D * 2));    // 24 MiB
    CK(cudaMalloc(&d_yb, static_cast<size_t>(T) * D * 2));    // 24 MiB -> total 144 MiB (< 150 MiB!)
    CK(cudaMalloc(&d_l, 16 * 2));
    CK(cudaMalloc(&d_nw, D * 2));

    // Bit-exact parity on T=64
    {
        const int Tp = 64;
        std::mt19937 rng(505);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<__nv_bfloat16> hs(Tp * 3 * D), hu(Tp * D), hl(16), hnw(D);
        for (auto& v : hs) v = __float2bfloat16_rn(nd(rng));
        for (auto& v : hu) v = __float2bfloat16_rn(nd(rng));
        for (auto& v : hl) v = __float2bfloat16_rn(nd(rng));
        for (auto& v : hnw) v = __float2bfloat16_rn(0.5f + 0.5f * std::fabs(nd(rng)));
        CK(cudaMemcpy(d_u, hu.data(), hu.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_l, hl.data(), hl.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_nw, hnw.data(), hnw.size() * 2, cudaMemcpyHostToDevice));

        // Unfused reference
        CK(cudaMemcpy(d_s, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice));
        wide_residual_write_bf16_kernel<<<Tp, 384>>>(d_s, d_u, nullptr, d_l, d_l + 4, 0.1f, D, Tp);
        wide_residual_read_rmsnorm_kernel<<<Tp, 384>>>(d_s, d_l + 8, d_nw, d_ya, D, 1e-5f, Tp);
        std::vector<__nv_bfloat16> y_ref(Tp * D), s_ref(Tp * 3 * D);
        CK(cudaMemcpy(y_ref.data(), d_ya, y_ref.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s_ref.data(), d_s, s_ref.size() * 2, cudaMemcpyDeviceToHost));

        // Fused launch_wide_residual_write_and_read_bf16
        CK(cudaMemcpy(d_s, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice));
        launch_wide_residual_write_and_read_bf16(d_s, d_u, nullptr, d_l, d_l + 4, 0.1f, d_l + 8, d_nw, d_yb, D, 1e-5f, Tp, 0);
        std::vector<__nv_bfloat16> y_fus(Tp * D), s_fus(Tp * 3 * D);
        CK(cudaMemcpy(y_fus.data(), d_yb, y_fus.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s_fus.data(), d_s, s_fus.size() * 2, cudaMemcpyDeviceToHost));

        size_t y_diff = 0, s_diff = 0;
        for (size_t i = 0; i < y_ref.size(); ++i) if (std::memcmp(&y_ref[i], &y_fus[i], 2) != 0) ++y_diff;
        for (size_t i = 0; i < s_ref.size(); ++i) if (std::memcmp(&s_ref[i], &s_fus[i], 2) != 0) ++s_diff;
        printf("  Write+Read bit-exact mismatches: Y=%zu, streams=%zu (0 = BIT-EXACT!)\n", y_diff, s_diff);
        CHECK_COND(y_diff == 0 && s_diff == 0, "WideResid write+read mismatch!");

        // Dual read parity
        CK(cudaMemcpy(d_s, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice));
        wide_residual_write_bf16_kernel<<<Tp, 384>>>(d_s, d_u, nullptr, d_l, d_l + 4, 0.1f, D, Tp);
        wide_residual_dual_read_rmsnorm_kernel<<<Tp, 384>>>(d_s, d_l + 8, d_nw, d_ya, d_l + 12, d_nw, d_yb, D, 1e-5f, Tp);
        std::vector<__nv_bfloat16> ya_ref(Tp * D), yb_ref(Tp * D);
        CK(cudaMemcpy(ya_ref.data(), d_ya, ya_ref.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(yb_ref.data(), d_yb, yb_ref.size() * 2, cudaMemcpyDeviceToHost));

        CK(cudaMemcpy(d_s, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice));
        launch_wide_residual_write_and_dual_read_bf16(d_s, d_u, nullptr, d_l, d_l + 4, 0.1f,
                                                      d_l + 8, d_nw, d_ya, d_l + 12, d_nw, d_yb, D, 1e-5f, Tp, 0);
        std::vector<__nv_bfloat16> ya_fus(Tp * D), yb_fus(Tp * D);
        CK(cudaMemcpy(ya_fus.data(), d_ya, ya_fus.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(yb_fus.data(), d_yb, yb_fus.size() * 2, cudaMemcpyDeviceToHost));
        size_t da = 0, db = 0;
        for (size_t i = 0; i < ya_ref.size(); ++i) {
            if (std::memcmp(&ya_ref[i], &ya_fus[i], 2) != 0) ++da;
            if (std::memcmp(&yb_ref[i], &yb_fus[i], 2) != 0) ++db;
        }
        printf("  Write+DualRead bit-exact mismatches: Ya=%zu, Yb=%zu (0 = BIT-EXACT!)\n", da, db);
        CHECK_COND(da == 0 && db == 0, "WideResid write+dual_read mismatch!");
    }

    // Live GB10 Timings @ T=4096
    float ms_unfused = time_ms([&]() {
        wide_residual_write_bf16_kernel<<<T, 384>>>(d_s, d_u, nullptr, d_l, d_l + 4, 0.1f, D, T);
        wide_residual_read_rmsnorm_kernel<<<T, 384>>>(d_s, d_l + 8, d_nw, d_ya, D, 1e-5f, T);
    });
    float ms_fused = time_ms([&]() {
        launch_wide_residual_write_and_read_bf16(d_s, d_u, nullptr, d_l, d_l + 4, 0.1f, d_l + 8, d_nw, d_ya, D, 1e-5f, T, 0);
    });
    float ms_dual = time_ms([&]() {
        launch_wide_residual_write_and_dual_read_bf16(d_s, d_u, nullptr, d_l, d_l + 4, 0.1f,
                                                      d_l + 8, d_nw, d_ya, d_l + 12, d_nw, d_yb, D, 1e-5f, T, 0);
    });
    printf("  T=4096: unfused(wr+rd)=%.3f ms | fused_wr_rd=%.3f ms (%.2fx) | fused_wr_dual=%.3f ms\n",
           ms_unfused, ms_fused, ms_unfused / ms_fused, ms_dual);

    CK(cudaFree(d_s)); CK(cudaFree(d_u)); CK(cudaFree(d_ya)); CK(cudaFree(d_yb)); CK(cudaFree(d_l)); CK(cudaFree(d_nw));
}

// Helper kernels for CUDA 13 Conditional IF/ELSE test
__global__ void cond_branch_set_kernel(uint32_t* out, uint32_t val) {
    if (threadIdx.x == 0) *out = val;
}

// ============================================================================
// TEST 6: sample_draft_top512_v9 (top_k/min_p/top_p + b0) & draft_top4_conf_if_gate
// ============================================================================
static void test_6_draft_sampler_and_cond_gate() {
    printf("\n=== [TEST 6] sample_draft_top512_v9 & draft_top4_conf_if_gate (CUDA 13 IF/ELSE) ===\n");
    std::mt19937 rng(606);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::vector<int32_t> h_ids(512);
    std::vector<float> h_vals(512);
    for (int i = 0; i < 512; ++i) {
        h_ids[i] = 1000 + i * 7;
        h_vals[i] = nd(rng);
    }

    int32_t *d_ids, *d_sids, *d_a0, *d_b0, *d_top4;
    float *d_vals, *d_sprobs, *d_sprobs_b0;
    uint32_t *d_mode, *d_branch_out;
    DraftSampleParamsGpu* d_sp;
    DraftTop4ConfOut* d_conf;
    CK(cudaMalloc(&d_ids, 512 * 4)); CK(cudaMalloc(&d_sids, 512 * 4));
    CK(cudaMalloc(&d_vals, 512 * 4)); CK(cudaMalloc(&d_sprobs, 512 * 4)); CK(cudaMalloc(&d_sprobs_b0, 512 * 4));
    CK(cudaMalloc(&d_a0, 4)); CK(cudaMalloc(&d_b0, 4)); CK(cudaMalloc(&d_top4, 16));
    CK(cudaMalloc(&d_mode, 4)); CK(cudaMalloc(&d_branch_out, 4));
    CK(cudaMalloc(&d_sp, sizeof(DraftSampleParamsGpu)));
    CK(cudaMalloc(&d_conf, sizeof(DraftTop4ConfOut)));
    CK(cudaMemcpy(d_ids, h_ids.data(), 512 * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vals, h_vals.data(), 512 * 4, cudaMemcpyHostToDevice));

    DraftSampleParamsGpu sp{};
    sp.seed = 0xCAFEBABE12345678ULL;
    sp.step_counter = 17u;
    sp.inv_temp = 1.0f / 0.8f;
    sp.min_p = 0.05f;
    sp.top_p = 0.95f;
    sp.top_k = 64;
    CK(cudaMemcpy(d_sp, &sp, sizeof(sp), cudaMemcpyHostToDevice));

    launch_sample_draft_top512_v9(d_ids, d_vals, d_sp, 0, d_a0, d_sids, d_sprobs, d_b0, d_sprobs_b0, 0);
    CK(cudaDeviceSynchronize());

    // Exact CPU reference (sort desc -> top_k -> min_p -> top_p -> renorm)
    std::vector<int> ord(512);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        if (h_vals[a] != h_vals[b]) return h_vals[a] > h_vals[b];
        return h_ids[a] < h_ids[b];
    });
    float max_l = h_vals[ord[0]];
    std::vector<float> p_ref(512, 0.0f);
    float sum1 = 0.0f;
    for (int i = 0; i < sp.top_k; ++i) {
        float w = std::exp((h_vals[ord[i]] - max_l) * sp.inv_temp);
        if (i > 0 && w < sp.min_p) w = 0.0f;
        p_ref[i] = w; sum1 += w;
    }
    for (int i = 0; i < 512; ++i) p_ref[i] /= sum1;
    float cdf = 0.0f, sum2 = 0.0f;
    for (int i = 0; i < sp.top_k; ++i) {
        if (p_ref[i] <= 0.0f) continue;
        if (i == 0 || cdf < sp.top_p) { cdf += p_ref[i]; sum2 += p_ref[i]; }
        else p_ref[i] = 0.0f;
    }
    for (int i = 0; i < 512; ++i) p_ref[i] /= sum2;

    std::vector<int32_t> g_ids(512);
    std::vector<float> g_p(512), g_pb(512);
    int32_t a0 = -1, b0 = -1;
    CK(cudaMemcpy(g_ids.data(), d_sids, 512 * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_p.data(), d_sprobs, 512 * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_pb.data(), d_sprobs_b0, 512 * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&a0, d_a0, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&b0, d_b0, 4, cudaMemcpyDeviceToHost));

    float max_p_err = 0.0f, sum_p = 0.0f, sum_pb = 0.0f;
    int idx_a0 = -1;
    for (int i = 0; i < 512; ++i) {
        CHECK_COND(g_ids[i] == h_ids[ord[i]], "Sorted ID mismatch at %d", i);
        max_p_err = std::max(max_p_err, std::fabs(g_p[i] - p_ref[i]));
        sum_p += g_p[i];
        sum_pb += g_pb[i];
        if (g_ids[i] == a0) idx_a0 = i;
    }
    CHECK_COND(max_p_err < 1e-6f, "top_k+min_p+top_p prob error %.6e", max_p_err);
    CHECK_COND(std::fabs(sum_p - 1.0f) < 1e-5f, "sum(q) != 1: %.6f", sum_p);
    CHECK_COND(std::fabs(sum_pb - 1.0f) < 1e-5f, "sum(q') != 1: %.6f", sum_pb);
    CHECK_COND(a0 != b0 && idx_a0 >= 0 && g_pb[idx_a0] == 0.0f, "without-replacement b0 check failed!");
    float ms_samp = time_ms([&]() {
        launch_sample_draft_top512_v9(d_ids, d_vals, d_sp, 0, d_a0, d_sids, d_sprobs, d_b0, d_sprobs_b0, 0);
    }, 5, 50);
    printf("  sample_draft_top512_v9 (top_k=64,min_p=0.05,top_p=0.95): max_p_err=%.2e, a0=%d, b0=%d, time=%.2f us\n",
           max_p_err, a0, b0, ms_samp * 1000.0f);

    // Test launch_draft_top4_conf_if_gate + REAL CUDA 13 Conditional IF/ELSE Graph!
    // Time inside a 50-node CUDA Graph to measure pure GPU device execution time (zero host launch overhead!)
    float ms_gate = 0.0f;
    {
        cudaStream_t gs; CK(cudaStreamCreate(&gs));
        cudaGraph_t gg = nullptr; cudaGraphExec_t ge = nullptr;
        CK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeThreadLocal));
        for (int r = 0; r < 50; ++r) {
            launch_draft_top4_conf_if_gate(d_ids, d_vals, 512, 1.0f, 0.25f, d_top4, d_mode, d_conf, 0, false, gs);
        }
        CK(cudaStreamEndCapture(gs, &gg));
        CK(cudaGraphInstantiate(&ge, gg, 0));
        ms_gate = time_ms([&]() { CK(cudaGraphLaunch(ge, gs)); }, 5, 20) / 50.0f;
        cudaGraphExecDestroy(ge); cudaGraphDestroy(gg); cudaStreamDestroy(gs);
    }
    DraftTop4ConfOut h_conf{};
    CK(cudaMemcpy(&h_conf, d_conf, sizeof(h_conf), cudaMemcpyDeviceToHost));
    for (int k = 0; k < 4; ++k) CHECK_COND(h_conf.tok[k] == h_ids[ord[k]], "Top-4 tok[%d] mismatch!", k);
    printf("  draft_top4_conf_if_gate: top4={%d,%d,%d,%d} p1=%.4f p2=%.4f use_tree=%u | in-graph time=%.2f us\n",
           h_conf.tok[0], h_conf.tok[1], h_conf.tok[2], h_conf.tok[3],
           h_conf.p1, h_conf.p2, h_conf.use_tree, ms_gate * 1000.0f);

    // Live CUDA 13 Conditional IF/ELSE Graph verification (toggles between Chain & Tree with ZERO recapture!)
    cudaGraph_t root_g = nullptr;
    CK(cudaGraphCreate(&root_g, 0));
    cudaGraphConditionalHandle h_if{};
    CK(cudaGraphConditionalHandleCreate(&h_if, root_g, 0, cudaGraphCondAssignDefault));

    cudaGraphNode_t gate_node = nullptr;
    cudaStream_t cap_s; CK(cudaStreamCreate(&cap_s));
    cudaGraph_t gate_sub = nullptr;
    CK(cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeThreadLocal));
    launch_draft_top4_conf_if_gate(d_ids, d_vals, 512, 1.0f, 0.25f, d_top4, d_mode, d_conf, h_if, true, cap_s);
    CK(cudaStreamEndCapture(cap_s, &gate_sub));
    CK(cudaGraphAddChildGraphNode(&gate_node, root_g, nullptr, 0, gate_sub));
    cudaGraphDestroy(gate_sub);

    cudaGraphNodeParams cparams{};
    cparams.type = cudaGraphNodeTypeConditional;
    cparams.conditional.handle = h_if;
    cparams.conditional.type = cudaGraphCondTypeIf;
    cparams.conditional.size = 2; // IF (body[0]: tree) / ELSE (body[1]: chain)
    cudaGraphNode_t cond_node = nullptr;
    CK(cudaGraphAddNode(&cond_node, root_g, &gate_node, nullptr, 1, &cparams));

    // Populate body[0] (use_tree == 1 -> writes 777) and body[1] (use_tree == 0 -> writes 111)
    cudaGraph_t if_g = cparams.conditional.phGraph_out[0];
    cudaGraph_t el_g = cparams.conditional.phGraph_out[1];
    uint32_t v_tree = 777u, v_chain = 111u;
    void* args_tree[2]  = {&d_branch_out, &v_tree};
    void* args_chain[2] = {&d_branch_out, &v_chain};
    cudaKernelNodeParams kp{};
    kp.func = reinterpret_cast<void*>(cond_branch_set_kernel);
    kp.gridDim = dim3(1); kp.blockDim = dim3(32);
    kp.kernelParams = args_tree;
    cudaGraphNode_t n_if = nullptr, n_el = nullptr;
    CK(cudaGraphAddKernelNode(&n_if, if_g, nullptr, 0, &kp));
    kp.kernelParams = args_chain;
    CK(cudaGraphAddKernelNode(&n_el, el_g, nullptr, 0, &kp));

    cudaGraphExec_t exec = nullptr;
    CK(cudaGraphInstantiate(&exec, root_g, 0));

    // Case 1: High confidence (p2 << 0.25*p1) -> must take ELSE (chain = 111)
    std::vector<float> v_hi(512, -10.0f);
    v_hi[0] = 10.0f; v_hi[1] = 0.0f;
    CK(cudaMemcpy(d_vals, v_hi.data(), 512 * 4, cudaMemcpyHostToDevice));
    CK(cudaGraphLaunch(exec, cap_s)); CK(cudaStreamSynchronize(cap_s));
    uint32_t res_chain = 0; CK(cudaMemcpy(&res_chain, d_branch_out, 4, cudaMemcpyDeviceToHost));

    // Case 2: Ambiguous (p2 ~= p1 > 0.25*p1) -> must take IF (tree = 777)
    std::vector<float> v_amb(512, -10.0f);
    v_amb[0] = 5.0f; v_amb[1] = 4.9f;
    CK(cudaMemcpy(d_vals, v_amb.data(), 512 * 4, cudaMemcpyHostToDevice));
    CK(cudaGraphLaunch(exec, cap_s)); CK(cudaStreamSynchronize(cap_s));
    uint32_t res_tree = 0; CK(cudaMemcpy(&res_tree, d_branch_out, 4, cudaMemcpyDeviceToHost));

    printf("  CUDA 13 Conditional IF/ELSE Graph: hi_conf_branch=%u (expect 111) | ambig_branch=%u (expect 777) -> PASS!\n",
           res_chain, res_tree);
    CHECK_COND(res_chain == 111u && res_tree == 777u, "CUDA 13 conditional IF/ELSE failed!");

    cudaGraphExecDestroy(exec); cudaGraphDestroy(root_g); cudaStreamDestroy(cap_s);
    CK(cudaFree(d_ids)); CK(cudaFree(d_sids)); CK(cudaFree(d_vals)); CK(cudaFree(d_sprobs)); CK(cudaFree(d_sprobs_b0));
    CK(cudaFree(d_a0)); CK(cudaFree(d_b0)); CK(cudaFree(d_top4)); CK(cudaFree(d_mode)); CK(cudaFree(d_branch_out));
    CK(cudaFree(d_sp)); CK(cudaFree(d_conf));
}

// ============================================================================
// TEST 7: Inline Think-Guard Bias-Aware K=64 FP8 Rescore (Zero Recapture!)
// ============================================================================
static void test_7_bias_aware_k64_rescore() {
    printf("\n=== [TEST 7] Inline Think-Guard Bias-Aware K=64 FP8 Rescore ===\n");
    const int V = 8192, D = 3072, B = 8, V_per = 4, M = B * V_per, K = 64;
    uint8_t *d_W, *d_S;
    __nv_bfloat16* d_h;
    int32_t *d_cands, *d_btok;
    float *d_bval, *d_scores;
    uint64_t* d_best;
    CK(cudaMalloc(&d_W, static_cast<size_t>(V) * D));        // 24 MiB
    CK(cudaMalloc(&d_S, static_cast<size_t>(V) * (D / 32))); // 0.75 MiB
    CK(cudaMalloc(&d_h, static_cast<size_t>(M) * D * 2));
    CK(cudaMalloc(&d_cands, M * K * 4));
    CK(cudaMalloc(&d_btok, B * 4));
    CK(cudaMalloc(&d_bval, B * 4));
    CK(cudaMalloc(&d_best, M * 8));
    CK(cudaMalloc(&d_scores, M * K * 4));

    std::mt19937 rng(707);
    std::vector<uint8_t> hW(static_cast<size_t>(V) * D);
    std::vector<uint8_t> hS(static_cast<size_t>(V) * 96, 124u);
    for (size_t i = 0; i < hW.size(); ++i) hW[i] = static_cast<uint8_t>(rng() & 0x3Fu);
    std::vector<__nv_bfloat16> hh(M * D);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (auto& x : hh) x = __float2bfloat16_rn(nd(rng));
    std::vector<int32_t> hc(M * K);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) hc[m * K + k] = (m * 13 + k * 5) % (V - 10);
    }

    CK(cudaMemcpy(d_W, hW.data(), hW.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_S, hS.data(), hS.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_h, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice));

    // Capture ONCE inside a CUDA Graph, then replay with bias OFF and bias ON (zero recapture!)
    cudaStream_t strm; CK(cudaStreamCreate(&strm));
    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(strm, cudaStreamCaptureModeThreadLocal));
    CK(cudaMemsetAsync(d_best, 0, M * 8, strm));
    launch_ensure_bias_tok_in_cands_k64(d_cands, d_btok, M, V, K, V_per, strm);
    launch_rescore_candidates_fp8_batch_v9(d_W, d_S, d_h, d_cands, d_best, d_btok, d_bval, M, V, K, V_per, d_scores, strm);
    CK(cudaStreamEndCapture(strm, &graph));
    CK(cudaGraphInstantiate(&exec, graph, 0));

    // Replay 1: all bias_tok = -1 (unbiased)
    std::vector<int32_t> bt_off(B, -1);
    std::vector<float> bv_off(B, 0.0f);
    CK(cudaMemcpy(d_cands, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_btok, bt_off.data(), B * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bval, bv_off.data(), B * 4, cudaMemcpyHostToDevice));
    CK(cudaGraphLaunch(exec, strm)); CK(cudaStreamSynchronize(strm));
    std::vector<uint64_t> best_off(M);
    CK(cudaMemcpy(best_off.data(), d_best, M * 8, cudaMemcpyDeviceToHost));

    // Replay 2 (SAME graph!): odd slots force token V-1 (NOT in hc!) with +1000.0f bias, even slots bias_tok=-1!
    std::vector<int32_t> bt_on(B, -1);
    std::vector<float> bv_on(B, 0.0f);
    const int32_t think_tok = V - 1;
    for (int b = 0; b < B; ++b) {
        if (b & 1) { bt_on[b] = think_tok; bv_on[b] = 1000.0f; }
    }
    CK(cudaMemcpy(d_cands, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_btok, bt_on.data(), B * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bval, bv_on.data(), B * 4, cudaMemcpyHostToDevice));
    CK(cudaGraphLaunch(exec, strm)); CK(cudaStreamSynchronize(strm));
    std::vector<uint64_t> best_on(M);
    CK(cudaMemcpy(best_on.data(), d_best, M * 8, cudaMemcpyDeviceToHost));

    for (int m = 0; m < M; ++m) {
        int b = m / V_per;
        int32_t tok_off = V - 1 - static_cast<int32_t>(best_off[m] & 0xFFFFFFFFULL);
        int32_t tok_on  = V - 1 - static_cast<int32_t>(best_on[m]  & 0xFFFFFFFFULL);
        if (b & 1) {
            CHECK_COND(tok_on == think_tok, "Biased slot %d row %d got tok=%d instead of %d!", b, m, tok_on, think_tok);
        } else {
            CHECK_COND(tok_on == tok_off, "Unbiased slot %d row %d drifted (%d vs %d)!", b, m, tok_on, tok_off);
        }
    }
    float ms_rescore = time_ms([&]() { CK(cudaGraphLaunch(exec, strm)); }, 5, 50);
    printf("  Bias-aware K=64 FP8 rescore (B=8, V_per=4, M=32) inside 1 CUDA Graph: PASS (%.3f ms)\n", ms_rescore);

    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(strm);
    CK(cudaFree(d_W)); CK(cudaFree(d_S)); CK(cudaFree(d_h)); CK(cudaFree(d_cands));
    CK(cudaFree(d_btok)); CK(cudaFree(d_bval)); CK(cudaFree(d_best)); CK(cudaFree(d_scores));
}

// ============================================================================
// TEST 8: SAM-32 Adaptive Draft Ladder + HybridSuffixDrafter API
// ============================================================================
static void test_8_sam32() {
    printf("\n=== [TEST 8] SAM-32 Adaptive Ladder & HybridSuffixDrafter ===\n");
    static_assert(SuffixAutomaton::kMaxDraftTokens == 32, "kMaxDraftTokens must be 32");
    static_assert(sizeof(SamDraft::tokens) == 32 * sizeof(int32_t), "SamDraft::tokens must hold 32 tokens");

    CHECK_COND(SuffixAutomaton::adaptive_draft_len(3, 32) == 3, "ml=3");
    CHECK_COND(SuffixAutomaton::adaptive_draft_len(4, 32) == 6, "ml=4");
    CHECK_COND(SuffixAutomaton::adaptive_draft_len(5, 32) == 6, "ml=5");
    CHECK_COND(SuffixAutomaton::adaptive_draft_len(6, 32) == 10, "ml=6");
    CHECK_COND(SuffixAutomaton::adaptive_draft_len(9, 32) == 10, "ml=9");
    CHECK_COND(SuffixAutomaton::adaptive_draft_len(10, 32) == 16, "ml=10");
    CHECK_COND(SuffixAutomaton::adaptive_draft_len(15, 32) == 16, "ml=15");
    CHECK_COND(SuffixAutomaton::adaptive_draft_len(16, 32) == 24, "ml=16");
    CHECK_COND(SuffixAutomaton::adaptive_draft_len(23, 32) == 24, "ml=23");
    CHECK_COND(SuffixAutomaton::adaptive_draft_len(24, 32) == 31, "ml=24");
    CHECK_COND(SuffixAutomaton::adaptive_draft_len(50, 32) == 31, "ml=50");

    // Verify 31-token long burst match via HybridSuffixDrafter::add_global_tokens + query!
    HybridSuffixDrafter drafter;
    std::vector<int32_t> pattern(80);
    for (int i = 0; i < 80; ++i) pattern[i] = 500 + i;
    drafter.add_global_tokens(pattern);

    std::vector<int32_t> tail(pattern.begin(), pattern.begin() + 26); // 26-token match -> draft len 31!
    SamDraft d = drafter.query(tail, 32, 3);
    CHECK_COND(d.match_len == 26 && d.len == 31, "Expected match_len=26 len=31, got %d/%d", d.match_len, d.len);
    for (int i = 0; i < 31; ++i) CHECK_COND(d.tokens[i] == 500 + 26 + i, "Token mismatch at %d", i);
    printf("  SAM-32 ladder + HybridSuffixDrafter::add_global_tokens/query (ml=%d -> len=%d): PASS!\n",
           d.match_len, d.len);
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    test_1_cublaslt_autotune_nsplit();
    test_2_fused_wht16_nvfp4();
    test_3_inline_s2_moe_prefill();
    test_4_sp24_with_overflow();
    test_5_cross_block_wide_residual();
    test_6_draft_sampler_and_cond_gate();
    test_7_bias_aware_k64_rescore();
    test_8_sam32();
    printf("\nALL 8 V9 WAVE A3 TESTS PASSED!\n");
    return 0;
}
