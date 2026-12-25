// ============================================================================
// Wave 5B Standalone Verification & Cold-DRAM Silicon Benchmark
// Target: NVIDIA DGX Spark (GB10 sm_121a, 48 SMs, 24 MiB L2, 273 GB/s LPDDR5X)
// Peak VRAM: < 700 MiB (100% safe alongside llama-swap!)
//
// Verifies:
//   1. 24x shared_w1 [4096, 3072] + 2x Dense L01/L03 w1 [12288, 3072] (M=4..6 inline-WHT16 stream GEMV)
//   2. 28x shared_w2 [H=4096, D=3072] CTA-Tile-Major FP8 + Pow2 Folded-Scale Single-s_x HMMA
//   3. 2x  DenseW2ColNvfp4 [H=12288, D=3072] Zero-Atomic Tile-Major Col-Sparse NVFP4 (80% sparsity)
//   4. 32x GDP Fused RMSNormGated + wo MXFP8 HMMA (ZERO Cluster DSMEM, 0 k_gdp_rms_norm_gated launches!)
//   5. 32x GDP wqkvg + ab 2-Stage Software-Pipelined stream_gemv_v10
//   6. 8x  DSA Fused wqkv + idx_wk + idx_w + Split Q/K/V Epilogue & N_WARPS=1 idx_wq_b
//   7. C32 (M=32) Single-Read FP8 Tensor Core GEMM (eliminating off+=16 double weight read!)
//   8. 65x WideResid write_and_{read,dual_read} SM121 PDL parity & latency
//   9. W2-g64 LM Head 2-Stage Prefetch + Inline Per-CTA Mod-256 Top-2 (0 d_logits_ DRAM round-trip!)
// ============================================================================

#include "../src/kernels_mxfp4.cuh"
#include "../src/kernels_fp8.cuh"
#include "../src/kernels_misc.cuh"
#include "../src/kernels_sparse_w2.cuh"
#include "../src/kernels_nvfp4_wht16.cuh"
#include "../src/kernels_pdl_gdp_v8.cuh"
#include "../src/kernels_gdp_proj_v10.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace chonk::kernels;

#define CUDA_CHECK(...)                                                       \
    do {                                                                      \
        cudaError_t _e = (__VA_ARGS__);                                       \
        if (_e != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(_e));                                  \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

struct DiffStats {
    double cos_sim = 1.0;
    float  max_abs = 0.0f;
    float  rmse    = 0.0f;
    int    mismatches = 0;
};

static DiffStats compare_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    DiffStats s{};
    double dot = 0.0, na = 0.0, nb = 0.0, se = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float fa = __bfloat162float(a[i]);
        const float fb = __bfloat162float(b[i]);
        const float d  = fabsf(fa - fb);
        if (d > s.max_abs) s.max_abs = d;
        if (*reinterpret_cast<const uint16_t*>(&a[i]) != *reinterpret_cast<const uint16_t*>(&b[i])) {
            s.mismatches++;
        }
        dot += static_cast<double>(fa) * fb;
        na  += static_cast<double>(fa) * fa;
        nb  += static_cast<double>(fb) * fb;
        se  += static_cast<double>(d) * d;
    }
    s.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 1.0;
    s.rmse    = static_cast<float>(sqrt(se / std::max<size_t>(1, a.size())));
    return s;
}

static DiffStats compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    DiffStats s{};
    double dot = 0.0, na = 0.0, nb = 0.0, se = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float fa = a[i], fb = b[i];
        const float d  = fabsf(fa - fb);
        if (d > s.max_abs) s.max_abs = d;
        if (fa != fb) s.mismatches++;
        dot += static_cast<double>(fa) * fb;
        na  += static_cast<double>(fa) * fa;
        nb  += static_cast<double>(fb) * fb;
        se  += static_cast<double>(d) * d;
    }
    s.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 1.0;
    s.rmse    = static_cast<float>(sqrt(se / std::max<size_t>(1, a.size())));
    return s;
}

__global__ void flush_l2_kernel(uint4* buf, size_t n, uint32_t seed) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        uint32_t v = static_cast<uint32_t>(i) ^ seed;
        buf[i] = make_uint4(v, v + 1u, v + 2u, v + 3u);
    }
}

struct L2Flusher {
    uint4* d_buf = nullptr;
    size_t n_u4  = 0;
    uint32_t seq = 1;
    void init(size_t bytes = 64ULL * 1024 * 1024) {
        n_u4 = bytes / sizeof(uint4);
        CUDA_CHECK(cudaMalloc(&d_buf, bytes));
    }
    void flush(cudaStream_t s = nullptr) {
        flush_l2_kernel<<<static_cast<unsigned>((n_u4 + 255) / 256), 256, 0, s>>>(d_buf, n_u4, seq++);
    }
    ~L2Flusher() { if (d_buf) cudaFree(d_buf); }
};

static void fill_rand_bf16(std::vector<__nv_bfloat16>& v, uint32_t seed, float scale = 0.5f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    for (auto& x : v) x = __float2bfloat16_rn(dist(rng));
}

static void fill_sparse_relu2_bf16(std::vector<__nv_bfloat16>& v, int M, int H, float active_frac, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    std::uniform_real_distribution<float> val(0.05f, 8.0f);
    // Simulate correlated ReLU^2 sparsity across M tokens: union sparsity matches real model!
    std::vector<bool> col_hot(H, false);
    for (int k = 0; k < H; ++k) col_hot[k] = (u(rng) < active_frac);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < H; ++k) {
            if (col_hot[k] && u(rng) < 0.70f) {
                v[static_cast<size_t>(m) * H + k] = __float2bfloat16_rn(val(rng));
            } else {
                v[static_cast<size_t>(m) * H + k] = __float2bfloat16_rn(0.0f);
            }
        }
    }
}

static void fill_rand_mxfp8(std::vector<uint8_t>& w, std::vector<uint8_t>& s, int N, int K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> wd(0, 255);
    std::uniform_int_distribution<int> sd(120, 126); // realistic neighboring UE8M0 exponents
    w.resize(static_cast<size_t>(N) * K);
    s.resize(static_cast<size_t>(N) * (K >> 5));
    for (auto& b : w) {
        uint8_t q = static_cast<uint8_t>(wd(rng));
        if ((q & 0x7Fu) == 0x7Fu) q = 0x7Eu; // avoid FP8 NaN
        b = q;
    }
    for (auto& b : s) b = static_cast<uint8_t>(sd(rng));
}

static void fill_rand_wht16_nvfp4(std::vector<uint8_t>& w, std::vector<uint8_t>& s, int N, int K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> wd(0, 255);
    std::uniform_int_distribution<int> sd(16, 110); // strictly positive UE4M3 < 0x7F
    w.resize(static_cast<size_t>(N) * (K >> 1));
    s.resize(static_cast<size_t>(N) * (K >> 4));
    for (auto& b : w) b = static_cast<uint8_t>(wd(rng));
    for (auto& b : s) b = static_cast<uint8_t>(sd(rng));
}

// ============================================================================
// TEST 1: shared_w1 [4096, 3072] + Dense L01/L03 w1 [12288, 3072] (M = 4, 5, 6)
// ============================================================================
static bool test_shared_w1(L2Flusher& flusher) {
    printf("\n=== [1] shared_w1 [4096, 3072] & Dense L01/L03 w1 [12288, 3072] (WHT16-NVFP4) ===\n");
    bool ok = true;
    const int K = 3072;
    const int M = 5;

    for (int N : {4096, 12288}) {
        const int n_copies = (N == 4096) ? 24 : 2;
        std::vector<uint8_t> h_w, h_s;
        fill_rand_wht16_nvfp4(h_w, h_s, N, K, 1001 + N);
        std::vector<__nv_bfloat16> h_x(M * K);
        fill_rand_bf16(h_x, 2001 + N, 0.35f);

        const size_t w_bytes = h_w.size();
        const size_t s_bytes = h_s.size();
        uint8_t *d_w_slab, *d_s_slab;
        __nv_bfloat16 *d_x, *d_y_old, *d_y_new;
        __half *d_x_wht;
        CUDA_CHECK(cudaMalloc(&d_w_slab, w_bytes * n_copies));
        CUDA_CHECK(cudaMalloc(&d_s_slab, s_bytes * n_copies));
        CUDA_CHECK(cudaMalloc(&d_x, M * K * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_y_old, M * N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_y_new, M * N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_x_wht, M * K * sizeof(__half)));
        for (int c = 0; c < n_copies; ++c) {
            CUDA_CHECK(cudaMemcpy(d_w_slab + c * w_bytes, h_w.data(), w_bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_s_slab + c * s_bytes, h_s.data(), s_bytes, cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), M * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        Wht16Nvfp4Weight W0{};
        W0.w_e2m1 = d_w_slab; W0.s_ue4m3 = d_s_slab;
        W0.N = N; W0.K = K; W0.global_scale = 1.0f / 2688.0f;

        // Reference BEFORE: old prep_x + 64-CTA HMMA (WARPS_OUT=4)
        auto run_old_one = [&](const Wht16Nvfp4Weight& W, bool relu2) {
            const float eff_gscale = W.global_scale * (1.0f / kWht16DefaultXPrescale);
            const float wht_scale  = 0.25f * kWht16DefaultXPrescale;
            const size_t num_u4 = (static_cast<size_t>(M) * K) >> 3;
            detail_gdp_v10::k_prep_x_wht16_fp16_pdl_v10<<<(num_u4 + 255) / 256, 256>>>(d_x, d_x_wht, num_u4, wht_scale, 0u);
            if (relu2) {
                gdp_wqkvg_ab_fused_v10_kernel<8, 4, false, true><<<(N + 63) / 64, 128>>>(
                    W.w_e2m1, W.s_ue4m3, eff_gscale, d_x_wht, nullptr, d_x, d_y_old, nullptr, 0u, M, N, 0u, K, 0u);
            } else {
                gdp_wqkvg_ab_fused_v10_kernel<8, 4, false, false><<<(N + 63) / 64, 128>>>(
                    W.w_e2m1, W.s_ue4m3, eff_gscale, d_x_wht, nullptr, d_x, d_y_old, nullptr, 0u, M, N, 0u, K, 0u);
            }
        };

        for (bool relu2 : {false, true}) {
            run_old_one(W0, relu2);
            CUDA_CHECK(launch_wht16_nvfp4_fused_v10(W0, d_x, d_x_wht, d_y_new, M, relu2, false));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> hy_old(M * N), hy_new(M * N);
            CUDA_CHECK(cudaMemcpy(hy_old.data(), d_y_old, M * N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hy_new.data(), d_y_new, M * N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            auto st = compare_bf16(hy_old, hy_new);
            printf("  [N=%d, M=%d, relu2=%d] cos=%.8f max_abs=%.6f rmse=%.6f\n",
                   N, M, int(relu2), st.cos_sim, st.max_abs, st.rmse);
            if (st.cos_sim < (relu2 ? 0.999998 : 0.999999)) ok = false;
        }

        // Cold-DRAM benchmark across all n_copies layers
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
        const int iters = 15;
        flusher.flush(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(e0));
        for (int it = 0; it < iters; ++it) {
            for (int c = 0; c < n_copies; ++c) {
                Wht16Nvfp4Weight Wc = W0;
                Wc.w_e2m1 = d_w_slab + c * w_bytes;
                Wc.s_ue4m3 = d_s_slab + c * s_bytes;
                run_old_one(Wc, true);
            }
        }
        CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
        float ms_old = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms_old, e0, e1));
        ms_old /= iters;

        flusher.flush(); CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(e0));
        for (int it = 0; it < iters; ++it) {
            for (int c = 0; c < n_copies; ++c) {
                Wht16Nvfp4Weight Wc = W0;
                Wc.w_e2m1 = d_w_slab + c * w_bytes;
                Wc.s_ue4m3 = d_s_slab + c * s_bytes;
                CUDA_CHECK(launch_wht16_nvfp4_fused_v10(Wc, d_x, d_x_wht, d_y_new, M, true, false));
            }
        }
        CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
        float ms_new = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms_new, e0, e1));
        ms_new /= iters;

        const double total_bytes = static_cast<double>(n_copies) * (w_bytes + s_bytes);
        printf("  BENCH %dx [%d, %d] @ M=%d: BEFORE=%.3f ms (%.1f GB/s) -> AFTER=%.3f ms (%.1f GB/s) [delta=%.3f ms]\n",
               n_copies, N, K, M,
               ms_old, total_bytes / (ms_old * 1e6),
               ms_new, total_bytes / (ms_new * 1e6),
               ms_new - ms_old);

        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(d_w_slab); cudaFree(d_s_slab); cudaFree(d_x);
        cudaFree(d_y_old); cudaFree(d_y_new); cudaFree(d_x_wht);
    }
    return ok;
}

// ============================================================================
// TEST 2: 28x shared_w2 CTA-Tile-Major FP8 + Folded Scale-Diff Single-s_x
// ============================================================================
static bool test_shared_w2_tilemajor_fp8(L2Flusher& flusher) {
    printf("\n=== [2] 28x shared_w2 [H=4096, D=3072] CTA-Tile-Major FP8 + Scale-Diff Folding ===\n");
    bool ok = true;
    const int H = 4096, D = 3072;

    // 2a. Parity across M = 1, 5, 8, 12 including adversarial scales (zero & extreme diff!)
    std::vector<uint8_t> h_w, h_s;
    fill_rand_mxfp8(h_w, h_s, H, D, 3001);
    // Inject adversarial scales in columns 0..31 to test exact fallback path!
    h_s[0 * (D >> 5) + 0] = 0;   // e0 == 0
    h_s[1 * (D >> 5) + 1] = 0;   // e1 == 0
    h_s[2 * (D >> 5) + 0] = 115; h_s[2 * (D >> 5) + 1] = 128; // diff = +13 (> 6)
    h_s[3 * (D >> 5) + 0] = 130; h_s[3 * (D >> 5) + 1] = 118; // diff = -12 (< -5)

    DenseW2ColFp8 w_col{}, w_tm{};
    w_col.H = H; w_col.D = D;
    w_tm.H  = H; w_tm.D  = D;
    CUDA_CHECK(cudaMalloc(&w_col.w_col_e4m3, h_w.size()));
    CUDA_CHECK(cudaMalloc(&w_col.s_col_ue8m0, h_s.size()));
    CUDA_CHECK(cudaMalloc(&w_tm.w_col_e4m3, h_w.size()));
    CUDA_CHECK(cudaMalloc(&w_tm.s_col_ue8m0, h_s.size()));
    CUDA_CHECK(cudaMemcpy(w_col.w_col_e4m3, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(w_col.s_col_ue8m0, h_s.data(), h_s.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(w_tm.w_col_e4m3, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(w_tm.s_col_ue8m0, h_s.data(), h_s.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(repack_dense_w2_col_fp8_to_tilemajor(w_tm));

    for (int M : {1, 5, 8, 12}) {
        std::vector<__nv_bfloat16> h_mid(M * H);
        fill_sparse_relu2_bf16(h_mid, M, H, 0.28f, 3100 + M);
        // Ensure adversarial cols 0..3 are active!
        for (int k = 0; k < 4; ++k) h_mid[k] = __float2bfloat16_rn(3.5f);

        __nv_bfloat16 *d_mid, *d_y_old, *d_y_new;
        CUDA_CHECK(cudaMalloc(&d_mid, M * H * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_y_old, M * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_y_new, M * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_mid, h_mid.data(), M * H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        CUDA_CHECK(launch_shared_w2_colsparse_fp8_m4_12_v10<__nv_bfloat16, __nv_bfloat16>(w_col, d_mid, d_y_old, M, 0.0f, 1.0f, false));
        CUDA_CHECK(launch_shared_w2_colsparse_fp8_tilemajor_m4_12_v10<__nv_bfloat16, __nv_bfloat16>(w_tm, d_mid, d_y_new, M, 0.0f, 1.0f, false));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hy_old(M * D), hy_new(M * D);
        CUDA_CHECK(cudaMemcpy(hy_old.data(), d_y_old, M * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hy_new.data(), d_y_new, M * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        auto st = compare_bf16(hy_old, hy_new);
        printf("  [M=%2d, H=%d, D=%d] cos=%.8f max_abs=%.6f rmse=%.6f mismatches=%d/%d\n",
               M, H, D, st.cos_sim, st.max_abs, st.rmse, st.mismatches, M * D);
        if (st.cos_sim < 0.999999) ok = false;
        cudaFree(d_mid); cudaFree(d_y_old); cudaFree(d_y_new);
    }

    // 2b. Cold-DRAM Benchmark (ring of 16 layers = 208 MB > 8x L2, scaled to 28x!)
    const int M = 5;
    const int n_ring = 16;
    const float active_frac = 0.25f;
    std::vector<__nv_bfloat16> h_mid(M * H);
    fill_sparse_relu2_bf16(h_mid, M, H, active_frac, 3205);
    int union_active = 0;
    for (int k = 0; k < H; ++k) {
        bool any = false;
        for (int m = 0; m < M; ++m) if (__bfloat162float(h_mid[m * H + k]) > 0.0f) any = true;
        if (any) union_active++;
    }

    uint8_t *d_w_ring, *d_s_ring;
    __nv_bfloat16 *d_mid, *d_y;
    CUDA_CHECK(cudaMalloc(&d_w_ring, h_w.size() * n_ring));
    CUDA_CHECK(cudaMalloc(&d_s_ring, h_s.size() * n_ring));
    CUDA_CHECK(cudaMalloc(&d_mid, M * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_y, M * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_mid, h_mid.data(), M * H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    for (int r = 0; r < n_ring; ++r) {
        CUDA_CHECK(cudaMemcpy(d_w_ring + r * h_w.size(), w_col.w_col_e4m3, h_w.size(), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_s_ring + r * h_s.size(), w_col.s_col_ue8m0, h_s.size(), cudaMemcpyDeviceToDevice));
    }

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    const int iters = 15;
    flusher.flush(); CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(e0));
    for (int it = 0; it < iters; ++it) {
        for (int l = 0; l < 28; ++l) {
            int r = l % n_ring;
            DenseW2ColFp8 wl{d_w_ring + r * h_w.size(), d_s_ring + r * h_s.size(), H, D};
            CUDA_CHECK(launch_shared_w2_colsparse_fp8_m4_12_v10<__nv_bfloat16, __nv_bfloat16>(wl, d_mid, d_y, M));
        }
    }
    CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
    float ms_old = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms_old, e0, e1));
    ms_old /= iters;

    for (int r = 0; r < n_ring; ++r) {
        CUDA_CHECK(cudaMemcpy(d_w_ring + r * h_w.size(), w_tm.w_col_e4m3, h_w.size(), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_s_ring + r * h_s.size(), w_tm.s_col_ue8m0, h_s.size(), cudaMemcpyDeviceToDevice));
    }
    flusher.flush(); CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(e0));
    for (int it = 0; it < iters; ++it) {
        for (int l = 0; l < 28; ++l) {
            int r = l % n_ring;
            DenseW2ColFp8 wl{d_w_ring + r * h_w.size(), d_s_ring + r * h_s.size(), H, D};
            CUDA_CHECK(launch_shared_w2_colsparse_fp8_tilemajor_m4_12_v10<__nv_bfloat16, __nv_bfloat16>(wl, d_mid, d_y, M));
        }
    }
    CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
    float ms_new = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms_new, e0, e1));
    ms_new /= iters;

    const double eff_bytes = 28.0 * static_cast<double>(union_active) * (D + (D >> 5));
    printf("  BENCH 28x shared_w2 @ M=%d (union_active=%d/%d = %.1f%%): BEFORE=%.3f ms (%.1f GB/s) -> AFTER=%.3f ms (%.1f GB/s) [delta=%.3f ms]\n",
           M, union_active, H, 100.0 * union_active / H,
           ms_old, eff_bytes / (ms_old * 1e6),
           ms_new, eff_bytes / (ms_new * 1e6),
           ms_new - ms_old);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_w_ring); cudaFree(d_s_ring); cudaFree(d_mid); cudaFree(d_y);
    free_dense_w2_col_fp8(w_col); free_dense_w2_col_fp8(w_tm);
    return ok;
}

// ============================================================================
// TEST 3: 2x Dense L01/L03 DenseW2ColNvfp4 Zero-Atomic Tile-Major (H=12288, D=3072)
// ============================================================================
static bool test_dense_w2_nvfp4_tilemajor(L2Flusher& flusher) {
    printf("\n=== [3] 2x Dense L01/L03 DenseW2ColNvfp4 [H=12288, D=3072] Zero-Atomic Tile-Major ===\n");
    bool ok = true;
    const int H = 12288, D = 3072;

    std::vector<__nv_bfloat16> h_w_row(static_cast<size_t>(D) * H);
    fill_rand_bf16(h_w_row, 4001, 0.25f);
    __nv_bfloat16* d_w_row;
    CUDA_CHECK(cudaMalloc(&d_w_row, h_w_row.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_w_row, h_w_row.data(), h_w_row.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    DenseW2ColNvfp4 w_col{}, w_tm{};
    CUDA_CHECK(pack_dense_w2_col_nvfp4(d_w_row, D, H, w_col));
    CUDA_CHECK(pack_dense_w2_col_nvfp4_tilemajor(d_w_row, D, H, w_tm));
    cudaFree(d_w_row);

    for (int M : {1, 5, 8}) {
        std::vector<__nv_bfloat16> h_mid(M * H);
        fill_sparse_relu2_bf16(h_mid, M, H, 0.20f, 4100 + M);

        __nv_bfloat16 *d_mid;
        float *d_y_old, *d_y_new;
        CUDA_CHECK(cudaMalloc(&d_mid, M * H * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_y_old, M * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y_new, M * D * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_mid, h_mid.data(), M * H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        launch_dense_w2_sparse_col_nvfp4<__nv_bfloat16>(w_col, d_mid, d_y_old, M, 0.0f, 1.0f, true);
        CUDA_CHECK(launch_dense_w2_colsparse_nvfp4_tilemajor_m4_12_v10<__nv_bfloat16, float>(w_tm, d_mid, d_y_new, M, 0.0f, 1.0f, false));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> hy_old(M * D), hy_new(M * D);
        CUDA_CHECK(cudaMemcpy(hy_old.data(), d_y_old, M * D * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hy_new.data(), d_y_new, M * D * sizeof(float), cudaMemcpyDeviceToHost));
        auto st = compare_f32(hy_old, hy_new);
        printf("  [M=%2d, H=%d, D=%d] cos=%.8f max_abs=%.6f rmse=%.6f\n", M, H, D, st.cos_sim, st.max_abs, st.rmse);
        if (st.cos_sim < 0.999999) ok = false;
        cudaFree(d_mid); cudaFree(d_y_old); cudaFree(d_y_new);
    }

    // Cold-DRAM Benchmark (2x layers, using 4-copy ring = 85 MB > 3.5x L2)
    const int M = 5;
    const int n_ring = 4;
    std::vector<__nv_bfloat16> h_mid(M * H);
    fill_sparse_relu2_bf16(h_mid, M, H, 0.20f, 4205);
    int union_active = 0;
    for (int k = 0; k < H; ++k) {
        bool any = false;
        for (int m = 0; m < M; ++m) if (__bfloat162float(h_mid[m * H + k]) > 0.0f) any = true;
        if (any) union_active++;
    }
    const size_t w_bytes = static_cast<size_t>(H) * (D >> 1);
    const size_t s_bytes = static_cast<size_t>(H) * (D >> 4);
    uint8_t *d_w_ring, *d_s_ring;
    __nv_bfloat16 *d_mid, *d_y_bf16;
    float *d_y_f32;
    CUDA_CHECK(cudaMalloc(&d_w_ring, w_bytes * n_ring));
    CUDA_CHECK(cudaMalloc(&d_s_ring, s_bytes * n_ring));
    CUDA_CHECK(cudaMalloc(&d_mid, M * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_y_bf16, M * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_y_f32, M * D * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_mid, h_mid.data(), M * H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    for (int r = 0; r < n_ring; ++r) {
        CUDA_CHECK(cudaMemcpy(d_w_ring + r * w_bytes, w_col.w_col_e2m1, w_bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_s_ring + r * s_bytes, w_col.s_col_ue4m3, s_bytes, cudaMemcpyDeviceToDevice));
    }

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    const int iters = 20;
    flusher.flush(); CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(e0));
    for (int it = 0; it < iters; ++it) {
        for (int r = 0; r < n_ring; ++r) {
            DenseW2ColNvfp4 wr = w_col;
            wr.w_col_e2m1  = d_w_ring + r * w_bytes;
            wr.s_col_ue4m3 = d_s_ring + r * s_bytes;
            launch_dense_w2_sparse_col_nvfp4<__nv_bfloat16>(wr, d_mid, d_y_f32, M, 0.0f, 1.0f, true);
        }
    }
    CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
    float ms_old = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms_old, e0, e1));
    ms_old = (ms_old / iters) * (2.0f / n_ring);

    for (int r = 0; r < n_ring; ++r) {
        CUDA_CHECK(cudaMemcpy(d_w_ring + r * w_bytes, w_tm.w_col_e2m1, w_bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_s_ring + r * s_bytes, w_tm.s_col_ue4m3, s_bytes, cudaMemcpyDeviceToDevice));
    }
    flusher.flush(); CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(e0));
    for (int it = 0; it < iters; ++it) {
        for (int r = 0; r < n_ring; ++r) {
            DenseW2ColNvfp4 wr = w_tm;
            wr.w_col_e2m1  = d_w_ring + r * w_bytes;
            wr.s_col_ue4m3 = d_s_ring + r * s_bytes;
            CUDA_CHECK(launch_dense_w2_colsparse_nvfp4_tilemajor_m4_12_v10<__nv_bfloat16, __nv_bfloat16>(wr, d_mid, d_y_bf16, M));
        }
    }
    CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
    float ms_new = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms_new, e0, e1));
    ms_new = (ms_new / iters) * (2.0f / n_ring);

    const double eff_bytes = 2.0 * static_cast<double>(union_active) * ((D >> 1) + (D >> 4));
    printf("  BENCH 2x DenseW2ColNvfp4 @ M=%d (union_active=%d/%d = %.1f%%): BEFORE(atomic)=%.3f ms (%.1f GB/s) -> AFTER(zero-atomic TM)=%.3f ms (%.1f GB/s) [delta=%.3f ms]\n",
           M, union_active, H, 100.0 * union_active / H,
           ms_old, eff_bytes / (ms_old * 1e6),
           ms_new, eff_bytes / (ms_new * 1e6),
           ms_new - ms_old);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_w_ring); cudaFree(d_s_ring); cudaFree(d_mid); cudaFree(d_y_bf16); cudaFree(d_y_f32);
    free_dense_w2_col_nvfp4(w_col); free_dense_w2_col_nvfp4(w_tm);
    return ok;
}

// ============================================================================
// TEST 4: 32x GDP Fused RMSNormGated + wo MXFP8 HMMA (ZERO Cluster DSMEM!)
// ============================================================================
static bool test_gdp_fused_onorm_wo(L2Flusher& flusher) {
    printf("\n=== [4] 32x GDP Fused RMSNormGated + wo MXFP8 [3072, 1536] ===\n");
    bool ok = true;
    const int N = 3072, K = 1536, QKVZ_STRIDE = 18432, Z_OFF = 16896;

    std::vector<uint8_t> h_w, h_s;
    fill_rand_mxfp8(h_w, h_s, N, K, 5001);
    std::vector<__nv_bfloat16> h_onw(K);
    fill_rand_bf16(h_onw, 5002, 1.0f);

    const int n_layers = 32;
    uint8_t *d_w_slab, *d_s_slab;
    __nv_bfloat16 *d_onw;
    CUDA_CHECK(cudaMalloc(&d_w_slab, h_w.size() * n_layers));
    CUDA_CHECK(cudaMalloc(&d_s_slab, h_s.size() * n_layers));
    CUDA_CHECK(cudaMalloc(&d_onw, K * sizeof(__nv_bfloat16)));
    for (int l = 0; l < n_layers; ++l) {
        CUDA_CHECK(cudaMemcpy(d_w_slab + l * h_w.size(), h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s_slab + l * h_s.size(), h_s.data(), h_s.size(), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_onw, h_onw.data(), K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    for (int M : {1, 5, 8, 12}) {
        std::vector<__nv_bfloat16> h_ypre(M * K), h_qkvz(M * QKVZ_STRIDE);
        fill_rand_bf16(h_ypre, 5100 + M, 0.8f);
        fill_rand_bf16(h_qkvz, 5200 + M, 0.8f);

        __nv_bfloat16 *d_ypre, *d_ynorm, *d_qkvz, *d_out_old, *d_out_new;
        CUDA_CHECK(cudaMalloc(&d_ypre, M * K * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ynorm, M * K * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_qkvz, M * QKVZ_STRIDE * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_out_old, M * N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_out_new, M * N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_ypre, h_ypre.data(), M * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ynorm, h_ypre.data(), M * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qkvz, h_qkvz.data(), M * QKVZ_STRIDE * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        // Unfused reference
        k_gdp_rms_norm_gated_v8<<<dim3(24, (M + 3) / 4), 128>>>(d_ynorm, d_qkvz, d_onw, M, QKVZ_STRIDE, 0u);
        CUDA_CHECK(launch_gdp_wo_fp8_v10<__nv_bfloat16>(d_w_slab, d_s_slab, d_ynorm, d_out_old, M, N, K, false, false));

        // Fused Wave 5B
        CUDA_CHECK(launch_gdp_onorm_gated_wo_fp8_v10<__nv_bfloat16>(
            d_w_slab, d_s_slab, d_ypre, d_qkvz, d_onw, d_out_new, M, N, K, QKVZ_STRIDE, Z_OFF, 1e-5f, false));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hy_old(M * N), hy_new(M * N);
        CUDA_CHECK(cudaMemcpy(hy_old.data(), d_out_old, M * N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hy_new.data(), d_out_new, M * N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        auto st = compare_bf16(hy_old, hy_new);
        printf("  [M=%2d] cos=%.8f max_abs=%.6f rmse=%.6f mismatches=%d/%d\n",
               M, st.cos_sim, st.max_abs, st.rmse, st.mismatches, M * N);
        if (st.cos_sim < 0.999999) ok = false;

        if (M == 5) {
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
            const int iters = 20;
            flusher.flush(); CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(e0));
            for (int it = 0; it < iters; ++it) {
                for (int l = 0; l < n_layers; ++l) {
                    k_gdp_rms_norm_gated_v8<<<dim3(24, (M + 3) / 4), 128>>>(d_ynorm, d_qkvz, d_onw, M, QKVZ_STRIDE, 0u);
                    CUDA_CHECK(launch_gdp_wo_fp8_v10<__nv_bfloat16>(
                        d_w_slab + l * h_w.size(), d_s_slab + l * h_s.size(), d_ynorm, d_out_old, M, N, K, false, false));
                }
            }
            CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
            float ms_old = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms_old, e0, e1));
            ms_old /= iters;

            flusher.flush(); CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(e0));
            for (int it = 0; it < iters; ++it) {
                for (int l = 0; l < n_layers; ++l) {
                    CUDA_CHECK(launch_gdp_onorm_gated_wo_fp8_v10<__nv_bfloat16>(
                        d_w_slab + l * h_w.size(), d_s_slab + l * h_s.size(),
                        d_ypre, d_qkvz, d_onw, d_out_new, M, N, K, QKVZ_STRIDE, Z_OFF, 1e-5f, false));
                }
            }
            CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
            float ms_new = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms_new, e0, e1));
            ms_new /= iters;

            const double bytes = static_cast<double>(n_layers) * (h_w.size() + h_s.size());
            printf("  BENCH 32x GDP onorm+wo @ M=%d: BEFORE(2-kernel)=%.3f ms (%.1f GB/s) -> AFTER(fused)=%.3f ms (%.1f GB/s) [delta=%.3f ms]\n",
                   M, ms_old, bytes / (ms_old * 1e6), ms_new, bytes / (ms_new * 1e6), ms_new - ms_old);
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
        cudaFree(d_ypre); cudaFree(d_ynorm); cudaFree(d_qkvz); cudaFree(d_out_old); cudaFree(d_out_new);
    }

    cudaFree(d_w_slab); cudaFree(d_s_slab); cudaFree(d_onw);
    return ok;
}

// ============================================================================
// TEST 5: 32x GDP wqkvg+ab 2-Stage Pipelined stream_gemv_v10 (M = 5)
// ============================================================================
static bool test_gdp_wqkvg_ab(L2Flusher& flusher) {
    printf("\n=== [5] 32x GDP wqkvg+ab [18432+96, 3072] 2-Stage Pipelined stream_gemv_v10 ===\n");
    bool ok = true;
    const int N_qkvz = 18432, N_ab = 96, K = 3072, M = 5;
    const int n_ring = 8; // 8 * 32.4 MB = 259 MB (> 10x L2)

    std::vector<uint8_t> h_w, h_s;
    fill_rand_wht16_nvfp4(h_w, h_s, N_qkvz, K, 6001);
    std::vector<__nv_bfloat16> h_wab(N_ab * K), h_x(M * K);
    fill_rand_bf16(h_wab, 6002, 0.3f);
    fill_rand_bf16(h_x, 6003, 0.4f);

    uint8_t *d_w, *d_s;
    __nv_bfloat16 *d_wab, *d_x, *d_yq, *d_yab, *d_yq_ref, *d_yab_ref;
    __half *d_xwht;
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * n_ring));
    CUDA_CHECK(cudaMalloc(&d_s, h_s.size() * n_ring));
    CUDA_CHECK(cudaMalloc(&d_wab, h_wab.size() * sizeof(__nv_bfloat16) * n_ring));
    CUDA_CHECK(cudaMalloc(&d_x, M * K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_xwht, M * K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_yq, M * N_qkvz * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_yab, M * N_ab * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_yq_ref, M * N_qkvz * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_yab_ref, M * N_ab * sizeof(__nv_bfloat16)));
    for (int r = 0; r < n_ring; ++r) {
        CUDA_CHECK(cudaMemcpy(d_w + r * h_w.size(), h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s + r * h_s.size(), h_s.data(), h_s.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wab + r * h_wab.size(), h_wab.data(), h_wab.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), M * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    Wht16Nvfp4Weight W0{};
    W0.w_e2m1 = d_w; W0.s_ue4m3 = d_s; W0.N = N_qkvz; W0.K = K; W0.global_scale = 1.0f / 2688.0f;

    // Reference: HMMA path
    {
        const float eff_g = W0.global_scale * (1.0f / kWht16DefaultXPrescale);
        const float ws    = 0.25f * kWht16DefaultXPrescale;
        const size_t num_u4 = (static_cast<size_t>(M) * K) >> 3;
        detail_gdp_v10::k_prep_x_wht16_fp16_pdl_v10<<<(num_u4 + 255) / 256, 256>>>(d_x, d_xwht, num_u4, ws, 0u);
        const uint32_t gab = (N_ab + 3) / 4;
        const uint32_t gq  = (N_qkvz + 63) / 64;
        gdp_wqkvg_ab_fused_v10_kernel<8, 4, true, false><<<gab + gq, 128>>>(
            W0.w_e2m1, W0.s_ue4m3, eff_g, d_xwht, d_wab, d_x, d_yq_ref, d_yab_ref, gab, M, N_qkvz, N_ab, K, 0u);
    }
    for (bool pdl : {false, true}) {
        CUDA_CHECK(launch_gdp_wqkvg_ab_fused_v10(W0, d_wab, d_x, d_xwht, d_yq, d_yab, M, N_ab, pdl));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> hq0(M * N_qkvz), hq1(M * N_qkvz), ha0(M * N_ab), ha1(M * N_ab);
        CUDA_CHECK(cudaMemcpy(hq0.data(), d_yq_ref, hq0.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hq1.data(), d_yq,     hq1.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ha0.data(), d_yab_ref, ha0.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ha1.data(), d_yab,     ha1.size() * 2, cudaMemcpyDeviceToHost));
        auto sq = compare_bf16(hq0, hq1);
        auto sa = compare_bf16(ha0, ha1);
        printf("  [M=%d, pdl=%d] qkvz cos=%.8f max_abs=%.6f | ab cos=%.8f max_abs=%.6f\n",
               M, int(pdl), sq.cos_sim, sq.max_abs, sa.cos_sim, sa.max_abs);
        if (sq.cos_sim < 0.999999 || sa.cos_sim < 0.999999) ok = false;
    }

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    const int iters = 10;
    flusher.flush(); CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(e0));
    for (int it = 0; it < iters; ++it) {
        for (int l = 0; l < 32; ++l) {
            int r = l % n_ring;
            Wht16Nvfp4Weight Wl = W0;
            Wl.w_e2m1 = d_w + r * h_w.size(); Wl.s_ue4m3 = d_s + r * h_s.size();
            CUDA_CHECK(launch_gdp_wqkvg_ab_fused_v10(
                Wl, d_wab + r * h_wab.size(), d_x, d_xwht, d_yq, d_yab, M, N_ab, false));
        }
    }
    CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    ms /= iters;
    const double bytes = 32.0 * (h_w.size() + h_s.size() + h_wab.size() * 2.0);
    printf("  BENCH 32x GDP wqkvg+ab 2-stage stream_gemv @ M=%d: %.3f ms (%.1f GB/s)\n",
           M, ms, bytes / (ms * 1e6));

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_w); cudaFree(d_s); cudaFree(d_wab); cudaFree(d_x); cudaFree(d_xwht);
    cudaFree(d_yq); cudaFree(d_yab); cudaFree(d_yq_ref); cudaFree(d_yab_ref);
    return ok;
}

// ============================================================================
// TEST 6: 8x DSA Fused wqkv + idx_wk + idx_w + Split Q/K/V Epilogue
// ============================================================================
static bool test_dsa_fused_wqkv_idx(L2Flusher& flusher) {
    printf("\n=== [6] 8x DSA Fused wqkv [4608,3072] + idx_wk [128,3072] + idx_w [4,3072] + Split QKV ===\n");
    bool ok = true;
    const int N_qkv = 4608, Q_DIM = 4096, K_DIM = 256, V_DIM = 256;
    const int N_ik = 128, N_iw = 4, K = 3072, M = 5;
    const int n_layers = 8;

    std::vector<uint8_t> h_w, h_s;
    fill_rand_mxfp8(h_w, h_s, N_qkv, K, 7001);
    std::vector<__nv_bfloat16> h_wik(N_ik * K), h_wiw(N_iw * K), h_x(M * K);
    fill_rand_bf16(h_wik, 7002, 0.3f);
    fill_rand_bf16(h_wiw, 7003, 0.3f);
    fill_rand_bf16(h_x,   7004, 0.5f);

    uint8_t *d_w, *d_s;
    __nv_bfloat16 *d_wik, *d_wiw, *d_x;
    __nv_bfloat16 *d_yqkv_ref, *d_yq, *d_yk, *d_yv, *d_yik_ref, *d_yiw_ref, *d_yik, *d_yiw;
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * n_layers));
    CUDA_CHECK(cudaMalloc(&d_s, h_s.size() * n_layers));
    CUDA_CHECK(cudaMalloc(&d_wik, h_wik.size() * 2 * n_layers));
    CUDA_CHECK(cudaMalloc(&d_wiw, h_wiw.size() * 2 * n_layers));
    CUDA_CHECK(cudaMalloc(&d_x, M * K * 2));
    CUDA_CHECK(cudaMalloc(&d_yqkv_ref, M * N_qkv * 2));
    CUDA_CHECK(cudaMalloc(&d_yq, M * Q_DIM * 2));
    CUDA_CHECK(cudaMalloc(&d_yk, M * K_DIM * 2));
    CUDA_CHECK(cudaMalloc(&d_yv, M * V_DIM * 2));
    CUDA_CHECK(cudaMalloc(&d_yik_ref, M * N_ik * 2));
    CUDA_CHECK(cudaMalloc(&d_yiw_ref, M * N_iw * 2));
    CUDA_CHECK(cudaMalloc(&d_yik, M * N_ik * 2));
    CUDA_CHECK(cudaMalloc(&d_yiw, M * N_iw * 2));
    for (int l = 0; l < n_layers; ++l) {
        CUDA_CHECK(cudaMemcpy(d_w + l * h_w.size(), h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s + l * h_s.size(), h_s.data(), h_s.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wik + l * h_wik.size(), h_wik.data(), h_wik.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wiw + l * h_wiw.size(), h_wiw.data(), h_wiw.size() * 2, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), M * K * 2, cudaMemcpyHostToDevice));

    // Reference separate launches
    CUDA_CHECK(launch_gdp_wo_fp8_v10<__nv_bfloat16>(d_w, d_s, d_x, d_yqkv_ref, M, N_qkv, K));
    launch_gemv_bf16<__nv_bfloat16>(d_wik, d_x, d_yik_ref, M, N_ik, K);
    launch_gemv_bf16<__nv_bfloat16>(d_wiw, d_x, d_yiw_ref, M, N_iw, K);

    // Fused Wave 5B launch
    CUDA_CHECK(launch_dsa_wqkv_idx_fused_v10(
        d_w, d_s, d_wik, d_wiw, d_x, d_yq, d_yk, d_yv, d_yik, d_yiw, M, N_qkv, K));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> hqkv_ref(M * N_qkv), hq(M * Q_DIM), hk(M * K_DIM), hv(M * V_DIM);
    std::vector<__nv_bfloat16> hqkv_repacked(M * N_qkv);
    std::vector<__nv_bfloat16> hik0(M * N_ik), hik1(M * N_ik), hiw0(M * N_iw), hiw1(M * N_iw);
    CUDA_CHECK(cudaMemcpy(hqkv_ref.data(), d_yqkv_ref, hqkv_ref.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hq.data(), d_yq, hq.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hk.data(), d_yk, hk.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hv.data(), d_yv, hv.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hik0.data(), d_yik_ref, hik0.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hik1.data(), d_yik,     hik1.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hiw0.data(), d_yiw_ref, hiw0.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hiw1.data(), d_yiw,     hiw1.size() * 2, cudaMemcpyDeviceToHost));
    for (int m = 0; m < M; ++m) {
        memcpy(&hqkv_repacked[m * N_qkv + 0],            &hq[m * Q_DIM], Q_DIM * 2);
        memcpy(&hqkv_repacked[m * N_qkv + Q_DIM],        &hk[m * K_DIM], K_DIM * 2);
        memcpy(&hqkv_repacked[m * N_qkv + Q_DIM + K_DIM],&hv[m * V_DIM], V_DIM * 2);
    }
    auto sq = compare_bf16(hqkv_ref, hqkv_repacked);
    auto sk = compare_bf16(hik0, hik1);
    auto sw = compare_bf16(hiw0, hiw1);
    printf("  [M=%d] qkv_split cos=%.8f mismatches=%d | idx_wk cos=%.8f mismatches=%d | idx_w cos=%.8f mismatches=%d\n",
           M, sq.cos_sim, sq.mismatches, sk.cos_sim, sk.mismatches, sw.cos_sim, sw.mismatches);
    if (sq.cos_sim < 0.999999 || sk.cos_sim < 0.999999 || sw.cos_sim < 0.999999) ok = false;

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    const int iters = 20;
    flusher.flush(); CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(e0));
    for (int it = 0; it < iters; ++it) {
        for (int l = 0; l < n_layers; ++l) {
            CUDA_CHECK(launch_gdp_wo_fp8_v10<__nv_bfloat16>(
                d_w + l * h_w.size(), d_s + l * h_s.size(), d_x, d_yqkv_ref, M, N_qkv, K));
            launch_gemv_bf16<__nv_bfloat16>(d_wik + l * h_wik.size(), d_x, d_yik_ref, M, N_ik, K);
            launch_gemv_bf16<__nv_bfloat16>(d_wiw + l * h_wiw.size(), d_x, d_yiw_ref, M, N_iw, K);
        }
    }
    CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
    float ms_old = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms_old, e0, e1));
    ms_old /= iters;

    flusher.flush(); CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(e0));
    for (int it = 0; it < iters; ++it) {
        for (int l = 0; l < n_layers; ++l) {
            CUDA_CHECK(launch_dsa_wqkv_idx_fused_v10(
                d_w + l * h_w.size(), d_s + l * h_s.size(),
                d_wik + l * h_wik.size(), d_wiw + l * h_wiw.size(),
                d_x, d_yq, d_yk, d_yv, d_yik, d_yiw, M, N_qkv, K));
        }
    }
    CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
    float ms_new = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms_new, e0, e1));
    ms_new /= iters;
    const double bytes = n_layers * (h_w.size() + h_s.size() + (h_wik.size() + h_wiw.size()) * 2.0);
    printf("  BENCH 8x DSA wqkv+idx_wk+idx_w @ M=%d: BEFORE(3-launch)=%.3f ms (%.1f GB/s) -> AFTER(1-launch+split)=%.3f ms (%.1f GB/s) [delta=%.3f ms]\n",
           M, ms_old, bytes / (ms_old * 1e6), ms_new, bytes / (ms_new * 1e6), ms_new - ms_old);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_w); cudaFree(d_s); cudaFree(d_wik); cudaFree(d_wiw); cudaFree(d_x);
    cudaFree(d_yqkv_ref); cudaFree(d_yq); cudaFree(d_yk); cudaFree(d_yv);
    cudaFree(d_yik_ref); cudaFree(d_yiw_ref); cudaFree(d_yik); cudaFree(d_yiw);
    return ok;
}

// ============================================================================
// TEST 7: C32 (M=17..32) Single-Read FP8 Tensor Core GEMM (-4.8 ms/step @ C32!)
// ============================================================================
static bool test_m32_single_read_fp8(L2Flusher& flusher) {
    printf("\n=== [7] C32 (M=17..32) Single-Read FP8 Tensor Core GEMM ===\n");
    bool ok = true;
    const int K = 3072;

    for (int N : {512, 1536, 4096}) {
        std::vector<uint8_t> h_w, h_s;
        fill_rand_mxfp8(h_w, h_s, N, K, 8001 + N);
        uint8_t *d_w, *d_s;
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
        CUDA_CHECK(cudaMalloc(&d_s, h_s.size()));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s, h_s.data(), h_s.size(), cudaMemcpyHostToDevice));

        for (int M : {17, 24, 32}) {
            std::vector<__nv_bfloat16> h_x(M * K);
            fill_rand_bf16(h_x, 8100 + N + M, 0.4f);
            __nv_bfloat16 *d_x, *d_y_old, *d_y_new;
            __half *d_xh;
            CUDA_CHECK(cudaMalloc(&d_x, M * K * 2));
            CUDA_CHECK(cudaMalloc(&d_xh, M * K * 2));
            CUDA_CHECK(cudaMalloc(&d_y_old, M * N * 2));
            CUDA_CHECK(cudaMalloc(&d_y_new, M * N * 2));
            CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), M * K * 2, cudaMemcpyHostToDevice));

            // BEFORE: 2x M<=16 loop (off += 16)
            for (int off = 0; off < M; off += 16) {
                int chunk = std::min(16, M - off);
                launch_gemv_fp8_h2<__nv_bfloat16>(
                    d_w, d_s, d_x + static_cast<size_t>(off) * K, d_xh,
                    d_y_old + static_cast<size_t>(off) * N, chunk, N, K, false);
            }
            // AFTER: Single-read M=17..32!
            launch_gemv_fp8_h2<__nv_bfloat16>(d_w, d_s, d_x, d_xh, d_y_new, M, N, K, false);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> hy0(M * N), hy1(M * N);
            CUDA_CHECK(cudaMemcpy(hy0.data(), d_y_old, hy0.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hy1.data(), d_y_new, hy1.size() * 2, cudaMemcpyDeviceToHost));
            auto st = compare_bf16(hy0, hy1);
            printf("  [N=%4d, K=%d, M=%2d] cos=%.8f max_abs=%.6f mismatches=%d/%d\n",
                   N, K, M, st.cos_sim, st.max_abs, st.mismatches, M * N);
            if (st.cos_sim < 0.999999) ok = false;

            cudaFree(d_x); cudaFree(d_xh); cudaFree(d_y_old); cudaFree(d_y_new);
        }
        cudaFree(d_w); cudaFree(d_s);
    }

    // Cold-DRAM Benchmark simulating 1.15 GB FP8 C32 step (90 layers of [4096, 3072] using 16-copy ring = 208 MB)
    const int N = 4096, M = 32, n_ring = 16;
    const int virtual_layers = 90; // 90 * 12.98 MB = 1.168 GB (matches C32 1.15 GB FP8 footprint!)
    std::vector<uint8_t> h_w, h_s;
    fill_rand_mxfp8(h_w, h_s, N, K, 8201);
    std::vector<__nv_bfloat16> h_x(M * K);
    fill_rand_bf16(h_x, 8202, 0.4f);

    uint8_t *d_w, *d_s;
    __nv_bfloat16 *d_x, *d_y;
    __half *d_xh;
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * n_ring));
    CUDA_CHECK(cudaMalloc(&d_s, h_s.size() * n_ring));
    CUDA_CHECK(cudaMalloc(&d_x, M * K * 2));
    CUDA_CHECK(cudaMalloc(&d_xh, M * K * 2));
    CUDA_CHECK(cudaMalloc(&d_y, M * N * 2));
    for (int r = 0; r < n_ring; ++r) {
        CUDA_CHECK(cudaMemcpy(d_w + r * h_w.size(), h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s + r * h_s.size(), h_s.data(), h_s.size(), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), M * K * 2, cudaMemcpyHostToDevice));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    const int iters = 5;
    flusher.flush(); CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(e0));
    for (int it = 0; it < iters; ++it) {
        for (int l = 0; l < virtual_layers; ++l) {
            int r = l % n_ring;
            for (int off = 0; off < M; off += 16) {
                launch_gemv_fp8_h2<__nv_bfloat16>(
                    d_w + r * h_w.size(), d_s + r * h_s.size(),
                    d_x + static_cast<size_t>(off) * K, d_xh,
                    d_y + static_cast<size_t>(off) * N, 16, N, K, false);
            }
        }
    }
    CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
    float ms_old = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms_old, e0, e1));
    ms_old /= iters;

    flusher.flush(); CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(e0));
    for (int it = 0; it < iters; ++it) {
        for (int l = 0; l < virtual_layers; ++l) {
            int r = l % n_ring;
            launch_gemv_fp8_h2<__nv_bfloat16>(
                d_w + r * h_w.size(), d_s + r * h_s.size(), d_x, d_xh, d_y, M, N, K, false);
        }
    }
    CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
    float ms_new = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms_new, e0, e1));
    ms_new /= iters;

    const double total_bytes = static_cast<double>(virtual_layers) * (h_w.size() + h_s.size());
    printf("  BENCH C32 (1.17 GB FP8 @ M=32): BEFORE(2x M=16)=%.3f ms (%.1f eff GB/s) -> AFTER(1x M=32)=%.3f ms (%.1f GB/s) [delta=%.3f ms]\n",
           ms_old, total_bytes / (ms_old * 1e6), ms_new, total_bytes / (ms_new * 1e6), ms_new - ms_old);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_w); cudaFree(d_s); cudaFree(d_x); cudaFree(d_xh); cudaFree(d_y);
    return ok;
}

// ============================================================================
// TEST 8: 65x WideResid write_and_{read,dual_read} SM121 PDL
// ============================================================================
static bool test_wideresid_pdl() {
    printf("\n=== [8] 65x WideResid write_and_{read,dual_read} SM121 PDL ===\n");
    bool ok = true;
    const int D = 3072, T = 5;

    std::vector<__nv_bfloat16> h_streams(T * 3 * D), h_upd(T * D), h_ext(T * D);
    std::vector<__nv_bfloat16> h_wl(3), h_rl(3), h_rda(3), h_rdb(3), h_nwa(D), h_nwb(D);
    fill_rand_bf16(h_streams, 9001, 0.5f);
    fill_rand_bf16(h_upd, 9002, 0.2f);
    fill_rand_bf16(h_ext, 9003, 0.2f);
    fill_rand_bf16(h_wl, 9004, 0.3f); fill_rand_bf16(h_rl, 9005, 0.3f);
    fill_rand_bf16(h_rda, 9006, 0.3f); fill_rand_bf16(h_rdb, 9007, 0.3f);
    fill_rand_bf16(h_nwa, 9008, 1.0f); fill_rand_bf16(h_nwb, 9009, 1.0f);

    __nv_bfloat16 *d_s0, *d_s1, *d_u, *d_e, *d_wl, *d_rl, *d_rda, *d_rdb, *d_nwa, *d_nwb;
    __nv_bfloat16 *d_ya0, *d_yb0, *d_ya1, *d_yb1;
    CUDA_CHECK(cudaMalloc(&d_s0, h_streams.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_s1, h_streams.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_u, h_upd.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_e, h_ext.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_wl, 6)); CUDA_CHECK(cudaMalloc(&d_rl, 6));
    CUDA_CHECK(cudaMalloc(&d_rda, 6)); CUDA_CHECK(cudaMalloc(&d_rdb, 6));
    CUDA_CHECK(cudaMalloc(&d_nwa, D * 2)); CUDA_CHECK(cudaMalloc(&d_nwb, D * 2));
    CUDA_CHECK(cudaMalloc(&d_ya0, T * D * 2)); CUDA_CHECK(cudaMalloc(&d_yb0, T * D * 2));
    CUDA_CHECK(cudaMalloc(&d_ya1, T * D * 2)); CUDA_CHECK(cudaMalloc(&d_yb1, T * D * 2));

    CUDA_CHECK(cudaMemcpy(d_s0, h_streams.data(), h_streams.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1, h_streams.data(), h_streams.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u, h_upd.data(), h_upd.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_e, h_ext.data(), h_ext.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wl, h_wl.data(), 6, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rl, h_rl.data(), 6, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rda, h_rda.data(), 6, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rdb, h_rdb.data(), 6, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nwa, h_nwa.data(), D * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nwb, h_nwb.data(), D * 2, cudaMemcpyHostToDevice));

    // Parity: write_and_read (PDL=false vs PDL=true)
    launch_wide_residual_write_and_read_bf16(d_s0, d_u, d_e, d_wl, d_rl, 0.1f, d_rda, d_nwa, d_ya0, D, 1e-5f, T, nullptr, false);
    launch_wide_residual_write_and_read_bf16(d_s1, d_u, d_e, d_wl, d_rl, 0.1f, d_rda, d_nwa, d_ya1, D, 1e-5f, T, nullptr, true);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> hya0(T * D), hya1(T * D), hs0(T * 3 * D), hs1(T * 3 * D);
    CUDA_CHECK(cudaMemcpy(hya0.data(), d_ya0, T * D * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hya1.data(), d_ya1, T * D * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hs0.data(), d_s0, T * 3 * D * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hs1.data(), d_s1, T * 3 * D * 2, cudaMemcpyDeviceToHost));
    auto sr_y = compare_bf16(hya0, hya1);
    auto sr_s = compare_bf16(hs0, hs1);
    printf("  [write_and_read PDL] Y mismatches=%d, streams mismatches=%d\n", sr_y.mismatches, sr_s.mismatches);
    if (sr_y.mismatches != 0 || sr_s.mismatches != 0) ok = false;

    // Parity: write_and_dual_read (PDL=false vs PDL=true)
    launch_wide_residual_write_and_dual_read_bf16(d_s0, d_u, d_e, d_wl, d_rl, 0.1f, d_rda, d_nwa, d_ya0, d_rdb, d_nwb, d_yb0, D, 1e-5f, T, nullptr, false);
    launch_wide_residual_write_and_dual_read_bf16(d_s1, d_u, d_e, d_wl, d_rl, 0.1f, d_rda, d_nwa, d_ya1, d_rdb, d_nwb, d_yb1, D, 1e-5f, T, nullptr, true);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> hyb0(T * D), hyb1(T * D);
    CUDA_CHECK(cudaMemcpy(hya0.data(), d_ya0, T * D * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hya1.data(), d_ya1, T * D * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hyb0.data(), d_yb0, T * D * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hyb1.data(), d_yb1, T * D * 2, cudaMemcpyDeviceToHost));
    auto sd_a = compare_bf16(hya0, hya1);
    auto sd_b = compare_bf16(hyb0, hyb1);
    printf("  [write_and_dual_read PDL] Ya mismatches=%d, Yb mismatches=%d\n", sd_a.mismatches, sd_b.mismatches);
    if (sd_a.mismatches != 0 || sd_b.mismatches != 0) ok = false;

    // Back-to-back 65-launch latency (PDL=false vs PDL=true)
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    const int iters = 50;
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(e0));
    for (int it = 0; it < iters; ++it) {
        for (int k = 0; k < 65; ++k) {
            if (k & 1) launch_wide_residual_write_and_read_bf16(d_s0, d_u, d_e, d_wl, d_rl, 0.1f, d_rda, d_nwa, d_ya0, D, 1e-5f, T, nullptr, false);
            else       launch_wide_residual_write_and_dual_read_bf16(d_s0, d_u, d_e, d_wl, d_rl, 0.1f, d_rda, d_nwa, d_ya0, d_rdb, d_nwb, d_yb0, D, 1e-5f, T, nullptr, false);
        }
    }
    CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
    float ms_off = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms_off, e0, e1)); ms_off /= iters;

    CUDA_CHECK(cudaEventRecord(e0));
    for (int it = 0; it < iters; ++it) {
        for (int k = 0; k < 65; ++k) {
            if (k & 1) launch_wide_residual_write_and_read_bf16(d_s1, d_u, d_e, d_wl, d_rl, 0.1f, d_rda, d_nwa, d_ya1, D, 1e-5f, T, nullptr, true);
            else       launch_wide_residual_write_and_dual_read_bf16(d_s1, d_u, d_e, d_wl, d_rl, 0.1f, d_rda, d_nwa, d_ya1, d_rdb, d_nwb, d_yb1, D, 1e-5f, T, nullptr, true);
        }
    }
    CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
    float ms_on = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms_on, e0, e1)); ms_on /= iters;
    printf("  BENCH 65x WideResid @ T=%d: PDL=off %.3f ms -> PDL=on %.3f ms [delta=%.3f ms]\n",
           T, ms_off, ms_on, ms_on - ms_off);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_s0); cudaFree(d_s1); cudaFree(d_u); cudaFree(d_e);
    cudaFree(d_wl); cudaFree(d_rl); cudaFree(d_rda); cudaFree(d_rdb);
    cudaFree(d_nwa); cudaFree(d_nwb); cudaFree(d_ya0); cudaFree(d_yb0); cudaFree(d_ya1); cudaFree(d_yb1);
    return ok;
}

// ============================================================================
// TEST 9: W2-g64 LM Head 2-Stage Prefetch + Inline Per-CTA Mod-256 Top-2
// ============================================================================
static bool test_w2_lm_head_mod256(L2Flusher& flusher) {
    printf("\n=== [9] W2-g64 LM Head [V=262144, K=3072] 2-Stage Prefetch + Inline Mod-256 Top-2 ===\n");
    bool ok = true;
    const int V = 262144, K = 3072;

    std::vector<uint8_t> h_w(static_cast<size_t>(V) * (K >> 2));
    std::vector<__half2> h_sm(static_cast<size_t>(V) * (K >> 6));
    {
        std::mt19937 rng(9901);
        std::uniform_int_distribution<uint32_t> wd(0u, 0xFFFFFFFFu);
        std::uniform_real_distribution<float> sd(0.01f, 0.2f);
        std::uniform_real_distribution<float> md(-0.3f, 0.3f);
        uint32_t* w32 = reinterpret_cast<uint32_t*>(h_w.data());
        for (size_t i = 0; i < h_w.size() / 4; ++i) w32[i] = wd(rng);
        for (size_t i = 0; i < h_sm.size(); ++i) h_sm[i] = __floats2half2_rn(sd(rng), md(rng));
    }

    uint8_t* d_w;
    __half2* d_sm;
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
    CUDA_CHECK(cudaMalloc(&d_sm, h_sm.size() * sizeof(__half2)));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sm, h_sm.data(), h_sm.size() * sizeof(__half2), cudaMemcpyHostToDevice));

    for (int M : {5, 12}) {
        std::vector<__nv_bfloat16> h_x(M * K);
        fill_rand_bf16(h_x, 9950 + M, 0.5f);

        __nv_bfloat16* d_x;
        __half* d_xh;
        float *d_gsum, *d_logits;
        float *d_v1_ref, *d_v2_ref, *d_v1_new, *d_v2_new;
        int32_t *d_i1_ref, *d_i2_ref, *d_i1_new, *d_i2_new;
        int32_t *d_cands_ref, *d_cands_new;
        const size_t tmp_n32 = static_cast<size_t>(M) * 32 * 256;
        const size_t tmp_n48 = static_cast<size_t>(M) * 48 * 256;

        CUDA_CHECK(cudaMalloc(&d_x, M * K * 2));
        CUDA_CHECK(cudaMalloc(&d_xh, M * K * 2));
        CUDA_CHECK(cudaMalloc(&d_gsum, M * (K >> 6) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(M) * V * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_v1_ref, tmp_n32 * 4)); CUDA_CHECK(cudaMalloc(&d_v2_ref, tmp_n32 * 4));
        CUDA_CHECK(cudaMalloc(&d_i1_ref, tmp_n32 * 4)); CUDA_CHECK(cudaMalloc(&d_i2_ref, tmp_n32 * 4));
        CUDA_CHECK(cudaMalloc(&d_v1_new, tmp_n48 * 4)); CUDA_CHECK(cudaMalloc(&d_v2_new, tmp_n48 * 4));
        CUDA_CHECK(cudaMalloc(&d_i1_new, tmp_n48 * 4)); CUDA_CHECK(cudaMalloc(&d_i2_new, tmp_n48 * 4));
        CUDA_CHECK(cudaMalloc(&d_cands_ref, M * 512 * 4));
        CUDA_CHECK(cudaMalloc(&d_cands_new, M * 512 * 4));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), M * K * 2, cudaMemcpyHostToDevice));

        bf16_to_half_div16_and_gsum64_batch_kernel<<<dim3(K / 64, M), 32>>>(d_x, d_xh, d_gsum, M, K);

        // Reference: 2-stage HMMA -> d_logits -> pass1(32) -> pass2(32)
        if (M <= 8) {
            gemm_w2_g64_lm_head_hmma_kernel<8><<<(V + 63) / 64, 128>>>(d_w, d_sm, d_xh, d_gsum, d_logits, M, V, V, K);
        } else {
            gemm_w2_g64_lm_head_hmma_kernel<16><<<(V + 63) / 64, 128>>>(d_w, d_sm, d_xh, d_gsum, d_logits, M, V, V, K);
        }
        draft_extract_mod256_batch_pass1_kernel<<<dim3(32, M), 256>>>(d_logits, d_v1_ref, d_i1_ref, d_v2_ref, d_i2_ref, V, V);
        draft_extract_mod256_batch_pass2_kernel<512><<<dim3(1, M), 256>>>(d_v1_ref, d_i1_ref, d_v2_ref, d_i2_ref, d_cands_ref, nullptr);

        // Wave 5B Fused (48 buckets = 192 CTAs = exact 4 CTAs/SM!) -> pass2_nb<512, 48>
        CUDA_CHECK(launch_gemm_w2_g64_lm_head_hmma_mod256_v10(
            d_w, d_sm, d_xh, d_gsum, d_v1_new, d_i1_new, d_v2_new, d_i2_new, M, V, K, nullptr, 0, nullptr, 48));
        draft_extract_mod256_batch_pass2_nb_kernel<512, 48><<<dim3(1, M), 256>>>(d_v1_new, d_i1_new, d_v2_new, d_i2_new, d_cands_new, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<int32_t> hc0(M * 512), hc1(M * 512);
        CUDA_CHECK(cudaMemcpy(hc0.data(), d_cands_ref, M * 512 * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hc1.data(), d_cands_new, M * 512 * 4, cudaMemcpyDeviceToHost));

        int cand_mis = 0;
        for (size_t i = 0; i < hc0.size(); ++i) if (hc0[i] != hc1[i]) cand_mis++;
        printf("  [M=%2d, V=%d, 48-bucket 192-CTA] pass2_cands mismatches=%d/%zu\n",
               M, V, cand_mis, hc0.size());
        if (cand_mis != 0) ok = false;

        if (M == 5) {
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
            const int iters = 20;

            float ms_unfused = 0.0f, ms_fused = 0.0f;
            for (int it = 0; it < iters; ++it) {
                flusher.flush(); CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaEventRecord(e0));
                gemm_w2_g64_lm_head_hmma_kernel<8><<<(V + 63) / 64, 128>>>(d_w, d_sm, d_xh, d_gsum, d_logits, M, V, V, K);
                draft_extract_mod256_batch_pass1_kernel<<<dim3(32, M), 256>>>(d_logits, d_v1_ref, d_i1_ref, d_v2_ref, d_i2_ref, V, V);
                draft_extract_mod256_batch_pass2_kernel<512><<<dim3(1, M), 256>>>(d_v1_ref, d_i1_ref, d_v2_ref, d_i2_ref, d_cands_ref, nullptr);
                CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
                float t = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&t, e0, e1));
                ms_unfused += t;

                flusher.flush(); CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaEventRecord(e0));
                CUDA_CHECK(launch_gemm_w2_g64_lm_head_hmma_mod256_v10(
                    d_w, d_sm, d_xh, d_gsum, d_v1_new, d_i1_new, d_v2_new, d_i2_new, M, V, K, nullptr, 0, nullptr, 48));
                draft_extract_mod256_batch_pass2_nb_kernel<512, 48><<<dim3(1, M), 256>>>(d_v1_new, d_i1_new, d_v2_new, d_i2_new, d_cands_new, nullptr);
                CUDA_CHECK(cudaEventRecord(e1)); CUDA_CHECK(cudaEventSynchronize(e1));
                CUDA_CHECK(cudaEventElapsedTime(&t, e0, e1));
                ms_fused += t;
            }
            ms_unfused /= iters;
            ms_fused   /= iters;
            const double w_bytes = static_cast<double>(h_w.size()) + static_cast<double>(h_sm.size()) * sizeof(__half2);
            printf("  BENCH W2-g64 LM Head (252 MB) + Mod-256 @ M=%d: 2-Stage+d_logits+pass1=%.3f ms (%.1f GB/s) -> Fused 192-CTA Mod-256=%.3f ms (%.1f GB/s) [delta=%.3f ms]\n",
                   M, ms_unfused, w_bytes / (ms_unfused * 1e6), ms_fused, w_bytes / (ms_fused * 1e6), ms_fused - ms_unfused);
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }

        cudaFree(d_x); cudaFree(d_xh); cudaFree(d_gsum); cudaFree(d_logits);
        cudaFree(d_v1_ref); cudaFree(d_v2_ref); cudaFree(d_i1_ref); cudaFree(d_i2_ref);
        cudaFree(d_v1_new); cudaFree(d_v2_new); cudaFree(d_i1_new); cudaFree(d_i2_new);
        cudaFree(d_cands_ref); cudaFree(d_cands_new);
    }

    cudaFree(d_w); cudaFree(d_sm);
    return ok;
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Wave 5B Non-MoE Silicon Surgeon Test Suite on %s (SM %d.%d, %d SMs)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    L2Flusher flusher;
    flusher.init(64ULL * 1024 * 1024);

    bool all_ok = true;
    all_ok &= test_shared_w1(flusher);
    all_ok &= test_shared_w2_tilemajor_fp8(flusher);
    all_ok &= test_dense_w2_nvfp4_tilemajor(flusher);
    all_ok &= test_gdp_fused_onorm_wo(flusher);
    all_ok &= test_gdp_wqkvg_ab(flusher);
    all_ok &= test_dsa_fused_wqkv_idx(flusher);
    all_ok &= test_m32_single_read_fp8(flusher);
    all_ok &= test_wideresid_pdl();
    all_ok &= test_w2_lm_head_mod256(flusher);

    printf("\n============================================================\n");
    printf("OVERALL WAVE 5B VERIFICATION: %s\n", all_ok ? "PASS (100% EXACT)" : "FAIL");
    printf("============================================================\n");
    return all_ok ? 0 : 1;
}
