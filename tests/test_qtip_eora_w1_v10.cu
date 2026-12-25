// ============================================================================
// spark.cu v10-turbo — Pillar 2B (Turbo-B) Verification & Live GB10 Benchmark:
//   Zero-Spill `3INST` QTIP-2b + Decoupled SVD-EoRA r=16 Hyb `W1` Engine
//   with EoRA-First Conformal Early-Exit (`kernels_qtip_eora_w1_v10.cuh`)
//
// Tests:
//   1. Exhaustive bit-exact verification of `qtip_3inst_decode_state16` (all
//      65,536 states!), `qtip_3inst_decode_u32` (1,024 random words), `WHT-16`,
//      and `Bent-WHT-64` vs FP64 CPU reference.
//   2. End-to-end FP64 CPU reference parity across M = 1, 4, 5, 8, 12, 16
//      (under 16 MiB VRAM!):
//      - `c_eora = 0.0f` (full decode): max_abs_err < 1e-3, cos >= 0.999999
//        (covering g64 scales, per-row scale fallback, per-col U scales,
//        project_x_perp=true/false, perp_norm<0 dead rows, w1_alive_mask!)
//      - `c_eora = 1.0f` (exact Cauchy-Schwarz bound): BIT-EXACT 0.0 error!
//      - `c_eora = 0.45f` (conformal early-exit): skips 55-75%+ at cos >= 0.9999!
//   3. Live GB10 Cold-DRAM 28-Layer Wall-Clock Microbenchmark (E=512, k=10,
//      N_mid=4096, K_lat=768, M=1,4,5,8, 70% & 80% ReLU^2 sparsity):
//      Compares Dense MXFP4-S2 vs Wave 2B-1 Bit-Plane W1 vs QTIP-2b+DecSVD
//      (c_eora=0 full decode) vs QTIP-2b+DecSVD (c_eora=0.45 EoRA-First)!
// ============================================================================

#include "kernels_mxfp4.cuh"
#include "kernels_bitplane_w1_v10.cuh"
#include "kernels_qtip_eora_w1_v10.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace chonk::kernels;
using namespace spark_v10::bitplane_w1;
using namespace spark_v10::qtip_eora_w1;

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

struct Parity {
    float  max_abs = 0.0f;
    double cosine  = 1.0;
};

static Parity eval_parity_f64_vs_half(const std::vector<double>& ref, const std::vector<__half>& got) {
    TEST_ASSERT(ref.size() == got.size(), "size mismatch");
    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    float max_e = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = ref[i];
        const double b = static_cast<double>(__half2float(got[i]));
        max_e = std::max(max_e, static_cast<float>(std::fabs(a - b)));
        dot += a * b;
        n1  += a * a;
        n2  += b * b;
    }
    Parity p;
    p.max_abs = max_e;
    p.cosine  = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2)))
                                       : ((n1 == 0.0 && n2 == 0.0) ? 1.0 : 0.0);
    return p;
}

static Parity eval_parity_half(const std::vector<__half>& ref, const std::vector<__half>& got) {
    TEST_ASSERT(ref.size() == got.size(), "size mismatch");
    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    float max_e = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = static_cast<double>(__half2float(ref[i]));
        const double b = static_cast<double>(__half2float(got[i]));
        max_e = std::max(max_e, static_cast<float>(std::fabs(a - b)));
        dot += a * b;
        n1  += a * a;
        n2  += b * b;
    }
    Parity p;
    p.max_abs = max_e;
    p.cosine  = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2)))
                                       : ((n1 == 0.0 && n2 == 0.0) ? 1.0 : 0.0);
    return p;
}

static double clamped_relu2_f64(double x, double clamp_scale = 16.0) {
    const double c = clamp_scale * std::tanh(x / clamp_scale);
    const double r = (c > 0.0) ? c : 0.0;
    return r * r;
}

// ============================================================================
// Test 1: Exhaustive Bit-Exact `3INST` ALU Decode + `WHT-16` / `Bent-WHT-64`
// ============================================================================
__global__ void k_test_3inst_all65536(float* __restrict__ out_f32) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= 65536) return;
    const __half2 h2 = qtip_3inst_decode_state16(static_cast<uint32_t>(idx));
    const float2  f2 = __half22float2(h2);
    out_f32[idx * 2 + 0] = f2.x;
    out_f32[idx * 2 + 1] = f2.y;
}

__global__ void k_test_3inst_u32_stream(
    const uint32_t* __restrict__ cur_words,
    const uint32_t* __restrict__ prev_words,
    float* __restrict__ out_f32,
    int n_words) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_words) return;
    __half2 h[8];
    qtip_3inst_decode_u32(cur_words[idx], h, prev_words[idx]);
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const float2 f2 = __half22float2(h[p]);
        out_f32[idx * 16 + 2 * p + 0] = f2.x;
        out_f32[idx * 16 + 2 * p + 1] = f2.y;
    }
}

__global__ void k_test_wht_gpu(
    const float* __restrict__ in64,
    float* __restrict__ out64,
    const float* __restrict__ in16,
    float* __restrict__ out16) {
    const int tid = threadIdx.x;
    if (tid < 32) {
        float v0 = in64[tid];
        float v1 = in64[tid + 32];
        qtip_wht64_bent_warp_f32(v0, v1, tid);
        out64[tid]      = v0;
        out64[tid + 32] = v1;
    }
    if (tid < 16) {
        out16[tid] = qtip_wht16_warp_f32(in16[tid], tid);
    }
}

static void test_3inst_and_wht_bit_exact() {
    std::printf("[Test 1] Exhaustive Bit-Exact 3INST ALU (all 65,536 states) + u32 Stream + WHT-16/64...\n");

    // 1a. All 65,536 states of qtip_3inst_decode_state16
    float* d_all = nullptr;
    CUDA_CHECK(cudaMalloc(&d_all, 65536 * 2 * sizeof(float)));
    k_test_3inst_all65536<<<256, 256>>>(d_all);
    std::vector<float> h_all(65536 * 2);
    CUDA_CHECK(cudaMemcpy(h_all.data(), d_all, h_all.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_all));

    double max_err_all = 0.0;
    double sum_w = 0.0, sum_w2 = 0.0;
    for (uint32_t s = 0; s < 65536u; ++s) {
        const uint32_t h  = s * kQtip3InstLcgA + kQtip3InstLcgB;
        const double ref0 = static_cast<double>(static_cast<int>(h & 0xFFu) - static_cast<int>((h >> 8) & 0xFFu)) / 128.0;
        const double ref1 = static_cast<double>(static_cast<int>((h >> 16) & 0xFFu) - static_cast<int>((h >> 24) & 0xFFu)) / 128.0;
        max_err_all = std::max(max_err_all, std::fabs(static_cast<double>(h_all[s * 2 + 0]) - ref0));
        max_err_all = std::max(max_err_all, std::fabs(static_cast<double>(h_all[s * 2 + 1]) - ref1));
        sum_w  += ref0 + ref1;
        sum_w2 += ref0 * ref0 + ref1 * ref1;
    }
    const double mean_w = sum_w / (65536.0 * 2.0);
    const double std_w  = std::sqrt(sum_w2 / (65536.0 * 2.0) - mean_w * mean_w);
    std::printf("  [3INST all 65,536 states] max_abs_err=%.1e (mean=%+.4f, std=%.4f)\n",
                max_err_all, mean_w, std_w);
    TEST_ASSERT(max_err_all == 0.0, "3INST decode MUST be 0.0 bit-exact across all 65,536 states!");

    // 1b. qtip_3inst_decode_u32 across 1,024 random stream words
    const int NW = 1024;
    std::mt19937 rng(20261223u);
    std::vector<uint32_t> h_cur(NW), h_prev(NW);
    for (int i = 0; i < NW; ++i) {
        h_cur[i]  = rng();
        h_prev[i] = rng();
    }
    uint32_t *d_cur = nullptr, *d_prev = nullptr;
    float* d_u32_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cur,  NW * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_prev, NW * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_u32_out, NW * 16 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_cur,  h_cur.data(),  NW * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_prev, h_prev.data(), NW * sizeof(uint32_t), cudaMemcpyHostToDevice));
    k_test_3inst_u32_stream<<<(NW + 127) / 128, 128>>>(d_cur, d_prev, d_u32_out, NW);
    std::vector<float> h_u32_out(NW * 16);
    CUDA_CHECK(cudaMemcpy(h_u32_out.data(), d_u32_out, h_u32_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_cur));
    CUDA_CHECK(cudaFree(d_prev));
    CUDA_CHECK(cudaFree(d_u32_out));

    double max_err_u32 = 0.0;
    for (int i = 0; i < NW; ++i) {
        float ref16[16];
        qtip_3inst_decode_u32_f32(h_cur[i], h_prev[i], ref16);
        for (int j = 0; j < 16; ++j) {
            max_err_u32 = std::max(max_err_u32, std::fabs(static_cast<double>(h_u32_out[i * 16 + j]) - ref16[j]));
        }
    }
    std::printf("  [3INST u32 stream x 1024] max_abs_err=%.1e\n", max_err_u32);
    TEST_ASSERT(max_err_u32 == 0.0, "qtip_3inst_decode_u32 MUST be 0.0 bit-exact!");

    // 1c. WHT-16 & Bent-WHT-64 GPU vs FP64 CPU reference + orthogonality check
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> in64_d(64), ref64_d(64), in16_d(16), ref16_d(16);
    std::vector<float>  in64_f(64), out64_f(64), in16_f(16), out16_f(16);
    for (int i = 0; i < 64; ++i) { in64_d[i] = nd(rng); in64_f[i] = static_cast<float>(in64_d[i]); }
    for (int i = 0; i < 16; ++i) { in16_d[i] = nd(rng); in16_f[i] = static_cast<float>(in16_d[i]); }
    qtip_wht64_bent_host_f64(in64_d.data(), ref64_d.data());
    for (int i = 0; i < 16; ++i) {
        double acc = 0.0;
        for (int j = 0; j < 16; ++j) {
            const double s = (__builtin_popcount(i & j) & 1) ? -1.0 : 1.0;
            acc += s * in16_d[j];
        }
        ref16_d[i] = acc * 0.25;
    }

    float *d_i64, *d_o64, *d_i16, *d_o16;
    CUDA_CHECK(cudaMalloc(&d_i64, 64 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o64, 64 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_i16, 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o16, 16 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_i64, in64_f.data(), 64 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_i16, in16_f.data(), 16 * sizeof(float), cudaMemcpyHostToDevice));
    k_test_wht_gpu<<<1, 32>>>(d_i64, d_o64, d_i16, d_o16);
    CUDA_CHECK(cudaMemcpy(out64_f.data(), d_o64, 64 * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out16_f.data(), d_o16, 16 * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_i64)); CUDA_CHECK(cudaFree(d_o64));
    CUDA_CHECK(cudaFree(d_i16)); CUDA_CHECK(cudaFree(d_o16));

    double err64 = 0.0, err16 = 0.0, n_in64 = 0.0, n_out64 = 0.0;
    for (int i = 0; i < 64; ++i) {
        err64 = std::max(err64, std::fabs(static_cast<double>(out64_f[i]) - ref64_d[i]));
        n_in64  += in64_d[i] * in64_d[i];
        n_out64 += ref64_d[i] * ref64_d[i];
    }
    for (int i = 0; i < 16; ++i) err16 = std::max(err16, std::fabs(static_cast<double>(out16_f[i]) - ref16_d[i]));
    std::printf("  [WHT-64 bent] max_abs_err=%.2e norm_diff=%.2e | [WHT-16] max_abs_err=%.2e\n",
                err64, std::fabs(n_in64 - n_out64), err16);
    TEST_ASSERT(err64 < 1e-5 && std::fabs(n_in64 - n_out64) < 1e-12 && err16 < 1e-5, "WHT verification failed!");
    std::printf("  PASS: 3INST ALU (0.0 bit-exact) & WHT-16/64 verified!\n");
}

// ============================================================================
// Test 2: Full End-to-End Parity vs FP64 CPU Reference (M = 1, 4, 5, 8, 12, 16)
//         Runs strictly in < 16 MiB VRAM!
// ============================================================================
static void compute_fp64_reference_slot(
    const uint4* w_qtip_exp,          // [N_mid, 12]
    const U16HybRow* u16_exp,         // [N_mid]
    const __half* s_g64_exp,          // [N_mid, 12] nullable
    const float* u_col_sc_exp,        // [16] nullable
    const __half* v16_shared,         // [16, 768]
    const uint32_t* alive_exp,        // [N_mid/32] nullable
    const __half* x_tok,              // [768]
    bool project_x_perp,
    int N_mid,
    float clamp_scale,
    double* out_ref) {                // [N_mid]

    // Step 0 in FP64
    double x[kQtipKLat];
    for (int k = 0; k < kQtipKLat; ++k) x[k] = static_cast<double>(__half2float(x_tok[k]));

    double z[kEoraRank];
    for (int r = 0; r < kEoraRank; ++r) {
        double acc = 0.0;
        for (int k = 0; k < kQtipKLat; ++k) {
            acc += static_cast<double>(__half2float(v16_shared[r * kQtipKLat + k])) * x[k];
        }
        z[r] = acc;
    }

    double x_perp[kQtipKLat];
    for (int k = 0; k < kQtipKLat; ++k) {
        double v = x[k];
        if (project_x_perp) {
            for (int r = 0; r < kEoraRank; ++r) {
                v -= static_cast<double>(__half2float(v16_shared[r * kQtipKLat + k])) * z[r];
            }
        }
        x_perp[k] = v;
    }

    double x_rot[kQtipKLat];
    for (int g = 0; g < kQtipNumGroups; ++g) {
        qtip_wht64_bent_host_f64(x_perp + g * 64, x_rot + g * 64);
    }

    for (int row = 0; row < N_mid; ++row) {
        if (alive_exp != nullptr && (((alive_exp[row >> 5] >> (row & 31)) & 1u) == 0u)) {
            out_ref[row] = 0.0;
            continue;
        }
        const U16HybRow& ur = u16_exp[row];
        if (__half2float(ur.perp_norm) < 0.0f) {
            out_ref[row] = 0.0;
            continue;
        }
        const double cs0 = (u_col_sc_exp != nullptr) ? static_cast<double>(u_col_sc_exp[0]) : 1.0;
        double y_eora = static_cast<double>(__half2float(ur.u0)) * cs0 * z[0];
        double tail = 0.0;
        for (int r = 1; r < kEoraRank; ++r) {
            const double csr = (u_col_sc_exp != nullptr) ? static_cast<double>(u_col_sc_exp[r]) : 1.0;
            tail += static_cast<double>(qt_fp8_e4m3_to_f32_host(ur.u_fp8[r - 1])) * csr * z[r];
        }
        y_eora += static_cast<double>(__half2float(ur.u_scale)) * tail;

        double y_perp = 0.0;
        for (int g = 0; g < kQtipNumGroups; ++g) {
            float w64[64];
            qtip_3inst_decode_g64_f32(w_qtip_exp[row * 12 + g], w64);
            const double sc = (s_g64_exp != nullptr)
                ? static_cast<double>(__half2float(s_g64_exp[row * 12 + g]))
                : static_cast<double>(__half2float(ur.qtip_row_sc));
            double bd = 0.0;
            for (int j = 0; j < 64; ++j) bd += static_cast<double>(w64[j]) * x_rot[g * 64 + j];
            y_perp += bd * sc;
        }

        const double h = clamped_relu2_f64(y_eora + y_perp, static_cast<double>(clamp_scale));
        out_ref[row] = static_cast<double>(__half2float(__float2half_rn(static_cast<float>(h * 0.25))));
    }
}

static void test_end_to_end_parity() {
    std::printf("\n[Test 2] End-to-End QTIP-2b + WHT-64 + U16_hyb @ V16 Parity vs FP64 CPU (M=1,4,5,8,12,16)...\n");

    const int E = 6, N_mid = 4096, K_lat = 768, TOP_K = 10, MAX_TEST_M = 16;
    std::mt19937 rng(20261223u);
    std::normal_distribution<double> nd(0.0, 1.0);

    // Build genuine non-trivial orthonormal V_16 [16, 768] via Modified Gram-Schmidt in FP64 -> FP16
    std::vector<double> v16_f64(kEoraRank * K_lat);
    for (int r = 0; r < kEoraRank; ++r) {
        for (int k = 0; k < K_lat; ++k) v16_f64[r * K_lat + k] = nd(rng);
        for (int prev = 0; prev < r; ++prev) {
            double dot = 0.0;
            for (int k = 0; k < K_lat; ++k) dot += v16_f64[r * K_lat + k] * v16_f64[prev * K_lat + k];
            for (int k = 0; k < K_lat; ++k) v16_f64[r * K_lat + k] -= dot * v16_f64[prev * K_lat + k];
        }
        double nrm = 0.0;
        for (int k = 0; k < K_lat; ++k) nrm += v16_f64[r * K_lat + k] * v16_f64[r * K_lat + k];
        nrm = std::sqrt(nrm);
        for (int k = 0; k < K_lat; ++k) v16_f64[r * K_lat + k] /= nrm;
    }
    std::vector<__half> h_v16(kEoraRank * K_lat);
    for (size_t i = 0; i < h_v16.size(); ++i) h_v16[i] = __float2half_rn(static_cast<float>(v16_f64[i]));

    // Build realistic experts (E=6 -> total weight memory < 7 MiB!)
    std::vector<uint4>     h_w_qtip(static_cast<size_t>(E) * N_mid * 12);
    std::vector<U16HybRow> h_u16(static_cast<size_t>(E) * N_mid);
    std::vector<__half>    h_s_g64(static_cast<size_t>(E) * N_mid * 12);
    std::vector<float>     h_u_col_sc(static_cast<size_t>(E) * kEoraRank);
    std::vector<uint32_t>  h_alive(static_cast<size_t>(E) * (N_mid / 32), 0xFFFFFFFFu);

    for (int e = 0; e < E; ++e) {
        // Mark 6.25% neurons dead in w1_alive_mask
        for (int w = 0; w < N_mid / 32; ++w) {
            if ((w & 15) == 15) h_alive[static_cast<size_t>(e) * (N_mid / 32) + w] = 0x0000FFFFu;
        }
        for (int r = 0; r < kEoraRank; ++r) {
            h_u_col_sc[e * kEoraRank + r] = (r == 0) ? 1.0f : (0.5f + 0.08f * static_cast<float>(r));
        }

        for (int row = 0; row < N_mid; ++row) {
            const bool is_active = ((row % 5) == 0);  // ~80% ReLU^2 sparsity!
            const bool dead_flag = ((row % 313) == 0); // Test perp_norm < 0 dead-row skip!

            uint4* wr = h_w_qtip.data() + (static_cast<size_t>(e) * N_mid + row) * 12;
            __half* sr = h_s_g64.data() + (static_cast<size_t>(e) * N_mid + row) * 12;

            // Fill random QTIP trellis words & realistic g64 scales, compute exact ||w_perp||_2
            double perp_sq = 0.0;
            const float row_sc = 0.025f + 0.005f * static_cast<float>(row & 3);
            for (int g = 0; g < 12; ++g) {
                wr[g] = make_uint4(rng(), rng(), rng(), rng());
                const float sc_g = row_sc * (0.85f + 0.03f * static_cast<float>(g));
                sr[g] = __float2half_rn(sc_g);
                const double sc_h = static_cast<double>(__half2float(sr[g]));
                float w64[64];
                qtip_3inst_decode_g64_f32(wr[g], w64);
                for (int j = 0; j < 64; ++j) {
                    const double wv = static_cast<double>(w64[j]) * sc_h;
                    perp_sq += wv * wv;
                }
            }

            U16HybRow ur{};
            // Col 0 carries ~70% energy (strong negative sink on inactive rows, positive on active rows)
            // Target active pre-act z ~ 1.4..2.0 -> H_mid_h = 0.25*clamped_relu2(z) ~ 0.5..1.0 (FP16 ULP <= 4.9e-4)
            const float u0_val = (is_active ? 0.55f : -1.15f) + 0.12f * static_cast<float>(nd(rng));
            ur.u0 = __float2half_rn(u0_val);

            float raw_tail[15];
            float max_a = 0.0f;
            for (int r = 0; r < 15; ++r) {
                raw_tail[r] = 0.12f * static_cast<float>(nd(rng));
                max_a = std::max(max_a, std::fabs(raw_tail[r]));
            }
            const float usc = std::max(max_a / 16.0f, 1e-4f);
            ur.u_scale = __float2half_rn(usc);
            const float usc_h = __half2float(ur.u_scale);
            for (int r = 0; r < 15; ++r) {
                ur.u_fp8[r] = qt_f32_to_fp8_e4m3_host(raw_tail[r] / usc_h);
            }
            ur.pad_zero = 0u;
            ur.perp_norm = dead_flag ? __float2half_rn(-1.0f) : __float2half_rn(static_cast<float>(std::sqrt(perp_sq)));
            ur.qtip_row_sc = __float2half_rn(row_sc);

            h_u16[static_cast<size_t>(e) * N_mid + row] = ur;
        }
    }

    // Build realistic heavy-tailed latent activations X [16, 768]:
    // 76% energy in span(V_16) (dominated by v_0!), 24% energy in V_perp!
    std::vector<__half> h_x(static_cast<size_t>(MAX_TEST_M) * K_lat);
    for (int m = 0; m < MAX_TEST_M; ++m) {
        std::vector<double> xm(K_lat, 0.0);
        // Dominant v_0 component + cols 1..15
        const double z0 = 2.6 + 0.25 * nd(rng);
        for (int k = 0; k < K_lat; ++k) xm[k] += z0 * v16_f64[0 * K_lat + k];
        for (int r = 1; r < kEoraRank; ++r) {
            const double zr = 0.30 * nd(rng);
            for (int k = 0; k < K_lat; ++k) xm[k] += zr * v16_f64[r * K_lat + k];
        }
        // Small perpendicular component (matches Mistral 5 Nano ~24% H_w1 tail energy!)
        for (int k = 0; k < K_lat; ++k) xm[k] += 0.035 * nd(rng);
        for (int k = 0; k < K_lat; ++k) h_x[static_cast<size_t>(m) * K_lat + k] = __float2half_rn(static_cast<float>(xm[k]));
    }

    // Allocate device buffers (< 15 MiB total!)
    uint4*     d_w_qtip   = nullptr;
    U16HybRow* d_u16      = nullptr;
    __half*    d_s_g64    = nullptr;
    float*     d_u_col_sc = nullptr;
    __half*    d_v16      = nullptr;
    uint32_t*  d_alive    = nullptr;
    const uint4**     d_w_ptrs   = nullptr;
    const U16HybRow** d_u_ptrs   = nullptr;
    const __half**    d_s_ptrs   = nullptr;
    const float**     d_cs_ptrs  = nullptr;

    CUDA_CHECK(cudaMalloc(&d_w_qtip,   h_w_qtip.size()   * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_u16,      h_u16.size()      * sizeof(U16HybRow)));
    CUDA_CHECK(cudaMalloc(&d_s_g64,    h_s_g64.size()    * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_u_col_sc, h_u_col_sc.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v16,      h_v16.size()      * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_alive,    h_alive.size()    * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_w_ptrs,   E * sizeof(uint4*)));
    CUDA_CHECK(cudaMalloc(&d_u_ptrs,   E * sizeof(U16HybRow*)));
    CUDA_CHECK(cudaMalloc(&d_s_ptrs,   E * sizeof(__half*)));
    CUDA_CHECK(cudaMalloc(&d_cs_ptrs,  E * sizeof(float*)));

    CUDA_CHECK(cudaMemcpy(d_w_qtip,   h_w_qtip.data(),   h_w_qtip.size()   * sizeof(uint4),     cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u16,      h_u16.data(),      h_u16.size()      * sizeof(U16HybRow), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_g64,    h_s_g64.data(),    h_s_g64.size()    * sizeof(__half),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_col_sc, h_u_col_sc.data(), h_u_col_sc.size() * sizeof(float),     cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v16,      h_v16.data(),      h_v16.size()      * sizeof(__half),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_alive,    h_alive.data(),    h_alive.size()    * sizeof(uint32_t),  cudaMemcpyHostToDevice));

    std::vector<const uint4*>     h_wp(E);
    std::vector<const U16HybRow*> h_up(E);
    std::vector<const __half*>    h_sp(E);
    std::vector<const float*>     h_csp(E);
    for (int e = 0; e < E; ++e) {
        h_wp[e]  = d_w_qtip   + static_cast<size_t>(e) * N_mid * 12;
        h_up[e]  = d_u16      + static_cast<size_t>(e) * N_mid;
        h_sp[e]  = d_s_g64    + static_cast<size_t>(e) * N_mid * 12;
        h_csp[e] = d_u_col_sc + static_cast<size_t>(e) * kEoraRank;
    }
    CUDA_CHECK(cudaMemcpy(d_w_ptrs,  h_wp.data(),  E * sizeof(uint4*),     cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u_ptrs,  h_up.data(),  E * sizeof(U16HybRow*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_ptrs,  h_sp.data(),  E * sizeof(__half*),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cs_ptrs, h_csp.data(), E * sizeof(float*),     cudaMemcpyHostToDevice));

    __half *d_x = nullptr, *d_h_full = nullptr, *d_h_test = nullptr;
    int32_t *d_topk_ids = nullptr, *d_num_u = nullptr, *d_u_exp = nullptr, *d_u_slot = nullptr;
    int32_t *d_u_cnt = nullptr, *d_u_toks = nullptr, *d_u_slots = nullptr;
    uint8_t *d_u_mask = nullptr;
    float   *d_topk_w = nullptr, *d_u_rw = nullptr;
    uint64_t* d_stats = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x,        h_x.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h_full,   static_cast<size_t>(MAX_TEST_M) * TOP_K * N_mid * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h_test,   static_cast<size_t>(MAX_TEST_M) * TOP_K * N_mid * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_topk_ids, static_cast<size_t>(MAX_TEST_M) * TOP_K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_w,   static_cast<size_t>(MAX_TEST_M) * TOP_K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_num_u,    sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_exp,    256 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_mask,   256 * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_u_slot,   256 * 16 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_rw,     256 * 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_u_cnt,    256 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_toks,   256 * 16 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_slots,  256 * 16 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_stats,    3 * sizeof(uint64_t)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__half), cudaMemcpyHostToDevice));

    std::vector<int32_t> h_topk_ids(MAX_TEST_M * TOP_K, -1);
    std::vector<float>   h_topk_w(MAX_TEST_M * TOP_K, 0.0f);
    for (int m = 0; m < MAX_TEST_M; ++m) {
        for (int k = 0; k < E; ++k) {
            h_topk_ids[m * TOP_K + k] = (k + m) % E;
            h_topk_w[m * TOP_K + k]   = 1.0f / static_cast<float>(E);
        }
    }
    CUDA_CHECK(cudaMemcpy(d_topk_ids, h_topk_ids.data(), h_topk_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_topk_w,   h_topk_w.data(),   h_topk_w.size()   * sizeof(float),   cudaMemcpyHostToDevice));

    // Precompute FP64 CPU reference for all (m, k) slots!
    std::vector<double> h_ref_all(static_cast<size_t>(MAX_TEST_M) * TOP_K * N_mid, 0.0);
    for (int m = 0; m < MAX_TEST_M; ++m) {
        for (int k = 0; k < TOP_K; ++k) {
            const int e = h_topk_ids[m * TOP_K + k];
            double* dst = h_ref_all.data() + (static_cast<size_t>(m) * TOP_K + k) * N_mid;
            if (e < 0) continue;
            compute_fp64_reference_slot(
                h_w_qtip.data() + static_cast<size_t>(e) * N_mid * 12,
                h_u16.data()    + static_cast<size_t>(e) * N_mid,
                h_s_g64.data()  + static_cast<size_t>(e) * N_mid * 12,
                nullptr,
                h_v16.data(),
                h_alive.data()  + static_cast<size_t>(e) * (N_mid / 32),
                h_x.data()      + static_cast<size_t>(m) * K_lat,
                true, N_mid, 16.0f, dst);
        }
    }

    const int M_tests[6] = {1, 4, 5, 8, 12, 16};
    for (int mi = 0; mi < 6; ++mi) {
        const int M = M_tests[mi];
        const size_t out_n = static_cast<size_t>(M) * TOP_K * N_mid;
        std::vector<double> ref_m(h_ref_all.begin(), h_ref_all.begin() + out_n);
        std::vector<__half> h_full(out_n), h_exact(out_n), h_conf(out_n);

        if (M == 4)      build_moe_dedup_kernel<4><<<1, 32>>>(d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw, M);
        else if (M == 5) build_moe_dedup_kernel<5><<<1, 32>>>(d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw, M);
        else if (M == 8) build_moe_dedup_kernel<8><<<1, 32>>>(d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw, M);
        else if (M > 8)  build_moe_dedup_m16_kernel<<<1, 32>>>(d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rw, M, 16);

        auto run_mode = [&](float c_val, __half* d_out, uint64_t* st_ptr) {
            // Note: slots with exp_id == -1 are zeroed by t1; for dedup modes, zero d_out for unused slots
            CUDA_CHECK(cudaMemset(d_out, 0, out_n * sizeof(__half)));
            if (st_ptr) CUDA_CHECK(cudaMemset(st_ptr, 0, 3 * sizeof(uint64_t)));
            if (M == 1) {
                CUDA_CHECK(launch_moe_w1_qtip_eora_v10_t1(
                    d_w_ptrs, d_u_ptrs, d_v16, d_topk_ids, d_x, d_out,
                    TOP_K, N_mid, K_lat, c_val, 0.0f, 16.0f, d_s_ptrs, nullptr, d_alive, st_ptr, true));
            } else if (M <= 8) {
                CUDA_CHECK(launch_moe_w1_qtip_eora_v10_mask(
                    d_w_ptrs, d_u_ptrs, d_v16, d_num_u, d_u_exp, d_u_mask, d_u_slot,
                    d_x, d_out, M, M, N_mid, K_lat, c_val, 0.0f, 16.0f, d_s_ptrs, nullptr, d_alive, st_ptr, true));
            } else {
                CUDA_CHECK(launch_moe_w1_qtip_eora_v10_list(
                    d_w_ptrs, d_u_ptrs, d_v16, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
                    d_x, d_out, M, 16, N_mid, K_lat, c_val, 0.0f, 16.0f, d_s_ptrs, nullptr, d_alive, st_ptr, true));
            }
        };

        // 2a. c_eora = 0.0f (full decode vs FP64 CPU reference!)
        run_mode(0.0f, d_h_full, nullptr);
        CUDA_CHECK(cudaMemcpy(h_full.data(), d_h_full, out_n * sizeof(__half), cudaMemcpyDeviceToHost));
        const Parity p0 = eval_parity_f64_vs_half(ref_m, h_full);

        // 2b. c_eora = 1.0f (exact Cauchy-Schwarz bound vs c_eora = 0.0f -> MUST be 0.0!)
        run_mode(1.0f, d_h_test, d_stats);
        CUDA_CHECK(cudaMemcpy(h_exact.data(), d_h_test, out_n * sizeof(__half), cudaMemcpyDeviceToHost));
        uint64_t st_ex[3] = {};
        CUDA_CHECK(cudaMemcpy(st_ex, d_stats, sizeof(st_ex), cudaMemcpyDeviceToHost));
        const Parity p1 = eval_parity_half(h_full, h_exact);

        // 2c. c_eora = 0.45f (conformal early-exit -> skips 55-75%+ at cos >= 0.9999!)
        run_mode(0.45f, d_h_test, d_stats);
        CUDA_CHECK(cudaMemcpy(h_conf.data(), d_h_test, out_n * sizeof(__half), cudaMemcpyDeviceToHost));
        uint64_t st_cf[3] = {};
        CUDA_CHECK(cudaMemcpy(st_cf, d_stats, sizeof(st_cf), cudaMemcpyDeviceToHost));
        const Parity p_cf = eval_parity_half(h_full, h_conf);
        const double sk_ex = 100.0 * static_cast<double>(st_ex[2]) / std::max<uint64_t>(1, st_ex[0]);
        const double sk_cf = 100.0 * static_cast<double>(st_cf[2]) / std::max<uint64_t>(1, st_cf[0]);

        std::printf("  [M=%-2d %-4s] c=0 vs FP64: max_err=%.2e cos=%.7f | c=1 vs c=0: max_err=%.1e skip=%4.1f%% | c=0.45: skip=%4.1f%% cos=%.7f\n",
                    M, (M == 1 ? "t1" : (M <= 8 ? "mask" : "list")),
                    p0.max_abs, p0.cosine, p1.max_abs, sk_ex, sk_cf, p_cf.cosine);
        TEST_ASSERT(p0.max_abs < 1e-3f && p0.cosine >= 0.999999,
                    "M=%d c=0 parity failed: max_err=%g cos=%.8f", M, p0.max_abs, p0.cosine);
        TEST_ASSERT(p1.max_abs == 0.0f,
                    "M=%d c=1.00 MUST be 0.0 bit-exact vs c=0, got %g!", M, p1.max_abs);
        TEST_ASSERT(sk_cf >= 50.0 && p_cf.cosine >= 0.9999,
                    "M=%d c=0.45 conformal failed: skip=%.1f%% cos=%.7f", M, sk_cf, p_cf.cosine);
    }

    // 2d. Also verify row-scale fallback (S_g64_ptrs=nullptr) + U_col_sc_ptrs!=nullptr + project_x_perp=false!
    {
        const size_t out_n = static_cast<size_t>(TOP_K) * N_mid;
        std::vector<double> ref_alt(out_n, 0.0);
        for (int k = 0; k < TOP_K; ++k) {
            const int e = h_topk_ids[k];
            if (e < 0) continue;
            compute_fp64_reference_slot(
                h_w_qtip.data()   + static_cast<size_t>(e) * N_mid * 12,
                h_u16.data()      + static_cast<size_t>(e) * N_mid,
                nullptr,
                h_u_col_sc.data() + static_cast<size_t>(e) * kEoraRank,
                h_v16.data(),
                h_alive.data()    + static_cast<size_t>(e) * (N_mid / 32),
                h_x.data(),
                false, N_mid, 16.0f, ref_alt.data() + static_cast<size_t>(k) * N_mid);
        }
        CUDA_CHECK(cudaMemset(d_h_test, 0, out_n * sizeof(__half)));
        CUDA_CHECK(launch_moe_w1_qtip_eora_v10_t1(
            d_w_ptrs, d_u_ptrs, d_v16, d_topk_ids, d_x, d_h_test,
            TOP_K, N_mid, K_lat, 0.0f, 0.0f, 16.0f, nullptr, d_cs_ptrs, d_alive, nullptr, false));
        std::vector<__half> h_alt(out_n);
        CUDA_CHECK(cudaMemcpy(h_alt.data(), d_h_test, out_n * sizeof(__half), cudaMemcpyDeviceToHost));
        const Parity p_alt = eval_parity_f64_vs_half(ref_alt, h_alt);
        std::printf("  [M=1 row_sc+col_sc+no_proj] max_err=%.2e cos=%.7f\n", p_alt.max_abs, p_alt.cosine);
        TEST_ASSERT(p_alt.max_abs < 1e-3f && p_alt.cosine >= 0.999999, "Alt mode parity failed!");
    }

    CUDA_CHECK(cudaFree(d_w_qtip)); CUDA_CHECK(cudaFree(d_u16)); CUDA_CHECK(cudaFree(d_s_g64));
    CUDA_CHECK(cudaFree(d_u_col_sc)); CUDA_CHECK(cudaFree(d_v16)); CUDA_CHECK(cudaFree(d_alive));
    CUDA_CHECK(cudaFree(d_w_ptrs)); CUDA_CHECK(cudaFree(d_u_ptrs)); CUDA_CHECK(cudaFree(d_s_ptrs));
    CUDA_CHECK(cudaFree(d_cs_ptrs)); CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_h_full));
    CUDA_CHECK(cudaFree(d_h_test)); CUDA_CHECK(cudaFree(d_topk_ids)); CUDA_CHECK(cudaFree(d_topk_w));
    CUDA_CHECK(cudaFree(d_num_u)); CUDA_CHECK(cudaFree(d_u_exp)); CUDA_CHECK(cudaFree(d_u_mask));
    CUDA_CHECK(cudaFree(d_u_slot)); CUDA_CHECK(cudaFree(d_u_rw)); CUDA_CHECK(cudaFree(d_u_cnt));
    CUDA_CHECK(cudaFree(d_u_toks)); CUDA_CHECK(cudaFree(d_u_slots)); CUDA_CHECK(cudaFree(d_stats));
    std::printf("  PASS: All M=1,4,5,8,12,16 FP64 parity & exact/conformal early-exit checks PASSED!\n");
}

// ============================================================================
// Test 3: Live GB10 Cold-DRAM 28-Layer Wall-Clock Microbenchmark
//   Compares:
//     1. Dense MXFP4-S2 W1
//     2. Wave 2B-1 Bit-Plane W1 (c_conf = 0.45)
//     3. QTIP-2b + DecSVD r=16 (c_eora = 0.0, full decode, g64 scales)
//     4. QTIP-2b + DecSVD r=16 (c_eora = 0.45, EoRA-First Early-Exit, g64 scales)
//     5. QTIP-2b + DecSVD r=16 (c_eora = 0.45, EoRA-First Early-Exit, row-scale)
// ============================================================================
__device__ __forceinline__ uint32_t bench_hash_u32(uint32_t s) {
    s ^= s >> 16; s *= 0x7feb352du; s ^= s >> 15; s *= 0x846ca68bu; s ^= s >> 16;
    return s;
}

__device__ __forceinline__ float bench_hash_norm(uint32_t s) {
    s = bench_hash_u32(s);
    const uint32_t a = (s & 0xFFu) + ((s >> 8) & 0xFFu) + ((s >> 16) & 0xFFu) + ((s >> 24) & 0xFFu);
    return (static_cast<float>(a) - 510.0f) * (1.0f / 147.2f);
}

__device__ __forceinline__ uint8_t bench_quant_e2m1(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint8_t m = 0u;
    if      (a < 0.25f) m = 0u;
    else if (a < 0.75f) m = 1u;
    else if (a < 1.25f) m = 2u;
    else if (a < 1.75f) m = 3u;
    else if (a < 2.50f) m = 4u;
    else if (a < 3.50f) m = 5u;
    else if (a < 5.00f) m = 6u;
    else                m = 7u;
    return static_cast<uint8_t>(sign | m);
}

__global__ void k_init_mxfp4_bench_v10(
    uint8_t* __restrict__ w1_raw, uint8_t* __restrict__ s1_raw,
    int E, int N_mid, int active_pct) {
    const int e   = static_cast<int>(blockIdx.y);
    const int row = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= E || row >= N_mid) return;

    uint32_t rh = bench_hash_u32(static_cast<uint32_t>(row) * 2654435761u ^ static_cast<uint32_t>(e) * 2246822519u);
    const bool is_active = static_cast<int>(rh % 100u) < active_pct;

    uint8_t* wr = w1_raw + (static_cast<size_t>(e) * N_mid + row) * 384u;
    uint8_t* sr = s1_raw + (static_cast<size_t>(e) * N_mid + row) * 24u;
    const uint8_t base_exp = static_cast<uint8_t>(122 + (row & 3));
    for (int b = 0; b < 24; ++b) sr[b] = static_cast<uint8_t>(base_exp + ((b + row) & 3));
    for (int b = 0; b < 24; ++b) {
        for (int j = 0; j < 16; ++j) {
            const int k0 = b * 32 + 2 * j;
            const int k1 = k0 + 1;
            float v0 = (k0 < 16) ? ((is_active ? 3.2f : -3.6f) + 0.7f * bench_hash_norm(rh ^ (k0 * 0x9e3779b1u)))
                                 : (1.1f * bench_hash_norm(rh ^ (k0 * 0x9e3779b1u)));
            float v1 = (k1 < 16) ? ((is_active ? 3.2f : -3.6f) + 0.7f * bench_hash_norm(rh ^ (k1 * 0x9e3779b1u)))
                                 : (1.1f * bench_hash_norm(rh ^ (k1 * 0x9e3779b1u)));
            wr[b * 16 + j] = static_cast<uint8_t>(bench_quant_e2m1(v0) | (bench_quant_e2m1(v1) << 4));
        }
    }
}

__global__ void k_init_qtip_bench_v10(
    uint4* __restrict__ w_qtip,       // [E, N_mid, 12]
    U16HybRow* __restrict__ u16_hyb,  // [E, N_mid]
    __half* __restrict__ s_g64,       // [E, N_mid, 12]
    int E, int N_mid, int active_pct) {

    const int e   = static_cast<int>(blockIdx.y);
    const int row = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= E || row >= N_mid) return;

    const uint32_t rh = bench_hash_u32(static_cast<uint32_t>(row) * 2654435761u ^ static_cast<uint32_t>(e) * 2246822519u);
    const bool is_active = static_cast<int>(rh % 100u) < active_pct;

    uint4*  wr = w_qtip + (static_cast<size_t>(e) * N_mid + row) * 12u;
    __half* sr = s_g64  + (static_cast<size_t>(e) * N_mid + row) * 12u;

    const float base_sc = 0.025f + 0.004f * static_cast<float>(row & 3);
    for (int g = 0; g < 12; ++g) {
        const uint32_t s0 = bench_hash_u32(rh ^ static_cast<uint32_t>(g * 4 + 0));
        const uint32_t s1 = bench_hash_u32(rh ^ static_cast<uint32_t>(g * 4 + 1));
        const uint32_t s2 = bench_hash_u32(rh ^ static_cast<uint32_t>(g * 4 + 2));
        const uint32_t s3 = bench_hash_u32(rh ^ static_cast<uint32_t>(g * 4 + 3));
        wr[g] = make_uint4(s0, s1, s2, s3);
        sr[g] = __float2half_rn(base_sc * (0.9f + 0.02f * static_cast<float>(g)));
    }

    U16HybRow ur{};
    // Realistic heavy-tailed EoRA row: active rows fire strongly, inactive rows sit negative
    ur.u0 = __float2half_rn((is_active ? 1.15f : -1.40f) + 0.22f * bench_hash_norm(rh ^ 0x12345678u));
    ur.u_scale = __float2half_rn(0.05f);
    // Exact RMS norm of 768 QTIP weights with std=0.8165 and scale ~0.028: sqrt(768)*0.8165*0.028 = 0.634
    ur.perp_norm = __float2half_rn(0.65f);
    ur.qtip_row_sc = __float2half_rn(base_sc);
    for (int r = 0; r < 15; ++r) {
        // Valid FP8 E4M3FN byte in [-2.0, +2.0] (exp in 5..7, sign random)
        const uint32_t h = bench_hash_u32(rh ^ static_cast<uint32_t>(r * 0x517cc1b7u));
        const uint8_t sgn = static_cast<uint8_t>((h & 1u) << 7);
        const uint8_t mag = static_cast<uint8_t>(0x28u + ((h >> 1) & 0x1Fu)); // ~0.5..3.75
        ur.u_fp8[r] = static_cast<uint8_t>(sgn | mag);
    }
    ur.pad_zero = 0u;
    u16_hyb[static_cast<size_t>(e) * N_mid + row] = ur;
}

static void bench_gb10_28l_wallclock() {
    std::printf("\n[Test 3] Live GB10 Cold-DRAM 28-Layer Wall-Clock Microbenchmark\n");
    std::printf("         Config: E=512, k=10, N_mid=4096, K_lat=768, 28L cold-DRAM (exact same routing!)\n");

    const int E = 512, N_mid = 4096, K_lat = 768, TOP_K = 10, N_LAYERS = 28;
    const int MAX_BM = 8, MAX_U = 128;
    const int sparsity_levels[2] = {70, 80};
    const int M_list[4] = {1, 4, 5, 8};

    // Realistic heavy-tailed X_lat_h [8, 768] + identity-first-16 V16 [16, 768]
    std::mt19937 rng(20261223u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<__half> h_x(static_cast<size_t>(MAX_BM) * K_lat);
    for (int m = 0; m < MAX_BM; ++m) {
        for (int k = 0; k < K_lat; ++k) {
            float val = (k < 16) ? ((k == 0 ? 3.5f : 1.6f) + 0.35f * nd(rng)) : (0.045f * nd(rng));
            h_x[static_cast<size_t>(m) * K_lat + k] = __float2half_rn(val);
        }
    }
    std::vector<__half> h_v16(kEoraRank * K_lat, __float2half_rn(0.0f));
    for (int r = 0; r < kEoraRank; ++r) h_v16[r * K_lat + r] = __float2half_rn(1.0f);

    __half *d_x = nullptr, *d_v16 = nullptr, *d_h_out = nullptr, *d_h_ref = nullptr;
    int32_t *d_topk_ids = nullptr, *d_num_u = nullptr, *d_u_exp = nullptr, *d_u_slot = nullptr;
    uint8_t *d_u_mask = nullptr;
    float   *d_topk_w = nullptr, *d_u_rw = nullptr;
    uint64_t* d_stats = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x,        h_x.size()   * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_v16,      h_v16.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h_out,    static_cast<size_t>(MAX_BM) * TOP_K * N_mid * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h_ref,    static_cast<size_t>(MAX_BM) * TOP_K * N_mid * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_topk_ids, static_cast<size_t>(N_LAYERS) * MAX_BM * TOP_K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_w,   static_cast<size_t>(N_LAYERS) * MAX_BM * TOP_K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_num_u,    static_cast<size_t>(N_LAYERS) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_exp,    static_cast<size_t>(N_LAYERS) * MAX_U * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_mask,   static_cast<size_t>(N_LAYERS) * MAX_U * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_u_slot,   static_cast<size_t>(N_LAYERS) * MAX_U * MAX_BM * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_rw,     static_cast<size_t>(N_LAYERS) * MAX_U * MAX_BM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_stats,    3 * sizeof(uint64_t)));

    CUDA_CHECK(cudaMemcpy(d_x,   h_x.data(),   h_x.size()   * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v16, h_v16.data(), h_v16.size() * sizeof(__half), cudaMemcpyHostToDevice));

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    // Store results across both passes so we never hold MXFP4 & QTIP slabs in memory at once!
    struct BenchRow {
        double avg_U      = 0.0;
        double dense_ms   = 0.0;
        double bp_ms      = 0.0;
        double qt_full_ms = 0.0;
        double qt_g64_ms  = 0.0;
        double qt_row_ms  = 0.0;
        double qt_skip    = 0.0;
        double qt_cos     = 1.0;
    };
    BenchRow res[2][4];

    auto setup_routing = [&](int sp_pct, int M) -> double {
        std::vector<int32_t> h_ids(static_cast<size_t>(N_LAYERS) * M * TOP_K);
        std::vector<float>   h_ws(static_cast<size_t>(N_LAYERS) * M * TOP_K, 0.1f);
        std::mt19937 r_rng(1000u + static_cast<uint32_t>(M * 97 + sp_pct));
        for (int l = 0; l < N_LAYERS; ++l) {
            const int hot_base = (l * 19) % E;
            for (int t = 0; t < M; ++t) {
                int used[10];
                for (int k = 0; k < TOP_K; ++k) {
                    int cand = 0;
                    for (;;) {
                        if (k < 3) cand = (hot_base + static_cast<int>(r_rng() % 24u)) % E;
                        else       cand = static_cast<int>(r_rng() % static_cast<uint32_t>(E));
                        bool dup = false;
                        for (int p = 0; p < k; ++p) if (used[p] == cand) { dup = true; break; }
                        if (!dup) break;
                    }
                    used[k] = cand;
                    h_ids[(static_cast<size_t>(l) * M + t) * TOP_K + k] = cand;
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(d_topk_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_topk_w,   h_ws.data(),  h_ws.size()  * sizeof(float),   cudaMemcpyHostToDevice));
        if (M == 1) return static_cast<double>(TOP_K);
        for (int l = 0; l < N_LAYERS; ++l) {
            const int32_t* ids_l = d_topk_ids + static_cast<size_t>(l) * M * TOP_K;
            const float*   ws_l  = d_topk_w   + static_cast<size_t>(l) * M * TOP_K;
            int32_t* nu_l = d_num_u + l;
            int32_t* ue_l = d_u_exp  + static_cast<size_t>(l) * MAX_U;
            uint8_t* um_l = d_u_mask + static_cast<size_t>(l) * MAX_U;
            int32_t* us_l = d_u_slot + static_cast<size_t>(l) * MAX_U * M;
            float*   ur_l = d_u_rw   + static_cast<size_t>(l) * MAX_U * M;
            if (M == 4)      build_moe_dedup_kernel<4><<<1, 32>>>(ids_l, ws_l, nu_l, ue_l, um_l, us_l, ur_l, M);
            else if (M == 5) build_moe_dedup_kernel<5><<<1, 32>>>(ids_l, ws_l, nu_l, ue_l, um_l, us_l, ur_l, M);
            else             build_moe_dedup_kernel<8><<<1, 32>>>(ids_l, ws_l, nu_l, ue_l, um_l, us_l, ur_l, M);
        }
        std::vector<int32_t> h_nu(N_LAYERS);
        CUDA_CHECK(cudaMemcpy(h_nu.data(), d_num_u, N_LAYERS * sizeof(int32_t), cudaMemcpyDeviceToHost));
        int sum_u = 0;
        for (int l = 0; l < N_LAYERS; ++l) sum_u += h_nu[l];
        return static_cast<double>(sum_u) / N_LAYERS;
    };

    auto time_fn = [&](auto&& fn, int warmup = 2, int iters = 5) -> double {
        for (int w = 0; w < warmup; ++w) fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev_start));
        for (int it = 0; it < iters; ++it) fn();
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        return static_cast<double>(ms) / iters;
    };

    // ---- Pass A: Dense MXFP4-S2 & Wave 2B-1 Bit-Plane W1 (freed before Pass B!) ----
    {
        const size_t w1_one = static_cast<size_t>(N_mid) * (K_lat / 2);
        const size_t s1_one = static_cast<size_t>(N_mid) * (K_lat / 32);
        uint8_t *d_w1_raw = nullptr, *d_s1 = nullptr;
        uint64_t* d_s1_s2 = nullptr;
        const uint8_t **d_w1_ptrs = nullptr, **d_s1_ptrs = nullptr;
        const uint64_t** d_s1_s2_ptrs = nullptr;
        CUDA_CHECK(cudaMalloc(&d_w1_raw, static_cast<size_t>(E) * w1_one));
        CUDA_CHECK(cudaMalloc(&d_s1,     static_cast<size_t>(E) * s1_one));
        CUDA_CHECK(cudaMalloc(&d_s1_s2,  static_cast<size_t>(E) * N_mid * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_w1_ptrs,    E * sizeof(uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_s1_ptrs,    E * sizeof(uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_s1_s2_ptrs, E * sizeof(uint64_t*)));
        std::vector<const uint8_t*> h_wp(E), h_sp(E);
        std::vector<const uint64_t*> h_s2p(E);
        for (int e = 0; e < E; ++e) {
            h_wp[e]  = d_w1_raw + static_cast<size_t>(e) * w1_one;
            h_sp[e]  = d_s1     + static_cast<size_t>(e) * s1_one;
            h_s2p[e] = d_s1_s2  + static_cast<size_t>(e) * N_mid;
        }
        CUDA_CHECK(cudaMemcpy(d_w1_ptrs,    h_wp.data(),  E * sizeof(uint8_t*),  cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s1_ptrs,    h_sp.data(),  E * sizeof(uint8_t*),  cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s1_s2_ptrs, h_s2p.data(), E * sizeof(uint64_t*), cudaMemcpyHostToDevice));

        for (int si = 0; si < 2; ++si) {
            dim3 gi((N_mid + 255) / 256, E);
            k_init_mxfp4_bench_v10<<<gi, 256>>>(d_w1_raw, d_s1, E, N_mid, 100 - sparsity_levels[si]);
            for (int e = 0; e < E; ++e) {
                pack_mxfp4_s2_w1_kernel<<<(N_mid + 255) / 256, 256>>>(
                    d_s1 + static_cast<size_t>(e) * s1_one, d_s1_s2 + static_cast<size_t>(e) * N_mid, N_mid, K_lat);
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            for (int mi = 0; mi < 4; ++mi) {
                const int M = M_list[mi];
                res[si][mi].avg_U = setup_routing(sparsity_levels[si], M);
                res[si][mi].dense_ms = time_fn([&]() {
                    for (int l = 0; l < N_LAYERS; ++l) {
                        if (M == 1) {
                            dim3 g1((N_mid + 31) / 32, TOP_K);
                            moe_mxfp4_w1_t1_s2_kernel<10><<<g1, 128>>>(
                                d_w1_ptrs, d_s1_ptrs, d_topk_ids + static_cast<size_t>(l) * TOP_K,
                                d_x, d_h_out, N_mid, K_lat, d_s1_s2_ptrs, nullptr);
                        } else if (M == 4) {
                            moe_mxfp4_w1_dedup_h2_kernel<8, 2, 128, 4><<<384, 128>>>(
                                d_w1_ptrs, d_s1_ptrs, d_num_u + l,
                                d_u_exp + static_cast<size_t>(l) * MAX_U,
                                d_u_mask + static_cast<size_t>(l) * MAX_U,
                                d_u_slot + static_cast<size_t>(l) * MAX_U * M,
                                d_x, d_h_out, N_mid, K_lat, d_s1_s2_ptrs, nullptr);
                        } else if (M == 5) {
                            moe_mxfp4_w1_dedup_h2_kernel<8, 2, 128, 5><<<384, 128>>>(
                                d_w1_ptrs, d_s1_ptrs, d_num_u + l,
                                d_u_exp + static_cast<size_t>(l) * MAX_U,
                                d_u_mask + static_cast<size_t>(l) * MAX_U,
                                d_u_slot + static_cast<size_t>(l) * MAX_U * M,
                                d_x, d_h_out, N_mid, K_lat, d_s1_s2_ptrs, nullptr);
                        } else {
                            moe_mxfp4_w1_dedup_h2_kernel<8, 2, 128, 8><<<384, 128>>>(
                                d_w1_ptrs, d_s1_ptrs, d_num_u + l,
                                d_u_exp + static_cast<size_t>(l) * MAX_U,
                                d_u_mask + static_cast<size_t>(l) * MAX_U,
                                d_u_slot + static_cast<size_t>(l) * MAX_U * M,
                                d_x, d_h_out, N_mid, K_lat, d_s1_s2_ptrs, nullptr);
                        }
                    }
                });
            }

            // Repack IN-PLACE to Bit-Plane (0 extra VRAM!) and benchmark Wave 2B-1!
            CUDA_CHECK(repack_w1_mxfp4_to_bitplane_v10(d_w1_raw, E, N_mid, K_lat));
            CUDA_CHECK(cudaDeviceSynchronize());

            for (int mi = 0; mi < 4; ++mi) {
                const int M = M_list[mi];
                setup_routing(sparsity_levels[si], M);
                res[si][mi].bp_ms = time_fn([&]() {
                    for (int l = 0; l < N_LAYERS; ++l) {
                        if (M == 1) {
                            launch_moe_w1_bitplane_v10_t1(
                                d_w1_ptrs, d_s1_ptrs, d_topk_ids + static_cast<size_t>(l) * TOP_K,
                                d_x, d_h_out, TOP_K, N_mid, K_lat, 0.45f, 0.0f, 0.0f, 16.0f,
                                d_s1_s2_ptrs, nullptr, nullptr);
                        } else {
                            launch_moe_w1_bitplane_v10_mask(
                                d_w1_ptrs, d_s1_ptrs, d_num_u + l,
                                d_u_exp + static_cast<size_t>(l) * MAX_U,
                                d_u_mask + static_cast<size_t>(l) * MAX_U,
                                d_u_slot + static_cast<size_t>(l) * MAX_U * M,
                                d_x, d_h_out, M, M, N_mid, K_lat, 0.45f, 0.0f, 0.0f, 16.0f,
                                d_s1_s2_ptrs, nullptr, nullptr);
                        }
                    }
                });
            }
        }
        CUDA_CHECK(cudaFree(d_w1_raw)); CUDA_CHECK(cudaFree(d_s1)); CUDA_CHECK(cudaFree(d_s1_s2));
        CUDA_CHECK(cudaFree(d_w1_ptrs)); CUDA_CHECK(cudaFree(d_s1_ptrs)); CUDA_CHECK(cudaFree(d_s1_s2_ptrs));
    }

    // ---- Pass B: QTIP-2b + DecSVD r=16 Hyb (c_eora=0 full decode vs c_eora=0.45 EoRA-First!) ----
    {
        uint4*     d_w_qtip = nullptr;
        U16HybRow* d_u16    = nullptr;
        __half*    d_s_g64  = nullptr;
        const uint4**     d_w_ptrs = nullptr;
        const U16HybRow** d_u_ptrs = nullptr;
        const __half**    d_s_ptrs = nullptr;

        CUDA_CHECK(cudaMalloc(&d_w_qtip, static_cast<size_t>(E) * N_mid * 12 * sizeof(uint4)));     // 384 MiB
        CUDA_CHECK(cudaMalloc(&d_u16,    static_cast<size_t>(E) * N_mid * sizeof(U16HybRow)));      //  48 MiB
        CUDA_CHECK(cudaMalloc(&d_s_g64,  static_cast<size_t>(E) * N_mid * 12 * sizeof(__half)));    //  48 MiB
        CUDA_CHECK(cudaMalloc(&d_w_ptrs, E * sizeof(uint4*)));
        CUDA_CHECK(cudaMalloc(&d_u_ptrs, E * sizeof(U16HybRow*)));
        CUDA_CHECK(cudaMalloc(&d_s_ptrs, E * sizeof(__half*)));

        std::vector<const uint4*>     h_wp(E);
        std::vector<const U16HybRow*> h_up(E);
        std::vector<const __half*>    h_sp(E);
        for (int e = 0; e < E; ++e) {
            h_wp[e] = d_w_qtip + static_cast<size_t>(e) * N_mid * 12;
            h_up[e] = d_u16    + static_cast<size_t>(e) * N_mid;
            h_sp[e] = d_s_g64  + static_cast<size_t>(e) * N_mid * 12;
        }
        CUDA_CHECK(cudaMemcpy(d_w_ptrs, h_wp.data(), E * sizeof(uint4*),     cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_u_ptrs, h_up.data(), E * sizeof(U16HybRow*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s_ptrs, h_sp.data(), E * sizeof(__half*),    cudaMemcpyHostToDevice));

        for (int si = 0; si < 2; ++si) {
            dim3 gi((N_mid + 255) / 256, E);
            k_init_qtip_bench_v10<<<gi, 256>>>(d_w_qtip, d_u16, d_s_g64, E, N_mid, 100 - sparsity_levels[si]);
            CUDA_CHECK(cudaDeviceSynchronize());

            for (int mi = 0; mi < 4; ++mi) {
                const int M = M_list[mi];
                setup_routing(sparsity_levels[si], M);

                auto run_qtip_28l = [&](float c_val, const __half* const* s_ptrs, __half* out_buf, uint64_t* st_ptr) {
                    for (int l = 0; l < N_LAYERS; ++l) {
                        if (M == 1) {
                            launch_moe_w1_qtip_eora_v10_t1(
                                d_w_ptrs, d_u_ptrs, d_v16, d_topk_ids + static_cast<size_t>(l) * TOP_K,
                                d_x, out_buf, TOP_K, N_mid, K_lat, c_val, 0.0f, 16.0f, s_ptrs, nullptr, nullptr, st_ptr, true);
                        } else {
                            launch_moe_w1_qtip_eora_v10_mask(
                                d_w_ptrs, d_u_ptrs, d_v16, d_num_u + l,
                                d_u_exp + static_cast<size_t>(l) * MAX_U,
                                d_u_mask + static_cast<size_t>(l) * MAX_U,
                                d_u_slot + static_cast<size_t>(l) * MAX_U * M,
                                d_x, out_buf, M, M, N_mid, K_lat, c_val, 0.0f, 16.0f, s_ptrs, nullptr, nullptr, st_ptr, true);
                        }
                    }
                };

                // Measure skip rate & cosine vs c_eora=0 on last layer
                CUDA_CHECK(cudaMemset(d_stats, 0, 3 * sizeof(uint64_t)));
                run_qtip_28l(0.0f,  d_s_ptrs, d_h_ref, nullptr);
                run_qtip_28l(0.45f, d_s_ptrs, d_h_out, d_stats);
                CUDA_CHECK(cudaDeviceSynchronize());

                uint64_t st[3] = {};
                CUDA_CHECK(cudaMemcpy(st, d_stats, sizeof(st), cudaMemcpyDeviceToHost));
                res[si][mi].qt_skip = 100.0 * static_cast<double>(st[2]) / std::max<uint64_t>(1, st[0]);
                const size_t out_n = static_cast<size_t>(M) * TOP_K * N_mid;
                std::vector<__half> hr(out_n), ho(out_n);
                CUDA_CHECK(cudaMemcpy(hr.data(), d_h_ref, out_n * sizeof(__half), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(ho.data(), d_h_out, out_n * sizeof(__half), cudaMemcpyDeviceToHost));
                res[si][mi].qt_cos = eval_parity_half(hr, ho).cosine;

                res[si][mi].qt_full_ms = time_fn([&]() { run_qtip_28l(0.0f,  d_s_ptrs, d_h_out, nullptr); });
                res[si][mi].qt_g64_ms  = time_fn([&]() { run_qtip_28l(0.45f, d_s_ptrs, d_h_out, nullptr); });
                res[si][mi].qt_row_ms  = time_fn([&]() { run_qtip_28l(0.45f, nullptr,  d_h_out, nullptr); });
            }
        }
        CUDA_CHECK(cudaFree(d_w_qtip)); CUDA_CHECK(cudaFree(d_u16)); CUDA_CHECK(cudaFree(d_s_g64));
        CUDA_CHECK(cudaFree(d_w_ptrs)); CUDA_CHECK(cudaFree(d_u_ptrs)); CUDA_CHECK(cudaFree(d_s_ptrs));
    }

    // Print clean summary tables
    for (int si = 0; si < 2; ++si) {
        std::printf("\n  === Target ReLU^2 Sparsity: %d%% (28 Layers Cold-DRAM on GB10) ===\n", sparsity_levels[si]);
        std::printf("  %-4s | %-5s | %-9s | %-9s | %-10s | %-11s | %-11s | %-7s | %-6s | %-9s\n",
                    "M", "avgU", "Dense W1", "BP-W1", "QTIP c=0", "QTIP+EE g64", "QTIP+EE row", "vsDense", "Skip%%", "Cos");
        std::printf("  -----+-------+-----------+-----------+------------+-------------+-------------+---------+--------+----------\n");
        for (int mi = 0; mi < 4; ++mi) {
            const auto& r = res[si][mi];
            std::printf("  M=%-2d | %5.1f | %6.3f ms | %6.3f ms | %7.3f ms | %8.3f ms | %8.3f ms | %6.2fx | %5.1f%% | %.7f\n",
                        M_list[mi], r.avg_U, r.dense_ms, r.bp_ms, r.qt_full_ms,
                        r.qt_g64_ms, r.qt_row_ms, r.dense_ms / r.qt_g64_ms, r.qt_skip, r.qt_cos);
        }
    }

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_v16));
    CUDA_CHECK(cudaFree(d_h_out)); CUDA_CHECK(cudaFree(d_h_ref));
    CUDA_CHECK(cudaFree(d_topk_ids)); CUDA_CHECK(cudaFree(d_topk_w));
    CUDA_CHECK(cudaFree(d_num_u)); CUDA_CHECK(cudaFree(d_u_exp));
    CUDA_CHECK(cudaFree(d_u_mask)); CUDA_CHECK(cudaFree(d_u_slot));
    CUDA_CHECK(cudaFree(d_u_rw)); CUDA_CHECK(cudaFree(d_stats));
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool parity_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--parity-only") == 0) parity_only = true;
    }

    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("Running spark.cu v10-turbo QTIP-2b + EoRA-First W1 Test on %s (sm_%d%d)\n",
                prop.name, prop.major, prop.minor);

    test_3inst_and_wht_bit_exact();
    test_end_to_end_parity();
    if (!parity_only) {
        bench_gb10_28l_wallclock();
    }

    std::printf("\nALL V10-TURBO QTIP-2B + EORA-FIRST W1 TESTS PASSED!\n");
    return 0;
}
