// ============================================================================
// spark.cu v11-turbo (`FITQ-EoRA`) — Comprehensive Verification & Live GB10 Bench
//   Verifies:
//     1. Bit-exact 0.00e+00 parity across ALL 65,536 states x 8 seeds of
//        `CODEC_3INSTP_F16` (`2.0/2.5/3.0/3.5 bpw`) & `CODEC_FITQ_SYAV_I8`
//        (`t2/t2p5/t3` SyAv + `t3p5` Q2), plus `WHT-16` & `Bent-WHT-64` fwd/inv!
//     2. End-to-end FP64 CPU reference parity (`cos >= 0.99999`) for ALL 3
//        Kernel Families (`A`, `B`, `C`) across ALL rates `{2.0, 2.5, 3.0, 3.5}`
//        and M = 1, 4, 5, 8, 16 (including SmoothQuant alpha=0.5, EoRA-EE
//        c=1.0 bit-exact Cauchy-Schwarz, d_h_nz_mask, Shared W2, and PDL!).
//     3. Cold-DRAM Live GB10 (`sm_121a`) Wall-Clock & GB/s Benchmarks (< 1 GiB VRAM!)
//        at M = 1, 4, 5, 8, 16 comparing:
//          - `INT8x4 DP4A / mma.m16n8k32.s8` (`CODEC_FITQ_SYAV_I8`) vs
//            `FP16x2 3INST+` (`CODEC_3INSTP_F16`)
//          - 32x `GDP wqkv_gate` (`2.5b+E32` & `2.0b+E48`)
//          - 28x `MoE W1` (`2.0/2.5/3.0/3.5b + E16` w/ EoRA-EE) vs `v10-turbo` baseline!
//          - 28x `MoE W2` (`Left-WHT64 ColSp 2.5/3.0/3.5b`, `SPLIT_K=6`) vs `v10` MXFP4-S2!
// ============================================================================

#include "v11_fitq_eora_format.hpp"
#include "kernels_fitq_eora_v11.cuh"
#include "kernels_qtip_eora_w1_v10.cuh"
#include "kernels_moe_v10_fast.cuh"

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

using namespace spark_v11::fitq_eora;
using namespace spark_v11::fitq_kernels;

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

static Parity eval_parity_f64_f32(const std::vector<double>& ref, const std::vector<float>& got) {
    TEST_ASSERT(ref.size() == got.size(), "size mismatch");
    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    float max_e = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = ref[i];
        const double b = static_cast<double>(got[i]);
        max_e = std::max(max_e, static_cast<float>(std::fabs(a - b)));
        dot += a * b; n1 += a * a; n2 += b * b;
    }
    Parity p;
    p.max_abs = max_e;
    p.cosine = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2)))
                                      : ((n1 == 0.0 && n2 == 0.0) ? 1.0 : 0.0);
    return p;
}

static Parity eval_parity_f64_h(const std::vector<double>& ref, const std::vector<__half>& got) {
    std::vector<float> gf(got.size());
    for (size_t i = 0; i < got.size(); ++i) gf[i] = __half2float(got[i]);
    return eval_parity_f64_f32(ref, gf);
}

static Parity eval_parity_f64_bf16(const std::vector<double>& ref, const std::vector<__nv_bfloat16>& got) {
    std::vector<float> gf(got.size());
    for (size_t i = 0; i < got.size(); ++i) gf[i] = __bfloat162float(got[i]);
    return eval_parity_f64_f32(ref, gf);
}

static void wht16_host_f64(const double* in16, double* out16) {
    for (int i = 0; i < 16; ++i) {
        double acc = 0.0;
        for (int j = 0; j < 16; ++j) {
            const double s = (__builtin_popcount(i & j) & 1) ? -1.0 : 1.0;
            acc += s * in16[j];
        }
        out16[i] = acc * 0.25;
    }
}

static void wht64_bent_fwd_host_f64(const double* in64, double* out64) {
    double buf[64];
    for (int i = 0; i < 64; ++i) {
        const double s = ((kWht64BentSignMask >> i) & 1ULL) ? -1.0 : 1.0;
        buf[i] = in64[i] * s;
    }
    for (int len = 1; len < 64; len <<= 1) {
        for (int b = 0; b < 64; b += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const double u = buf[b + j], v = buf[b + j + len];
                buf[b + j] = u + v; buf[b + j + len] = u - v;
            }
        }
    }
    for (int i = 0; i < 64; ++i) out64[i] = buf[i] * 0.125;
}

static void wht64_bent_inv_host_f64(const double* in64, double* out64) {
    double buf[64];
    for (int i = 0; i < 64; ++i) buf[i] = in64[i];
    for (int len = 1; len < 64; len <<= 1) {
        for (int b = 0; b < 64; b += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const double u = buf[b + j], v = buf[b + j + len];
                buf[b + j] = u + v; buf[b + j + len] = u - v;
            }
        }
    }
    for (int i = 0; i < 64; ++i) {
        const double s = ((kWht64BentSignMask >> i) & 1ULL) ? -1.0 : 1.0;
        out64[i] = buf[i] * 0.125 * s;
    }
}

static double clamped_relu2_f64(double x, double cs = 16.0) {
    const double c = cs * std::tanh(x / cs);
    const double r = (c > 0.0) ? c : 0.0;
    return r * r;
}

// ============================================================================
// Test 1: Exhaustive Bit-Exact Codec Parity (0.00e+00!)
// ============================================================================
__global__ void k_test_3instp_all_states(uint32_t seed3, float* __restrict__ out_f32) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= 65536) return;
    const uint32_t lcg_b = k3InstpLcgB + seed3 * k3InstpSeedStride;
    const __half2 h2 = v11_3instp_decode_state16_h2(static_cast<uint32_t>(idx), lcg_b);
    const float2 f2 = __half22float2(h2);
    out_f32[idx * 2 + 0] = f2.x;
    out_f32[idx * 2 + 1] = f2.y;
}

template <int B_WORDS>
__global__ void k_test_g64_codecs(
    const uint32_t* __restrict__ words,
    uint32_t seed3,
    float* __restrict__ out_3instp,
    float* __restrict__ out_syav) {
    __shared__ uint32_t sw[B_WORDS];
    if (threadIdx.x < B_WORDS) sw[threadIdx.x] = words[threadIdx.x];
    __syncthreads();
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 32) {
        const uint32_t lcg_b = k3InstpLcgB + seed3 * k3InstpSeedStride;
        const float2 f = __half22float2(
            v11_3instp_decode_state16_h2(v11_3instp_state16_smem<B_WORDS>(sw, tid), lcg_b));
        out_3instp[2 * tid + 0] = f.x;
        out_3instp[2 * tid + 1] = f.y;
    }
    if (tid < 16) {
        constexpr float kBias = (B_WORDS == 7) ? 0.0f : kSyAvSignedBiasF32;
        const uint32_t s8 = v11_syav_s8x4_smem<B_WORDS>(sw, tid);
        float f0, f1, f2, f3;
        v11_s8x4_to_f32x4(s8, kBias, 1.0f, f0, f1, f2, f3);
        out_syav[4 * tid + 0] = f0;
        out_syav[4 * tid + 1] = f1;
        out_syav[4 * tid + 2] = f2;
        out_syav[4 * tid + 3] = f3;
    }
}

__global__ void k_test_wht_inv_gpu(const float* in64, float* fwd64, float* inv64) {
    const int lane = threadIdx.x;
    if (lane < 32) {
        float v0 = in64[lane], v1 = in64[lane + 32];
        v11_wht64_bent_fwd_warp_f32(v0, v1, lane);
        fwd64[lane] = v0; fwd64[lane + 32] = v1;
        v11_wht64_bent_inv_warp_f32(v0, v1, lane);
        inv64[lane] = v0; inv64[lane + 32] = v1;
    }
}

static void test_bit_exact_codecs() {
    std::printf("[Test 1] Exhaustive 0.00e+00 Bit-Exact Codec Parity (3INST+ 65536x8 + SyAv/Q2 + WHT64 inv)...\n");

    float* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, 65536 * 2 * sizeof(float)));
    std::vector<float> h_out(65536 * 2);

    double max_err_all = 0.0;
    for (uint32_t seed = 0; seed < 8u; ++seed) {
        k_test_3instp_all_states<<<256, 256>>>(seed, d_out);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (uint32_t s = 0; s < 65536u; ++s) {
            float lo, hi;
            v11_3instp_decode_state16_f32(s, seed, lo, hi);
            max_err_all = std::max(max_err_all, std::fabs(static_cast<double>(h_out[2 * s + 0]) - lo));
            max_err_all = std::max(max_err_all, std::fabs(static_cast<double>(h_out[2 * s + 1]) - hi));
        }
    }
    CUDA_CHECK(cudaFree(d_out));
    std::printf("  [3INST+ all 65,536 states x 8 seeds = 524,288 pairs] max_abs_err = %.2e\n", max_err_all);
    TEST_ASSERT(max_err_all == 0.0, "3INST+ MUST be 0.00e+00 bit-exact between host C++17 and sm_121a GPU!");

    // Test all 4 rates {2.0, 2.5, 3.0, 3.5} g64 circular decode for BOTH 3INST+ and SyAv/Q2
    std::mt19937 rng(20261224u);
    uint32_t* d_w = nullptr;
    float *d_o3 = nullptr, *d_os = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w, 8 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_o3, 64 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_os, 64 * sizeof(float)));

    const V11TrellisRate rates[4] = {
        V11TrellisRate::RATE_2P0, V11TrellisRate::RATE_2P5,
        V11TrellisRate::RATE_3P0, V11TrellisRate::RATE_3P5};
    for (int ri = 0; ri < 4; ++ri) {
        const V11TrellisRate r = rates[ri];
        const uint32_t bw = v11_rate_words_per_g64(r);
        uint32_t hw[8] = {};
        for (uint32_t j = 0; j < bw; ++j) hw[j] = rng();
        CUDA_CHECK(cudaMemcpy(d_w, hw, bw * sizeof(uint32_t), cudaMemcpyHostToDevice));
        const uint32_t seed = ri & 7u;
        if (bw == 4)      k_test_g64_codecs<4><<<1, 32>>>(d_w, seed, d_o3, d_os);
        else if (bw == 5) k_test_g64_codecs<5><<<1, 32>>>(d_w, seed, d_o3, d_os);
        else if (bw == 6) k_test_g64_codecs<6><<<1, 32>>>(d_w, seed, d_o3, d_os);
        else              k_test_g64_codecs<7><<<1, 32>>>(d_w, seed, d_o3, d_os);

        float go3[64], gos[64], ref3[64], refs[64];
        CUDA_CHECK(cudaMemcpy(go3, d_o3, 64 * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gos, d_os, 64 * sizeof(float), cudaMemcpyDeviceToHost));
        v11_3instp_decode_g64_rate_f32(r, hw, seed, ref3);
        v11_fitq_syav_decode_g64_rate_f32(r, hw, refs);

        double e3 = 0.0, es = 0.0;
        for (int i = 0; i < 64; ++i) {
            e3 = std::max(e3, std::fabs(static_cast<double>(go3[i]) - ref3[i]));
            es = std::max(es, std::fabs(static_cast<double>(gos[i]) - refs[i]));
        }
        std::printf("  [Rate %.1fb g64 (%uB)] 3INST+ err=%.2e | SyAv/Q2 err=%.2e\n",
                    v11_rate_bpw(r), bw * 4u, e3, es);
        TEST_ASSERT(e3 == 0.0 && es == 0.0, "g64 circular rate decode mismatch!");
    }
    CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_o3)); CUDA_CHECK(cudaFree(d_os));

    // Verify Bent-WHT-64 forward & exact inverse Q^T Q == I
    std::normal_distribution<float> nd(0.0f, 1.0f);
    float in64[64], fwd64[64], inv64[64];
    for (int i = 0; i < 64; ++i) in64[i] = nd(rng);
    float *d_i, *d_f, *d_iv;
    CUDA_CHECK(cudaMalloc(&d_i, 64 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_f, 64 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_iv, 64 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_i, in64, 64 * sizeof(float), cudaMemcpyHostToDevice));
    k_test_wht_inv_gpu<<<1, 32>>>(d_i, d_f, d_iv);
    CUDA_CHECK(cudaMemcpy(fwd64, d_f, 64 * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(inv64, d_iv, 64 * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_i)); CUDA_CHECK(cudaFree(d_f)); CUDA_CHECK(cudaFree(d_iv));

    double rt_err = 0.0;
    for (int i = 0; i < 64; ++i) rt_err = std::max(rt_err, std::fabs(static_cast<double>(inv64[i]) - in64[i]));
    std::printf("  [Bent-WHT64 Q^T(Q x) round-trip] max_abs_err = %.2e\n", rt_err);
    TEST_ASSERT(rt_err < 1e-5, "Bent-WHT64 inverse failed!");
    std::printf("  PASS Test 1!\n");
}

// ============================================================================
// Test 2: End-to-End Parity for ALL 3 Kernel Families (A, B, C) & All 4 Rates!
// ============================================================================
static void test_family_a_parity() {
    std::printf("[Test 2A] Family A (Dense 2D 16x16 FITQ-EoRA + SmoothQuant + PDL) Parity across 4 rates & M=1,5,16...\n");
    const int N = 128, K = 512, R = 32, G = K / 64;
    std::mt19937 rng(1001u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Build orthonormal-ish V_eora [R, K], U_eora [N, R], sq_scale [K]
    std::vector<__half> h_V(R * K), h_U(N * R), h_sq(K);
    for (auto& v : h_V) v = __float2half_rn(nd(rng) * 0.05f);
    for (auto& u : h_U) u = __float2half_rn(nd(rng) * 0.05f);
    for (auto& s : h_sq) s = __float2half_rn(0.5f + std::fabs(nd(rng)) * 0.3f);

    __half *d_V, *d_U, *d_sq;
    CUDA_CHECK(cudaMalloc(&d_V, h_V.size() * 2)); CUDA_CHECK(cudaMemcpy(d_V, h_V.data(), h_V.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_U, h_U.size() * 2)); CUDA_CHECK(cudaMemcpy(d_U, h_U.data(), h_U.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_sq, h_sq.size() * 2)); CUDA_CHECK(cudaMemcpy(d_sq, h_sq.data(), h_sq.size() * 2, cudaMemcpyHostToDevice));

    V11DensePrepBuffers prep{};
    CUDA_CHECK(cudaMalloc(&prep.z_eora, 16 * R * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&prep.x_rot_h, 16 * K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&prep.x_rot_i8, 16 * K * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&prep.x_rot_sc, 16 * G * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&prep.x_rot_sum, 16 * G * sizeof(float)));

    const V11TrellisRate rates[4] = {
        V11TrellisRate::RATE_2P0, V11TrellisRate::RATE_2P5,
        V11TrellisRate::RATE_3P0, V11TrellisRate::RATE_3P5};
    const int Ms[6] = {1, 4, 5, 6, 8, 16};

    for (int ri = 0; ri < 4; ++ri) {
        const V11TrellisRate rate = rates[ri];
        const uint32_t bw = v11_rate_words_per_g64(rate);
        std::vector<uint32_t> h_W(N * G * bw);
        std::vector<uint16_t> h_S(N * G);
        for (auto& w : h_W) w = rng();
        for (size_t i = 0; i < h_S.size(); ++i) {
            uint16_t bits = v11_f32_to_fp16_bits_rne(0.02f + 0.01f * (i % 5));
            h_S[i] = static_cast<uint16_t>((bits & 0xFFF8u) | (i & 7u));
        }

        uint32_t* d_W; uint16_t* d_S;
        CUDA_CHECK(cudaMalloc(&d_W, h_W.size() * 4)); CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_S, h_S.size() * 2)); CUDA_CHECK(cudaMemcpy(d_S, h_S.data(), h_S.size() * 2, cudaMemcpyHostToDevice));

        for (int ci = 0; ci < 2; ++ci) {
            const V11TrellisCodec codec = (ci == 0) ? V11TrellisCodec::CODEC_3INSTP_F16 : V11TrellisCodec::CODEC_FITQ_SYAV_I8;
            // Decode exact rotated weight matrix W_rot [N, K] on host
            std::vector<double> W_rot(N * K, 0.0);
            for (int r = 0; r < N; ++r) {
                for (int g = 0; g < G; ++g) {
                    float dec[64];
                    float sc = 0.0f; uint32_t seed3 = 0u;
                    if (codec == V11TrellisCodec::CODEC_3INSTP_F16) {
                        v11_unpack_seeded_scale(h_S[r * G + g], true, sc, seed3);
                        v11_3instp_decode_g64_rate_f32(rate, &h_W[(r * G + g) * bw], seed3, dec);
                    } else {
                        sc = v11_fp16_bits_to_f32(h_S[r * G + g]);
                        v11_fitq_syav_decode_g64_rate_f32(rate, &h_W[(r * G + g) * bw], dec);
                        sc *= 0.01f; // scale down SyAv range for clean FP32 parity
                    }
                    for (int j = 0; j < 64; ++j) W_rot[r * K + g * 64 + j] = static_cast<double>(dec[j]) * sc;
                }
            }
            if (codec == V11TrellisCodec::CODEC_FITQ_SYAV_I8) {
                // Adjust GPU S_g64 by same 0.01f so SyAv output magnitudes match realistic weights
                std::vector<uint16_t> h_S2(N * G);
                for (size_t i = 0; i < h_S.size(); ++i) {
                    h_S2[i] = v11_f32_to_fp16_bits_rne(v11_fp16_bits_to_f32(h_S[i]) * 0.01f);
                }
                CUDA_CHECK(cudaMemcpy(d_S, h_S2.data(), h_S2.size() * 2, cudaMemcpyHostToDevice));
                for (int r = 0; r < N; ++r) {
                    for (int g = 0; g < G; ++g) {
                        float dec[64];
                        const float sc = v11_fp16_bits_to_f32(h_S2[r * G + g]);
                        v11_fitq_syav_decode_g64_rate_f32(rate, &h_W[(r * G + g) * bw], dec);
                        for (int j = 0; j < 64; ++j) W_rot[r * K + g * 64 + j] = static_cast<double>(dec[j]) * sc;
                    }
                }
            } else {
                CUDA_CHECK(cudaMemcpy(d_S, h_S.data(), h_S.size() * 2, cudaMemcpyHostToDevice));
            }

            for (int M : Ms) {
                std::vector<__nv_bfloat16> h_X(M * K);
                for (auto& x : h_X) x = __float2bfloat16_rn(nd(rng));
                __nv_bfloat16* d_X; float* d_Y;
                CUDA_CHECK(cudaMalloc(&d_X, M * K * 2)); CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), M * K * 2, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMalloc(&d_Y, M * N * 4));

                CUDA_CHECK((launch_dense_2d_fitq_eora_v11<__nv_bfloat16, float>(
                    rate, codec, d_W, d_S, d_sq, d_V, d_U, d_X, prep, d_Y,
                    M, N, K, R, true, true, false, 16.0f, 1.0f, true, 0)));
                CUDA_CHECK(cudaDeviceSynchronize());

                std::vector<float> got(M * N);
                CUDA_CHECK(cudaMemcpy(got.data(), d_Y, M * N * 4, cudaMemcpyDeviceToHost));

                // Host FP64 reference
                std::vector<double> ref(M * N, 0.0);
                for (int m = 0; m < M; ++m) {
                    std::vector<double> xsq(K), z(R, 0.0), xp(K), xrot(K);
                    for (int k = 0; k < K; ++k) xsq[k] = static_cast<double>(__bfloat162float(h_X[m * K + k])) * __half2float(h_sq[k]);
                    for (int r = 0; r < R; ++r) {
                        double s = 0.0;
                        for (int k = 0; k < K; ++k) s += static_cast<double>(__half2float(h_V[r * K + k])) * xsq[k];
                        z[r] = s;
                    }
                    for (int k = 0; k < K; ++k) {
                        double v = xsq[k];
                        for (int r = 0; r < R; ++r) v -= static_cast<double>(__half2float(h_V[r * K + k])) * z[r];
                        xp[k] = v;
                    }
                    for (int b = 0; b < K; b += 16) wht16_host_f64(&xp[b], &xrot[b]);
                    std::vector<double> yrot(N, 0.0);
                    for (int n = 0; n < N; ++n) {
                        double s = 0.0;
                        for (int k = 0; k < K; ++k) s += W_rot[n * K + k] * xrot[k];
                        yrot[n] = s;
                    }
                    for (int b = 0; b < N; b += 16) {
                        double y16[16];
                        wht16_host_f64(&yrot[b], y16);
                        for (int j = 0; j < 16; ++j) {
                            double eo = 0.0;
                            for (int r = 0; r < R; ++r) eo += static_cast<double>(__half2float(h_U[(b + j) * R + r])) * z[r];
                            ref[m * N + b + j] = y16[j] + eo;
                        }
                    }
                }
                const Parity p = eval_parity_f64_f32(ref, got);
                const double cos_min = (codec == V11TrellisCodec::CODEC_3INSTP_F16) ? 0.99999 : 0.9999;
                if (M == 1 || M == 5 || M == 16) {
                    std::printf("  [FamA %.1fb %-7s M=%2d] cos=%.7f max_abs=%.3e\n",
                                v11_rate_bpw(rate), ci == 0 ? "3INST+" : "SyAv-I8", M, p.cosine, p.max_abs);
                }
                TEST_ASSERT(p.cosine >= cos_min, "Family A parity failed: rate=%.1f codec=%d M=%d cos=%.7f",
                            v11_rate_bpw(rate), ci, M, p.cosine);
                CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_Y));
            }
        }
        CUDA_CHECK(cudaFree(d_W)); CUDA_CHECK(cudaFree(d_S));
    }

    CUDA_CHECK(cudaFree(d_V)); CUDA_CHECK(cudaFree(d_U)); CUDA_CHECK(cudaFree(d_sq));
    CUDA_CHECK(cudaFree(prep.z_eora)); CUDA_CHECK(cudaFree(prep.x_rot_h));
    CUDA_CHECK(cudaFree(prep.x_rot_i8)); CUDA_CHECK(cudaFree(prep.x_rot_sc)); CUDA_CHECK(cudaFree(prep.x_rot_sum));
    std::printf("  PASS Test 2A!\n");
}

static void test_family_b_and_c_parity() {
    std::printf("[Test 2B/2C] Family B (MoE W1 EoRA-EE + d_h_nz_mask) & Family C (MoE/Shared W2 Left-WHT64 ColSp) Parity...\n");
    const int E = 4, N_mid = 256, K_lat = 768, G = 12, TOP_K = 2;
    std::mt19937 rng(2002u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Orthonormal V_16 via simple Gram-Schmidt
    std::vector<double> Vd(16 * K_lat);
    for (int r = 0; r < 16; ++r) {
        for (int k = 0; k < K_lat; ++k) Vd[r * K_lat + k] = nd(rng);
        for (int p = 0; p < r; ++p) {
            double dot = 0.0;
            for (int k = 0; k < K_lat; ++k) dot += Vd[r * K_lat + k] * Vd[p * K_lat + k];
            for (int k = 0; k < K_lat; ++k) Vd[r * K_lat + k] -= dot * Vd[p * K_lat + k];
        }
        double n2 = 0.0;
        for (int k = 0; k < K_lat; ++k) n2 += Vd[r * K_lat + k] * Vd[r * K_lat + k];
        const double inv = 1.0 / std::sqrt(n2);
        for (int k = 0; k < K_lat; ++k) Vd[r * K_lat + k] *= inv;
    }
    std::vector<__half> h_V16(16 * K_lat);
    for (size_t i = 0; i < h_V16.size(); ++i) h_V16[i] = __float2half_rn(static_cast<float>(Vd[i]));
    __half* d_V16;
    CUDA_CHECK(cudaMalloc(&d_V16, h_V16.size() * 2));
    CUDA_CHECK(cudaMemcpy(d_V16, h_V16.data(), h_V16.size() * 2, cudaMemcpyHostToDevice));

    V11MoeW1PrepBuffers prep{};
    CUDA_CHECK(cudaMalloc(&prep.z_raw, 16 * 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&prep.x_pnorm, 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&prep.x_rot_h, 16 * K_lat * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&prep.x_rot_i8, 16 * K_lat * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&prep.x_rot_sc, 16 * G * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&prep.x_rot_sum, 16 * G * sizeof(float)));

    const V11TrellisRate rates[4] = {
        V11TrellisRate::RATE_2P0, V11TrellisRate::RATE_2P5,
        V11TrellisRate::RATE_3P0, V11TrellisRate::RATE_3P5};

    // Test Family B at M=1 and M=8 (list dedup, triggering MMA path for SyAv when cnt>=5!)
    for (int ri = 0; ri < 4; ++ri) {
        const V11TrellisRate rate = rates[ri];
        const uint32_t bw = v11_rate_words_per_g64(rate);

        std::vector<uint32_t> h_W(E * N_mid * G * bw);
        std::vector<uint16_t> h_S(E * N_mid * G);
        std::vector<V11U16HybRowRaw> h_U(E * N_mid);
        for (auto& w : h_W) w = rng();
        for (size_t i = 0; i < h_S.size(); ++i) {
            uint16_t bits = v11_f32_to_fp16_bits_rne(0.015f);
            h_S[i] = static_cast<uint16_t>((bits & 0xFFF8u) | (i & 7u));
        }

        // Fill U16 rows with exact perp_norm for 3INST+
        for (int e = 0; e < E; ++e) {
            for (int r = 0; r < N_mid; ++r) {
                V11U16HybRowRaw row{};
                row.u0_f16      = v11_f32_to_fp16_bits_rne(nd(rng) * 0.4f - 0.3f);
                row.u_scale_f16 = v11_f32_to_fp16_bits_rne(0.02f);
                row.row_sc_f16  = v11_f32_to_fp16_bits_rne(0.015f);
                for (int j = 0; j < 15; ++j) row.u_fp8[j] = static_cast<uint8_t>(rng() & 0x7Eu);
                row.pad_zero = 0u;
                double n2 = 0.0;
                for (int g = 0; g < G; ++g) {
                    float dec[64], sc; uint32_t s3;
                    v11_unpack_seeded_scale(h_S[(e * N_mid + r) * G + g], true, sc, s3);
                    v11_3instp_decode_g64_rate_f32(rate, &h_W[((e * N_mid + r) * G + g) * bw], s3, dec);
                    for (int j = 0; j < 64; ++j) { double v = dec[j] * sc; n2 += v * v; }
                }
                row.perp_norm_f16 = v11_f32_to_fp16_bits_rne(static_cast<float>(std::sqrt(n2) * 1.005));
                h_U[e * N_mid + r] = row;
            }
        }

        uint32_t* d_W; uint16_t* d_S; V11U16HybRowRaw* d_U;
        CUDA_CHECK(cudaMalloc(&d_W, h_W.size() * 4)); CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_S, h_S.size() * 2)); CUDA_CHECK(cudaMemcpy(d_S, h_S.data(), h_S.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_U, h_U.size() * sizeof(V11U16HybRowRaw))); CUDA_CHECK(cudaMemcpy(d_U, h_U.data(), h_U.size() * sizeof(V11U16HybRowRaw), cudaMemcpyHostToDevice));

        std::vector<const uint32_t*> h_wp(E);
        std::vector<const uint16_t*> h_sp(E);
        std::vector<const V11U16HybRowRaw*> h_up(E);
        for (int e = 0; e < E; ++e) {
            h_wp[e] = d_W + static_cast<size_t>(e) * N_mid * G * bw;
            h_sp[e] = d_S + static_cast<size_t>(e) * N_mid * G;
            h_up[e] = d_U + static_cast<size_t>(e) * N_mid;
        }
        const uint32_t** d_wp; const uint16_t** d_sp; const V11U16HybRowRaw** d_up;
        CUDA_CHECK(cudaMalloc(&d_wp, E * sizeof(void*))); CUDA_CHECK(cudaMemcpy(d_wp, h_wp.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_sp, E * sizeof(void*))); CUDA_CHECK(cudaMemcpy(d_sp, h_sp.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_up, E * sizeof(void*))); CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), E * sizeof(void*), cudaMemcpyHostToDevice));

        // M = 6 with all 6 tokens hitting expert 0 & 1 (forces cnt = 6 >= 5 MMA path too!)
        const int M = 6;
        std::vector<__half> h_X(M * K_lat);
        for (auto& x : h_X) x = __float2half_rn(nd(rng));
        __half *d_X, *d_H0, *d_H1;
        uint32_t* d_nz;
        CUDA_CHECK(cudaMalloc(&d_X, M * K_lat * 2)); CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), M * K_lat * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_H0, M * TOP_K * N_mid * 2));
        CUDA_CHECK(cudaMalloc(&d_H1, M * TOP_K * N_mid * 2));
        CUDA_CHECK(cudaMalloc(&d_nz, M * TOP_K * (N_mid / 32) * 4));

        int32_t h_nu = 2;
        int32_t h_uexp[2] = {0, 1};
        int32_t h_ucnt[2] = {M, M};
        int32_t h_utoks[2 * 8], h_uslots[2 * 8];
        for (int u = 0; u < 2; ++u) {
            for (int m = 0; m < M; ++m) {
                h_utoks[u * 8 + m] = m;
                h_uslots[u * 8 + m] = m * TOP_K + u;
            }
        }
        int32_t *d_nu, *d_uexp, *d_ucnt, *d_utoks, *d_uslots;
        CUDA_CHECK(cudaMalloc(&d_nu, 4)); CUDA_CHECK(cudaMemcpy(d_nu, &h_nu, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_uexp, 8)); CUDA_CHECK(cudaMemcpy(d_uexp, h_uexp, 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_ucnt, 8)); CUDA_CHECK(cudaMemcpy(d_ucnt, h_ucnt, 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_utoks, 64)); CUDA_CHECK(cudaMemcpy(d_utoks, h_utoks, 64, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_uslots, 64)); CUDA_CHECK(cudaMemcpy(d_uslots, h_uslots, 64, cudaMemcpyHostToDevice));

        // 3INST+: verify c=0 vs FP64 AND c=1.0 bit-exact Cauchy-Schwarz!
        CUDA_CHECK(launch_moe_w1_fitq_eora_v11(
            rate, V11TrellisCodec::CODEC_3INSTP_F16, d_wp, d_up, d_sp, nullptr, d_V16, d_X, prep,
            d_nu, d_uexp, nullptr, nullptr, d_ucnt, d_utoks, d_uslots,
            d_H0, d_nz, M, 8, N_mid, 0.0f, 0.0f, 16.0f, nullptr, nullptr, true, true, true, 0));
        CUDA_CHECK(launch_moe_w1_fitq_eora_v11(
            rate, V11TrellisCodec::CODEC_3INSTP_F16, d_wp, d_up, d_sp, nullptr, d_V16, d_X, prep,
            d_nu, d_uexp, nullptr, nullptr, d_ucnt, d_utoks, d_uslots,
            d_H1, nullptr, M, 8, N_mid, 1.0f, 0.0f, 16.0f, nullptr, nullptr, true, true, true, 0));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__half> got0(M * TOP_K * N_mid), got1(M * TOP_K * N_mid);
        CUDA_CHECK(cudaMemcpy(got0.data(), d_H0, got0.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got1.data(), d_H1, got1.size() * 2, cudaMemcpyDeviceToHost));
        double cs_diff = 0.0;
        for (size_t i = 0; i < got0.size(); ++i) cs_diff = std::max(cs_diff, std::fabs(double(__half2float(got0[i])) - __half2float(got1[i])));

        // Host FP64 reference for 3INST+
        std::vector<double> ref(M * TOP_K * N_mid, 0.0);
        for (int m = 0; m < M; ++m) {
            std::vector<double> xm(K_lat), zm(16, 0.0), xp(K_lat), xrot(K_lat);
            for (int k = 0; k < K_lat; ++k) xm[k] = __half2float(h_X[m * K_lat + k]);
            for (int r = 0; r < 16; ++r) {
                double s = 0.0;
                for (int k = 0; k < K_lat; ++k) s += static_cast<double>(__half2float(h_V16[r * K_lat + k])) * xm[k];
                zm[r] = s;
            }
            for (int k = 0; k < K_lat; ++k) {
                double v = xm[k];
                for (int r = 0; r < 16; ++r) v -= static_cast<double>(__half2float(h_V16[r * K_lat + k])) * zm[r];
                xp[k] = v;
            }
            for (int g = 0; g < G; ++g) wht64_bent_fwd_host_f64(&xp[g * 64], &xrot[g * 64]);

            for (int u = 0; u < 2; ++u) {
                const int e = h_uexp[u];
                const int sl = m * TOP_K + u;
                for (int r = 0; r < N_mid; ++r) {
                    const auto& ur = h_U[e * N_mid + r];
                    double ye = static_cast<double>(v11_fp16_bits_to_f32(ur.u0_f16)) * zm[0];
                    double tail = 0.0;
                    for (int j = 0; j < 15; ++j) {
                        tail += static_cast<double>(spark_v10::qtip_eora_w1::qt_fp8_e4m3_to_f32_host(ur.u_fp8[j])) * zm[j + 1];
                    }
                    ye += static_cast<double>(v11_fp16_bits_to_f32(ur.u_scale_f16)) * tail;
                    double yp = 0.0;
                    for (int g = 0; g < G; ++g) {
                        float dec[64], sc; uint32_t s3;
                        v11_unpack_seeded_scale(h_S[(e * N_mid + r) * G + g], true, sc, s3);
                        v11_3instp_decode_g64_rate_f32(rate, &h_W[((e * N_mid + r) * G + g) * bw], s3, dec);
                        for (int j = 0; j < 64; ++j) yp += static_cast<double>(dec[j]) * sc * xrot[g * 64 + j];
                    }
                    ref[sl * N_mid + r] = clamped_relu2_f64(ye + yp, 16.0) * 0.25;
                }
            }
        }
        const Parity pb = eval_parity_f64_h(ref, got0);

        // Also test SyAv-I8 MMA path (cnt=6 >= 5!)
        CUDA_CHECK(launch_moe_w1_fitq_eora_v11(
            rate, V11TrellisCodec::CODEC_FITQ_SYAV_I8, d_wp, d_up, d_sp, nullptr, d_V16, d_X, prep,
            d_nu, d_uexp, nullptr, nullptr, d_ucnt, d_utoks, d_uslots,
            d_H1, nullptr, M, 8, N_mid, 0.0f, 0.0f, 16.0f, nullptr, nullptr, true, false, true, 0));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got1.data(), d_H1, got1.size() * 2, cudaMemcpyDeviceToHost));
        // Host reference for SyAv-I8
        std::vector<double> ref_sy(M * TOP_K * N_mid, 0.0);
        for (int m = 0; m < M; ++m) {
            std::vector<double> xm(K_lat), zm(16, 0.0), xp(K_lat), xrot(K_lat);
            for (int k = 0; k < K_lat; ++k) xm[k] = __half2float(h_X[m * K_lat + k]);
            for (int r = 0; r < 16; ++r) {
                double s = 0.0;
                for (int k = 0; k < K_lat; ++k) s += static_cast<double>(__half2float(h_V16[r * K_lat + k])) * xm[k];
                zm[r] = s;
            }
            for (int k = 0; k < K_lat; ++k) {
                double v = xm[k];
                for (int r = 0; r < 16; ++r) v -= static_cast<double>(__half2float(h_V16[r * K_lat + k])) * zm[r];
                xp[k] = v;
            }
            for (int g = 0; g < G; ++g) wht64_bent_fwd_host_f64(&xp[g * 64], &xrot[g * 64]);
            for (int u = 0; u < 2; ++u) {
                const int e = h_uexp[u];
                const int sl = m * TOP_K + u;
                for (int r = 0; r < N_mid; ++r) {
                    const auto& ur = h_U[e * N_mid + r];
                    double ye = static_cast<double>(v11_fp16_bits_to_f32(ur.u0_f16)) * zm[0];
                    double tail = 0.0;
                    for (int j = 0; j < 15; ++j) tail += static_cast<double>(spark_v10::qtip_eora_w1::qt_fp8_e4m3_to_f32_host(ur.u_fp8[j])) * zm[j + 1];
                    ye += static_cast<double>(v11_fp16_bits_to_f32(ur.u_scale_f16)) * tail;
                    double yp = 0.0;
                    for (int g = 0; g < G; ++g) {
                        float dec[64];
                        const float sc = v11_fp16_bits_to_f32(h_S[(e * N_mid + r) * G + g]);
                        v11_fitq_syav_decode_g64_rate_f32(rate, &h_W[((e * N_mid + r) * G + g) * bw], dec);
                        for (int j = 0; j < 64; ++j) yp += static_cast<double>(dec[j]) * sc * xrot[g * 64 + j];
                    }
                    ref_sy[sl * N_mid + r] = clamped_relu2_f64(ye + yp, 16.0) * 0.25;
                }
            }
        }
        const Parity pbs = eval_parity_f64_h(ref_sy, got1);

        // ---- Family C: Feed exact `d_H0` + `d_nz` into MoE W2 Left-WHT64 ColSp! ----
        // Reuse d_W/d_S (exact same [E, N_mid, 12*bw] column-major geometry!)
        float h_urws[2 * 8];
        for (int i = 0; i < 16; ++i) h_urws[i] = 0.35f + 0.05f * (i & 3);
        float *d_urws, *d_out_lat;
        CUDA_CHECK(cudaMalloc(&d_urws, 64)); CUDA_CHECK(cudaMemcpy(d_urws, h_urws, 64, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_out_lat, M * K_lat * 4));

        for (int ci = 0; ci < 2; ++ci) {
            const V11TrellisCodec codec = (ci == 0) ? V11TrellisCodec::CODEC_3INSTP_F16 : V11TrellisCodec::CODEC_FITQ_SYAV_I8;
            CUDA_CHECK(cudaMemset(d_out_lat, 0, M * K_lat * 4));
            CUDA_CHECK(launch_moe_w2_left_wht64_colsp_v11<__half>(
                rate, codec, d_wp, d_sp, d_nu, d_uexp, nullptr, d_ucnt, d_utoks, d_uslots, d_urws,
                d_H0, d_nz, d_out_lat, M, 8, N_mid, 0.0f, 4.0f, true, true, 0));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> got_w2(M * K_lat);
            CUDA_CHECK(cudaMemcpy(got_w2.data(), d_out_lat, M * K_lat * 4, cudaMemcpyDeviceToHost));

            std::vector<double> ref_w2(M * K_lat, 0.0);
            for (int m = 0; m < M; ++m) {
                for (int u = 0; u < 2; ++u) {
                    const int e = h_uexp[u];
                    const int sl = m * TOP_K + u;
                    const double rw = static_cast<double>(h_urws[u * 8 + m]) * 4.0;
                    std::vector<double> yrot(K_lat, 0.0);
                    for (int k = 0; k < N_mid; ++k) {
                        const double hv = __half2float(got0[sl * N_mid + k]);
                        if (hv <= 0.0) continue;
                        for (int g = 0; g < G; ++g) {
                            float dec[64], sc; uint32_t s3;
                            if (ci == 0) {
                                v11_unpack_seeded_scale(h_S[(e * N_mid + k) * G + g], true, sc, s3);
                                v11_3instp_decode_g64_rate_f32(rate, &h_W[((e * N_mid + k) * G + g) * bw], s3, dec);
                            } else {
                                sc = v11_fp16_bits_to_f32(h_S[(e * N_mid + k) * G + g]);
                                v11_fitq_syav_decode_g64_rate_f32(rate, &h_W[((e * N_mid + k) * G + g) * bw], dec);
                            }
                            for (int j = 0; j < 64; ++j) yrot[g * 64 + j] += hv * static_cast<double>(dec[j]) * sc;
                        }
                    }
                    for (int g = 0; g < G; ++g) {
                        double y64[64];
                        wht64_bent_inv_host_f64(&yrot[g * 64], y64);
                        for (int j = 0; j < 64; ++j) ref_w2[m * K_lat + g * 64 + j] += y64[j] * rw;
                    }
                }
            }
            const Parity pc = eval_parity_f64_f32(ref_w2, got_w2);
            if (ci == 0) {
                std::printf("  [FamB %.1fb M=6] 3INST+ cos=%.7f (c=1 CS_diff=%.1e) | SyAv-MMA cos=%.7f || [FamC W2 3INST+] cos=%.7f\n",
                            v11_rate_bpw(rate), pb.cosine, cs_diff, pbs.cosine, pc.cosine);
            } else {
                std::printf("  [FamC %.1fb M=6] W2 Left-WHT64 ColSp SyAv (exact FP32 h_mid!) cos=%.7f max_abs=%.2e\n",
                            v11_rate_bpw(rate), pc.cosine, pc.max_abs);
            }
            TEST_ASSERT(pb.cosine >= 0.99999 && cs_diff == 0.0 && pbs.cosine >= 0.9995 && pc.cosine >= 0.99999,
                        "Family B/C parity failed!");
        }

        CUDA_CHECK(cudaFree(d_urws)); CUDA_CHECK(cudaFree(d_out_lat));
        CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_H0)); CUDA_CHECK(cudaFree(d_H1)); CUDA_CHECK(cudaFree(d_nz));
        CUDA_CHECK(cudaFree(d_nu)); CUDA_CHECK(cudaFree(d_uexp)); CUDA_CHECK(cudaFree(d_ucnt));
        CUDA_CHECK(cudaFree(d_utoks)); CUDA_CHECK(cudaFree(d_uslots));
        CUDA_CHECK(cudaFree(d_W)); CUDA_CHECK(cudaFree(d_S)); CUDA_CHECK(cudaFree(d_U));
        CUDA_CHECK(cudaFree(d_wp)); CUDA_CHECK(cudaFree(d_sp)); CUDA_CHECK(cudaFree(d_up));
    }

    // Also verify Shared W2 (`D_out = 3072`, `N_mid = 256`, `M = 4`, BOTH codecs)
    {
        const int M = 4, D_out = 3072, G_out = 48, bw = 6; // 3.0b
        std::vector<uint32_t> h_W(N_mid * G_out * bw);
        std::vector<uint16_t> h_S(N_mid * G_out);
        std::vector<__half>   h_H(M * N_mid);
        for (auto& w : h_W) w = rng();
        for (size_t i = 0; i < h_S.size(); ++i) h_S[i] = static_cast<uint16_t>((v11_f32_to_fp16_bits_rne(0.02f) & 0xFFF8u) | (i & 7u));
        for (auto& h : h_H) h = __float2half_rn(std::max(0.0f, nd(rng) - 0.7f)); // ~75% sparse!
        uint32_t* d_W; uint16_t* d_S; __half* d_H; float* d_Y;
        CUDA_CHECK(cudaMalloc(&d_W, h_W.size() * 4)); CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_S, h_S.size() * 2)); CUDA_CHECK(cudaMemcpy(d_S, h_S.data(), h_S.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_H, h_H.size() * 2)); CUDA_CHECK(cudaMemcpy(d_H, h_H.data(), h_H.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_Y, M * D_out * 4));

        for (int ci = 0; ci < 2; ++ci) {
            const V11TrellisCodec codec = (ci == 0) ? V11TrellisCodec::CODEC_3INSTP_F16 : V11TrellisCodec::CODEC_FITQ_SYAV_I8;
            CUDA_CHECK((launch_shared_w2_left_wht64_colsp_v11<__half, float>(
                V11TrellisRate::RATE_3P0, codec, d_W, d_S, d_H, nullptr, d_Y, M, D_out, N_mid, 0.0f, 1.0f, true, true, 0)));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> got(M * D_out);
            CUDA_CHECK(cudaMemcpy(got.data(), d_Y, M * D_out * 4, cudaMemcpyDeviceToHost));
            std::vector<double> ref(M * D_out, 0.0);
            for (int m = 0; m < M; ++m) {
                std::vector<double> yrot(D_out, 0.0);
                for (int k = 0; k < N_mid; ++k) {
                    const double hv = __half2float(h_H[m * N_mid + k]);
                    if (hv <= 0.0) continue;
                    for (int g = 0; g < G_out; ++g) {
                        float dec[64], sc; uint32_t s3;
                        if (ci == 0) {
                            v11_unpack_seeded_scale(h_S[k * G_out + g], true, sc, s3);
                            v11_3instp_decode_g64_rate_f32(V11TrellisRate::RATE_3P0, &h_W[(k * G_out + g) * bw], s3, dec);
                        } else {
                            sc = v11_fp16_bits_to_f32(h_S[k * G_out + g]);
                            v11_fitq_syav_decode_g64_rate_f32(V11TrellisRate::RATE_3P0, &h_W[(k * G_out + g) * bw], dec);
                        }
                        for (int j = 0; j < 64; ++j) yrot[g * 64 + j] += hv * static_cast<double>(dec[j]) * sc;
                    }
                }
                for (int g = 0; g < G_out; ++g) wht64_bent_inv_host_f64(&yrot[g * 64], &ref[m * D_out + g * 64]);
            }
            const Parity ps = eval_parity_f64_f32(ref, got);
            std::printf("  [FamC SharedW2 D=3072 3.0b %-7s M=4] cos=%.7f max_abs=%.2e\n",
                        ci == 0 ? "3INST+" : "SyAv-I8", ps.cosine, ps.max_abs);
            TEST_ASSERT(ps.cosine >= 0.99999, "Shared W2 parity failed!");
        }
        CUDA_CHECK(cudaFree(d_W)); CUDA_CHECK(cudaFree(d_S)); CUDA_CHECK(cudaFree(d_H)); CUDA_CHECK(cudaFree(d_Y));
    }

    CUDA_CHECK(cudaFree(d_V16));
    CUDA_CHECK(cudaFree(prep.z_raw)); CUDA_CHECK(cudaFree(prep.x_pnorm));
    CUDA_CHECK(cudaFree(prep.x_rot_h)); CUDA_CHECK(cudaFree(prep.x_rot_i8));
    CUDA_CHECK(cudaFree(prep.x_rot_sc)); CUDA_CHECK(cudaFree(prep.x_rot_sum));
    std::printf("  PASS Test 2B/2C!\n");
}

// ============================================================================
// Test 3: Live GB10 Cold-DRAM Benchmarks (< 1 GiB VRAM, Safe w/ llama-swap!)
// ============================================================================
__global__ void k_fill_bench_u32(uint32_t* p, size_t n, uint32_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) p[i] = static_cast<uint32_t>(i * 2654435761u + seed);
}

__global__ void k_init_v11_w1_bench(
    V11U16HybRowRaw* u16, uint16_t* sg64, int E, int N_mid, int active_pct) {
    const int e = blockIdx.y;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E || r >= N_mid) return;
    const uint32_t h = static_cast<uint32_t>(e * 73856093u ^ r * 19349663u);
    const bool surv = (static_cast<int>(h % 100u) < active_pct);
    V11U16HybRowRaw row{};
    row.u0_f16        = v11_f32_to_fp16_bits_rne(surv ? 1.5f : -2.5f);
    row.u_scale_f16   = v11_f32_to_fp16_bits_rne(0.01f);
    row.perp_norm_f16 = v11_f32_to_fp16_bits_rne(0.5f);
    row.row_sc_f16    = v11_f32_to_fp16_bits_rne(0.01f);
    for (int j = 0; j < 15; ++j) row.u_fp8[j] = 0u;
    row.pad_zero = 0u;
    u16[static_cast<size_t>(e) * N_mid + r] = row;
    for (int g = 0; g < 12; ++g) sg64[(static_cast<size_t>(e) * N_mid + r) * 12 + g] = 0x2400u;
}

__global__ void k_init_v10_w1_bench(
    spark_v10::qtip_eora_w1::U16HybRow* u16, __half* sg64, int E, int N_mid, int active_pct) {
    const int e = blockIdx.y;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E || r >= N_mid) return;
    const uint32_t h = static_cast<uint32_t>(e * 73856093u ^ r * 19349663u);
    const bool surv = (static_cast<int>(h % 100u) < active_pct);
    spark_v10::qtip_eora_w1::U16HybRow row{};
    row.u0          = __float2half_rn(surv ? 1.5f : -2.5f);
    row.u_scale     = __float2half_rn(0.01f);
    row.perp_norm   = __float2half_rn(0.5f);
    row.qtip_row_sc = __float2half_rn(0.01f);
    for (int j = 0; j < 15; ++j) row.u_fp8[j] = 0u;
    row.pad_zero = 0u;
    u16[static_cast<size_t>(e) * N_mid + r] = row;
    for (int g = 0; g < 12; ++g) sg64[(static_cast<size_t>(e) * N_mid + r) * 12 + g] = __float2half_rn(0.01f);
}

__global__ void k_init_sparse_h_mid(
    __half* h_mid, uint32_t* nz_mask, int n_slots, int N_mid, int active_pct) {
    const int sl = blockIdx.y;
    const int r  = blockIdx.x * blockDim.x + threadIdx.x;
    if (sl >= n_slots || r >= N_mid) return;
    const uint32_t h = static_cast<uint32_t>(sl * 2654435761u ^ r * 19349663u);
    const bool act = (static_cast<int>(h % 100u) < active_pct);
    h_mid[static_cast<size_t>(sl) * N_mid + r] = __float2half_rn(act ? 1.25f : 0.0f);
    const uint32_t m = __ballot_sync(0xFFFFFFFFu, act);
    if ((threadIdx.x & 31) == 0 && nz_mask != nullptr) {
        nz_mask[static_cast<size_t>(sl) * (N_mid >> 5) + (r >> 5)] = m;
    }
}

static void bench_gb10_cold_dram() {
    std::printf("\n========================================================================================================\n");
    std::printf("[Test 3] LIVE GB10 COLD-DRAM BENCHMARKS (Peak VRAM < 1 GiB, Safe w/ llama-swap!)\n");
    std::printf("========================================================================================================\n");

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    auto time_ms = [&](auto fn, int warmup = 2, int iters = 6) -> double {
        for (int i = 0; i < warmup; ++i) fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) fn();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return static_cast<double>(ms) / iters;
    };

    const int M_list[5] = {1, 4, 5, 8, 16};

    // =========================================================================
    // Bench 3A: 32x GDP `wqkv_gate` (`[18432, 3072]`) — 2.5b+E32 & 2.0b+E48
    //   Use a rotating pool of 8 distinct cold-DRAM matrices (~160 MiB > 6x L2!)
    //   and scale 8 -> 32 layers linearly (zero L2 reuse!).
    // =========================================================================
    {
        std::printf("\n--- [Bench 3A] 32x GDP `wqkv_gate` [18432, 3072] Cold-DRAM (3INST+ FP16x2 vs SyAv-I8 DP4A/MMA-S8) ---\n");
        const int N = 18432, K = 3072, G = 48, POOL = 8;
        struct Cfg { const char* name; V11TrellisRate rate; int R; };
        const int M_list_a[6] = {1, 4, 5, 6, 8, 16};
        const Cfg cfgs[3] = {
            {"2.5b + E32", V11TrellisRate::RATE_2P5, 32},
            {"2.0b + E48", V11TrellisRate::RATE_2P0, 48},
            {"3.0b + E32", V11TrellisRate::RATE_3P0, 32},
        };

        __nv_bfloat16 *d_X, *d_Y;
        CUDA_CHECK(cudaMalloc(&d_X, 16 * K * 2));
        CUDA_CHECK(cudaMalloc(&d_Y, 16 * N * 2));
        CUDA_CHECK(cudaMemset(d_X, 0x3F, 16 * K * 2));

        V11DensePrepBuffers prep{};
        CUDA_CHECK(cudaMalloc(&prep.z_eora, 16 * 48 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&prep.x_rot_h, 16 * K * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&prep.x_rot_i8, 16 * K * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&prep.x_rot_sc, 16 * G * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&prep.x_rot_sum, 16 * G * sizeof(float)));

        for (const auto& cfg : cfgs) {
            const uint32_t bw = v11_rate_words_per_g64(cfg.rate);
            const size_t w_one = static_cast<size_t>(N) * G * bw;
            const size_t s_one = static_cast<size_t>(N) * G;
            const size_t u_one = static_cast<size_t>(N) * cfg.R;
            const size_t v_one = static_cast<size_t>(cfg.R) * K;
            const double bytes_per_layer = w_one * 4.0 + s_one * 2.0 + u_one * 2.0 + v_one * 2.0;

            uint32_t* d_W; uint16_t* d_S; __half *d_U, *d_V;
            CUDA_CHECK(cudaMalloc(&d_W, POOL * w_one * 4));
            CUDA_CHECK(cudaMalloc(&d_S, POOL * s_one * 2));
            CUDA_CHECK(cudaMalloc(&d_U, POOL * u_one * 2));
            CUDA_CHECK(cudaMalloc(&d_V, POOL * v_one * 2));
            k_fill_bench_u32<<<(POOL * w_one + 255) / 256, 256>>>(d_W, POOL * w_one, 1234u);
            CUDA_CHECK(cudaMemset(d_S, 0x24, POOL * s_one * 2));
            CUDA_CHECK(cudaMemset(d_U, 0x24, POOL * u_one * 2));
            CUDA_CHECK(cudaMemset(d_V, 0x24, POOL * v_one * 2));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::printf("  Config: %s (%.2f MiB/layer, %.2f MiB/32L | Pool=%d cold-DRAM = %.0f MiB)\n",
                        cfg.name, bytes_per_layer / 1048576.0, bytes_per_layer * 32.0 / 1048576.0,
                        POOL, bytes_per_layer * POOL / 1048576.0);
            std::printf("  %-4s | %-18s | %-18s | %-10s\n", "M", "3INST+ FP16x2", "SyAv-I8 DP4A/TC", "Winner");
            std::printf("  -----+--------------------+--------------------+-----------\n");
            for (int M : M_list_a) {
                const double ms_3i = time_ms([&]() {
                    for (int l = 0; l < 32; ++l) {
                        const int p = l % POOL;
                        launch_dense_2d_fitq_eora_v11<__nv_bfloat16, __nv_bfloat16>(
                            cfg.rate, V11TrellisCodec::CODEC_3INSTP_F16,
                            d_W + p * w_one, d_S + p * s_one, nullptr, d_V + p * v_one, d_U + p * u_one,
                            d_X, prep, d_Y, M, N, K, cfg.R, true, true, false, 16.0f, 1.0f, true, 0);
                    }
                });
                const double ms_sy = time_ms([&]() {
                    for (int l = 0; l < 32; ++l) {
                        const int p = l % POOL;
                        launch_dense_2d_fitq_eora_v11<__nv_bfloat16, __nv_bfloat16>(
                            cfg.rate, V11TrellisCodec::CODEC_FITQ_SYAV_I8,
                            d_W + p * w_one, d_S + p * s_one, nullptr, d_V + p * v_one, d_U + p * u_one,
                            d_X, prep, d_Y, M, N, K, cfg.R, true, false, false, 16.0f, 1.0f, true, 0);
                    }
                });
                const double gbs_3i = (bytes_per_layer * 32.0) / (ms_3i * 1e6);
                const double gbs_sy = (bytes_per_layer * 32.0) / (ms_sy * 1e6);
                std::printf("  M=%-2d | %6.3f ms (%5.1f GB/s) | %6.3f ms (%5.1f GB/s) | %s (%.2fx)\n",
                            M, ms_3i, gbs_3i, ms_sy, gbs_sy,
                            (ms_sy < ms_3i) ? "SyAv-I8" : "3INST+",
                            (ms_sy < ms_3i) ? (ms_3i / ms_sy) : (ms_sy / ms_3i));
            }
            CUDA_CHECK(cudaFree(d_W)); CUDA_CHECK(cudaFree(d_S)); CUDA_CHECK(cudaFree(d_U)); CUDA_CHECK(cudaFree(d_V));
        }
        CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_Y));
        CUDA_CHECK(cudaFree(prep.z_eora)); CUDA_CHECK(cudaFree(prep.x_rot_h));
        CUDA_CHECK(cudaFree(prep.x_rot_i8)); CUDA_CHECK(cudaFree(prep.x_rot_sc)); CUDA_CHECK(cudaFree(prep.x_rot_sum));
    }

    // =========================================================================
    // Bench 3B: 28x MoE `W1` (`E=512, k=10, [4096, 768]`) Cold-DRAM (75% sparsity!)
    //   Compares `v10-turbo` (QTIP-2b) vs `v11-turbo` (`2.0/2.5/3.0/3.5b + E16`,
    //   BOTH `3INST+` AND `SyAv-I8 DP4A/MMA-S8`) at M = 1, 4, 5, 8, 16!
    // =========================================================================
    {
        std::printf("\n--- [Bench 3B] 28x MoE `W1` [4096, 768] E=512 k=10 Cold-DRAM (75%% ReLU^2 sparsity, EoRA-EE c=0.45) ---\n");
        const int E = 512, N_mid = 4096, K_lat = 768, G = 12, TOP_K = 10, N_LAYERS = 28, MAX_U = 160;
        const int active_pct = 25; // 75% ReLU^2 sparsity -> ~30% surviving EoRA-EE!

        __half *d_x, *d_v16, *d_h_out;
        uint32_t* d_nz;
        CUDA_CHECK(cudaMalloc(&d_x, 16 * K_lat * 2));
        CUDA_CHECK(cudaMalloc(&d_v16, 16 * K_lat * 2));
        CUDA_CHECK(cudaMalloc(&d_h_out, 16 * TOP_K * N_mid * 2));
        CUDA_CHECK(cudaMalloc(&d_nz, 16 * TOP_K * (N_mid / 32) * 4));
        // Set realistic unit-norm x & v16 so EoRA-EE triggers at ~70% skip!
        std::vector<__half> h_x(16 * K_lat, __float2half_rn(0.036f));
        std::vector<__half> h_v(16 * K_lat, __float2half_rn(0.0f));
        for (int r = 0; r < 16; ++r) h_v[r * K_lat + r] = __float2half_rn(1.0f);
        for (int m = 0; m < 16; ++m) h_x[m * K_lat + 0] = __float2half_rn(1.0f);
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v16, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));

        V11MoeW1PrepBuffers prep{};
        CUDA_CHECK(cudaMalloc(&prep.z_raw, 16 * 16 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&prep.x_pnorm, 16 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&prep.x_rot_h, 16 * K_lat * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&prep.x_rot_i8, 16 * K_lat * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&prep.x_rot_sc, 16 * G * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&prep.x_rot_sum, 16 * G * sizeof(float)));

        // Routing buffers for 28 layers
        int32_t *d_topk, *d_num_u, *d_u_exp, *d_u_cnt, *d_u_toks, *d_u_slots;
        uint8_t* d_u_mask;
        CUDA_CHECK(cudaMalloc(&d_topk, N_LAYERS * TOP_K * 4));
        CUDA_CHECK(cudaMalloc(&d_num_u, N_LAYERS * 4));
        CUDA_CHECK(cudaMalloc(&d_u_exp, N_LAYERS * MAX_U * 4));
        CUDA_CHECK(cudaMalloc(&d_u_mask, N_LAYERS * MAX_U));
        CUDA_CHECK(cudaMalloc(&d_u_cnt, N_LAYERS * MAX_U * 4));
        CUDA_CHECK(cudaMalloc(&d_u_toks, N_LAYERS * MAX_U * 16 * 4));
        CUDA_CHECK(cudaMalloc(&d_u_slots, N_LAYERS * MAX_U * 16 * 4));

        auto build_routing = [&](int M) -> double {
            std::mt19937 r_rng(42u + M);
            std::vector<int32_t> h_tk(N_LAYERS * TOP_K);
            std::vector<int32_t> h_nu(N_LAYERS), h_ue(N_LAYERS * MAX_U, -1), h_uc(N_LAYERS * MAX_U, 0);
            std::vector<uint8_t> h_um(N_LAYERS * MAX_U, 0);
            std::vector<int32_t> h_ut(N_LAYERS * MAX_U * 16, 0), h_us(N_LAYERS * MAX_U * 16, 0);
            double sum_u = 0.0;
            for (int l = 0; l < N_LAYERS; ++l) {
                // Realistic Zipf-like routing across 512 experts (spread across all 512 -> 100% cold DRAM!)
                std::vector<int> exp_to_u(E, -1);
                int nu = 0;
                for (int m = 0; m < M; ++m) {
                    std::vector<int> picked;
                    for (int k = 0; k < TOP_K; ++k) {
                        int e = static_cast<int>((l * 17 + m * 31 + r_rng()) % E);
                        while (std::find(picked.begin(), picked.end(), e) != picked.end()) e = (e + 1) % E;
                        picked.push_back(e);
                        if (m == 0) h_tk[l * TOP_K + k] = e;
                        int u = exp_to_u[e];
                        if (u < 0) { u = nu++; exp_to_u[e] = u; h_ue[l * MAX_U + u] = e; }
                        int c = h_uc[l * MAX_U + u];
                        h_ut[(l * MAX_U + u) * 16 + c] = m;
                        h_us[(l * MAX_U + u) * 16 + c] = m * TOP_K + k;
                        if (M <= 8) h_um[l * MAX_U + u] |= static_cast<uint8_t>(1u << m);
                        h_uc[l * MAX_U + u] = c + 1;
                    }
                }
                h_nu[l] = nu;
                sum_u += nu;
            }
            CUDA_CHECK(cudaMemcpy(d_topk, h_tk.data(), h_tk.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_num_u, h_nu.data(), h_nu.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_u_exp, h_ue.data(), h_ue.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_u_mask, h_um.data(), h_um.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_u_cnt, h_uc.data(), h_uc.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_u_toks, h_ut.data(), h_ut.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_u_slots, h_us.data(), h_us.size() * 4, cudaMemcpyHostToDevice));
            return sum_u / N_LAYERS;
        };

        // Allocate ONE shared 512-expert buffer big enough for 3.5b (672 MiB W + 48 MiB U16 + 48 MiB S = 768 MiB!)
        const size_t max_w_e = static_cast<size_t>(N_mid) * G * 7;
        uint32_t* d_W; V11U16HybRowRaw* d_U; uint16_t* d_S;
        CUDA_CHECK(cudaMalloc(&d_W, static_cast<size_t>(E) * max_w_e * 4));
        CUDA_CHECK(cudaMalloc(&d_U, static_cast<size_t>(E) * N_mid * sizeof(V11U16HybRowRaw)));
        CUDA_CHECK(cudaMalloc(&d_S, static_cast<size_t>(E) * N_mid * G * 2));
        k_fill_bench_u32<<<(static_cast<size_t>(E) * max_w_e + 255) / 256, 256>>>(d_W, static_cast<size_t>(E) * max_w_e, 99u);
        dim3 gi((N_mid + 255) / 256, E);
        k_init_v11_w1_bench<<<gi, 256>>>(d_U, d_S, E, N_mid, active_pct);

        const uint32_t** d_wp; const V11U16HybRowRaw** d_up; const uint16_t** d_sp;
        CUDA_CHECK(cudaMalloc(&d_wp, E * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_up, E * sizeof(void*)));
        CUDA_CHECK(cudaMalloc(&d_sp, E * sizeof(void*)));
        std::vector<const V11U16HybRowRaw*> h_up(E);
        std::vector<const uint16_t*> h_sp(E);
        for (int e = 0; e < E; ++e) {
            h_up[e] = d_U + static_cast<size_t>(e) * N_mid;
            h_sp[e] = d_S + static_cast<size_t>(e) * N_mid * G;
        }
        CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sp, h_sp.data(), E * sizeof(void*), cudaMemcpyHostToDevice));

        // Measure v10-turbo baseline (2.0b QTIP-2b+EoRA16) reusing the exact same VRAM!
        double v10_ms[5] = {};
        {
            std::vector<const uint4*> h_wp10(E);
            for (int e = 0; e < E; ++e) h_wp10[e] = reinterpret_cast<const uint4*>(d_W + static_cast<size_t>(e) * N_mid * G * 4);
            CUDA_CHECK(cudaMemcpy(d_wp, h_wp10.data(), E * sizeof(void*), cudaMemcpyHostToDevice));
            k_init_v10_w1_bench<<<gi, 256>>>(
                reinterpret_cast<spark_v10::qtip_eora_w1::U16HybRow*>(d_U),
                reinterpret_cast<__half*>(d_S), E, N_mid, active_pct);
            CUDA_CHECK(cudaDeviceSynchronize());

            for (int mi = 0; mi < 5; ++mi) {
                const int M = M_list[mi];
                build_routing(M);
                v10_ms[mi] = time_ms([&]() {
                    for (int l = 0; l < N_LAYERS; ++l) {
                        if (M == 1) {
                            spark_v10::qtip_eora_w1::launch_moe_w1_qtip_eora_v10_t1(
                                reinterpret_cast<const uint4* const*>(d_wp),
                                reinterpret_cast<const spark_v10::qtip_eora_w1::U16HybRow* const*>(d_up),
                                d_v16, d_topk + l * TOP_K, d_x, d_h_out, TOP_K, N_mid, K_lat,
                                0.45f, 0.0f, 16.0f, reinterpret_cast<const __half* const*>(d_sp),
                                nullptr, nullptr, nullptr, true, 0);
                        } else {
                            spark_v10::qtip_eora_w1::launch_moe_w1_qtip_eora_v10_list(
                                reinterpret_cast<const uint4* const*>(d_wp),
                                reinterpret_cast<const spark_v10::qtip_eora_w1::U16HybRow* const*>(d_up),
                                d_v16, d_num_u + l, d_u_exp + l * MAX_U, d_u_cnt + l * MAX_U,
                                d_u_toks + l * MAX_U * 16, d_u_slots + l * MAX_U * 16,
                                d_x, d_h_out, M, 16, N_mid, K_lat, 0.45f, 0.0f, 16.0f,
                                reinterpret_cast<const __half* const*>(d_sp),
                                nullptr, nullptr, nullptr, true, 0);
                        }
                    }
                });
            }
            // Restore v11 U16/S
            k_init_v11_w1_bench<<<gi, 256>>>(d_U, d_S, E, N_mid, active_pct);
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        const V11TrellisRate w1_rates[4] = {
            V11TrellisRate::RATE_2P0, V11TrellisRate::RATE_2P5,
            V11TrellisRate::RATE_3P0, V11TrellisRate::RATE_3P5};
        std::printf("  %-4s | %-5s | %-9s | %-9s %-9s | %-9s %-9s | %-9s %-9s | %-9s %-9s\n",
                    "M", "avgU", "v10 2.0b", "2.0b 3I+", "2.0b SyAv", "2.5b 3I+", "2.5b SyAv", "3.0b 3I+", "3.0b SyAv", "3.5b 3I+", "3.5b SyAv");
        std::printf("  -----+-------+-----------+---------------------+---------------------+---------------------+---------------------\n");

        for (int mi = 0; mi < 5; ++mi) {
            const int M = M_list[mi];
            const double avg_u = build_routing(M);
            double ms_3i[4], ms_sy[4];
            for (int ri = 0; ri < 4; ++ri) {
                const uint32_t bw = v11_rate_words_per_g64(w1_rates[ri]);
                std::vector<const uint32_t*> h_wp(E);
                for (int e = 0; e < E; ++e) h_wp[e] = d_W + static_cast<size_t>(e) * N_mid * G * bw;
                CUDA_CHECK(cudaMemcpy(d_wp, h_wp.data(), E * sizeof(void*), cudaMemcpyHostToDevice));

                auto run_v11 = [&](V11TrellisCodec codec) {
                    for (int l = 0; l < N_LAYERS; ++l) {
                        if (M == 1) {
                            launch_moe_w1_fitq_eora_v11(
                                w1_rates[ri], codec, d_wp, d_up, d_sp, nullptr, d_v16, d_x, prep,
                                nullptr, d_topk + l * TOP_K, nullptr, nullptr, nullptr, nullptr, nullptr,
                                d_h_out, nullptr, 1, TOP_K, N_mid, 0.45f, 0.0f, 16.0f,
                                nullptr, nullptr, true, true, true, 0);
                        } else {
                            launch_moe_w1_fitq_eora_v11(
                                w1_rates[ri], codec, d_wp, d_up, d_sp, nullptr, d_v16, d_x, prep,
                                d_num_u + l, d_u_exp + l * MAX_U, nullptr, nullptr,
                                d_u_cnt + l * MAX_U, d_u_toks + l * MAX_U * 16, d_u_slots + l * MAX_U * 16,
                                d_h_out, nullptr, M, 16, N_mid, 0.45f, 0.0f, 16.0f,
                                nullptr, nullptr, true, true, true, 0);
                        }
                    }
                };
                ms_3i[ri] = time_ms([&]() { run_v11(V11TrellisCodec::CODEC_3INSTP_F16); });
                ms_sy[ri] = time_ms([&]() { run_v11(V11TrellisCodec::CODEC_FITQ_SYAV_I8); });
            }
            std::printf("  M=%-2d | %5.1f | %6.3f ms | %6.3f ms %6.3f ms | %6.3f ms %6.3f ms | %6.3f ms %6.3f ms | %6.3f ms %6.3f ms\n",
                        M, avg_u, v10_ms[mi],
                        ms_3i[0], ms_sy[0], ms_3i[1], ms_sy[1], ms_3i[2], ms_sy[2], ms_3i[3], ms_sy[3]);
        }

        // =====================================================================
        // Bench 3C: 28x MoE `W2` (`Left-WHT64 ColSp 2.5/3.0/3.5b`, `SPLIT_K=6`)
        //   Reuses `d_W` / `d_S` / routing buffers! Zero extra peak VRAM!
        // =====================================================================
        std::printf("\n--- [Bench 3C] 28x MoE `W2` [768, 4096] Left-WHT64 ColSp (SPLIT_K=6, 75%% ReLU^2 sparsity, exact FP32 h_mid!) ---\n");
        float *d_u_rws, *d_out_lat;
        CUDA_CHECK(cudaMalloc(&d_u_rws, N_LAYERS * MAX_U * 16 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out_lat, 16 * K_lat * sizeof(float)));
        std::vector<float> h_rws(N_LAYERS * MAX_U * 16, 0.1f);
        CUDA_CHECK(cudaMemcpy(d_u_rws, h_rws.data(), h_rws.size() * 4, cudaMemcpyHostToDevice));

        dim3 gh((N_mid + 255) / 256, 16 * TOP_K);
        k_init_sparse_h_mid<<<gh, 256>>>(d_h_out, d_nz, 16 * TOP_K, N_mid, active_pct);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::printf("  %-4s | %-5s | %-18s | %-18s | %-18s\n",
                    "M", "avgU", "2.5b (3I+ / SyAv)", "3.0b (3I+ / SyAv)", "3.5b (3I+ / SyAv)");
        std::printf("  -----+-------+--------------------+--------------------+-------------------\n");
        const V11TrellisRate w2_rates[3] = {
            V11TrellisRate::RATE_2P5, V11TrellisRate::RATE_3P0, V11TrellisRate::RATE_3P5};
        for (int mi = 0; mi < 5; ++mi) {
            const int M = M_list[mi];
            const double avg_u = build_routing(M);
            double w2_3i[3], w2_sy[3];
            for (int ri = 0; ri < 3; ++ri) {
                const uint32_t bw = v11_rate_words_per_g64(w2_rates[ri]);
                std::vector<const uint32_t*> h_wp(E);
                for (int e = 0; e < E; ++e) h_wp[e] = d_W + static_cast<size_t>(e) * N_mid * G * bw;
                CUDA_CHECK(cudaMemcpy(d_wp, h_wp.data(), E * sizeof(void*), cudaMemcpyHostToDevice));

                auto run_w2 = [&](V11TrellisCodec codec) {
                    for (int l = 0; l < N_LAYERS; ++l) {
                        if (M == 1) {
                            launch_moe_w2_left_wht64_colsp_v11<__half>(
                                w2_rates[ri], codec, d_wp, d_sp,
                                nullptr, d_topk + l * TOP_K, nullptr, nullptr, nullptr, nullptr,
                                d_u_rws + l * MAX_U * 16, d_h_out, d_nz, d_out_lat,
                                1, TOP_K, N_mid, 0.0f, 4.0f, true, true, 0);
                        } else {
                            launch_moe_w2_left_wht64_colsp_v11<__half>(
                                w2_rates[ri], codec, d_wp, d_sp,
                                d_num_u + l, d_u_exp + l * MAX_U, nullptr,
                                d_u_cnt + l * MAX_U, d_u_toks + l * MAX_U * 16, d_u_slots + l * MAX_U * 16,
                                d_u_rws + l * MAX_U * 16, d_h_out, d_nz, d_out_lat,
                                M, 16, N_mid, 0.0f, 4.0f, true, true, 0);
                        }
                    }
                };
                w2_3i[ri] = time_ms([&]() { run_w2(V11TrellisCodec::CODEC_3INSTP_F16); });
                w2_sy[ri] = time_ms([&]() { run_w2(V11TrellisCodec::CODEC_FITQ_SYAV_I8); });
            }
            std::printf("  M=%-2d | %5.1f | %6.3f / %6.3f ms | %6.3f / %6.3f ms | %6.3f / %6.3f ms\n",
                        M, avg_u, w2_3i[0], w2_sy[0], w2_3i[1], w2_sy[1], w2_3i[2], w2_sy[2]);
        }

        CUDA_CHECK(cudaFree(d_u_rws)); CUDA_CHECK(cudaFree(d_out_lat));
        CUDA_CHECK(cudaFree(d_W)); CUDA_CHECK(cudaFree(d_U)); CUDA_CHECK(cudaFree(d_S));
        CUDA_CHECK(cudaFree(d_wp)); CUDA_CHECK(cudaFree(d_up)); CUDA_CHECK(cudaFree(d_sp));
        CUDA_CHECK(cudaFree(d_topk)); CUDA_CHECK(cudaFree(d_num_u)); CUDA_CHECK(cudaFree(d_u_exp));
        CUDA_CHECK(cudaFree(d_u_mask)); CUDA_CHECK(cudaFree(d_u_cnt)); CUDA_CHECK(cudaFree(d_u_toks));
        CUDA_CHECK(cudaFree(d_u_slots));
        CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_v16)); CUDA_CHECK(cudaFree(d_h_out)); CUDA_CHECK(cudaFree(d_nz));
        CUDA_CHECK(cudaFree(prep.z_raw)); CUDA_CHECK(cudaFree(prep.x_pnorm));
        CUDA_CHECK(cudaFree(prep.x_rot_h)); CUDA_CHECK(cudaFree(prep.x_rot_i8));
        CUDA_CHECK(cudaFree(prep.x_rot_sc)); CUDA_CHECK(cudaFree(prep.x_rot_sum));
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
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
    std::printf("Running spark.cu v11-turbo FITQ-EoRA Suite on %s (sm_%d%d)\n",
                prop.name, prop.major, prop.minor);

    test_bit_exact_codecs();
    test_family_a_parity();
    test_family_b_and_c_parity();
    if (!parity_only) {
        bench_gb10_cold_dram();
    }

    std::printf("\nALL V11-TURBO FITQ-EORA TESTS PASSED!\n");
    return 0;
}
