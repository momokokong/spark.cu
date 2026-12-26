// ============================================================================
// spark.cu v10 Sprint 1A — Bijective Bit-Plane W1 & Freq/Neuron MoE Permute Test
// Lightweight (<18 MiB VRAM, <1 s) verification suite for:
//   1. In-Place Bijective MXFP4 Bit-Plane Split (`repack_w1_mxfp4_to_bitplane_v10`
//      & `unpack_w1_bitplane_to_mxfp4_v10`) across ALL 16 E2M1 codes & 256 byte values.
//   2. 3-Stage Fused Bit-Plane Conformal W1 Kernel (`moe_w1_bitplane_v10_kernel`):
//      - `c_conf = 1.0f`: BIT-EXACT `0.0` error vs standard MXFP4-S2 W1 (M=1,4,8,12)
//        including S1_s2 normal rows, S1 outlier fallback rows, and w1_alive_mask!
//      - `c_conf = 0.45f`: skip rate, net DRAM save, and cosine >= 0.9999 on
//        realistic heavy-tailed ReLU^2 inputs (+ optional Stage 0 c_sign test).
//   3. In-Place Frequency-Sorted Expert + H_w2_diag Neuron-Sorted MoE Slab Helper
//      (`permute_moe_layer_v10`) with both shared and per-expert H_w2_diag:
//      - Verifies W2(ReLU^2(W1 x)) max abs diff < 1e-5 with S2ColS2Table (incl. outliers),
//        bitplane-packed W1, S1_s2, w1_alive_mask, gate_bf16, and router_biases!
// ============================================================================

#include "kernels_mxfp4.cuh"
#include "kernels_sparse_w2.cuh"
#include "kernels_bitplane_w1_v10.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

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
using namespace spark_v10::bitplane_w1;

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

static constexpr float kE2M1Host[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static uint8_t quant_e2m1_host(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = std::fabs(v);
    uint8_t m = 0u;
    if      (a < 0.25f) m = 0u;
    else if (a < 0.75f) m = 1u;
    else if (a < 1.25f) m = 2u;
    else if (a < 1.75f) m = 3u;
    else if (a < 2.50f) m = 4u;
    else if (a < 3.50f) m = 5u;
    else if (a < 5.00f) m = 6u;
    else                m = 7u;
    return sign | m;
}

struct Parity {
    float max_abs = 0.0f;
    double cosine = 1.0;
};

static Parity eval_parity_half(const std::vector<__half>& ref, const std::vector<__half>& got) {
    TEST_ASSERT(ref.size() == got.size(), "size mismatch");
    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    float max_e = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float a = __half2float(ref[i]);
        const float b = __half2float(got[i]);
        max_e = std::max(max_e, std::fabs(a - b));
        dot += static_cast<double>(a) * b;
        n1  += static_cast<double>(a) * a;
        n2  += static_cast<double>(b) * b;
    }
    Parity p;
    p.max_abs = max_e;
    p.cosine  = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2)))
                                       : ((n1 == 0.0 && n2 == 0.0) ? 1.0 : 0.0);
    return p;
}

static Parity eval_parity_f32(const std::vector<float>& ref, const std::vector<float>& got) {
    TEST_ASSERT(ref.size() == got.size(), "size mismatch");
    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    float max_e = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float a = ref[i];
        const float b = got[i];
        max_e = std::max(max_e, std::fabs(a - b));
        dot += static_cast<double>(a) * b;
        n1  += static_cast<double>(a) * a;
        n2  += static_cast<double>(b) * b;
    }
    Parity p;
    p.max_abs = max_e;
    p.cosine  = (n1 > 0.0 && n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2)))
                                       : ((n1 == 0.0 && n2 == 0.0) ? 1.0 : 0.0);
    return p;
}

// ============================================================================
// Test 1: Bit-Exact Bijection of `repack_w1_mxfp4_to_bitplane_v10`
// ============================================================================
static void test_bitplane_bijection() {
    std::printf("[Test 1] In-Place Bijective MXFP4 Bit-Plane Split (all 16 E2M1 codes)...\n");

    // 1a. Host-level exhaustive check across all 256 packed byte pairs (all 16x16 E2M1 nibbles)
    //     and explicit verification of Plane 0 (sign b3), Plane 1 (mag b2), Plane 2 (fine b1:b0).
    for (int base_pat = 0; base_pat < 256; base_pat += 16) {
        uint4 w_in;
        uint8_t bytes[16];
        for (int i = 0; i < 16; ++i) bytes[i] = static_cast<uint8_t>(base_pat + i);
        std::memcpy(&w_in, bytes, 16);

        uint32_t p0 = 0, p1 = 0;
        uint2 p2 = {0, 0};
        bpw1_pack_block32(w_in, p0, p1, p2);

        // Verify Plane 0 popcount == exact number of negative nibbles (b3==1)
        // Verify Plane 1 popcount == exact number of coarse-high nibbles (b2==1)
        int expected_b3 = 0, expected_b2 = 0;
        for (int i = 0; i < 16; ++i) {
            const uint8_t lo = bytes[i] & 0x0Fu;
            const uint8_t hi = (bytes[i] >> 4) & 0x0Fu;
            expected_b3 += ((lo >> 3) & 1) + ((hi >> 3) & 1);
            expected_b2 += ((lo >> 2) & 1) + ((hi >> 2) & 1);
        }
        TEST_ASSERT(__builtin_popcount(p0) == expected_b3, "Plane 0 sign bit count mismatch");
        TEST_ASSERT(__builtin_popcount(p1) == expected_b2, "Plane 1 mag bit count mismatch");

        const uint4 w_out = bpw1_unpack_block32(p0, p1, p2);
        TEST_ASSERT(w_out.x == w_in.x && w_out.y == w_in.y &&
                    w_out.z == w_in.z && w_out.w == w_in.w,
                    "Host block32 bijection mismatch at base_pat=%d", base_pat);

        // Also verify exact E2M1 interval midpoints & radii for all 16 codes!
        for (int q = 0; q < 16; ++q) {
            const int b3 = (q >> 3) & 1;
            const int b2 = (q >> 2) & 1;
            const float w_true = kE2M1Host[q];
            const float w_mid  = (b3 ? -1.0f : 1.0f) * (b2 ? 4.0f : 0.75f);
            const float rad    = b2 ? 2.0f : 0.75f;
            TEST_ASSERT(std::fabs(w_true - w_mid) <= rad + 1e-7f,
                        "E2M1 interval bound violated for code %d", q);
        }
    }

    // 1b. GPU in-place round-trip on full [E=4, N_mid=4096, K_lat=768] = 6 MiB slab
    const int E = 4, N_mid = 4096, K_lat = 768;
    const size_t nbytes = static_cast<size_t>(E) * N_mid * (K_lat / 2);
    std::vector<uint8_t> h_orig(nbytes), h_bp(nbytes), h_rt(nbytes);

    std::mt19937 rng(20261223u);
    for (size_t i = 0; i < nbytes; ++i) {
        // First 256 bytes systematically cover every byte value 0..255
        h_orig[i] = (i < 256) ? static_cast<uint8_t>(i) : static_cast<uint8_t>(rng() & 0xFFu);
    }

    uint8_t* d_w1 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w1, nbytes));
    CUDA_CHECK(cudaMemcpy(d_w1, h_orig.data(), nbytes, cudaMemcpyHostToDevice));

    CUDA_CHECK(repack_w1_mxfp4_to_bitplane_v10(d_w1, E, N_mid, K_lat));
    CUDA_CHECK(cudaMemcpy(h_bp.data(), d_w1, nbytes, cudaMemcpyDeviceToHost));

    // Confirm data actually transformed (not a no-op)
    TEST_ASSERT(std::memcmp(h_orig.data(), h_bp.data(), nbytes) != 0, "Repack was a no-op!");

    CUDA_CHECK(unpack_w1_bitplane_to_mxfp4_v10(d_w1, E, N_mid, K_lat));
    CUDA_CHECK(cudaMemcpy(h_rt.data(), d_w1, nbytes, cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < nbytes; ++i) {
        TEST_ASSERT(h_rt[i] == h_orig[i],
                    "GPU round-trip mismatch at byte %zu: got 0x%02x expected 0x%02x",
                    i, h_rt[i], h_orig[i]);
    }

    CUDA_CHECK(cudaFree(d_w1));
    std::printf("  PASS: 100%% bit-exact bijection verified across %zu bytes (all 16 E2M1 codes, 0 extra VRAM)\n", nbytes);
}

// ============================================================================
// Test 2 & 3: Bit-Exact c_conf=1.0f (M=1,4,8,12) & Heavy-Tailed Conformal c_conf=0.45f
// ============================================================================
static void test_bitplane_w1_exact_and_conformal() {
    std::printf("[Test 2 & 3] Bit-Plane W1 Kernel: c_conf=1.0f Exactness (M=1,4,8,12) & c_conf=0.45f Conformal...\n");

    const int E = 6, N_mid = 4096, K_lat = 768, TOP_K = 10;
    const int k_half = K_lat / 2;
    const int k_blks = K_lat / 32;
    const size_t w1_one   = static_cast<size_t>(N_mid) * k_half;
    const size_t s1_one   = static_cast<size_t>(N_mid) * k_blks;
    const size_t w1_bytes = static_cast<size_t>(E) * w1_one;
    const size_t s1_bytes = static_cast<size_t>(E) * s1_one;

    // Generate realistic heavy-tailed NemoChonk-Nano W1 weights:
    // - Strong negative v_0 sink projection on ~82% of neurons (so ReLU^2 sparsity ~80-85%)
    // - ~18% active firing neurons with strong semantic feature alignment
    // - Include forced MXFP4-S2 outlier scale rows (span > 3) & dead neurons in w1_alive_mask!
    std::mt19937 rng(424242u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<uint8_t> h_w1(w1_bytes, 0u);
    std::vector<uint8_t> h_s1(s1_bytes, 125u);
    std::vector<uint32_t> h_alive(static_cast<size_t>(E) * (N_mid / 32), 0xFFFFFFFFu);

    for (int e = 0; e < E; ++e) {
        // Mark 12.5% of neurons dead in w1_alive_mask (testing 0.0000 KL dead-neuron skip!)
        for (int w = 0; w < N_mid / 32; ++w) {
            if ((w & 7) == 7) h_alive[static_cast<size_t>(e) * (N_mid / 32) + w] = 0x0000FFFFu;
        }
        for (int row = 0; row < N_mid; ++row) {
            uint8_t* wr = h_w1.data() + (static_cast<size_t>(e) * N_mid + row) * k_half;
            uint8_t* sr = h_s1.data() + (static_cast<size_t>(e) * N_mid + row) * k_blks;

            const bool is_active_neuron = ((row % 6) == 0);
            const bool is_outlier_scale = ((row % 257) == 0); // Force S1_s2 fallback path!

            const uint8_t base_exp = static_cast<uint8_t>(122 + (row & 3));
            for (int b = 0; b < k_blks; ++b) {
                if (is_outlier_scale && b == 0) {
                    sr[b] = static_cast<uint8_t>(base_exp + 5); // span = 5 > 3 -> S1_s2 sentinel!
                } else {
                    sr[b] = static_cast<uint8_t>(base_exp + ((b + row) & 3));
                }
            }
            for (int b = 0; b < k_blks; ++b) {
                for (int j = 0; j < 16; ++j) {
                    int k0 = b * 32 + 2 * j;
                    int k1 = k0 + 1;
                    auto make_w = [&](int k) -> uint8_t {
                        // First 16 channels carry the dominant heavy-tailed latent subspace (v_0..v_15)
                        if (k < 16) {
                            float mean = is_active_neuron ? 3.2f : -3.5f;
                            float v = mean + 0.8f * nd(rng);
                            return quant_e2m1_host(v);
                        }
                        float v = 1.1f * nd(rng);
                        return quant_e2m1_host(v);
                    };
                    wr[b * 16 + j] = static_cast<uint8_t>(make_w(k0) | (make_w(k1) << 4));
                }
            }
        }
    }

    // Build realistic heavy-tailed latent activations X_lat_h [12, 768]
    const int MAX_TEST_M = 16;
    std::vector<__half> h_x(static_cast<size_t>(MAX_TEST_M) * K_lat);
    for (int m = 0; m < MAX_TEST_M; ++m) {
        for (int k = 0; k < K_lat; ++k) {
            float val;
            if (k < 16) {
                // Heavy-tailed principal latent channels (like NemoChonk v_0..v_15!)
                val = 1.6f + 0.35f * nd(rng);
            } else {
                // Small perpendicular channels (752 dims)
                val = 0.045f * nd(rng);
            }
            h_x[static_cast<size_t>(m) * K_lat + k] = __float2half_rn(val);
        }
    }

    // Allocate device buffers (~12 MiB total!)
    uint8_t *d_w1_raw = nullptr, *d_w1_bp = nullptr, *d_s1 = nullptr;
    uint64_t* d_s1_s2 = nullptr;
    uint32_t* d_alive = nullptr;
    const uint8_t **d_w1_raw_ptrs = nullptr, **d_w1_bp_ptrs = nullptr, **d_s1_ptrs = nullptr;
    const uint64_t** d_s1_s2_ptrs = nullptr;

    CUDA_CHECK(cudaMalloc(&d_w1_raw, w1_bytes));
    CUDA_CHECK(cudaMalloc(&d_w1_bp,  w1_bytes));
    CUDA_CHECK(cudaMalloc(&d_s1,     s1_bytes));
    CUDA_CHECK(cudaMalloc(&d_s1_s2,  static_cast<size_t>(E) * N_mid * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_alive,  h_alive.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_w1_raw_ptrs, E * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_w1_bp_ptrs,  E * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_s1_ptrs,     E * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_s1_s2_ptrs,  E * sizeof(uint64_t*)));

    CUDA_CHECK(cudaMemcpy(d_w1_raw, h_w1.data(), w1_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w1_bp,  h_w1.data(), w1_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1,     h_s1.data(), s1_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_alive,  h_alive.data(), h_alive.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    // Pack S1_s2 on GPU (same exact kernel as model.cu!)
    for (int e = 0; e < E; ++e) {
        pack_mxfp4_s2_w1_kernel<<<(N_mid + 255) / 256, 256>>>(
            d_s1 + static_cast<size_t>(e) * s1_one,
            d_s1_s2 + static_cast<size_t>(e) * N_mid,
            N_mid, K_lat);
    }
    // Repack d_w1_bp in-place to bit-planes!
    CUDA_CHECK(repack_w1_mxfp4_to_bitplane_v10(d_w1_bp, E, N_mid, K_lat));

    std::vector<const uint8_t*>  h_w1_raw_p(E), h_w1_bp_p(E), h_s1_p(E);
    std::vector<const uint64_t*> h_s1_s2_p(E);
    for (int e = 0; e < E; ++e) {
        h_w1_raw_p[e] = d_w1_raw + static_cast<size_t>(e) * w1_one;
        h_w1_bp_p[e]  = d_w1_bp  + static_cast<size_t>(e) * w1_one;
        h_s1_p[e]     = d_s1     + static_cast<size_t>(e) * s1_one;
        h_s1_s2_p[e]  = d_s1_s2  + static_cast<size_t>(e) * N_mid;
    }
    CUDA_CHECK(cudaMemcpy(d_w1_raw_ptrs, h_w1_raw_p.data(), E * sizeof(uint8_t*),  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w1_bp_ptrs,  h_w1_bp_p.data(),  E * sizeof(uint8_t*),  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1_ptrs,     h_s1_p.data(),     E * sizeof(uint8_t*),  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1_s2_ptrs,  h_s1_s2_p.data(),  E * sizeof(uint64_t*), cudaMemcpyHostToDevice));

    __half *d_x = nullptr, *d_h_ref = nullptr, *d_h_got = nullptr;
    int32_t *d_topk_ids = nullptr, *d_num_u = nullptr, *d_u_exp = nullptr, *d_u_slot = nullptr;
    int32_t *d_u_cnt = nullptr, *d_u_toks = nullptr, *d_u_slots = nullptr;
    uint8_t *d_u_mask = nullptr;
    float   *d_topk_w = nullptr, *d_u_rw = nullptr;
    uint64_t* d_stats = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x,        h_x.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h_ref,    static_cast<size_t>(MAX_TEST_M) * TOP_K * N_mid * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h_got,    static_cast<size_t>(MAX_TEST_M) * TOP_K * N_mid * sizeof(__half)));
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

    // Deterministic routing: each token routes to up to E unique experts (remaining slots = -1 or distinct experts)
    // Wait: topk_ids in build_moe_dedup expects 10 distinct experts or repeats; use E=6 -> fill slots 0..5 with 0..5, slots 6..9 with -1!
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

    // ---- 2a. M=1 Bit-Exact Check (c_conf = 1.0f) + Conformal Check (c_conf = 0.45f) ----
    {
        const size_t out_n = static_cast<size_t>(TOP_K) * N_mid;
        std::vector<__half> h_ref(out_n), h_got(out_n);

        CUDA_CHECK(cudaMemset(d_h_ref, 0, out_n * sizeof(__half)));
        dim3 g1((N_mid + 31) / 32, TOP_K);
        moe_mxfp4_w1_t1_s2_kernel<10><<<g1, 128>>>(
            d_w1_raw_ptrs, d_s1_ptrs, d_topk_ids, d_x, d_h_ref, N_mid, K_lat, d_s1_s2_ptrs, d_alive);
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_h_ref, out_n * sizeof(__half), cudaMemcpyDeviceToHost));

        // c_conf = 1.0f (must be BIT-EXACT 0.0 error!)
        CUDA_CHECK(cudaMemset(d_h_got, 0x5A, out_n * sizeof(__half))); // Poison output to prove kernel writes all zeros!
        CUDA_CHECK(cudaMemset(d_stats, 0, 3 * sizeof(uint64_t)));
        CUDA_CHECK(launch_moe_w1_bitplane_v10_t1(
            d_w1_bp_ptrs, d_s1_ptrs, d_topk_ids, d_x, d_h_got, TOP_K, N_mid, K_lat,
            1.0f, 0.0f, 0.0f, 16.0f, d_s1_s2_ptrs, d_alive, d_stats));
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_h_got, out_n * sizeof(__half), cudaMemcpyDeviceToHost));
        uint64_t st_exact[3] = {};
        CUDA_CHECK(cudaMemcpy(st_exact, d_stats, sizeof(st_exact), cudaMemcpyDeviceToHost));
        const Parity p_ex = eval_parity_half(h_ref, h_got);
        std::printf("  [M=1 c=1.00] max_abs=%.6f cos=%.7f skip=%.1f%% (alive=%llu, s1_skip=%llu)\n",
                    p_ex.max_abs, p_ex.cosine,
                    100.0 * static_cast<double>(st_exact[2]) / std::max<uint64_t>(1, st_exact[0]),
                    static_cast<unsigned long long>(st_exact[0]),
                    static_cast<unsigned long long>(st_exact[2]));
        TEST_ASSERT(p_ex.max_abs == 0.0f, "M=1 c_conf=1.0f MUST be bit-exact 0.0 error, got %g!", p_ex.max_abs);

        // c_conf = 0.45f (realistic heavy-tailed conformal test!)
        CUDA_CHECK(cudaMemset(d_h_got, 0, out_n * sizeof(__half)));
        CUDA_CHECK(cudaMemset(d_stats, 0, 3 * sizeof(uint64_t)));
        CUDA_CHECK(launch_moe_w1_bitplane_v10_t1(
            d_w1_bp_ptrs, d_s1_ptrs, d_topk_ids, d_x, d_h_got, TOP_K, N_mid, K_lat,
            0.45f, 0.0f, 0.0f, 16.0f, d_s1_s2_ptrs, d_alive, d_stats));
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_h_got, out_n * sizeof(__half), cudaMemcpyDeviceToHost));
        uint64_t st_conf[3] = {};
        CUDA_CHECK(cudaMemcpy(st_conf, d_stats, sizeof(st_conf), cudaMemcpyDeviceToHost));
        const Parity p_cf = eval_parity_half(h_ref, h_got);
        const double skip_pct = 100.0 * static_cast<double>(st_conf[2]) / std::max<uint64_t>(1, st_conf[0]);
        const double dram_save_pct = 0.50 * skip_pct; // Plane 2 = 192 B / 384 B = 50% of W1!
        std::printf("  [M=1 c=0.45] max_abs=%.6f cos=%.7f skip=%.1f%% net_W1_DRAM_save=%.1f%%\n",
                    p_cf.max_abs, p_cf.cosine, skip_pct, dram_save_pct);
        TEST_ASSERT(p_cf.cosine >= 0.9999, "M=1 c=0.45 cosine %.7f < 0.9999!", p_cf.cosine);
        TEST_ASSERT(skip_pct >= 50.0, "M=1 c=0.45 skip rate %.1f%% unexpectedly low!", skip_pct);

        // Optional Stage 0 (c_sign = 0.65f, c_conf = 0.45f)
        CUDA_CHECK(cudaMemset(d_h_got, 0, out_n * sizeof(__half)));
        CUDA_CHECK(cudaMemset(d_stats, 0, 3 * sizeof(uint64_t)));
        CUDA_CHECK(launch_moe_w1_bitplane_v10_t1(
            d_w1_bp_ptrs, d_s1_ptrs, d_topk_ids, d_x, d_h_got, TOP_K, N_mid, K_lat,
            0.45f, 0.65f, 0.0f, 16.0f, d_s1_s2_ptrs, d_alive, d_stats));
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_h_got, out_n * sizeof(__half), cudaMemcpyDeviceToHost));
        uint64_t st_s0[3] = {};
        CUDA_CHECK(cudaMemcpy(st_s0, d_stats, sizeof(st_s0), cudaMemcpyDeviceToHost));
        const Parity p_s0 = eval_parity_half(h_ref, h_got);
        const double s0_pct = 100.0 * static_cast<double>(st_s0[1]) / std::max<uint64_t>(1, st_s0[0]);
        const double s1_pct = 100.0 * static_cast<double>(st_s0[2]) / std::max<uint64_t>(1, st_s0[0]);
        const double net_s0 = 0.75 * s0_pct + 0.50 * s1_pct;
        std::printf("  [M=1 3-Stage s0=0.65 c=0.45] cos=%.7f s0_skip=%.1f%% s1_skip=%.1f%% net_W1_DRAM_save=%.1f%%\n",
                    p_s0.cosine, s0_pct, s1_pct, net_s0);
        TEST_ASSERT(p_s0.cosine >= 0.9999, "M=1 3-Stage cosine %.7f < 0.9999!", p_s0.cosine);
    }

    // ---- 2b. M=4 & M=8 Mask-Dedup Bit-Exact (c_conf = 1.0f) + Conformal (c_conf = 0.45f) ----
    auto run_mask_test = [&](int M) {
        const size_t out_n = static_cast<size_t>(M) * TOP_K * N_mid;
        std::vector<__half> h_ref(out_n), h_got(out_n);

        CUDA_CHECK(cudaMemset(d_h_ref, 0, out_n * sizeof(__half)));
        if (M == 4) {
            build_moe_dedup_kernel<4><<<1, 32>>>(
                d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw, M);
            moe_mxfp4_w1_dedup_h2_kernel<8, 2, 128, 4><<<384, 128>>>(
                d_w1_raw_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_mask, d_u_slot,
                d_x, d_h_ref, N_mid, K_lat, d_s1_s2_ptrs, d_alive);
        } else if (M == 5) {
            build_moe_dedup_kernel<5><<<1, 32>>>(
                d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw, M);
            moe_mxfp4_w1_dedup_h2_kernel<8, 2, 128, 5><<<384, 128>>>(
                d_w1_raw_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_mask, d_u_slot,
                d_x, d_h_ref, N_mid, K_lat, d_s1_s2_ptrs, d_alive);
        } else {
            build_moe_dedup_kernel<8><<<1, 32>>>(
                d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw, M);
            moe_mxfp4_w1_dedup_h2_kernel<8, 2, 128, 8><<<384, 128>>>(
                d_w1_raw_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_mask, d_u_slot,
                d_x, d_h_ref, N_mid, K_lat, d_s1_s2_ptrs, d_alive);
        }
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_h_ref, out_n * sizeof(__half), cudaMemcpyDeviceToHost));

        // c_conf = 1.0f (bit-exact!)
        CUDA_CHECK(cudaMemset(d_h_got, 0, out_n * sizeof(__half)));
        CUDA_CHECK(cudaMemset(d_stats, 0, 3 * sizeof(uint64_t)));
        CUDA_CHECK(launch_moe_w1_bitplane_v10_mask(
            d_w1_bp_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_mask, d_u_slot,
            d_x, d_h_got, M, M, N_mid, K_lat, 1.0f, 0.0f, 0.0f, 16.0f, d_s1_s2_ptrs, d_alive, d_stats));
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_h_got, out_n * sizeof(__half), cudaMemcpyDeviceToHost));
        const Parity p_ex = eval_parity_half(h_ref, h_got);
        std::printf("  [M=%d mask c=1.00] max_abs=%.6f cos=%.7f\n", M, p_ex.max_abs, p_ex.cosine);
        TEST_ASSERT(p_ex.max_abs == 0.0f, "M=%d c_conf=1.0f MUST be bit-exact 0.0 error, got %g!", M, p_ex.max_abs);

        // c_conf = 0.45f
        CUDA_CHECK(cudaMemset(d_h_got, 0, out_n * sizeof(__half)));
        CUDA_CHECK(cudaMemset(d_stats, 0, 3 * sizeof(uint64_t)));
        CUDA_CHECK(launch_moe_w1_bitplane_v10_mask(
            d_w1_bp_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_mask, d_u_slot,
            d_x, d_h_got, M, M, N_mid, K_lat, 0.45f, 0.0f, 0.0f, 16.0f, d_s1_s2_ptrs, d_alive, d_stats));
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_h_got, out_n * sizeof(__half), cudaMemcpyDeviceToHost));
        uint64_t st[3] = {};
        CUDA_CHECK(cudaMemcpy(st, d_stats, sizeof(st), cudaMemcpyDeviceToHost));
        const Parity p_cf = eval_parity_half(h_ref, h_got);
        const double skip_pct = 100.0 * static_cast<double>(st[2]) / std::max<uint64_t>(1, st[0]);
        std::printf("  [M=%d mask c=0.45] max_abs=%.6f cos=%.7f skip=%.1f%% net_W1_DRAM_save=%.1f%%\n",
                    M, p_cf.max_abs, p_cf.cosine, skip_pct, 0.50 * skip_pct);
        TEST_ASSERT(p_cf.cosine >= 0.9999, "M=%d c=0.45 cosine %.7f < 0.9999!", M, p_cf.cosine);
        TEST_ASSERT(skip_pct >= 50.0, "M=%d c=0.45 skip rate %.1f%% unexpectedly low!", M, skip_pct);
    };
    run_mask_test(4);
    run_mask_test(5);
    run_mask_test(8);

    // ---- 2c. M=8, M=12 & M=16 List-Dedup (MAX_M=8, MAX_M=12 & MAX_M=16 TILE_R=32) Bit-Exact & Conformal ----
    for (int M : {8, 12, 16}) {
        const size_t out_n = static_cast<size_t>(M) * TOP_K * N_mid;
        std::vector<__half> h_ref(out_n), h_got(out_n);

        // Build per-token reference using exact T=1 standard MXFP4-S2 W1 (exact ground truth for any M!)
        CUDA_CHECK(cudaMemset(d_h_ref, 0, out_n * sizeof(__half)));
        dim3 g1((N_mid + 31) / 32, TOP_K);
        for (int t = 0; t < M; ++t) {
            moe_mxfp4_w1_t1_s2_kernel<10><<<g1, 128>>>(
                d_w1_raw_ptrs, d_s1_ptrs,
                d_topk_ids + t * TOP_K,
                d_x + static_cast<size_t>(t) * K_lat,
                d_h_ref + static_cast<size_t>(t) * TOP_K * N_mid,
                N_mid, K_lat, d_s1_s2_ptrs, d_alive);
        }
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_h_ref, out_n * sizeof(__half), cudaMemcpyDeviceToHost));

        build_moe_dedup_m16_kernel<<<1, 32>>>(
            d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rw, M, 16);

        // c_conf = 1.0f (bit-exact!)
        CUDA_CHECK(cudaMemset(d_h_got, 0, out_n * sizeof(__half)));
        CUDA_CHECK(launch_moe_w1_bitplane_v10_list(
            d_w1_bp_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
            d_x, d_h_got, M, 16, N_mid, K_lat, 1.0f, 0.0f, 0.0f, 16.0f, d_s1_s2_ptrs, d_alive, nullptr));
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_h_got, out_n * sizeof(__half), cudaMemcpyDeviceToHost));
        const Parity p_ex = eval_parity_half(h_ref, h_got);
        std::printf("  [M=%d list c=1.00] max_abs=%.6f cos=%.7f\n", M, p_ex.max_abs, p_ex.cosine);
        TEST_ASSERT(p_ex.max_abs == 0.0f, "M=%d list c=1.00 MUST be bit-exact 0.0 error, got %g!", M, p_ex.max_abs);

        // c_conf = 0.45f (+ Stage 0 s0=0.65f exercise on M=12!)
        CUDA_CHECK(cudaMemset(d_h_got, 0, out_n * sizeof(__half)));
        CUDA_CHECK(cudaMemset(d_stats, 0, 3 * sizeof(uint64_t)));
        CUDA_CHECK(launch_moe_w1_bitplane_v10_list(
            d_w1_bp_ptrs, d_s1_ptrs, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots,
            d_x, d_h_got, M, 16, N_mid, K_lat, 0.45f, (M == 12) ? 0.65f : 0.0f, 0.0f, 16.0f,
            d_s1_s2_ptrs, d_alive, d_stats));
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_h_got, out_n * sizeof(__half), cudaMemcpyDeviceToHost));
        uint64_t st[3] = {};
        CUDA_CHECK(cudaMemcpy(st, d_stats, sizeof(st), cudaMemcpyDeviceToHost));
        const Parity p_cf = eval_parity_half(h_ref, h_got);
        const double s0_pct = 100.0 * static_cast<double>(st[1]) / std::max<uint64_t>(1, st[0]);
        const double s1_pct = 100.0 * static_cast<double>(st[2]) / std::max<uint64_t>(1, st[0]);
        std::printf("  [M=%d list c=0.45] cos=%.7f s0_skip=%.1f%% s1_skip=%.1f%% net_W1_DRAM_save=%.1f%%\n",
                    M, p_cf.cosine, s0_pct, s1_pct, 0.75 * s0_pct + 0.50 * s1_pct);
        TEST_ASSERT(p_cf.cosine >= 0.9999, "M=%d list c=0.45 cosine %.7f < 0.9999!", M, p_cf.cosine);
    }

    CUDA_CHECK(cudaFree(d_w1_raw));
    CUDA_CHECK(cudaFree(d_w1_bp));
    CUDA_CHECK(cudaFree(d_s1));
    CUDA_CHECK(cudaFree(d_s1_s2));
    CUDA_CHECK(cudaFree(d_alive));
    CUDA_CHECK(cudaFree(d_w1_raw_ptrs));
    CUDA_CHECK(cudaFree(d_w1_bp_ptrs));
    CUDA_CHECK(cudaFree(d_s1_ptrs));
    CUDA_CHECK(cudaFree(d_s1_s2_ptrs));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_h_ref));
    CUDA_CHECK(cudaFree(d_h_got));
    CUDA_CHECK(cudaFree(d_topk_ids));
    CUDA_CHECK(cudaFree(d_topk_w));
    CUDA_CHECK(cudaFree(d_num_u));
    CUDA_CHECK(cudaFree(d_u_exp));
    CUDA_CHECK(cudaFree(d_u_mask));
    CUDA_CHECK(cudaFree(d_u_slot));
    CUDA_CHECK(cudaFree(d_u_rw));
    CUDA_CHECK(cudaFree(d_u_cnt));
    CUDA_CHECK(cudaFree(d_u_toks));
    CUDA_CHECK(cudaFree(d_u_slots));
    CUDA_CHECK(cudaFree(d_stats));
    std::printf("  PASS: All M=1,4,8,12,16 exact (0.0 err) & conformal (cos>=0.9999) checks passed!\n");
}

// ============================================================================
// Test 4: Exact Equivalence of `permute_moe_layer_v10` (W2(ReLU^2(W1 x)))
//   Tests BOTH shared perm_h and per-expert perm_h, with:
//     - bitplane-packed W1 + S1 + S1_s2 + w1_alive_mask
//     - column-major w2_col + raw S2 + packed S2ColS2Table (incl. forced 0xFF outliers!)
//     - BF16 gate + FP32 router_biases
// ============================================================================
static void test_permute_moe_layer(bool per_expert_h) {
    std::printf("[Test 4%s] In-Place Frequency + H_w2_diag MoE Slab Permutation (per_expert_h=%d)...\n",
                per_expert_h ? "b" : "a", per_expert_h ? 1 : 0);

    const int E = 4, N_mid = 4096, K_lat = 768, D_model = 256;
    const int k_half = K_lat / 2;
    const int k_blks = K_lat / 32;
    const int KG     = N_mid / 32;
    const size_t w1_one = static_cast<size_t>(N_mid) * k_half;
    const size_t s1_one = static_cast<size_t>(N_mid) * k_blks;
    const size_t w2_one = static_cast<size_t>(N_mid) * k_half; // col-major [N_mid, K_lat/2]
    const size_t s2_one = static_cast<size_t>(K_lat) * KG;     // [K_lat, KG]

    std::mt19937 rng(per_expert_h ? 99991u : 77771u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<uint8_t> h_w1(E * w1_one);
    std::vector<uint8_t> h_s1(E * s1_one);
    std::vector<uint8_t> h_w2_col(E * w2_one);
    std::vector<uint8_t> h_s2(E * s2_one);
    std::vector<uint32_t> h_alive(E * (N_mid / 32), 0xFFFFFFFFu);
    std::vector<__nv_bfloat16> h_gate(E * D_model);
    std::vector<float> h_bias(E);
    std::vector<float> h_exp_freq(E);
    std::vector<float> h_w2_diag(static_cast<size_t>(per_expert_h ? E : 1) * N_mid);

    for (size_t i = 0; i < h_w1.size(); ++i)     h_w1[i]     = static_cast<uint8_t>(rng() & 0xFFu);
    for (size_t i = 0; i < h_w2_col.size(); ++i) h_w2_col[i] = static_cast<uint8_t>(rng() & 0xFFu);

    // Populate S1 (with outlier rows) and S2 (with forced outlier rows span > 3!)
    for (int e = 0; e < E; ++e) {
        h_exp_freq[e] = 0.05f + static_cast<float>((e * 7 + 3) % 11); // non-trivial permutation!
        h_bias[e]     = -0.5f + 0.37f * static_cast<float>(e);
        for (int d = 0; d < D_model; ++d) h_gate[e * D_model + d] = __float2bfloat16(0.2f * nd(rng));
        for (int w = 0; w < N_mid / 32; ++w) {
            // Non-trivial alive mask pattern to verify bit-level permutation
            h_alive[e * (N_mid / 32) + w] = (w % 5 == 0) ? 0xAAAAAAAAu : 0xFFFFFFFFu;
        }
        for (int r = 0; r < N_mid; ++r) {
            const uint8_t be = static_cast<uint8_t>(120 + (r & 3));
            for (int b = 0; b < k_blks; ++b) {
                h_s1[(e * N_mid + r) * k_blks + b] = static_cast<uint8_t>(be + ((r % 199 == 0 && b == 3) ? 6 : (b & 3)));
            }
        }
        for (int d = 0; d < K_lat; ++d) {
            const uint8_t be = static_cast<uint8_t>(112 + (d & 3)); // realistic unit-scale latent output |Y| ~ 1..3
            for (int kg = 0; kg < KG; ++kg) {
                // Force ~2% of S2 rows into s2_col_s2 outlier table (span = 6 > 3)!
                const uint8_t delta = ((d % 47 == 0) && (kg == (d % KG))) ? 6u : static_cast<uint8_t>((kg + d) & 3);
                h_s2[(e * K_lat + d) * KG + kg] = static_cast<uint8_t>(be + delta);
            }
        }
    }
    for (size_t i = 0; i < h_w2_diag.size(); ++i) {
        h_w2_diag[i] = std::fabs(nd(rng)) + 0.01f * static_cast<float>((i * 13) % 97);
    }

    // Input activation x_lat [K_lat]
    std::vector<__half> h_x(K_lat);
    for (int k = 0; k < K_lat; ++k) h_x[k] = __float2half_rn(0.35f * nd(rng));

    // Allocate device slabs (~12.5 MiB total!)
    uint8_t *d_w1 = nullptr, *d_s1 = nullptr, *d_w2_col = nullptr, *d_s2 = nullptr;
    uint64_t* d_s1_s2 = nullptr;
    uint32_t* d_alive = nullptr;
    __nv_bfloat16* d_gate = nullptr;
    float* d_bias = nullptr;
    const uint8_t **d_w1_ptrs = nullptr, **d_s1_ptrs = nullptr;
    const uint64_t** d_s1_s2_ptrs = nullptr;

    CUDA_CHECK(cudaMalloc(&d_w1,     h_w1.size()));
    CUDA_CHECK(cudaMalloc(&d_s1,     h_s1.size()));
    CUDA_CHECK(cudaMalloc(&d_s1_s2,  static_cast<size_t>(E) * N_mid * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_w2_col, h_w2_col.size()));
    CUDA_CHECK(cudaMalloc(&d_s2,     h_s2.size()));
    CUDA_CHECK(cudaMalloc(&d_alive,  h_alive.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_gate,   h_gate.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_bias,   h_bias.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w1_ptrs,    E * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_s1_ptrs,    E * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_s1_s2_ptrs, E * sizeof(uint64_t*)));

    CUDA_CHECK(cudaMemcpy(d_w1,     h_w1.data(),     h_w1.size(),     cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1,     h_s1.data(),     h_s1.size(),     cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2_col, h_w2_col.data(), h_w2_col.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s2,     h_s2.data(),     h_s2.size(),     cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_alive,  h_alive.data(),  h_alive.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gate,   h_gate.data(),   h_gate.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias,   h_bias.data(),   h_bias.size() * sizeof(float), cudaMemcpyHostToDevice));

    for (int e = 0; e < E; ++e) {
        pack_mxfp4_s2_w1_kernel<<<(N_mid + 255) / 256, 256>>>(
            d_s1 + static_cast<size_t>(e) * s1_one, d_s1_s2 + static_cast<size_t>(e) * N_mid, N_mid, K_lat);
    }
    CUDA_CHECK(repack_w1_mxfp4_to_bitplane_v10(d_w1, E, N_mid, K_lat));

    S2ColS2Table s2_tbl{};
    CUDA_CHECK(pack_s2_col_s2_experts(d_s2, E, K_lat, N_mid, s2_tbl, false));
    TEST_ASSERT(s2_tbl.num_outliers > 0, "Expected forced s2_col_s2 outliers for test coverage!");

    std::vector<const uint8_t*>  h_w1_p(E), h_s1_p(E);
    std::vector<const uint64_t*> h_s1_s2_p(E);
    for (int e = 0; e < E; ++e) {
        h_w1_p[e]    = d_w1    + static_cast<size_t>(e) * w1_one;
        h_s1_p[e]    = d_s1    + static_cast<size_t>(e) * s1_one;
        h_s1_s2_p[e] = d_s1_s2 + static_cast<size_t>(e) * N_mid;
    }
    CUDA_CHECK(cudaMemcpy(d_w1_ptrs,    h_w1_p.data(),    E * sizeof(uint8_t*),  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1_ptrs,    h_s1_p.data(),    E * sizeof(uint8_t*),  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1_s2_ptrs, h_s1_s2_p.data(), E * sizeof(uint64_t*), cudaMemcpyHostToDevice));

    __half *d_x = nullptr, *d_h_mid = nullptr;
    float *d_y_before = nullptr, *d_y_after = nullptr, *d_topk_w = nullptr;
    int32_t* d_topk_ids = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x,        K_lat * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h_mid,    static_cast<size_t>(E) * N_mid * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_y_before, K_lat * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y_after,  K_lat * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_topk_ids, E * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_w,   E * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), K_lat * sizeof(__half), cudaMemcpyHostToDevice));

    // Route all E experts with distinct weights
    std::vector<int32_t> h_ids_before(E);
    std::vector<float>   h_w_before(E);
    for (int e = 0; e < E; ++e) {
        h_ids_before[e] = e;
        h_w_before[e]   = 0.1f + 0.17f * static_cast<float>(e);
    }
    CUDA_CHECK(cudaMemcpy(d_topk_ids, h_ids_before.data(), E * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_topk_w,   h_w_before.data(),   E * sizeof(float),   cudaMemcpyHostToDevice));

    // Evaluate Y_before = sum_e w_e * W2[e](clamped_relu2(W1[e] x)) BEFORE permutation!
    CUDA_CHECK(launch_moe_w1_bitplane_v10_t1(
        d_w1_ptrs, d_s1_ptrs, d_topk_ids, d_x, d_h_mid, E, N_mid, K_lat,
        1.0f, 0.0f, 0.0f, 16.0f, d_s1_s2_ptrs, d_alive, nullptr));
    std::vector<__half> h_mid_before(static_cast<size_t>(E) * N_mid);
    CUDA_CHECK(cudaMemcpy(h_mid_before.data(), d_h_mid, h_mid_before.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    launch_moe_w2_sparse_t1<__half, 8>(
        d_w2_col, s2_tbl, d_topk_ids, d_topk_w, d_h_mid, d_y_before,
        E, K_lat, N_mid, 0.0f, 4.0f, true);
    std::vector<float> h_y_before(K_lat), h_y_after(K_lat);
    CUDA_CHECK(cudaMemcpy(h_y_before.data(), d_y_before, K_lat * sizeof(float), cudaMemcpyDeviceToHost));

    // Run IN-PLACE `permute_moe_layer_v10`!
    MoeLayerPermuteDesc desc{};
    desc.exp_w1_slab     = d_w1;
    desc.exp_s1_slab     = d_s1;
    desc.s1_s2_slab      = d_s1_s2;
    desc.exp_w2_slab     = d_w2_col;
    desc.exp_s2_slab     = d_s2;
    desc.s2_col_s2       = &s2_tbl;
    desc.w1_alive_mask   = d_alive;
    desc.gate_bf16       = d_gate;
    desc.router_biases   = d_bias;
    desc.E               = E;
    desc.N_mid           = N_mid;
    desc.K_lat           = K_lat;
    desc.D_model         = D_model;
    desc.w2_is_col_major = true;

    MoePermutationV10 perm;
    CUDA_CHECK(permute_moe_layer_v10(desc, h_exp_freq.data(), h_w2_diag.data(), per_expert_h, &perm));

    // Verify permutation properties (bijection + descending frequency + descending block & intra-block H_w2_diag)
    for (int e = 0; e < E; ++e) {
        TEST_ASSERT(perm.inv_perm_e[perm.perm_e[e]] == e, "inv_perm_e bijection failed");
        if (e + 1 < E) {
            TEST_ASSERT(h_exp_freq[perm.perm_e[e]] >= h_exp_freq[perm.perm_e[e + 1]],
                        "perm_e not descending by exp_freq");
        }
    }
    // Verify gate_bf16 and router_biases moved consistently with perm_e!
    std::vector<__nv_bfloat16> h_gate_after(E * D_model);
    std::vector<float> h_bias_after(E);
    CUDA_CHECK(cudaMemcpy(h_gate_after.data(), d_gate, h_gate_after.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_bias_after.data(), d_bias, h_bias_after.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int new_e = 0; new_e < E; ++new_e) {
        const int old_e = perm.perm_e[new_e];
        TEST_ASSERT(h_bias_after[new_e] == h_bias[old_e], "router_biases permutation mismatch");
        for (int d = 0; d < D_model; ++d) {
            TEST_ASSERT(__bfloat162float(h_gate_after[new_e * D_model + d]) == __bfloat162float(h_gate[old_e * D_model + d]),
                        "gate_bf16 permutation mismatch");
        }
    }

    // Remap topk_ids using inv_perm_e (matching what the permuted router naturally emits!)
    std::vector<int32_t> h_ids_after(E);
    for (int k = 0; k < E; ++k) h_ids_after[k] = perm.inv_perm_e[h_ids_before[k]];
    CUDA_CHECK(cudaMemcpy(d_topk_ids, h_ids_after.data(), E * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Evaluate Y_after = sum_e w_e * W2_new[new_e](clamped_relu2(W1_new[new_e] x)) AFTER permutation!
    CUDA_CHECK(launch_moe_w1_bitplane_v10_t1(
        d_w1_ptrs, d_s1_ptrs, d_topk_ids, d_x, d_h_mid, E, N_mid, K_lat,
        1.0f, 0.0f, 0.0f, 16.0f, d_s1_s2_ptrs, d_alive, nullptr));
    std::vector<__half> h_mid_after(static_cast<size_t>(E) * N_mid);
    CUDA_CHECK(cudaMemcpy(h_mid_after.data(), d_h_mid, h_mid_after.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    // Verify BIT-EXACT W1 permutation: H_mid_after[slot=k, new_h] == H_mid_before[slot=k, perm_h(old_e, new_h)]!
    for (int k = 0; k < E; ++k) {
        const int old_e = h_ids_before[k];
        const int32_t* ph = per_expert_h ? (perm.perm_h.data() + static_cast<size_t>(old_e) * N_mid) : perm.perm_h.data();
        for (int new_h = 0; new_h < N_mid; ++new_h) {
            const float a = __half2float(h_mid_after[static_cast<size_t>(k) * N_mid + new_h]);
            const float b = __half2float(h_mid_before[static_cast<size_t>(k) * N_mid + ph[new_h]]);
            TEST_ASSERT(a == b, "W1 H_mid bit-exact perm mismatch at k=%d new_h=%d: %g vs %g", k, new_h, a, b);
        }
    }
    launch_moe_w2_sparse_t1<__half, 8>(
        d_w2_col, s2_tbl, d_topk_ids, d_topk_w, d_h_mid, d_y_after,
        E, K_lat, N_mid, 0.0f, 4.0f, true);
    CUDA_CHECK(cudaMemcpy(h_y_after.data(), d_y_after, K_lat * sizeof(float), cudaMemcpyDeviceToHost));

    float max_y = 0.0f;
    for (float v : h_y_before) max_y = std::max(max_y, std::fabs(v));
    const Parity p = eval_parity_f32(h_y_before, h_y_after);
    std::printf("  [permute_moe_layer_v10 per_expert_h=%d] outliers=%d max_y=%.3f max_abs=%.3e rel=%.2e cos=%.9f (W1 H_mid bit-exact=0.0)\n",
                per_expert_h ? 1 : 0, s2_tbl.num_outliers, max_y, p.max_abs, p.max_abs / std::max(1e-6f, max_y), p.cosine);
    TEST_ASSERT(p.max_abs < 1e-5f, "permute_moe_layer_v10 max_abs=%.3e >= 1e-5!", p.max_abs);
    TEST_ASSERT(p.cosine >= 0.9999999, "permute_moe_layer_v10 cosine=%.9f < 0.9999999!", p.cosine);

    free_s2_col_s2_table(s2_tbl);
    CUDA_CHECK(cudaFree(d_w1));
    CUDA_CHECK(cudaFree(d_s1));
    CUDA_CHECK(cudaFree(d_s1_s2));
    CUDA_CHECK(cudaFree(d_w2_col));
    CUDA_CHECK(cudaFree(d_s2));
    CUDA_CHECK(cudaFree(d_alive));
    CUDA_CHECK(cudaFree(d_gate));
    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_w1_ptrs));
    CUDA_CHECK(cudaFree(d_s1_ptrs));
    CUDA_CHECK(cudaFree(d_s1_s2_ptrs));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_h_mid));
    CUDA_CHECK(cudaFree(d_y_before));
    CUDA_CHECK(cudaFree(d_y_after));
    CUDA_CHECK(cudaFree(d_topk_ids));
    CUDA_CHECK(cudaFree(d_topk_w));
    std::printf("  PASS: Exact W2(ReLU^2(W1 x)) equivalence confirmed (< 1e-5)!\n");
}

// ============================================================================
// Test 5: Live GB10 Wall-Clock Microbenchmark (Dense MXFP4-S2 W1 vs Bit-Plane W1)
//   Models Mistral 5 Nano: E=512, k=10, N_mid=4096, K_lat=768, 28 layers cold-DRAM
//   at M = 1, 4, 5, 8 under realistic scattered 70% and 80% ReLU^2 sparsity!
// ============================================================================
__device__ __forceinline__ uint8_t bench_quant_e2m1_dev(float v) {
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

__device__ __forceinline__ float bench_hash_norm(uint32_t s) {
    // Fast Irwin-Hall approximate N(0, 1) from 32-bit hash (zero cuRAND overhead!)
    s ^= s >> 16; s *= 0x7feb352du; s ^= s >> 15; s *= 0x846ca68bu; s ^= s >> 16;
    const uint32_t a = (s & 0xFFu) + ((s >> 8) & 0xFFu) + ((s >> 16) & 0xFFu) + ((s >> 24) & 0xFFu);
    return (static_cast<float>(a) - 510.0f) * (1.0f / 147.2f);
}

__global__ void k_init_bench_w1_v10(
    uint8_t* __restrict__ w1_raw,   // [E, N_mid, 384]
    uint8_t* __restrict__ s1_raw,   // [E, N_mid, 24]
    int E,
    int N_mid,
    int active_pct) {               // 30 -> ~70% sparsity, 20 -> ~80% sparsity

    const int e   = static_cast<int>(blockIdx.y);
    const int row = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= E || row >= N_mid) return;

    // Scatter active rows pseudo-randomly across warps (realistic warp-divergence stress!)
    uint32_t rh = static_cast<uint32_t>(row) * 2654435761u ^ static_cast<uint32_t>(e) * 2246822519u;
    rh ^= rh >> 16;
    const bool is_active = static_cast<int>(rh % 100u) < active_pct;

    uint8_t* wr = w1_raw + (static_cast<size_t>(e) * N_mid + row) * 384u;
    uint8_t* sr = s1_raw + (static_cast<size_t>(e) * N_mid + row) * 24u;

    const uint8_t base_exp = static_cast<uint8_t>(122 + (row & 3));
    for (int b = 0; b < 24; ++b) {
        sr[b] = static_cast<uint8_t>(base_exp + ((b + row) & 3));
    }
    for (int b = 0; b < 24; ++b) {
        for (int j = 0; j < 16; ++j) {
            const int k0 = b * 32 + 2 * j;
            const int k1 = k0 + 1;
            const uint32_t seed0 = rh ^ (static_cast<uint32_t>(k0) * 0x9e3779b1u);
            const uint32_t seed1 = rh ^ (static_cast<uint32_t>(k1) * 0x9e3779b1u);
            float v0 = (k0 < 16) ? ((is_active ? 3.2f : -3.6f) + 0.7f * bench_hash_norm(seed0))
                                 : (1.1f * bench_hash_norm(seed0));
            float v1 = (k1 < 16) ? ((is_active ? 3.2f : -3.6f) + 0.7f * bench_hash_norm(seed1))
                                 : (1.1f * bench_hash_norm(seed1));
            wr[b * 16 + j] = static_cast<uint8_t>(bench_quant_e2m1_dev(v0) | (bench_quant_e2m1_dev(v1) << 4));
        }
    }
}

static void bench_gb10_wallclock_w1() {
    std::printf("\n[Test 5] Live GB10 Wall-Clock Microbenchmark: Dense MXFP4-S2 W1 vs Bit-Plane W1\n");
    std::printf("         Config: E=512, k=10, N_mid=4096, K_lat=768, 28L cold-DRAM (768 MiB W1 slab)\n");

    const int E = 512, N_mid = 4096, K_lat = 768, TOP_K = 10, N_LAYERS = 28;
    const size_t w1_one   = static_cast<size_t>(N_mid) * (K_lat / 2); // 1.5 MiB
    const size_t s1_one   = static_cast<size_t>(N_mid) * (K_lat / 32);
    const size_t w1_bytes = static_cast<size_t>(E) * w1_one;          // 768 MiB
    const size_t s1_bytes = static_cast<size_t>(E) * s1_one;          // 48 MiB

    uint8_t *d_w1_raw = nullptr, *d_w1_bp = nullptr, *d_s1 = nullptr;
    uint64_t* d_s1_s2 = nullptr;
    const uint8_t **d_w1_raw_ptrs = nullptr, **d_w1_bp_ptrs = nullptr, **d_s1_ptrs = nullptr;
    const uint64_t** d_s1_s2_ptrs = nullptr;

    CUDA_CHECK(cudaMalloc(&d_w1_raw, w1_bytes));
    CUDA_CHECK(cudaMalloc(&d_w1_bp,  w1_bytes));
    CUDA_CHECK(cudaMalloc(&d_s1,     s1_bytes));
    CUDA_CHECK(cudaMalloc(&d_s1_s2,  static_cast<size_t>(E) * N_mid * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_w1_raw_ptrs, E * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_w1_bp_ptrs,  E * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_s1_ptrs,     E * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_s1_s2_ptrs,  E * sizeof(uint64_t*)));

    std::vector<const uint8_t*>  h_w1_raw_p(E), h_w1_bp_p(E), h_s1_p(E);
    std::vector<const uint64_t*> h_s1_s2_p(E);
    for (int e = 0; e < E; ++e) {
        h_w1_raw_p[e] = d_w1_raw + static_cast<size_t>(e) * w1_one;
        h_w1_bp_p[e]  = d_w1_bp  + static_cast<size_t>(e) * w1_one;
        h_s1_p[e]     = d_s1     + static_cast<size_t>(e) * s1_one;
        h_s1_s2_p[e]  = d_s1_s2  + static_cast<size_t>(e) * N_mid;
    }
    CUDA_CHECK(cudaMemcpy(d_w1_raw_ptrs, h_w1_raw_p.data(), E * sizeof(uint8_t*),  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w1_bp_ptrs,  h_w1_bp_p.data(),  E * sizeof(uint8_t*),  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1_ptrs,     h_s1_p.data(),     E * sizeof(uint8_t*),  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s1_s2_ptrs,  h_s1_s2_p.data(),  E * sizeof(uint64_t*), cudaMemcpyHostToDevice));

    // Realistic heavy-tailed X_lat_h [8, 768]
    const int MAX_BM = 8;
    std::mt19937 rng(20261223u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<__half> h_x(static_cast<size_t>(MAX_BM) * K_lat);
    for (int m = 0; m < MAX_BM; ++m) {
        for (int k = 0; k < K_lat; ++k) {
            float val = (k < 16) ? (1.6f + 0.35f * nd(rng)) : (0.045f * nd(rng));
            h_x[static_cast<size_t>(m) * K_lat + k] = __float2half_rn(val);
        }
    }

    __half *d_x = nullptr, *d_h_dense = nullptr, *d_h_bp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x,       h_x.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h_dense, static_cast<size_t>(MAX_BM) * TOP_K * N_mid * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_h_bp,    static_cast<size_t>(MAX_BM) * TOP_K * N_mid * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__half), cudaMemcpyHostToDevice));

    // Pre-build 28 layers of dedup tables on GPU (cycling across ALL 512 experts with realistic Zipfian sharing!)
    const int MAX_U = 128;
    int32_t *d_topk_ids = nullptr;
    float   *d_topk_w   = nullptr;
    int32_t *d_num_u    = nullptr;
    int32_t *d_u_exp    = nullptr;
    uint8_t *d_u_mask   = nullptr;
    int32_t *d_u_slot   = nullptr;
    float   *d_u_rw     = nullptr;
    uint64_t* d_stats   = nullptr;

    CUDA_CHECK(cudaMalloc(&d_topk_ids, static_cast<size_t>(N_LAYERS) * MAX_BM * TOP_K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_w,   static_cast<size_t>(N_LAYERS) * MAX_BM * TOP_K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_num_u,    static_cast<size_t>(N_LAYERS) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_exp,    static_cast<size_t>(N_LAYERS) * MAX_U * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_mask,   static_cast<size_t>(N_LAYERS) * MAX_U * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_u_slot,   static_cast<size_t>(N_LAYERS) * MAX_U * MAX_BM * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_rw,     static_cast<size_t>(N_LAYERS) * MAX_U * MAX_BM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_stats,    3 * sizeof(uint64_t)));

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    const int sparsity_levels[2] = {70, 80};
    const int M_list[4] = {1, 4, 5, 8};

    for (int sp_idx = 0; sp_idx < 2; ++sp_idx) {
        const int sp_pct     = sparsity_levels[sp_idx];
        const int active_pct = 100 - sp_pct;

        dim3 gi((N_mid + 255) / 256, E);
        k_init_bench_w1_v10<<<gi, 256>>>(d_w1_raw, d_s1, E, N_mid, active_pct);
        CUDA_CHECK(cudaMemcpy(d_w1_bp, d_w1_raw, w1_bytes, cudaMemcpyDeviceToDevice));
        for (int e = 0; e < E; ++e) {
            pack_mxfp4_s2_w1_kernel<<<(N_mid + 255) / 256, 256>>>(
                d_s1 + static_cast<size_t>(e) * s1_one, d_s1_s2 + static_cast<size_t>(e) * N_mid, N_mid, K_lat);
        }
        CUDA_CHECK(repack_w1_mxfp4_to_bitplane_v10(d_w1_bp, E, N_mid, K_lat));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::printf("\n  --- Target ReLU^2 Sparsity: %d%% (active=%d%%, c_conf=0.45) ---\n", sp_pct, active_pct);
        std::printf("  %-4s | %-6s | %-11s | %-11s | %-8s | %-8s | %-10s | %-9s\n",
                    "M", "avg_U", "Dense 28L", "BP-W1 28L", "Speedup", "Save%%", "Skip%%", "Cos");
        std::printf("  -----+--------+-------------+-------------+----------+----------+------------+----------\n");

        for (int mi = 0; mi < 4; ++mi) {
            const int M = M_list[mi];

            // Generate 28 layers of realistic routing across all 512 experts:
            // 25% hot-shared experts (within a 32-expert rotating window) + 75% uniform across all 512 experts
            // -> yields realistic Mistral-5-Nano unique expert counts (M=1:10, M=4:~33, M=5:~40, M=8:~59)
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

            // Pre-compute dedup metadata for all 28 layers (not timed in W1 kernel benchmark)
            double avg_U = static_cast<double>(TOP_K);
            if (M > 1) {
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
                avg_U = static_cast<double>(sum_u) / N_LAYERS;
            }

            auto run_dense_28l = [&]() {
                for (int l = 0; l < N_LAYERS; ++l) {
                    if (M == 1) {
                        dim3 g1((N_mid + 31) / 32, TOP_K);
                        moe_mxfp4_w1_t1_s2_kernel<10><<<g1, 128>>>(
                            d_w1_raw_ptrs, d_s1_ptrs, d_topk_ids + static_cast<size_t>(l) * TOP_K,
                            d_x, d_h_dense, N_mid, K_lat, d_s1_s2_ptrs, nullptr);
                    } else if (M == 4) {
                        moe_mxfp4_w1_dedup_h2_kernel<8, 2, 128, 4><<<384, 128>>>(
                            d_w1_raw_ptrs, d_s1_ptrs, d_num_u + l,
                            d_u_exp + static_cast<size_t>(l) * MAX_U,
                            d_u_mask + static_cast<size_t>(l) * MAX_U,
                            d_u_slot + static_cast<size_t>(l) * MAX_U * M,
                            d_x, d_h_dense, N_mid, K_lat, d_s1_s2_ptrs, nullptr);
                    } else if (M == 5) {
                        moe_mxfp4_w1_dedup_h2_kernel<8, 2, 128, 5><<<384, 128>>>(
                            d_w1_raw_ptrs, d_s1_ptrs, d_num_u + l,
                            d_u_exp + static_cast<size_t>(l) * MAX_U,
                            d_u_mask + static_cast<size_t>(l) * MAX_U,
                            d_u_slot + static_cast<size_t>(l) * MAX_U * M,
                            d_x, d_h_dense, N_mid, K_lat, d_s1_s2_ptrs, nullptr);
                    } else {
                        moe_mxfp4_w1_dedup_h2_kernel<8, 2, 128, 8><<<384, 128>>>(
                            d_w1_raw_ptrs, d_s1_ptrs, d_num_u + l,
                            d_u_exp + static_cast<size_t>(l) * MAX_U,
                            d_u_mask + static_cast<size_t>(l) * MAX_U,
                            d_u_slot + static_cast<size_t>(l) * MAX_U * M,
                            d_x, d_h_dense, N_mid, K_lat, d_s1_s2_ptrs, nullptr);
                    }
                }
            };

            auto run_bp_28l = [&](uint64_t* stats_ptr) {
                for (int l = 0; l < N_LAYERS; ++l) {
                    if (M == 1) {
                        launch_moe_w1_bitplane_v10_t1(
                            d_w1_bp_ptrs, d_s1_ptrs, d_topk_ids + static_cast<size_t>(l) * TOP_K,
                            d_x, d_h_bp, TOP_K, N_mid, K_lat, 0.45f, 0.0f, 0.0f, 16.0f,
                            d_s1_s2_ptrs, nullptr, stats_ptr);
                    } else {
                        launch_moe_w1_bitplane_v10_mask(
                            d_w1_bp_ptrs, d_s1_ptrs, d_num_u + l,
                            d_u_exp + static_cast<size_t>(l) * MAX_U,
                            d_u_mask + static_cast<size_t>(l) * MAX_U,
                            d_u_slot + static_cast<size_t>(l) * MAX_U * M,
                            d_x, d_h_bp, M, M, N_mid, K_lat, 0.45f, 0.0f, 0.0f, 16.0f,
                            d_s1_s2_ptrs, nullptr, stats_ptr);
                    }
                }
            };

            // Measure actual skip rate & cosine on layer 27 (output of last layer)
            CUDA_CHECK(cudaMemset(d_stats, 0, 3 * sizeof(uint64_t)));
            run_dense_28l();
            run_bp_28l(d_stats);
            CUDA_CHECK(cudaDeviceSynchronize());

            uint64_t st[3] = {};
            CUDA_CHECK(cudaMemcpy(st, d_stats, sizeof(st), cudaMemcpyDeviceToHost));
            const double skip_pct = 100.0 * static_cast<double>(st[2]) / std::max<uint64_t>(1, st[0]);

            const size_t out_n = static_cast<size_t>(M) * TOP_K * N_mid;
            std::vector<__half> h_d(out_n), h_b(out_n);
            CUDA_CHECK(cudaMemcpy(h_d.data(), d_h_dense, out_n * sizeof(__half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_b.data(), d_h_bp,    out_n * sizeof(__half), cudaMemcpyDeviceToHost));
            const Parity par = eval_parity_half(h_d, h_b);

            // Warmup & time (5 full 28-layer passes each -> stable cold-DRAM median!)
            const int WARMUP = 2, ITERS = 5;
            for (int w = 0; w < WARMUP; ++w) run_dense_28l();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev_start));
            for (int it = 0; it < ITERS; ++it) run_dense_28l();
            CUDA_CHECK(cudaEventRecord(ev_stop));
            CUDA_CHECK(cudaEventSynchronize(ev_stop));
            float dense_total_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&dense_total_ms, ev_start, ev_stop));
            const double dense_28l_ms = static_cast<double>(dense_total_ms) / ITERS;

            for (int w = 0; w < WARMUP; ++w) run_bp_28l(nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev_start));
            for (int it = 0; it < ITERS; ++it) run_bp_28l(nullptr);
            CUDA_CHECK(cudaEventRecord(ev_stop));
            CUDA_CHECK(cudaEventSynchronize(ev_stop));
            float bp_total_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&bp_total_ms, ev_start, ev_stop));
            const double bp_28l_ms = static_cast<double>(bp_total_ms) / ITERS;

            const double speedup = dense_28l_ms / bp_28l_ms;
            const double save_pct = 100.0 * (dense_28l_ms - bp_28l_ms) / dense_28l_ms;

            std::printf("  M=%-2d | %6.1f | %8.3f ms | %8.3f ms | %7.2fx | %+6.1f%% | %9.1f%% | %.7f\n",
                        M, avg_U, dense_28l_ms, bp_28l_ms, speedup, save_pct, skip_pct, par.cosine);
        }
    }

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaFree(d_w1_raw));
    CUDA_CHECK(cudaFree(d_w1_bp));
    CUDA_CHECK(cudaFree(d_s1));
    CUDA_CHECK(cudaFree(d_s1_s2));
    CUDA_CHECK(cudaFree(d_w1_raw_ptrs));
    CUDA_CHECK(cudaFree(d_w1_bp_ptrs));
    CUDA_CHECK(cudaFree(d_s1_ptrs));
    CUDA_CHECK(cudaFree(d_s1_s2_ptrs));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_h_dense));
    CUDA_CHECK(cudaFree(d_h_bp));
    CUDA_CHECK(cudaFree(d_topk_ids));
    CUDA_CHECK(cudaFree(d_topk_w));
    CUDA_CHECK(cudaFree(d_num_u));
    CUDA_CHECK(cudaFree(d_u_exp));
    CUDA_CHECK(cudaFree(d_u_mask));
    CUDA_CHECK(cudaFree(d_u_slot));
    CUDA_CHECK(cudaFree(d_u_rw));
    CUDA_CHECK(cudaFree(d_stats));
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("Running spark.cu v10 Bit-Plane W1 & MoE Permute Test on %s (sm_%d%d)\n",
                prop.name, prop.major, prop.minor);

    test_bitplane_bijection();
    test_bitplane_w1_exact_and_conformal();
    test_permute_moe_layer(false);
    test_permute_moe_layer(true);
    bench_gb10_wallclock_w1();

    std::printf("\nALL V10 BIT-PLANE W1 & MOE PERMUTE TESTS PASSED!\n");
    return 0;
}
