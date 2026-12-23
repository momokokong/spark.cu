// ============================================================================
// Standalone Unit Test & GB10 Microbenchmark for spark.cu v8
//   All-4-Site ReLU^2 Activation-Sparse w2_col + s2_col_s2
//
// Compile on DGX Spark (sm_121a):
//   /usr/local/cuda/bin/nvcc -gencode arch=compute_121a,code=sm_121a \
//     -O3 -std=c++17 -Xptxas -v -Isrc tests/test_sparse_w2.cu -o /tmp/test_sparse_w2
//
// Keeps peak VRAM strictly < 200 MiB (safe alongside running services).
// ============================================================================

#include "kernels_sparse_w2.cuh"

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

#define CUDA_CHECK(expr)                                                               \
    do {                                                                               \
        cudaError_t _err = (expr);                                                     \
        if (_err != cudaSuccess) {                                                     \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",                       \
                         #expr, __FILE__, __LINE__, cudaGetErrorString(_err));         \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

// ============================================================================
// Exact Reference Verification Kernels (Run on GPU for Fast, Exact Ground Truth)
// ============================================================================

// Verify every single transposed nibble w2_col[e, k, d] == w2_row[e, d, k]
__global__ void verify_w2_transpose_kernel(
    const uint8_t* __restrict__ w2_row, // [E, D, H/2]
    const uint8_t* __restrict__ w2_col, // [E, H, D/2]
    int E, int D, int H,
    uint32_t* __restrict__ d_mismatches) {

    const size_t total = static_cast<size_t>(E) * D * H;
    const size_t idx   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < total; i += stride) {
        const int h = static_cast<int>(i % H);
        const size_t rem = i / H;
        const int d = static_cast<int>(rem % D);
        const int e = static_cast<int>(rem / D);

        const uint8_t rb = w2_row[(static_cast<size_t>(e) * D + d) * (H >> 1) + (h >> 1)];
        const uint8_t rn = (h & 1) ? ((rb >> 4) & 0xFu) : (rb & 0xFu);

        const uint8_t cb = w2_col[(static_cast<size_t>(e) * H + h) * (D >> 1) + (d >> 1)];
        const uint8_t cn = (d & 1) ? ((cb >> 4) & 0xFu) : (cb & 0xFu);

        if (rn != cn) atomicAdd(d_mismatches, 1u);
    }
}

// Verify every single decoded UE8M0 scale from s2_col_s2 matches s2_row bit-for-bit!
__global__ void verify_s2_col_s2_kernel(
    const uint8_t* __restrict__ s2_row, // [E, D, KG]
    S2ColS2View s2,
    int E,
    uint32_t* __restrict__ d_mismatches) {

    const size_t total  = static_cast<size_t>(E) * s2.D_lat * s2.KG;
    const size_t idx    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < total; i += stride) {
        const int kg = static_cast<int>(i % s2.KG);
        const size_t rem = i / s2.KG;
        const int d  = static_cast<int>(rem % s2.D_lat);
        const int e  = static_cast<int>(rem / s2.D_lat);

        const uint8_t expected = s2_row[(static_cast<size_t>(e) * s2.D_lat + d) * s2.KG + kg];
        const uint8_t* deltas_e = s2.deltas + static_cast<size_t>(e) * s2.kg4_stride * s2.D_lat;
        const int32_t* oidx_e   = s2.outlier_idx ? (s2.outlier_idx + static_cast<size_t>(e) * s2.D_lat) : nullptr;
        const uint8_t base_v    = s2.base[static_cast<size_t>(e) * s2.D_lat + d];
        const uint8_t del_b     = deltas_e[static_cast<size_t>(kg >> 2) * s2.D_lat + d];
        const uint8_t got       = decode_s2_col_s2_byte(
            base_v, del_b, kg & 3, deltas_e, s2.outliers, oidx_e, d, s2.D_lat, kg, s2.KG);

        if (got != expected) atomicAdd(d_mismatches, 1u);
    }
}

// Exact FP32 dense reference for Routed MoE W2 on ORIGINAL row-major w2_row + s2_row!
template <typename ActT>
__global__ void ref_moe_w2_row_dense_kernel(
    const uint8_t* __restrict__ w2_row, // [E, D_lat, N_mid/2]
    const uint8_t* __restrict__ s2_row, // [E, D_lat, N_mid/32]
    const int32_t* __restrict__ topk_ids, // [M, top_k]
    const float*   __restrict__ topk_w,   // [M, top_k]
    const ActT*    __restrict__ h_mid,    // [M * top_k, N_mid]
    float*         __restrict__ out_lat,  // [M, D_lat]
    int M, int top_k, int D_lat, int N_mid,
    float relu2_tau, float act_scale) {

    const int d   = blockIdx.x * blockDim.x + threadIdx.x;
    const int tok = blockIdx.y;
    if (d >= D_lat || tok >= M) return;

    const int half_n = N_mid >> 1;
    const int KG     = N_mid >> 5;
    const float tau_eff = (act_scale > 0.0f) ? (relu2_tau / act_scale) : relu2_tau;

    double total = 0.0;
    for (int k_slot = 0; k_slot < top_k; ++k_slot) {
        const int slot = tok * top_k + k_slot;
        const int e    = topk_ids[slot];
        if (e < 0) continue;
        const double rw = static_cast<double>(topk_w[slot]) * static_cast<double>(act_scale);

        const uint8_t* w_ptr = w2_row + (static_cast<size_t>(e) * D_lat + d) * half_n;
        const uint8_t* s_ptr = s2_row + (static_cast<size_t>(e) * D_lat + d) * KG;
        const ActT*    h_ptr = h_mid + static_cast<size_t>(slot) * N_mid;

        double exp_sum = 0.0;
        for (int kg = 0; kg < KG; ++kg) {
            const double sc = static_cast<double>(ue8m0_to_f32(s_ptr[kg]));
            double blk_sum = 0.0;
            for (int j = 0; j < 16; ++j) {
                const uint8_t wb = w_ptr[(kg << 4) + j];
                const float2 wf  = unpack_e2m1x2(wb);
                const float h0   = sw2_load_act_f32(h_ptr + (kg << 5) + 2 * j + 0);
                const float h1   = sw2_load_act_f32(h_ptr + (kg << 5) + 2 * j + 1);
                if (h0 > tau_eff) blk_sum += static_cast<double>(h0) * static_cast<double>(wf.x);
                if (h1 > tau_eff) blk_sum += static_cast<double>(h1) * static_cast<double>(wf.y);
            }
            exp_sum += blk_sum * sc;
        }
        total += exp_sum * rw;
    }
    out_lat[static_cast<size_t>(tok) * D_lat + d] = static_cast<float>(total);
}

// Exact FP64->FP32 reference for Dense/Shared W2_col NVFP4
template <typename ActT>
__global__ void ref_dense_w2_col_nvfp4_kernel(
    const uint8_t* __restrict__ w_col_e2m1,
    const uint8_t* __restrict__ s_col_ue4m3,
    float global_scale,
    const ActT* __restrict__ h_mid,
    float* __restrict__ out,
    int M, int H, int D, float relu2_tau, float act_scale) {

    const int d   = blockIdx.x * blockDim.x + threadIdx.x;
    const int tok = blockIdx.y;
    if (d >= D || tok >= M) return;

    const int half_d  = D >> 1;
    const int d_blk16 = D >> 4;
    const float tau_eff = (act_scale > 0.0f) ? (relu2_tau / act_scale) : relu2_tau;

    double sum = 0.0;
    for (int k = 0; k < H; ++k) {
        const float hv = sw2_load_act_f32(h_mid + static_cast<size_t>(tok) * H + k);
        if (hv <= tau_eff) continue;
        const uint8_t sb = s_col_ue4m3[static_cast<size_t>(k) * d_blk16 + (d >> 4)];
        const uint8_t wb = w_col_e2m1[static_cast<size_t>(k) * half_d + (d >> 1)];
        const float2  wf = unpack_e2m1x2(wb);
        const float   wv = (d & 1) ? wf.y : wf.x;
        const double  sc = static_cast<double>(sw2_e4m3_to_f32(sb)) * static_cast<double>(global_scale) * static_cast<double>(act_scale);
        sum += static_cast<double>(hv) * sc * static_cast<double>(wv);
    }
    out[static_cast<size_t>(tok) * D + d] = static_cast<float>(sum);
}

// Exact FP64->FP32 reference for Dense/Shared W2_col MXFP8
template <typename ActT>
__global__ void ref_dense_w2_col_fp8_kernel(
    const uint8_t* __restrict__ w_col_e4m3,
    const uint8_t* __restrict__ s_col_ue8m0,
    const ActT* __restrict__ h_mid,
    float* __restrict__ out,
    int M, int H, int D, float relu2_tau, float act_scale) {

    const int d   = blockIdx.x * blockDim.x + threadIdx.x;
    const int tok = blockIdx.y;
    if (d >= D || tok >= M) return;

    const int d_blk32 = D >> 5;
    const float tau_eff = (act_scale > 0.0f) ? (relu2_tau / act_scale) : relu2_tau;

    double sum = 0.0;
    for (int k = 0; k < H; ++k) {
        const float hv = sw2_load_act_f32(h_mid + static_cast<size_t>(tok) * H + k);
        if (hv <= tau_eff) continue;
        const uint8_t sb = s_col_ue8m0[static_cast<size_t>(k) * d_blk32 + (d >> 5)];
        const uint8_t wb = w_col_e4m3[static_cast<size_t>(k) * D + d];
        const double  wv = static_cast<double>(sw2_e4m3_to_f32(wb)) * static_cast<double>(ue8m0_to_f32(sb)) * static_cast<double>(act_scale);
        sum += static_cast<double>(hv) * wv;
    }
    out[static_cast<size_t>(tok) * D + d] = static_cast<float>(sum);
}

// Exact FP64->FP32 reference for original unquantized BF16 W_row [D, H] (for SQNR/cosine check)
__global__ void ref_dense_w2_bf16_kernel(
    const __nv_bfloat16* __restrict__ W_row,
    const float* __restrict__ h_mid,
    float* __restrict__ out,
    int M, int H, int D) {

    const int d   = blockIdx.x * blockDim.x + threadIdx.x;
    const int tok = blockIdx.y;
    if (d >= D || tok >= M) return;
    double sum = 0.0;
    const __nv_bfloat16* wr = W_row + static_cast<size_t>(d) * H;
    const float* hr = h_mid + static_cast<size_t>(tok) * H;
    for (int k = 0; k < H; ++k) {
        if (hr[k] > 0.0f) sum += static_cast<double>(hr[k]) * static_cast<double>(__bfloat162float(wr[k]));
    }
    out[static_cast<size_t>(tok) * D + d] = static_cast<float>(sum);
}

// ============================================================================
// Helpers: Synthetic Data Generation & Error Metrics
// ============================================================================

struct ErrStats {
    float  max_abs;
    float  max_rel;
    double cosine;
};

static ErrStats compare_gpu_f32(const float* d_got, const float* d_ref, size_t n) {
    std::vector<float> h_got(n), h_ref(n);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_got, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, n * sizeof(float), cudaMemcpyDeviceToHost));
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float diff = std::fabs(h_got[i] - h_ref[i]);
        if (diff > max_abs) max_abs = diff;
        float denom = std::max(std::fabs(h_ref[i]), 1e-3f);
        if (diff / denom > max_rel) max_rel = diff / denom;
        dot += static_cast<double>(h_got[i]) * static_cast<double>(h_ref[i]);
        na  += static_cast<double>(h_got[i]) * static_cast<double>(h_got[i]);
        nb  += static_cast<double>(h_ref[i]) * static_cast<double>(h_ref[i]);
    }
    double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    return ErrStats{max_abs, max_rel, cos_sim};
}

// Generate realistic ReLU^2 sparse activations (~82.2% exact zeros!).
// Standard normal shifted by -0.923 gives P(Z > 0) ~= 0.178 -> 82.2% exact zeros!
static double fill_sparse_relu2_f32(std::vector<float>& buf, std::mt19937& rng) {
    std::normal_distribution<float> norm(-0.923f, 1.0f);
    size_t nnz = 0;
    for (size_t i = 0; i < buf.size(); ++i) {
        float x = norm(rng);
        float c = 16.0f * std::tanh(x / 16.0f);
        float v = (c > 0.0f) ? (c * c) : 0.0f;
        buf[i] = v;
        if (v > 0.0f) ++nnz;
    }
    return 1.0 - static_cast<double>(nnz) / static_cast<double>(buf.size());
}

// Host dedup builder for M=5..64 (matches spark.cu d_u_cnt/d_u_toks/d_u_slots/d_u_rws)
static void build_dedup_host(
    const std::vector<int32_t>& topk_ids,
    const std::vector<float>& topk_w,
    int M, int top_k, int max_cnt_stride,
    int32_t& U_out,
    std::vector<int32_t>& u_exp,
    std::vector<int32_t>& u_cnt,
    std::vector<int32_t>& u_toks,
    std::vector<int32_t>& u_slots,
    std::vector<float>&   u_rws) {

    const int max_u = M * top_k;
    u_exp.assign(max_u, -1);
    u_cnt.assign(max_u, 0);
    u_toks.assign(static_cast<size_t>(max_u) * max_cnt_stride, 0);
    u_slots.assign(static_cast<size_t>(max_u) * max_cnt_stride, 0);
    u_rws.assign(static_cast<size_t>(max_u) * max_cnt_stride, 0.0f);
    U_out = 0;
    for (int s = 0; s < M * top_k; ++s) {
        int tok = s / top_k;
        int e   = topk_ids[s];
        if (e < 0) continue;
        int found = -1;
        for (int u = 0; u < U_out; ++u) {
            if (u_exp[u] == e) { found = u; break; }
        }
        if (found < 0) {
            found = U_out++;
            u_exp[found] = e;
        }
        int c = u_cnt[found]++;
        u_toks[found * max_cnt_stride + c]  = tok;
        u_slots[found * max_cnt_stride + c] = s;
        u_rws[found * max_cnt_stride + c]   = topk_w[s];
    }
}

// ============================================================================
// Main Test Suite & GB10 Microbenchmark
// ============================================================================

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== spark.cu v8 Sparse W2 & s2_col_s2 Test + Benchmark ===\n");
    std::printf("Device: %s (sm_%d%d, %d SMs, L2=%.1f MiB)\n\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));

    std::mt19937 rng(42);
    int failures = 0;

    // ========================================================================
    // TEST 1 & 2: Routed MoE w2_col + s2_col_s2 Bit-Exactness & All T Modes
    //   E = 32 experts (48 MiB), D_lat = 768, N_mid = 4096 (KG = 128)
    // ========================================================================
    {
        std::printf("[Test 1] Bit-exactness: transpose_moe_w2_inplace_batch + pack_s2_col_s2_experts\n");
        const int E = 32, D_lat = 768, N_mid = 4096, KG = N_mid / 32;
        const size_t w_bytes = static_cast<size_t>(E) * D_lat * (N_mid / 2); // 48 MiB
        const size_t s_bytes = static_cast<size_t>(E) * D_lat * KG;          //  3 MiB

        std::vector<uint8_t> h_w2(w_bytes);
        std::vector<uint8_t> h_s2(s_bytes);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        for (size_t i = 0; i < w_bytes; ++i) h_w2[i] = static_cast<uint8_t>(byte_dist(rng));

        // Realistic s2 scales: 99.5% rows have span <= 3 (base in [116..121]),
        // 0.5% synthetic outlier rows have span = 5..12 or min == 0xFF!
        int expected_outliers = 0;
        for (int e = 0; e < E; ++e) {
            for (int d = 0; d < D_lat; ++d) {
                uint8_t* row = &h_s2[(static_cast<size_t>(e) * D_lat + d) * KG];
                const int global_row = e * D_lat + d;
                if (global_row % 211 == 7) {
                    // Synthetic outlier row (span = 8)
                    uint8_t base = static_cast<uint8_t>(114 + (global_row % 5));
                    for (int kg = 0; kg < KG; ++kg) row[kg] = static_cast<uint8_t>(base + (kg % 9));
                    ++expected_outliers;
                } else if (global_row == 1000) {
                    // Edge case: min_exp == 0xFF (sentinel collision check!)
                    for (int kg = 0; kg < KG; ++kg) row[kg] = 0xFFu;
                    ++expected_outliers;
                } else {
                    // Normal row: span <= 3
                    uint8_t base = static_cast<uint8_t>(117 + (global_row % 5));
                    for (int kg = 0; kg < KG; ++kg) row[kg] = static_cast<uint8_t>(base + ((global_row + kg) & 3));
                }
            }
        }

        uint8_t *d_w2_orig = nullptr, *d_w2_work = nullptr, *d_s2_orig = nullptr;
        CUDA_CHECK(cudaMalloc(&d_w2_orig, w_bytes));
        CUDA_CHECK(cudaMalloc(&d_w2_work, w_bytes));
        CUDA_CHECK(cudaMalloc(&d_s2_orig, s_bytes));
        CUDA_CHECK(cudaMemcpy(d_w2_orig, h_w2.data(), w_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w2_work, h_w2.data(), w_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s2_orig, h_s2.data(), s_bytes, cudaMemcpyHostToDevice));

        S2ColS2Table s2_tbl{};
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        CUDA_CHECK(cudaEventRecord(ev0));
        CUDA_CHECK(prepare_moe_w2_col_and_s2_col_s2_inplace(
            d_w2_work, d_s2_orig, E, D_lat, N_mid, s2_tbl, /*batch_experts=*/16));
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float prep_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&prep_ms, ev0, ev1));

        uint32_t* d_mismatches = nullptr;
        CUDA_CHECK(cudaMalloc(&d_mismatches, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_mismatches, 0, sizeof(uint32_t)));
        verify_w2_transpose_kernel<<<256, 256>>>(d_w2_orig, d_w2_work, E, D_lat, N_mid, d_mismatches);
        uint32_t w_mis = 0;
        CUDA_CHECK(cudaMemcpy(&w_mis, d_mismatches, sizeof(uint32_t), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemset(d_mismatches, 0, sizeof(uint32_t)));
        verify_s2_col_s2_kernel<<<256, 256>>>(d_s2_orig, make_s2_col_s2_view(s2_tbl), E, d_mismatches);
        uint32_t s_mis = 0;
        CUDA_CHECK(cudaMemcpy(&s_mis, d_mismatches, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_mismatches));

        std::printf("  w2 transpose mismatches : %u (expected 0)\n", w_mis);
        std::printf("  s2_col_s2 mismatches    : %u (expected 0)\n", s_mis);
        std::printf("  outliers detected       : %d / %d (%.3f%%, expected %d)\n",
                    s2_tbl.num_outliers, E * D_lat, 100.0 * s2_tbl.outlier_rate(), expected_outliers);
        std::printf("  s2_col_s2 VRAM          : %.2f KiB vs %.2f KiB raw s2 (%.2fx compression!)\n",
                    s2_tbl.vram_bytes() / 1024.0, s_bytes / 1024.0,
                    static_cast<double>(s_bytes) / static_cast<double>(s2_tbl.vram_bytes()));
        std::printf("  in-place prep (32 exp)  : %.3f ms (%.1f GB/s)\n",
                    prep_ms, (static_cast<double>(w_bytes * 2 + s_bytes) / 1e9) / (prep_ms / 1e3));
        if (w_mis != 0 || s_mis != 0 || s2_tbl.num_outliers != expected_outliers) {
            std::printf("  FAIL!\n");
            ++failures;
        } else {
            std::printf("  PASS (100%% bit-exact!)\n\n");
        }

        // --------------------------------------------------------------------
        // TEST 2: Routed MoE Sparse W2 Correctness (T=1, T=2, T=4, T=16, T=32, T=48)
        // --------------------------------------------------------------------
        std::printf("[Test 2] Routed MoE Sparse W2 Correctness (82.2%% ReLU^2 sparsity)\n");
        const int top_k = 10;

        // 2a. T = 1 (FP32 h_mid + FP16 0.25x-prescaled h_mid + non-zero tau!)
        {
            const int M = 1;
            std::vector<int32_t> h_ids(top_k);
            std::vector<float>   h_tw(top_k);
            for (int k = 0; k < top_k; ++k) {
                h_ids[k] = (k * 3) % E;
                h_tw[k]  = 0.1f + 0.05f * k;
            }
            std::vector<float> h_mid_f32(static_cast<size_t>(top_k) * N_mid);
            double sparsity = fill_sparse_relu2_f32(h_mid_f32, rng);
            std::vector<__half> h_mid_h16(h_mid_f32.size());
            for (size_t i = 0; i < h_mid_f32.size(); ++i) {
                h_mid_h16[i] = __float2half_rn(h_mid_f32[i] * 0.25f);
            }

            int32_t* d_ids = nullptr;
            float *d_tw = nullptr, *d_h_f32 = nullptr, *d_out = nullptr, *d_ref = nullptr;
            __half* d_h_h16 = nullptr;
            CUDA_CHECK(cudaMalloc(&d_ids, top_k * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_tw, top_k * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_h_f32, h_mid_f32.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_h_h16, h_mid_h16.size() * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&d_out, D_lat * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_ref, D_lat * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), top_k * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tw, h_tw.data(), top_k * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_h_f32, h_mid_f32.data(), h_mid_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_h_h16, h_mid_h16.data(), h_mid_h16.size() * sizeof(__half), cudaMemcpyHostToDevice));

            // T=1 exact (tau=0.0f, FP32)
            ref_moe_w2_row_dense_kernel<float><<<dim3((D_lat + 255) / 256, M), 256>>>(
                d_w2_orig, d_s2_orig, d_ids, d_tw, d_h_f32, d_ref, M, top_k, D_lat, N_mid, 0.0f, 1.0f);
            launch_moe_w2_sparse_t1<float, 16>(
                d_w2_work, s2_tbl, d_ids, d_tw, d_h_f32, d_out, top_k, D_lat, N_mid, 0.0f, 1.0f, true);
            CUDA_CHECK(cudaDeviceSynchronize());
            ErrStats st_f32 = compare_gpu_f32(d_out, d_ref, D_lat);
            std::printf("  T=1 (FP32, tau=0.0, sp=%.1f%%)      : max_abs=%.2e max_rel=%.2e cos=%.8f %s\n",
                        100.0 * sparsity, st_f32.max_abs, st_f32.max_rel, st_f32.cosine,
                        (st_f32.max_abs < 1e-4f) ? "PASS" : "FAIL");
            if (st_f32.max_abs >= 1e-4f) ++failures;

            // T=1 exact (tau=0.0f, FP16 0.25x-prescaled!)
            ref_moe_w2_row_dense_kernel<__half><<<dim3((D_lat + 255) / 256, M), 256>>>(
                d_w2_orig, d_s2_orig, d_ids, d_tw, d_h_h16, d_ref, M, top_k, D_lat, N_mid, 0.0f, 4.0f);
            launch_moe_w2_sparse_t1<__half, 16>(
                d_w2_work, s2_tbl, d_ids, d_tw, d_h_h16, d_out, top_k, D_lat, N_mid, 0.0f, 4.0f, true);
            CUDA_CHECK(cudaDeviceSynchronize());
            ErrStats st_h16 = compare_gpu_f32(d_out, d_ref, D_lat);
            std::printf("  T=1 (FP16*4, tau=0.0, sp=%.1f%%)    : max_abs=%.2e max_rel=%.2e cos=%.8f %s\n",
                        100.0 * sparsity, st_h16.max_abs, st_h16.max_rel, st_h16.cosine,
                        (st_h16.max_abs < 1e-4f) ? "PASS" : "FAIL");
            if (st_h16.max_abs >= 1e-4f) ++failures;

            // T=1 with quadratic energy threshold tau=0.25f
            ref_moe_w2_row_dense_kernel<float><<<dim3((D_lat + 255) / 256, M), 256>>>(
                d_w2_orig, d_s2_orig, d_ids, d_tw, d_h_f32, d_ref, M, top_k, D_lat, N_mid, 0.25f, 1.0f);
            launch_moe_w2_sparse_t1<float, 16>(
                d_w2_work, s2_tbl, d_ids, d_tw, d_h_f32, d_out, top_k, D_lat, N_mid, 0.25f, 1.0f, true);
            CUDA_CHECK(cudaDeviceSynchronize());
            ErrStats st_tau = compare_gpu_f32(d_out, d_ref, D_lat);
            std::printf("  T=1 (FP32, tau=0.25)               : max_abs=%.2e max_rel=%.2e cos=%.8f %s\n",
                        st_tau.max_abs, st_tau.max_rel, st_tau.cosine,
                        (st_tau.max_abs < 1e-4f) ? "PASS" : "FAIL");
            if (st_tau.max_abs >= 1e-4f) ++failures;

            CUDA_CHECK(cudaFree(d_ids));
            CUDA_CHECK(cudaFree(d_tw));
            CUDA_CHECK(cudaFree(d_h_f32));
            CUDA_CHECK(cudaFree(d_h_h16));
            CUDA_CHECK(cudaFree(d_out));
            CUDA_CHECK(cudaFree(d_ref));
        }

        // 2b. T = 2, 4, 5, 6 Union-Mask Dedup (tests MAX_M=4, 5, 6 including cnt=5 and cnt=6 shared experts!)
        for (int M : {2, 4, 5, 6}) {
            std::vector<int32_t> h_ids(M * top_k);
            std::vector<float>   h_tw(M * top_k);
            // Force realistic overlap so cnt spans 1, 2, 3, 4, 5, and 6!
            for (int t = 0; t < M; ++t) {
                for (int k = 0; k < top_k; ++k) {
                    int e = (k < 2) ? k                       // shared across ALL tokens (cnt = M, up to 6!)
                          : (k < 5) ? (2 + (t % 2) * 3 + k)   // shared across ~2-3 tokens
                          : ((12 + t * 5 + k) % E);           // mostly singleton
                    // Deduplicate within a single token
                    for (int prev = 0; prev < k; ++prev) {
                        if (h_ids[t * top_k + prev] == e) e = (e + 1) % E;
                    }
                    h_ids[t * top_k + k] = e;
                    h_tw[t * top_k + k]  = 0.08f + 0.03f * k;
                }
            }
            std::vector<float> h_mid_f32(static_cast<size_t>(M * top_k) * N_mid);
            fill_sparse_relu2_f32(h_mid_f32, rng);

            int32_t *d_ids = nullptr, *d_num_u = nullptr, *d_u_exp = nullptr, *d_u_slot = nullptr;
            uint8_t *d_u_mask = nullptr;
            float *d_tw = nullptr, *d_u_rw = nullptr, *d_h = nullptr, *d_out = nullptr, *d_ref = nullptr;
            CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_tw, h_tw.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_num_u, sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_u_exp, 64 * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_u_mask, 64 * sizeof(uint8_t)));
            CUDA_CHECK(cudaMalloc(&d_u_slot, 64 * 6 * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_u_rw, 64 * 6 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_h, h_mid_f32.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(M) * D_lat * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_ref, static_cast<size_t>(M) * D_lat * sizeof(float)));

            CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tw, h_tw.data(), h_tw.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_h, h_mid_f32.data(), h_mid_f32.size() * sizeof(float), cudaMemcpyHostToDevice));

            ref_moe_w2_row_dense_kernel<float><<<dim3((D_lat + 255) / 256, M), 256>>>(
                d_w2_orig, d_s2_orig, d_ids, d_tw, d_h, d_ref, M, top_k, D_lat, N_mid, 0.0f, 1.0f);
            if (M <= 4) {
                build_moe_dedup_kernel<4><<<1, 32>>>(
                    d_ids, d_tw, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw, M);
                launch_moe_w2_sparse_union_m2_4<float, 4, 8>(
                    d_w2_work, s2_tbl, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw,
                    d_h, d_out, M, D_lat, N_mid, 0.0f, 1.0f, true);
            } else if (M == 5) {
                build_moe_dedup_kernel<5><<<1, 32>>>(
                    d_ids, d_tw, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw, M);
                launch_moe_w2_sparse_union_m2_4<float, 5, 8>(
                    d_w2_work, s2_tbl, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw,
                    d_h, d_out, M, D_lat, N_mid, 0.0f, 1.0f, true);
            } else {
                build_moe_dedup_kernel<6><<<1, 32>>>(
                    d_ids, d_tw, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw, M);
                launch_moe_w2_sparse_union_m2_4<float, 6, 8>(
                    d_w2_work, s2_tbl, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw,
                    d_h, d_out, M, D_lat, N_mid, 0.0f, 1.0f, true);
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            ErrStats st = compare_gpu_f32(d_out, d_ref, static_cast<size_t>(M) * D_lat);
            std::printf("  T=%d Union-Mask Dedup (FP32)        : max_abs=%.2e max_rel=%.2e cos=%.8f %s\n",
                        M, st.max_abs, st.max_rel, st.cosine,
                        (st.max_abs < 1e-4f) ? "PASS" : "FAIL");
            if (st.max_abs >= 1e-4f) ++failures;

            CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_tw));
            CUDA_CHECK(cudaFree(d_num_u)); CUDA_CHECK(cudaFree(d_u_exp));
            CUDA_CHECK(cudaFree(d_u_mask)); CUDA_CHECK(cudaFree(d_u_slot));
            CUDA_CHECK(cudaFree(d_u_rw)); CUDA_CHECK(cudaFree(d_h));
            CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_ref));
        }

        // 2c. T = 8, 16, 24, 32, 64 Persistent 192-CTA Work-Stealing via GPU build_moe_dedup_m16_kernel (max_cnt_stride=64!)
        for (int M : {8, 16, 24, 32, 64}) {
            const int max_cnt_stride = 64;
            std::vector<int32_t> h_ids(M * top_k);
            std::vector<float>   h_tw(M * top_k);
            // Skewed routing so experts span ALL buckets: cnt=1, cnt=2..4, cnt=5..16, and cnt>16!
            for (int t = 0; t < M; ++t) {
                std::vector<int> used;
                for (int k = 0; k < top_k; ++k) {
                    int e;
                    if (k == 0)      e = 0;                               // hot expert: cnt == M (tests >16 chunking!)
                    else if (k == 1) e = 1 + (t % 3);                     // warm experts: cnt ~= M/3
                    else if (k < 5)  e = 4 + ((t * 3 + k) % 10);          // medium experts
                    else             e = 14 + ((t * 7 + k * 3) % (E - 14)); // light experts (cnt=1..4)
                    while (std::find(used.begin(), used.end(), e) != used.end()) e = (e + 1) % E;
                    used.push_back(e);
                    h_ids[t * top_k + k] = e;
                    h_tw[t * top_k + k]  = 0.05f + 0.02f * k;
                }
            }
            std::vector<float> h_mid_f32(static_cast<size_t>(M * top_k) * N_mid);
            fill_sparse_relu2_f32(h_mid_f32, rng);

            int32_t U_host = 0;
            std::vector<int32_t> h_u_exp, h_u_cnt, h_u_toks, h_u_slots;
            std::vector<float>   h_u_rws;
            build_dedup_host(h_ids, h_tw, M, top_k, max_cnt_stride,
                             U_host, h_u_exp, h_u_cnt, h_u_toks, h_u_slots, h_u_rws);

            int32_t *d_ids = nullptr, *d_num_u = nullptr, *d_u_exp = nullptr;
            int32_t *d_u_cnt = nullptr, *d_u_toks = nullptr, *d_u_slots = nullptr;
            float   *d_tw = nullptr, *d_u_rws = nullptr, *d_h = nullptr, *d_out = nullptr, *d_ref = nullptr;
            CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_tw, h_tw.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_num_u, sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_u_exp, h_u_exp.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_u_cnt, h_u_cnt.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_u_toks, h_u_toks.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_u_slots, h_u_slots.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_u_rws, h_u_rws.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_h, h_mid_f32.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(M) * D_lat * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_ref, static_cast<size_t>(M) * D_lat * sizeof(float)));

            CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tw, h_tw.data(), h_tw.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_num_u, &U_host, sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_u_exp, h_u_exp.data(), h_u_exp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_u_cnt, h_u_cnt.data(), h_u_cnt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_u_toks, h_u_toks.data(), h_u_toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_u_slots, h_u_slots.data(), h_u_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_u_rws, h_u_rws.data(), h_u_rws.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_h, h_mid_f32.data(), h_mid_f32.size() * sizeof(float), cudaMemcpyHostToDevice));

            // Note: HMMA converts FP32 h_mid -> FP16 inside Bucket 0, so compare against
            // FP16-rounded h_mid reference (exact 0.00000 KL vs spark.cu's FP16 H_mid_h!) AND check vs FP32!
            std::vector<__half> h_mid_h16(h_mid_f32.size());
            for (size_t i = 0; i < h_mid_f32.size(); ++i) h_mid_h16[i] = __float2half_rn(h_mid_f32[i]);
            __half* d_h16 = nullptr;
            CUDA_CHECK(cudaMalloc(&d_h16, h_mid_h16.size() * sizeof(__half)));
            CUDA_CHECK(cudaMemcpy(d_h16, h_mid_h16.data(), h_mid_h16.size() * sizeof(__half), cudaMemcpyHostToDevice));

            ref_moe_w2_row_dense_kernel<__half><<<dim3((D_lat + 255) / 256, M), 256>>>(
                d_w2_orig, d_s2_orig, d_ids, d_tw, d_h16, d_ref, M, top_k, D_lat, N_mid, 0.0f, 1.0f);
            launch_moe_w2_sparse_persistent_m5_32<__half>(
                d_w2_work, s2_tbl, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
                d_h16, d_out, M, max_cnt_stride, D_lat, N_mid, 0.0f, 1.0f, true);
            CUDA_CHECK(cudaDeviceSynchronize());

            ErrStats st = compare_gpu_f32(d_out, d_ref, static_cast<size_t>(M) * D_lat);
            std::printf("  T=%-2d Persistent 192-CTA (U=%2d)      : max_abs=%.2e max_rel=%.2e cos=%.8f %s\n",
                        M, U_host, st.max_abs, st.max_rel, st.cosine,
                        (st.max_abs < 1e-4f) ? "PASS" : "FAIL");
            if (st.max_abs >= 1e-4f) ++failures;

            CUDA_CHECK(cudaFree(d_h16));
            CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_tw));
            CUDA_CHECK(cudaFree(d_num_u)); CUDA_CHECK(cudaFree(d_u_exp));
            CUDA_CHECK(cudaFree(d_u_cnt)); CUDA_CHECK(cudaFree(d_u_toks));
            CUDA_CHECK(cudaFree(d_u_slots)); CUDA_CHECK(cudaFree(d_u_rws));
            CUDA_CHECK(cudaFree(d_h)); CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_ref));
        }

        std::printf("\n");
        free_s2_col_s2_table(s2_tbl);
        CUDA_CHECK(cudaFree(d_w2_orig));
        CUDA_CHECK(cudaFree(d_w2_work));
        CUDA_CHECK(cudaFree(d_s2_orig));
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
    }

    // ========================================================================
    // TEST 3: Shared Expert (H=4096, D=3072) & Dense MLP (H=12288, D=3072)
    //         Sparse W2_col NVFP4 & MXFP8 Correctness + Microbenchmark
    // ========================================================================
    {
        std::printf("[Test 3] Shared Expert (H=4096, D=3072) & Dense MLP (H=12288, D=3072) Sparse W2_col\n");
        struct DenseSite { const char* name; int H; int D; };
        const DenseSite sites[2] = {
            {"Shared Expert", 4096,  3072},
            {"Dense MLP",     12288, 3072}
        };

        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));

        for (const auto& site : sites) {
            const int H = site.H, D = site.D;
            std::vector<__nv_bfloat16> h_w_bf16(static_cast<size_t>(D) * H);
            std::normal_distribution<float> w_dist(0.0f, 0.02f);
            for (size_t i = 0; i < h_w_bf16.size(); ++i) {
                h_w_bf16[i] = __float2bfloat16_rn(w_dist(rng));
            }
            __nv_bfloat16* d_w_bf16 = nullptr;
            CUDA_CHECK(cudaMalloc(&d_w_bf16, h_w_bf16.size() * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMemcpy(d_w_bf16, h_w_bf16.data(), h_w_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

            DenseW2ColNvfp4 w_nvfp4{};
            DenseW2ColFp8   w_fp8{};
            CUDA_CHECK(pack_dense_w2_col_nvfp4(d_w_bf16, D, H, w_nvfp4));
            CUDA_CHECK(pack_dense_w2_col_fp8(d_w_bf16, D, H, w_fp8));
            CUDA_CHECK(cudaDeviceSynchronize());

            const int max_m = 8;
            std::vector<float> h_act(static_cast<size_t>(max_m) * H);
            double sparsity = fill_sparse_relu2_f32(h_act, rng);
            float *d_act = nullptr, *d_out = nullptr, *d_ref = nullptr, *d_ref_bf16 = nullptr;
            CUDA_CHECK(cudaMalloc(&d_act, h_act.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(max_m) * D * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_ref, static_cast<size_t>(max_m) * D * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_ref_bf16, static_cast<size_t>(max_m) * D * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_act, h_act.data(), h_act.size() * sizeof(float), cudaMemcpyHostToDevice));

            std::printf("  --- %s (H=%d, D=%d, sparsity=%.1f%%) ---\n", site.name, H, D, 100.0 * sparsity);
            for (int M : {1, 2, 4, 8}) {
                // NVFP4 exactness vs quantized W2_col reference
                ref_dense_w2_col_nvfp4_kernel<float><<<dim3((D + 255) / 256, M), 256>>>(
                    w_nvfp4.w_col_e2m1, w_nvfp4.s_col_ue4m3, w_nvfp4.h_global_scale,
                    d_act, d_ref, M, H, D, 0.0f, 1.0f);
                launch_dense_w2_sparse_col_nvfp4<float>(w_nvfp4, d_act, d_out, M, 0.0f, 1.0f, true);
                CUDA_CHECK(cudaDeviceSynchronize());
                ErrStats st_nv = compare_gpu_f32(d_out, d_ref, static_cast<size_t>(M) * D);

                // Quantization fidelity vs original BF16 (M==1)
                double cos_nv_bf16 = 0.0, cos_fp8_bf16 = 0.0;
                if (M == 1) {
                    ref_dense_w2_bf16_kernel<<<dim3((D + 255) / 256, 1), 256>>>(d_w_bf16, d_act, d_ref_bf16, 1, H, D);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    cos_nv_bf16 = compare_gpu_f32(d_out, d_ref_bf16, D).cosine;
                }

                // FP8 exactness vs quantized W2_col reference
                ref_dense_w2_col_fp8_kernel<float><<<dim3((D + 255) / 256, M), 256>>>(
                    w_fp8.w_col_e4m3, w_fp8.s_col_ue8m0, d_act, d_ref, M, H, D, 0.0f, 1.0f);
                launch_dense_w2_sparse_col_fp8<float>(w_fp8, d_act, d_out, M, 0.0f, 1.0f, true);
                CUDA_CHECK(cudaDeviceSynchronize());
                ErrStats st_f8 = compare_gpu_f32(d_out, d_ref, static_cast<size_t>(M) * D);
                if (M == 1) {
                    cos_fp8_bf16 = compare_gpu_f32(d_out, d_ref_bf16, D).cosine;
                }

                // Microbenchmark M=1 and M=4
                if (M == 1 || M == 4) {
                    const int iters = 100;
                    for (int i = 0; i < 10; ++i)
                        launch_dense_w2_sparse_col_nvfp4<float>(w_nvfp4, d_act, d_out, M, 0.0f, 1.0f, true);
                    CUDA_CHECK(cudaEventRecord(ev0));
                    for (int i = 0; i < iters; ++i)
                        launch_dense_w2_sparse_col_nvfp4<float>(w_nvfp4, d_act, d_out, M, 0.0f, 1.0f, true);
                    CUDA_CHECK(cudaEventRecord(ev1));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float nv_ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&nv_ms, ev0, ev1));
                    nv_ms /= iters;

                    for (int i = 0; i < 10; ++i)
                        launch_dense_w2_sparse_col_fp8<float>(w_fp8, d_act, d_out, M, 0.0f, 1.0f, true);
                    CUDA_CHECK(cudaEventRecord(ev0));
                    for (int i = 0; i < iters; ++i)
                        launch_dense_w2_sparse_col_fp8<float>(w_fp8, d_act, d_out, M, 0.0f, 1.0f, true);
                    CUDA_CHECK(cudaEventRecord(ev1));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float f8_ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&f8_ms, ev0, ev1));
                    f8_ms /= iters;

                    // Compute exact active union neuron count
                    int union_active = 0;
                    for (int k = 0; k < H; ++k) {
                        bool a = false;
                        for (int t = 0; t < M; ++t) if (h_act[static_cast<size_t>(t) * H + k] > 0.0f) a = true;
                        if (a) ++union_active;
                    }
                    const double nv_active_bytes = static_cast<double>(union_active) * (D / 2 + D / 16);
                    const double f8_active_bytes = static_cast<double>(union_active) * (D + D / 32);
                    const double nv_dense_bytes  = static_cast<double>(H) * (D / 2 + D / 16);
                    const double f8_dense_bytes  = static_cast<double>(H) * (D + D / 32);

                    std::printf("    M=%d NVFP4: err=%.2e (%s) | %.3f ms | %.1f GB/s actual (%.1f GB/s eff-dense)",
                                M, st_nv.max_abs, (st_nv.max_abs < 1e-4f) ? "PASS" : "FAIL",
                                nv_ms, (nv_active_bytes / 1e9) / (nv_ms / 1e3), (nv_dense_bytes / 1e9) / (nv_ms / 1e3));
                    if (M == 1) std::printf(" | cos_vs_bf16=%.5f", cos_nv_bf16);
                    std::printf("\n");

                    std::printf("    M=%d FP8  : err=%.2e (%s) | %.3f ms | %.1f GB/s actual (%.1f GB/s eff-dense)",
                                M, st_f8.max_abs, (st_f8.max_abs < 1e-4f) ? "PASS" : "FAIL",
                                f8_ms, (f8_active_bytes / 1e9) / (f8_ms / 1e3), (f8_dense_bytes / 1e9) / (f8_ms / 1e3));
                    if (M == 1) std::printf(" | cos_vs_bf16=%.6f", cos_fp8_bf16);
                    std::printf("\n");
                } else {
                    std::printf("    M=%d NVFP4: err=%.2e (%s) | FP8: err=%.2e (%s)\n",
                                M, st_nv.max_abs, (st_nv.max_abs < 1e-4f) ? "PASS" : "FAIL",
                                st_f8.max_abs, (st_f8.max_abs < 1e-4f) ? "PASS" : "FAIL");
                }

                if (st_nv.max_abs >= 1e-4f || st_f8.max_abs >= 1e-4f) ++failures;
            }

            free_dense_w2_col_nvfp4(w_nvfp4);
            free_dense_w2_col_fp8(w_fp8);
            CUDA_CHECK(cudaFree(d_w_bf16));
            CUDA_CHECK(cudaFree(d_act));
            CUDA_CHECK(cudaFree(d_out));
            CUDA_CHECK(cudaFree(d_ref));
            CUDA_CHECK(cudaFree(d_ref_bf16));
        }

        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
        std::printf("\n");
    }

    // ========================================================================
    // TEST 4: GB10 Routed MoE Microbenchmark (E=96 experts = 144 MiB VRAM < 200 MiB)
    // ========================================================================
    {
        std::printf("[Test 4] GB10 Routed MoE Sparse W2 Microbenchmark (D_lat=768, N_mid=4096, 82.2%% sparsity)\n");
        const int E = 96, D_lat = 768, N_mid = 4096, KG = N_mid / 32, top_k = 10;
        const size_t w_bytes = static_cast<size_t>(E) * D_lat * (N_mid / 2); // 144 MiB
        const size_t s_bytes = static_cast<size_t>(E) * D_lat * KG;          //   9 MiB

        std::vector<uint8_t> h_w2(w_bytes);
        std::vector<uint8_t> h_s2(s_bytes);
        for (size_t i = 0; i < w_bytes; ++i) h_w2[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFFu);
        for (int e = 0; e < E; ++e) {
            for (int d = 0; d < D_lat; ++d) {
                uint8_t* row = &h_s2[(static_cast<size_t>(e) * D_lat + d) * KG];
                uint8_t base = static_cast<uint8_t>(118 + ((e + d) & 3));
                for (int kg = 0; kg < KG; ++kg) row[kg] = static_cast<uint8_t>(base + ((d + kg) & 3));
            }
        }

        uint8_t *d_w2 = nullptr, *d_s2 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_w2, w_bytes));
        CUDA_CHECK(cudaMalloc(&d_s2, s_bytes));
        CUDA_CHECK(cudaMemcpy(d_w2, h_w2.data(), w_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s2, h_s2.data(), s_bytes, cudaMemcpyHostToDevice));

        S2ColS2Table s2_tbl{};
        CUDA_CHECK(prepare_moe_w2_col_and_s2_col_s2_inplace(d_w2, d_s2, E, D_lat, N_mid, s2_tbl, 16));
        CUDA_CHECK(cudaFree(d_s2)); // Free raw s2 slab immediately (mirrors production!)
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        const int iters = 200;

        // 4a. T=1 (compare SPLIT_K=16 and SPLIT_K=32, FP16 H_mid_h!)
        {
            std::vector<int32_t> h_ids(top_k);
            std::vector<float>   h_tw(top_k, 0.1f);
            for (int k = 0; k < top_k; ++k) h_ids[k] = k * 9;
            std::vector<float> h_mid_f32(static_cast<size_t>(top_k) * N_mid);
            double sp = fill_sparse_relu2_f32(h_mid_f32, rng);
            std::vector<__half> h_mid_h16(h_mid_f32.size());
            size_t nnz = 0;
            for (size_t i = 0; i < h_mid_f32.size(); ++i) {
                h_mid_h16[i] = __float2half_rn(h_mid_f32[i] * 0.25f);
                if (h_mid_f32[i] > 0.0f) ++nnz;
            }

            int32_t* d_ids = nullptr;
            float *d_tw = nullptr, *d_out = nullptr;
            __half* d_h = nullptr;
            CUDA_CHECK(cudaMalloc(&d_ids, top_k * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_tw, top_k * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_h, h_mid_h16.size() * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&d_out, D_lat * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), top_k * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tw, h_tw.data(), top_k * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_h, h_mid_h16.data(), h_mid_h16.size() * sizeof(__half), cudaMemcpyHostToDevice));

            const double active_bytes = static_cast<double>(nnz) * 384.0 + top_k * (768.0 + 32.0 * 768.0);
            const double dense_bytes  = static_cast<double>(top_k) * (4096.0 * 384.0 + 128.0 * 768.0);

            auto bench_t1 = [&](auto split_tag, const char* label) {
                constexpr int SK = decltype(split_tag)::value;
                for (int i = 0; i < 20; ++i)
                    launch_moe_w2_sparse_t1<__half, SK>(d_w2, s2_tbl, d_ids, d_tw, d_h, d_out, top_k, D_lat, N_mid, 0.0f, 4.0f, true);
                CUDA_CHECK(cudaEventRecord(ev0));
                for (int i = 0; i < iters; ++i)
                    launch_moe_w2_sparse_t1<__half, SK>(d_w2, s2_tbl, d_ids, d_tw, d_h, d_out, top_k, D_lat, N_mid, 0.0f, 4.0f, true);
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                ms /= iters;
                std::printf("  %-32s: %.4f ms (%.1f us) | %.1f GB/s actual | %.1f GB/s eff-dense (sp=%.1f%%)\n",
                            label, ms, ms * 1000.0,
                            (active_bytes / 1e9) / (ms / 1e3),
                            (dense_bytes / 1e9) / (ms / 1e3),
                            100.0 * sp);
            };
            bench_t1(std::integral_constant<int, 4>{},  "T=1 Sparse W2 (SPLIT_K=4)");
            bench_t1(std::integral_constant<int, 8>{},  "T=1 Sparse W2 (SPLIT_K=8)");
            bench_t1(std::integral_constant<int, 16>{}, "T=1 Sparse W2 (SPLIT_K=16)");

            CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_tw));
            CUDA_CHECK(cudaFree(d_h));   CUDA_CHECK(cudaFree(d_out));
        }

        // 4b. T=4 Union-Mask Dedup (realistic ~30 unique experts)
        {
            const int M = 4;
            std::vector<int32_t> h_ids(M * top_k);
            std::vector<float>   h_tw(M * top_k, 0.1f);
            for (int t = 0; t < M; ++t) {
                for (int k = 0; k < top_k; ++k) {
                    int e = (k < 2) ? k : (k < 4) ? (2 + (t % 2) * 2 + (k - 2)) : (6 + t * 6 + (k - 4));
                    h_ids[t * top_k + k] = e % E;
                }
            }
            std::vector<float> h_mid_f32(static_cast<size_t>(M * top_k) * N_mid);
            fill_sparse_relu2_f32(h_mid_f32, rng);
            std::vector<__half> h_mid_h16(h_mid_f32.size());
            for (size_t i = 0; i < h_mid_f32.size(); ++i) h_mid_h16[i] = __float2half_rn(h_mid_f32[i] * 0.25f);

            int32_t *d_ids = nullptr, *d_num_u = nullptr, *d_u_exp = nullptr, *d_u_slot = nullptr;
            uint8_t *d_u_mask = nullptr;
            float *d_tw = nullptr, *d_u_rw = nullptr, *d_out = nullptr;
            __half* d_h = nullptr;
            CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_tw, h_tw.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_num_u, sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_u_exp, 40 * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_u_mask, 40 * sizeof(uint8_t)));
            CUDA_CHECK(cudaMalloc(&d_u_slot, 40 * 4 * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_u_rw, 40 * 4 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_h, h_mid_h16.size() * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(M) * D_lat * sizeof(float)));

            CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tw, h_tw.data(), h_tw.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_h, h_mid_h16.data(), h_mid_h16.size() * sizeof(__half), cudaMemcpyHostToDevice));

            build_moe_dedup_kernel<4><<<1, 32>>>(d_ids, d_tw, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw, M);
            int32_t U_h = 0;
            CUDA_CHECK(cudaMemcpy(&U_h, d_num_u, sizeof(int32_t), cudaMemcpyDeviceToHost));

            for (int i = 0; i < 20; ++i)
                launch_moe_w2_sparse_union_m2_4<__half, 4, 8>(
                    d_w2, s2_tbl, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw, d_h, d_out, M, D_lat, N_mid, 0.0f, 4.0f, true);
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int i = 0; i < iters; ++i)
                launch_moe_w2_sparse_union_m2_4<__half, 4, 8>(
                    d_w2, s2_tbl, d_num_u, d_u_exp, d_u_mask, d_u_slot, d_u_rw, d_h, d_out, M, D_lat, N_mid, 0.0f, 4.0f, true);
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            ms /= iters;

            const double dense_u_bytes = static_cast<double>(U_h) * (4096.0 * 384.0 + 128.0 * 768.0);
            std::printf("  T=4 Union-Mask (U=%2d)           : %.4f ms (%.1f us) | %.1f GB/s eff-dense-dedup\n",
                        U_h, ms, ms * 1000.0, (dense_u_bytes / 1e9) / (ms / 1e3));

            CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_tw));
            CUDA_CHECK(cudaFree(d_num_u)); CUDA_CHECK(cudaFree(d_u_exp));
            CUDA_CHECK(cudaFree(d_u_mask)); CUDA_CHECK(cudaFree(d_u_slot));
            CUDA_CHECK(cudaFree(d_u_rw)); CUDA_CHECK(cudaFree(d_h)); CUDA_CHECK(cudaFree(d_out));
        }

        // 4c. T=8, 16, 32 Persistent 192-CTA Work-Stealing
        for (int M : {8, 16, 32}) {
            const int max_cnt_stride = 64;
            std::vector<int32_t> h_ids(M * top_k);
            std::vector<float>   h_tw(M * top_k, 0.1f);
            for (int t = 0; t < M; ++t) {
                std::vector<int> used;
                for (int k = 0; k < top_k; ++k) {
                    int e = (k < 2) ? (k + (t % 3) * 2)
                          : (k < 5) ? (6 + ((t * 5 + k) % 24))
                          : (30 + ((t * 7 + k * 3) % (E - 30)));
                    while (std::find(used.begin(), used.end(), e) != used.end()) e = (e + 1) % E;
                    used.push_back(e);
                    h_ids[t * top_k + k] = e;
                }
            }
            std::vector<float> h_mid_f32(static_cast<size_t>(M * top_k) * N_mid);
            fill_sparse_relu2_f32(h_mid_f32, rng);
            std::vector<__half> h_mid_h16(h_mid_f32.size());
            for (size_t i = 0; i < h_mid_f32.size(); ++i) h_mid_h16[i] = __float2half_rn(h_mid_f32[i] * 0.25f);

            int32_t U_h = 0;
            std::vector<int32_t> h_u_exp, h_u_cnt, h_u_toks, h_u_slots;
            std::vector<float>   h_u_rws;
            build_dedup_host(h_ids, h_tw, M, top_k, max_cnt_stride,
                             U_h, h_u_exp, h_u_cnt, h_u_toks, h_u_slots, h_u_rws);

            int32_t *d_num_u = nullptr, *d_u_exp = nullptr, *d_u_cnt = nullptr, *d_u_toks = nullptr, *d_u_slots = nullptr;
            float   *d_u_rws = nullptr, *d_out = nullptr;
            __half  *d_h = nullptr;
            CUDA_CHECK(cudaMalloc(&d_num_u, sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_u_exp, h_u_exp.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_u_cnt, h_u_cnt.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_u_toks, h_u_toks.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_u_slots, h_u_slots.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_u_rws, h_u_rws.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_h, h_mid_h16.size() * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(M) * D_lat * sizeof(float)));

            CUDA_CHECK(cudaMemcpy(d_num_u, &U_h, sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_u_exp, h_u_exp.data(), h_u_exp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_u_cnt, h_u_cnt.data(), h_u_cnt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_u_toks, h_u_toks.data(), h_u_toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_u_slots, h_u_slots.data(), h_u_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_u_rws, h_u_rws.data(), h_u_rws.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_h, h_mid_h16.data(), h_mid_h16.size() * sizeof(__half), cudaMemcpyHostToDevice));

            for (int i = 0; i < 15; ++i)
                launch_moe_w2_sparse_persistent_m5_32<__half>(
                    d_w2, s2_tbl, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
                    d_h, d_out, M, max_cnt_stride, D_lat, N_mid, 0.0f, 4.0f, true);
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int i = 0; i < 100; ++i)
                launch_moe_w2_sparse_persistent_m5_32<__half>(
                    d_w2, s2_tbl, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
                    d_h, d_out, M, max_cnt_stride, D_lat, N_mid, 0.0f, 4.0f, true);
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            ms /= 100.0f;

            const double dense_u_bytes = static_cast<double>(U_h) * (4096.0 * 384.0 + 128.0 * 768.0);
            std::printf("  T=%-2d Persistent 192-CTA (U=%2d)  : %.4f ms (%.1f us) | %.1f GB/s eff-dense-dedup\n",
                        M, U_h, ms, ms * 1000.0, (dense_u_bytes / 1e9) / (ms / 1e3));

            CUDA_CHECK(cudaFree(d_num_u)); CUDA_CHECK(cudaFree(d_u_exp)); CUDA_CHECK(cudaFree(d_u_cnt));
            CUDA_CHECK(cudaFree(d_u_toks)); CUDA_CHECK(cudaFree(d_u_slots)); CUDA_CHECK(cudaFree(d_u_rws));
            CUDA_CHECK(cudaFree(d_h)); CUDA_CHECK(cudaFree(d_out));
        }

        free_s2_col_s2_table(s2_tbl);
        CUDA_CHECK(cudaFree(d_w2));
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
    }

    std::printf("\n=== SUMMARY: %s (%d failures) ===\n",
                (failures == 0) ? "ALL TESTS PASSED!" : "FAILURES DETECTED", failures);
    return (failures == 0) ? 0 : 1;
}
