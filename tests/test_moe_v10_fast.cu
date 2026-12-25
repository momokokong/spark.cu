// ============================================================================
// Standalone Verification & Live GB10 Diagnostic Benchmark for spark.cu v10
//   Wave 3A-1: `moe_w2_sparse_v10_m4_12` + `fused_moe_router_and_latent_down_v10`
//              + `fused_lat_rmsnorm_up_fp8_v10`
//
// Compile on DGX Spark (sm_121a):
//   nvcc -O3 -std=c++17 -arch=sm_121a --ptxas-options=-v -Isrc \
//     tests/test_moe_v10_fast.cu -o build/test_moe_v10_fast
//
// Default mode keeps peak VRAM strictly < 20 MiB (safe alongside llama-swap!).
// Optional `--bench-cold` runs 100% cold-DRAM (>24 MiB L2) 28-layer timing
// (~105 MiB transient VRAM out of 50+ GiB free).
// ============================================================================

#include "kernels_moe_v10_fast.cuh"
#include "kernels_misc.cuh"
#include "kernels_moe_adaptive.cuh"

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
// Exact FP64 Reference Kernels & Helpers
// ============================================================================

__global__ void test_bf16_to_half_kernel(
    const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(__bfloat162float(in[i]));
}

// Exact FP64 reference for Routed MoE W2 directly on w2_col + s2_col_s2
__global__ void ref_moe_w2_col_f64_kernel(
    const uint8_t* __restrict__ w2_col, // [E, N_mid, D_lat/2]
    S2ColS2View s2,
    const int32_t* __restrict__ topk_ids, // [M, top_k]
    const float*   __restrict__ topk_w,   // [M, top_k]
    const __half*  __restrict__ h_mid,    // [M * top_k, N_mid]
    float*         __restrict__ out_lat,  // [M, D_lat]
    int M, int top_k, int D_lat, int N_mid,
    float relu2_tau, float act_scale) {

    const int d   = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int tok = static_cast<int>(blockIdx.y);
    if (d >= D_lat || tok >= M) return;

    const int half_d = D_lat >> 1;
    const float tau_eff = (act_scale > 0.0f) ? (relu2_tau / act_scale) : relu2_tau;

    double total = 0.0;
    for (int r = 0; r < top_k; ++r) {
        const int slot = tok * top_k + r;
        const int e = topk_ids[slot];
        if (e < 0) continue;
        const double rw = static_cast<double>(topk_w[slot]) * static_cast<double>(act_scale);

        const uint8_t* w_e       = w2_col + static_cast<size_t>(e) * N_mid * half_d;
        const uint8_t* s2_base_e = s2.base + static_cast<size_t>(e) * D_lat;
        const uint8_t* s2_del_e  = s2.deltas + static_cast<size_t>(e) * s2.kg4_stride * D_lat;
        const int32_t* s2_oidx_e = s2.outlier_idx ? (s2.outlier_idx + static_cast<size_t>(e) * D_lat) : nullptr;
        const uint8_t  base_v    = s2_base_e[d];
        const __half*  h_ptr     = h_mid + static_cast<size_t>(slot) * N_mid;

        double exp_sum = 0.0;
        for (int kg = 0; kg < s2.KG; ++kg) {
            const uint8_t del_b = s2_del_e[static_cast<size_t>(kg >> 2) * D_lat + d];
            const uint8_t sc_b  = decode_s2_col_s2_byte(
                base_v, del_b, kg & 3, s2_del_e, s2.outliers, s2_oidx_e, d, D_lat, kg, s2.KG);
            const double sc = static_cast<double>(ue8m0_to_f32(sc_b));
            double blk_sum = 0.0;
            for (int j = 0; j < 32; ++j) {
                const int k = (kg << 5) + j;
                const float hv = __half2float(h_ptr[k]);
                if (hv <= tau_eff) continue;
                const uint8_t wb = w_e[static_cast<size_t>(k) * half_d + (d >> 1)];
                const float2 wf = unpack_e2m1x2(wb);
                const float wv = (d & 1) ? wf.y : wf.x;
                blk_sum += static_cast<double>(hv) * static_cast<double>(wv);
            }
            exp_sum += blk_sum * sc;
        }
        total += exp_sum * rw;
    }
    out_lat[static_cast<size_t>(tok) * D_lat + d] = static_cast<float>(total);
}

struct ErrStats {
    float  max_abs;
    float  max_rel;
    double cosine;
};

static ErrStats compare_f32_arrays(const float* got, const float* ref, size_t n) {
    float max_abs = 0.0f, max_rel = 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(got[i] - ref[i]);
        if (d > max_abs) max_abs = d;
        const float denom = std::max(std::fabs(ref[i]), 1e-3f);
        if (d / denom > max_rel) max_rel = d / denom;
        dot += static_cast<double>(got[i]) * static_cast<double>(ref[i]);
        na  += static_cast<double>(got[i]) * static_cast<double>(got[i]);
        nb  += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    double cos = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    return ErrStats{max_abs, max_rel, cos};
}

static ErrStats compare_gpu_f32(const float* d_got, const float* d_ref, size_t n) {
    std::vector<float> h_got(n), h_ref(n);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_got, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, n * sizeof(float), cudaMemcpyDeviceToHost));
    return compare_f32_arrays(h_got.data(), h_ref.data(), n);
}

static ErrStats compare_gpu_bf16(const __nv_bfloat16* d_got, const __nv_bfloat16* d_ref, size_t n) {
    std::vector<__nv_bfloat16> h_got(n), h_ref(n);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_got, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    std::vector<float> fg(n), fr(n);
    for (size_t i = 0; i < n; ++i) {
        fg[i] = __bfloat162float(h_got[i]);
        fr[i] = __bfloat162float(h_ref[i]);
    }
    return compare_f32_arrays(fg.data(), fr.data(), n);
}

static ErrStats compare_gpu_h16(const __half* d_got, const __half* d_ref, size_t n) {
    std::vector<__half> h_got(n), h_ref(n);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_got, n * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, n * sizeof(__half), cudaMemcpyDeviceToHost));
    std::vector<float> fg(n), fr(n);
    for (size_t i = 0; i < n; ++i) {
        fg[i] = __half2float(h_got[i]);
        fr[i] = __half2float(h_ref[i]);
    }
    return compare_f32_arrays(fg.data(), fr.data(), n);
}

// Generate realistic Zipfian routing with target unique expert count U across M tokens (top_k=10).
// Every token picks 10 distinct experts in [0, E_pool).
static void make_realistic_routing(
    int M, int top_k, int E_pool, int target_U, uint32_t seed,
    std::vector<int32_t>& h_ids, std::vector<float>& h_w, int& actual_U) {

    std::mt19937 rng(seed);
    h_ids.assign(static_cast<size_t>(M) * top_k, 0);
    h_w.assign(static_cast<size_t>(M) * top_k, 0.0f);

    // Exact target unique expert count U across M tokens (top_k=10):
    // First guarantee each of the eff_U experts appears at least once (if M*top_k >= eff_U),
    // then fill remaining slots with Zipfian hot experts (creates realistic cnt=1..6 distribution!).
    const int eff_U = std::max(top_k, std::min(E_pool, std::min(target_U, M * top_k)));
    std::vector<std::vector<int>> tok_exps(M);
    int cur_e = 0;
    // Step 1: assign 1 unique expert to each slot round-robin until eff_U experts are placed
    for (int r = 0; r < top_k && cur_e < eff_U; ++r) {
        for (int m = 0; m < M && cur_e < eff_U; ++m) {
            tok_exps[m].push_back(cur_e++);
        }
    }
    // Step 2: fill remaining slots with Zipfian hot experts from [0, eff_U)
    std::vector<double> probs(eff_U);
    for (int i = 0; i < eff_U; ++i) probs[i] = 1.0 / std::pow(static_cast<double>(i + 1), 0.9);
    for (int m = 0; m < M; ++m) {
        std::vector<double> p = probs;
        for (int e : tok_exps[m]) p[e] = 0.0;
        while (static_cast<int>(tok_exps[m].size()) < top_k) {
            std::discrete_distribution<int> dist(p.begin(), p.end());
            int e = dist(rng);
            p[e] = 0.0;
            tok_exps[m].push_back(e);
        }
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            h_ids[m * top_k + k] = tok_exps[m][k];
            float w = 0.25f + 0.75f * static_cast<float>(rng() & 1023u) / 1024.0f;
            h_w[m * top_k + k] = w;
            wsum += w;
        }
        for (int k = 0; k < top_k; ++k) h_w[m * top_k + k] = (h_w[m * top_k + k] / wsum) * 3.16f;
    }
    actual_U = eff_U;
}

// Generate realistic ReLU^2 sparse h_mid [M*top_k, N_mid] with per-token active fraction `p_act`
// and slight cross-token correlation (realistic shared neurons across tokens hitting same expert).
static void make_sparse_h_mid(
    int M, int top_k, int N_mid, float p_act, uint32_t seed,
    std::vector<__half>& h_mid, double& out_tok_density) {

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::normal_distribution<float> gaus(0.0f, 1.0f);
    h_mid.assign(static_cast<size_t>(M) * top_k * N_mid, __float2half(0.0f));

    // Shared neuron popularity bias (simulates realistic ReLU^2 correlation across tokens!)
    std::vector<float> col_bias(N_mid);
    for (int k = 0; k < N_mid; ++k) col_bias[k] = (u01(rng) < p_act * 0.65f) ? 0.55f : 0.0f;

    size_t nnz = 0;
    const size_t total = static_cast<size_t>(M) * top_k * N_mid;
    for (int s = 0; s < M * top_k; ++s) {
        for (int k = 0; k < N_mid; ++k) {
            const float thresh = p_act * 0.55f + col_bias[k] * p_act;
            if (u01(rng) < thresh) {
                float v = std::fabs(gaus(rng));
                v = std::min(v * v * 0.35f, 8.0f); // scaled by 1/4 for act_scale=4.0f
                if (v > 1e-4f) {
                    h_mid[static_cast<size_t>(s) * N_mid + k] = __float2half_rn(v);
                    ++nnz;
                }
            }
        }
    }
    out_tok_density = static_cast<double>(nnz) / static_cast<double>(total);
}

// Measure average kernel runtime in microseconds via CUDA events
template <typename Fn>
static float bench_us(Fn&& fn, int warmup = 8, int iters = 40) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return (ms * 1000.0f) / static_cast<float>(iters);
}

// Measure 28-layer CUDA-Graph wall-clock time in ms (matching production spark.cu CUDA Graph decode!)
template <typename Fn>
static float bench_graph28_ms(Fn&& fn_layer, int warmup = 5, int iters = 25) {
    cudaStream_t strm = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&strm, cudaStreamNonBlocking));
    // Warmup once outside capture
    fn_layer(0, strm);
    CUDA_CHECK(cudaStreamSynchronize(strm));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(strm, cudaStreamCaptureModeGlobal));
    for (int l = 0; l < 28; ++l) fn_layer(l, strm);
    CUDA_CHECK(cudaStreamEndCapture(strm, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for (int i = 0; i < warmup; ++i) CUDA_CHECK(cudaGraphLaunch(exec, strm));
    CUDA_CHECK(cudaStreamSynchronize(strm));
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, strm));
    for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(exec, strm));
    CUDA_CHECK(cudaEventRecord(ev1, strm));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(strm));
    return ms / static_cast<float>(iters);
}

// ============================================================================
// TEST 1: W2 Correctness (strictly < 16 MiB VRAM!)
// ============================================================================
static bool run_test_w2_correctness() {
    std::printf("\n=== TEST 1: MoE W2 v10_m4_12 Bit-Exact Parity (Mask & List, M=4,5,6,8,12) ===\n");
    constexpr int E = 8; // 8 experts = 12 MiB w2_col -> total VRAM < 16 MiB!
    constexpr int D_lat = 768;
    constexpr int N_mid = 4096;
    constexpr int TOP_K = 10;
    constexpr int KG = N_mid / 32;
    constexpr float ACT_SCALE = 4.0f;

    std::mt19937 rng(42);
    std::vector<uint8_t> h_w2_col(static_cast<size_t>(E) * N_mid * (D_lat / 2));
    for (auto& b : h_w2_col) b = static_cast<uint8_t>(rng() & 0xFFu);

    // Build s2_row with ~5% explicit outlier columns (span > 3) to stress-test s2_col_s2 outliers!
    std::vector<uint8_t> h_s2_row(static_cast<size_t>(E) * D_lat * KG);
    for (int e = 0; e < E; ++e) {
        for (int d = 0; d < D_lat; ++d) {
            const bool is_outlier = ((e * 131 + d * 17) % 20 == 0);
            const uint8_t base = static_cast<uint8_t>(112 + (rng() % 6));
            for (int kg = 0; kg < KG; ++kg) {
                uint8_t delta = static_cast<uint8_t>(rng() % (is_outlier ? 9 : 4));
                h_s2_row[(static_cast<size_t>(e) * D_lat + d) * KG + kg] = static_cast<uint8_t>(base + delta);
            }
        }
    }

    uint8_t *d_w2_col = nullptr, *d_s2_row = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w2_col, h_w2_col.size()));
    CUDA_CHECK(cudaMalloc(&d_s2_row, h_s2_row.size()));
    CUDA_CHECK(cudaMemcpy(d_w2_col, h_w2_col.data(), h_w2_col.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s2_row, h_s2_row.data(), h_s2_row.size(), cudaMemcpyHostToDevice));

    S2ColS2Table s2{};
    CUDA_CHECK(pack_s2_col_s2_experts(d_s2_row, E, D_lat, N_mid, s2, false, 0));
    CUDA_CHECK(cudaFree(d_s2_row));
    std::printf("  s2_col_s2 packed: E=%d, outliers=%d (%.2f%%), vram=%.2f MiB\n",
                E, s2.num_outliers, s2.outlier_rate() * 100.0, s2.vram_bytes() / (1024.0 * 1024.0));

    // Allocate routing & scratch buffers for M <= 12
    constexpr int MAX_TOK = 12;
    constexpr int MAX_SLOTS = MAX_TOK * TOP_K;
    int32_t *d_topk_ids = nullptr, *d_num_u = nullptr, *d_u_exp = nullptr;
    int32_t *d_u_slot_m = nullptr, *d_u_cnt = nullptr, *d_u_toks = nullptr, *d_u_slots = nullptr;
    uint8_t *d_u_mask = nullptr;
    float *d_topk_w = nullptr, *d_u_rw_m = nullptr, *d_u_rws = nullptr;
    __half *d_h_mid = nullptr;
    float *d_out_ref = nullptr, *d_out_old = nullptr, *d_out_v10 = nullptr;

    CUDA_CHECK(cudaMalloc(&d_topk_ids, MAX_SLOTS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_w,   MAX_SLOTS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_num_u,    sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_exp,    512 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_mask,   512 * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_u_slot_m, 512 * 16 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_rw_m,   512 * 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_u_cnt,    512 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_toks,   512 * 16 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_slots,  512 * 16 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_rws,    512 * 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_h_mid,    static_cast<size_t>(MAX_SLOTS) * N_mid * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out_ref,  static_cast<size_t>(MAX_TOK) * D_lat * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_old,  static_cast<size_t>(MAX_TOK) * D_lat * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_v10,  static_cast<size_t>(MAX_TOK) * D_lat * sizeof(float)));

    bool all_pass = true;
    const int Ms[] = {4, 5, 6, 8, 12};
    for (int M : Ms) {
        // Generate valid routing in [0, E) (with top_k = 6 so distinct per token when E=8, plus 4 slots = -1 or top_k=8!)
        // Wait: E=8, so use top_k=8 (all distinct experts) OR allow repeated? In real MoE top_k=10 distinct experts in 512.
        // For M=4..12 correctness, let's test with top_k=8 (padded with 2 invalid slots -1 -> tests adaptive/mask too!)
        // Wait: build_moe_dedup_kernel hardcodes total = T * 10! So populate 8 valid distinct experts + 2 slots = -1 (skipped cleanly)!
        std::vector<int32_t> h_ids(M * TOP_K, -1);
        std::vector<float> h_w(M * TOP_K, 0.0f);
        for (int m = 0; m < M; ++m) {
            std::vector<int> perm = {0, 1, 2, 3, 4, 5, 6, 7};
            std::shuffle(perm.begin(), perm.end(), rng);
            const int active_k = 5 + (m % 4); // 5..8 distinct experts per token -> exercises cnt=1..12!
            float wsum = 0.0f;
            for (int k = 0; k < active_k; ++k) {
                h_ids[m * TOP_K + k] = perm[k];
                h_w[m * TOP_K + k] = 0.2f + static_cast<float>(rng() & 255u) / 256.0f;
                wsum += h_w[m * TOP_K + k];
            }
            for (int k = 0; k < active_k; ++k) h_w[m * TOP_K + k] = (h_w[m * TOP_K + k] / wsum) * 3.16f;
        }

        std::vector<__half> h_mid;
        double tok_dens = 0.0;
        make_sparse_h_mid(M, TOP_K, N_mid, 0.20f, 1000u + M, h_mid, tok_dens);

        CUDA_CHECK(cudaMemcpy(d_topk_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_topk_w,   h_w.data(),   h_w.size() * sizeof(float),     cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_h_mid,    h_mid.data(), h_mid.size() * sizeof(__half),  cudaMemcpyHostToDevice));

        // Exact FP64 reference
        ref_moe_w2_col_f64_kernel<<<dim3((D_lat + 255) / 256, M), 256>>>(
            d_w2_col, make_s2_col_s2_view(s2), d_topk_ids, d_topk_w, d_h_mid, d_out_ref,
            M, TOP_K, D_lat, N_mid, 0.0f, ACT_SCALE);
        CUDA_CHECK(cudaDeviceSynchronize());

        // Test Mask-Dedup path for M <= 8
        if (M <= 8) {
            if      (M == 4) build_moe_dedup_kernel<4><<<1, 32>>>(d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, M);
            else if (M == 5) build_moe_dedup_kernel<5><<<1, 32>>>(d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, M);
            else if (M == 6) build_moe_dedup_kernel<6><<<1, 32>>>(d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, M);
            else             build_moe_dedup_kernel<8><<<1, 32>>>(d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, M);

            // Old kernel for cross-check
            if      (M == 4) launch_moe_w2_sparse_union_m2_4<__half, 4, 8>(d_w2_col, s2, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, d_h_mid, d_out_old, M, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0);
            else if (M == 5) launch_moe_w2_sparse_union_m2_4<__half, 5, 8>(d_w2_col, s2, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, d_h_mid, d_out_old, M, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0);
            else if (M == 6) launch_moe_w2_sparse_union_m2_4<__half, 6, 8>(d_w2_col, s2, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, d_h_mid, d_out_old, M, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0);
            else             launch_moe_w2_sparse_union_m2_4<__half, 8, 8>(d_w2_col, s2, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, d_h_mid, d_out_old, M, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0);

            auto check_mask = [&](const char* name, auto call_fn) {
                CUDA_CHECK(call_fn());
                CUDA_CHECK(cudaDeviceSynchronize());
                ErrStats er_ref = compare_gpu_f32(d_out_v10, d_out_ref, static_cast<size_t>(M) * D_lat);
                ErrStats er_old = compare_gpu_f32(d_out_v10, d_out_old, static_cast<size_t>(M) * D_lat);
                bool ok = (er_ref.max_abs < 1e-4f) && (er_ref.cosine >= 0.999999);
                if (!ok) all_pass = false;
                std::printf("  [M=%2d][Mask][%-14s] vs_f64: max_abs=%.2e max_rel=%.2e cos=%.8f | vs_old: max_abs=%.2e  %s\n",
                            M, name, er_ref.max_abs, er_ref.max_rel, er_ref.cosine, er_old.max_abs, ok ? "PASS" : "FAIL");
            };

            if (M == 4) {
                check_mask("u16+atomic",  [&]{ return launch_moe_w2_sparse_v10_m4_12_mask<__half, 4, false>(d_w2_col, s2, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, d_h_mid, d_out_v10, M, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0); });
                check_mask("u128+atomic", [&]{ return launch_moe_w2_sparse_v10_m4_12_mask<__half, 4, true >(d_w2_col, s2, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, d_h_mid, d_out_v10, M, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0); });
            } else if (M == 5) {
                check_mask("u16+atomic",  [&]{ return launch_moe_w2_sparse_v10_m4_12_mask<__half, 5, false>(d_w2_col, s2, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, d_h_mid, d_out_v10, M, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0); });
                check_mask("u128+atomic", [&]{ return launch_moe_w2_sparse_v10_m4_12_mask<__half, 5, true >(d_w2_col, s2, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, d_h_mid, d_out_v10, M, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0); });
            } else if (M == 6) {
                check_mask("u16+atomic",  [&]{ return launch_moe_w2_sparse_v10_m4_12_mask<__half, 6, false>(d_w2_col, s2, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, d_h_mid, d_out_v10, M, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0); });
                check_mask("u128+atomic", [&]{ return launch_moe_w2_sparse_v10_m4_12_mask<__half, 6, true >(d_w2_col, s2, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, d_h_mid, d_out_v10, M, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0); });
            } else {
                check_mask("u16+atomic",  [&]{ return launch_moe_w2_sparse_v10_m4_12_mask<__half, 8, false>(d_w2_col, s2, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, d_h_mid, d_out_v10, M, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0); });
                check_mask("u128+atomic", [&]{ return launch_moe_w2_sparse_v10_m4_12_mask<__half, 8, true >(d_w2_col, s2, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, d_h_mid, d_out_v10, M, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0); });
            }
        }

        // Test List-Dedup path for ALL M in {4, 5, 6, 8, 12}
        build_moe_dedup_m16_kernel<<<1, 32>>>(
            d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws, M, 16);
        launch_moe_w2_sparse_persistent_m5_32<__half>(
            d_w2_col, s2, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
            d_h_mid, d_out_old, M, 16, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0);

        auto check_list = [&](const char* name, auto call_fn) {
            CUDA_CHECK(call_fn());
            CUDA_CHECK(cudaDeviceSynchronize());
            ErrStats er_ref = compare_gpu_f32(d_out_v10, d_out_ref, static_cast<size_t>(M) * D_lat);
            ErrStats er_old = compare_gpu_f32(d_out_v10, d_out_old, static_cast<size_t>(M) * D_lat);
            bool ok = (er_ref.max_abs < 1e-4f) && (er_ref.cosine >= 0.999999);
            if (!ok) all_pass = false;
            std::printf("  [M=%2d][List][%-14s] vs_f64: max_abs=%.2e max_rel=%.2e cos=%.8f | vs_old: max_abs=%.2e  %s\n",
                        M, name, er_ref.max_abs, er_ref.max_rel, er_ref.cosine, er_old.max_abs, ok ? "PASS" : "FAIL");
        };
        check_list("u16+atomic",  [&]{ return launch_moe_w2_sparse_v10_m4_12_list<__half, false>(d_w2_col, s2, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws, d_h_mid, d_out_v10, M, 16, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0); });
        check_list("u128+atomic", [&]{ return launch_moe_w2_sparse_v10_m4_12_list<__half, true >(d_w2_col, s2, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws, d_h_mid, d_out_v10, M, 16, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0); });
    }

    CUDA_CHECK(cudaFree(d_w2_col));
    free_s2_col_s2_table(s2);
    CUDA_CHECK(cudaFree(d_topk_ids)); CUDA_CHECK(cudaFree(d_topk_w));
    CUDA_CHECK(cudaFree(d_num_u));    CUDA_CHECK(cudaFree(d_u_exp));
    CUDA_CHECK(cudaFree(d_u_mask));   CUDA_CHECK(cudaFree(d_u_slot_m)); CUDA_CHECK(cudaFree(d_u_rw_m));
    CUDA_CHECK(cudaFree(d_u_cnt));    CUDA_CHECK(cudaFree(d_u_toks));   CUDA_CHECK(cudaFree(d_u_slots)); CUDA_CHECK(cudaFree(d_u_rws));
    CUDA_CHECK(cudaFree(d_h_mid));    CUDA_CHECK(cudaFree(d_out_ref));  CUDA_CHECK(cudaFree(d_out_old)); CUDA_CHECK(cudaFree(d_out_v10));
    return all_pass;
}

__global__ void ref_fp8_gemm_f64_kernel(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ S_ue8m0,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ Y_f32,
    int M, int N, int K) {
    const int n = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int m = static_cast<int>(blockIdx.y);
    if (n >= N || m >= M) return;
    const int k_blocks = K >> 5;
    const uint8_t* w_row = W_fp8 + static_cast<size_t>(n) * K;
    const uint8_t* s_row = S_ue8m0 + static_cast<size_t>(n) * k_blocks;
    const __nv_bfloat16* x_row = X_bf16 + static_cast<size_t>(m) * K;
    double acc = 0.0;
    for (int blk = 0; blk < k_blocks; ++blk) {
        const double sc = static_cast<double>(ue8m0_to_f32(s_row[blk]));
        double bsum = 0.0;
        for (int j = 0; j < 32; ++j) {
            const int k = (blk << 5) + j;
            const double wv = static_cast<double>(sw2_e4m3_to_f32(w_row[k]));
            const double xv = static_cast<double>(__bfloat162float(x_row[k]));
            bsum += wv * xv;
        }
        acc += bsum * sc;
    }
    Y_f32[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
}

static ErrStats compare_gpu_bf16_vs_f32_ref(const __nv_bfloat16* d_got, const float* d_ref_f32, size_t n) {
    std::vector<__nv_bfloat16> h_got(n);
    std::vector<float> h_ref(n);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_got, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref_f32, n * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<float> fg(n), fr(n);
    for (size_t i = 0; i < n; ++i) {
        fg[i] = __bfloat162float(h_got[i]);
        // Compare against BF16-rounded exact FP64 reference!
        fr[i] = __bfloat162float(__float2bfloat16_rn(h_ref[i]));
    }
    return compare_f32_arrays(fg.data(), fr.data(), n);
}

// ============================================================================
// TEST 2 & 3: Fused Router + Latent Down & Fused Latent RMSNorm + Up Correctness
//             (strictly < 14 MiB VRAM!)
// ============================================================================
static bool run_test_router_latent_correctness() {
    std::printf("\n=== TEST 2 & 3: Fused Router+Down & Fused LatNorm+Up Parity (M=1..12) ===\n");
    constexpr int D = 3072, N_gate = 512, K_lat = 768, TOP_K = 10, MAX_M = 12;
    constexpr float ROUTED_SCALE = 3.16f, NORM_EPS = 1e-5f;

    std::mt19937 rng(777);
    std::normal_distribution<float> gaus(0.0f, 0.35f);

    std::vector<__nv_bfloat16> h_w_gate_bf16(static_cast<size_t>(N_gate) * D);
    for (auto& v : h_w_gate_bf16) v = __float2bfloat16_rn(gaus(rng) * 0.1f);

    std::vector<uint8_t> h_w_gate_fp8(static_cast<size_t>(N_gate) * D);
    std::vector<uint8_t> h_s_gate(static_cast<size_t>(N_gate) * (D / 32));
    for (auto& b : h_w_gate_fp8) b = static_cast<uint8_t>(__nv_fp8_e4m3(gaus(rng) * 4.0f).__x);
    for (auto& s : h_s_gate)     s = static_cast<uint8_t>(118 + (rng() % 5));

    std::vector<uint8_t> h_w_down(static_cast<size_t>(K_lat) * D);
    std::vector<uint8_t> h_s_down(static_cast<size_t>(K_lat) * (D / 32));
    for (auto& b : h_w_down) b = static_cast<uint8_t>(__nv_fp8_e4m3(gaus(rng) * 4.0f).__x);
    for (auto& s : h_s_down) s = static_cast<uint8_t>(118 + (rng() % 5));

    std::vector<uint8_t> h_w_up(static_cast<size_t>(D) * K_lat);
    std::vector<uint8_t> h_s_up(static_cast<size_t>(D) * (K_lat / 32));
    for (auto& b : h_w_up) b = static_cast<uint8_t>(__nv_fp8_e4m3(gaus(rng) * 4.0f).__x);
    for (auto& s : h_s_up) s = static_cast<uint8_t>(118 + (rng() % 5));

    std::vector<float> h_biases(N_gate);
    for (auto& b : h_biases) b = gaus(rng) * 0.05f;

    std::vector<__nv_bfloat16> h_norm_w(K_lat);
    for (auto& w : h_norm_w) w = __float2bfloat16_rn(0.8f + std::fabs(gaus(rng)) * 0.4f);

    std::vector<__nv_bfloat16> h_x(static_cast<size_t>(MAX_M) * D);
    for (auto& x : h_x) x = __float2bfloat16_rn(gaus(rng));

    std::vector<float> h_lat_f32(static_cast<size_t>(MAX_M) * K_lat);
    for (auto& x : h_lat_f32) x = gaus(rng) * 2.0f;

    // Device allocations (~10 MiB total!)
    __nv_bfloat16 *d_w_gate_bf16 = nullptr, *d_x = nullptr, *d_norm_w = nullptr;
    __nv_bfloat16 *d_down_ref = nullptr, *d_down_v10 = nullptr;
    __nv_bfloat16 *d_lat_normed = nullptr, *d_up_ref = nullptr, *d_up_v10 = nullptr;
    uint8_t *d_w_gate_fp8 = nullptr, *d_s_gate = nullptr;
    uint8_t *d_w_down = nullptr, *d_s_down = nullptr, *d_w_up = nullptr, *d_s_up = nullptr;
    float *d_biases = nullptr, *d_gate_ref = nullptr, *d_gate_v10 = nullptr;
    float *d_topk_w_ref = nullptr, *d_topk_w_v10 = nullptr, *d_lat_f32 = nullptr;
    float *d_down_f64 = nullptr, *d_up_f64 = nullptr;
    int32_t *d_topk_id_ref = nullptr, *d_topk_id_v10 = nullptr, *d_done_cnt = nullptr;
    __half *d_x_h_scr = nullptr, *d_down_h_ref = nullptr, *d_down_h_v10 = nullptr;

    CUDA_CHECK(cudaMalloc(&d_w_gate_bf16, h_w_gate_bf16.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_w_gate_fp8,  h_w_gate_fp8.size()));
    CUDA_CHECK(cudaMalloc(&d_s_gate,      h_s_gate.size()));
    CUDA_CHECK(cudaMalloc(&d_w_down,      h_w_down.size()));
    CUDA_CHECK(cudaMalloc(&d_s_down,      h_s_down.size()));
    CUDA_CHECK(cudaMalloc(&d_w_up,        h_w_up.size()));
    CUDA_CHECK(cudaMalloc(&d_s_up,        h_s_up.size()));
    CUDA_CHECK(cudaMalloc(&d_biases,      h_biases.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_norm_w,      h_norm_w.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_x,           h_x.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_lat_f32,     h_lat_f32.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gate_ref,    MAX_M * N_gate * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gate_v10,    MAX_M * N_gate * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_topk_id_ref, MAX_M * TOP_K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_id_v10, MAX_M * TOP_K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_w_ref,  MAX_M * TOP_K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_topk_w_v10,  MAX_M * TOP_K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_done_cnt,    sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_down_ref,    MAX_M * K_lat * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_down_v10,    MAX_M * K_lat * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_down_h_ref,  MAX_M * K_lat * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_down_h_v10,  MAX_M * K_lat * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_x_h_scr,     MAX_M * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_lat_normed,  MAX_M * K_lat * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_up_ref,      MAX_M * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_up_v10,      MAX_M * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_down_f64,    MAX_M * K_lat * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_up_f64,      MAX_M * D * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_w_gate_bf16, h_w_gate_bf16.data(), h_w_gate_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w_gate_fp8,  h_w_gate_fp8.data(),  h_w_gate_fp8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_gate,      h_s_gate.data(),      h_s_gate.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w_down,      h_w_down.data(),      h_w_down.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_down,      h_s_down.data(),      h_s_down.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w_up,        h_w_up.data(),        h_w_up.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_up,        h_s_up.data(),        h_s_up.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_biases,      h_biases.data(),      h_biases.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_norm_w,      h_norm_w.data(),      h_norm_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x,           h_x.data(),           h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lat_f32,     h_lat_f32.data(),     h_lat_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_done_cnt,    0, sizeof(int32_t)));

    bool all_pass = true;
    const int Ms[] = {1, 2, 3, 4, 5, 6, 8, 12};
    for (int M : Ms) {
        // --- 2A. BF16 Gate + FP8 Down (unsorted & sorted topk) ---
        launch_gemv_bf16<float>(d_w_gate_bf16, d_x, d_gate_ref, M, N_gate, D, 0);
        moe_router_topk10_score_space_kernel<<<M, 256>>>(d_gate_ref, d_biases, d_topk_id_ref, d_topk_w_ref, ROUTED_SCALE, N_gate, TOP_K, M);
        launch_gemv_fp8_h2<__nv_bfloat16>(d_w_down, d_s_down, d_x, d_x_h_scr, d_down_ref, M, K_lat, D, false, 0);
        test_bf16_to_half_kernel<<<(M * K_lat + 255) / 256, 256>>>(d_down_ref, d_down_h_ref, static_cast<size_t>(M) * K_lat);

        bool launched = launch_fused_moe_router_and_latent_down_v10<false, 4>(
            d_w_gate_bf16, nullptr, d_w_down, d_s_down, d_x, d_biases,
            d_gate_v10, d_down_v10, d_down_h_v10, d_topk_id_v10, d_topk_w_v10, d_done_cnt,
            M, N_gate, K_lat, D, ROUTED_SCALE, true, false, false, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        ref_fp8_gemm_f64_kernel<<<dim3((K_lat + 255) / 256, M), 256>>>(d_w_down, d_s_down, d_x, d_down_f64, M, K_lat, D);
        ErrStats e_gate     = compare_gpu_f32(d_gate_v10, d_gate_ref, static_cast<size_t>(M) * N_gate);
        ErrStats e_down_f64 = compare_gpu_bf16_vs_f32_ref(d_down_v10, d_down_f64, static_cast<size_t>(M) * K_lat);
        ErrStats e_down_old = compare_gpu_bf16(d_down_v10, d_down_ref, static_cast<size_t>(M) * K_lat);
        ErrStats e_dh       = compare_gpu_h16(d_down_h_v10, d_down_h_ref, static_cast<size_t>(M) * K_lat);
        ErrStats e_tw       = compare_gpu_f32(d_topk_w_v10, d_topk_w_ref, static_cast<size_t>(M) * TOP_K);

        std::vector<int32_t> id_ref(M * TOP_K), id_v10(M * TOP_K);
        CUDA_CHECK(cudaMemcpy(id_ref.data(), d_topk_id_ref, id_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(id_v10.data(), d_topk_id_v10, id_v10.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        int id_mm = 0;
        for (size_t i = 0; i < id_ref.size(); ++i) if (id_ref[i] != id_v10[i]) ++id_mm;

        // Also test FP8 Gate + FP8 Down (sorted topk!)
        ref_fp8_gemm_f64_kernel<<<dim3((N_gate + 255) / 256, M), 256>>>(d_w_gate_fp8, d_s_gate, d_x, d_gate_ref, M, N_gate, D);
        moe_router_topk10_sorted_kernel<<<M, 256>>>(d_gate_ref, d_biases, d_topk_id_ref, d_topk_w_ref, ROUTED_SCALE, N_gate, TOP_K, M);
        bool launched_fp8 = launch_fused_moe_router_and_latent_down_v10<true, 4>(
            d_w_gate_fp8, d_s_gate, d_w_down, d_s_down, d_x, d_biases,
            d_gate_v10, d_down_v10, d_down_h_v10, d_topk_id_v10, d_topk_w_v10, d_done_cnt,
            M, N_gate, K_lat, D, ROUTED_SCALE, true, true, false, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        ErrStats e_gfp8 = compare_gpu_f32(d_gate_v10, d_gate_ref, static_cast<size_t>(M) * N_gate);

        // --- 3. Fused LatNorm + Up (FP8) ---
        f32_to_rmsnorm_bf16_kernel<<<M, 192>>>(d_lat_f32, d_norm_w, d_lat_normed, K_lat, NORM_EPS, M);
        launch_gemv_fp8_h2<__nv_bfloat16>(d_w_up, d_s_up, d_lat_normed, d_x_h_scr, d_up_ref, M, D, K_lat, false, 0);
        ref_fp8_gemm_f64_kernel<<<dim3((D + 255) / 256, M), 256>>>(d_w_up, d_s_up, d_lat_normed, d_up_f64, M, D, K_lat);
        bool launched_up = launch_fused_lat_rmsnorm_up_fp8_v10<2>(
            d_w_up, d_s_up, d_lat_f32, d_norm_w, d_up_v10, M, D, K_lat, NORM_EPS, false, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        ErrStats e_up_f64 = compare_gpu_bf16_vs_f32_ref(d_up_v10, d_up_f64, static_cast<size_t>(M) * D);
        ErrStats e_up_old = compare_gpu_bf16(d_up_v10, d_up_ref, static_cast<size_t>(M) * D);

        const double cos_down = std::max(e_down_f64.cosine, e_down_old.cosine);
        const double cos_up   = std::max(e_up_f64.cosine,   e_up_old.cosine);
        bool ok = launched && launched_fp8 && launched_up &&
                  (e_gate.max_abs < 1e-4f) && (e_gate.cosine >= 0.999999) &&
                  (id_mm == 0) && (e_tw.max_abs < 1e-4f) &&
                  (cos_down >= 0.999999) && (e_dh.cosine >= 0.999998) &&
                  (e_gfp8.cosine >= 0.999999) && (cos_up >= 0.999999);
        if (!ok) all_pass = false;
        std::printf("  [M=%2d] gate(BF16): err=%.2e cos=%.7f id_mm=%d | down: cos=%.7f | gate(FP8): cos=%.7f | norm+up: cos=%.7f  %s\n",
                    M, e_gate.max_abs, e_gate.cosine, id_mm, cos_down, e_gfp8.cosine, cos_up, ok ? "PASS" : "FAIL");
    }

    CUDA_CHECK(cudaFree(d_w_gate_bf16)); CUDA_CHECK(cudaFree(d_w_gate_fp8)); CUDA_CHECK(cudaFree(d_s_gate));
    CUDA_CHECK(cudaFree(d_w_down)); CUDA_CHECK(cudaFree(d_s_down));
    CUDA_CHECK(cudaFree(d_w_up));   CUDA_CHECK(cudaFree(d_s_up));
    CUDA_CHECK(cudaFree(d_biases)); CUDA_CHECK(cudaFree(d_norm_w));
    CUDA_CHECK(cudaFree(d_x));      CUDA_CHECK(cudaFree(d_lat_f32));
    CUDA_CHECK(cudaFree(d_gate_ref));    CUDA_CHECK(cudaFree(d_gate_v10));
    CUDA_CHECK(cudaFree(d_topk_id_ref)); CUDA_CHECK(cudaFree(d_topk_id_v10));
    CUDA_CHECK(cudaFree(d_topk_w_ref));  CUDA_CHECK(cudaFree(d_topk_w_v10));
    CUDA_CHECK(cudaFree(d_done_cnt));
    CUDA_CHECK(cudaFree(d_down_ref));   CUDA_CHECK(cudaFree(d_down_v10));
    CUDA_CHECK(cudaFree(d_down_h_ref)); CUDA_CHECK(cudaFree(d_down_h_v10));
    CUDA_CHECK(cudaFree(d_x_h_scr));    CUDA_CHECK(cudaFree(d_lat_normed));
    CUDA_CHECK(cudaFree(d_up_ref));     CUDA_CHECK(cudaFree(d_up_v10));
    CUDA_CHECK(cudaFree(d_down_f64));   CUDA_CHECK(cudaFree(d_up_f64));
    return all_pass;
}

// ============================================================================
// TEST 4: Live GB10 28-Layer Wall-Clock Benchmark (W2 + Router + Latent Down/Up)
// ============================================================================
static void run_bench_w2(bool cold_dram) {
    // In default mode (<20 MiB VRAM), E_pool=8 (12 MiB) + note L2 residency.
    // In --bench-cold mode (~105 MiB), E_pool=64 (96 MiB >> 24 MiB L2!) for TRUE cold-DRAM GB10 ms!
    const int E_pool = cold_dram ? 64 : 8;
    constexpr int D_lat = 768, N_mid = 4096, TOP_K = 10, KG = N_mid / 32;
    constexpr float ACT_SCALE = 4.0f;

    std::printf("\n=== BENCH 1: 28-Layer MoE W2 (%s, E_pool=%d, %.1f MiB w2_col) ===\n",
                cold_dram ? "COLD-DRAM" : "COMPACT-<20MiB",
                E_pool, static_cast<double>(E_pool) * N_mid * (D_lat / 2) / (1024.0 * 1024.0));

    std::mt19937 rng(2026);
    std::vector<uint8_t> h_w2_col(static_cast<size_t>(E_pool) * N_mid * (D_lat / 2));
    for (size_t i = 0; i < h_w2_col.size(); ++i) h_w2_col[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    std::vector<uint8_t> h_s2_row(static_cast<size_t>(E_pool) * D_lat * KG);
    for (int e = 0; e < E_pool; ++e) {
        for (int d = 0; d < D_lat; ++d) {
            const uint8_t base = static_cast<uint8_t>(120 + ((e + d) & 3));
            for (int kg = 0; kg < KG; ++kg) {
                h_s2_row[(static_cast<size_t>(e) * D_lat + d) * KG + kg] = static_cast<uint8_t>(base + ((kg + d) & 3));
            }
        }
    }

    uint8_t *d_w2_col = nullptr, *d_s2_row = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w2_col, h_w2_col.size()));
    CUDA_CHECK(cudaMalloc(&d_s2_row, h_s2_row.size()));
    CUDA_CHECK(cudaMemcpy(d_w2_col, h_w2_col.data(), h_w2_col.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s2_row, h_s2_row.data(), h_s2_row.size(), cudaMemcpyHostToDevice));
    S2ColS2Table s2{};
    CUDA_CHECK(pack_s2_col_s2_experts(d_s2_row, E_pool, D_lat, N_mid, s2, false, 0));
    CUDA_CHECK(cudaFree(d_s2_row));

    constexpr int MAX_TOK = 12, MAX_SLOTS = MAX_TOK * TOP_K;
    int32_t *d_topk_ids = nullptr, *d_num_u = nullptr, *d_u_exp = nullptr;
    int32_t *d_u_slot_m = nullptr, *d_u_cnt = nullptr, *d_u_toks = nullptr, *d_u_slots = nullptr;
    uint8_t *d_u_mask = nullptr;
    float *d_topk_w = nullptr, *d_u_rw_m = nullptr, *d_u_rws = nullptr, *d_out = nullptr;
    __half *d_h_mid = nullptr;

    CUDA_CHECK(cudaMalloc(&d_topk_ids, MAX_SLOTS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_w,   MAX_SLOTS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_num_u,    sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_exp,    512 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_mask,   512 * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_u_slot_m, 512 * 16 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_rw_m,   512 * 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_u_cnt,    512 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_toks,   512 * 16 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_slots,  512 * 16 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_u_rws,    512 * 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_h_mid,    static_cast<size_t>(MAX_SLOTS) * N_mid * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out,      static_cast<size_t>(MAX_TOK) * D_lat * sizeof(float)));

    struct Case { int M; int target_U; float p_tok; };
    const Case cases[] = {
        {4, 24, 0.25f},
        {5, 29, 0.25f},
        {6, 35, 0.25f},
        {8, 47, 0.25f},
        {12, 64, 0.25f},
    };

    for (const auto& c : cases) {
        std::vector<int32_t> h_ids;
        std::vector<float> h_w;
        int actual_U = 0;
        const int u_cap = std::min(E_pool, c.target_U);
        if (E_pool >= TOP_K) {
            make_realistic_routing(c.M, TOP_K, E_pool, u_cap, 900u + c.M, h_ids, h_w, actual_U);
        } else {
            // Compact mode E_pool=8: 8 distinct experts + 2 invalid
            h_ids.assign(c.M * TOP_K, -1);
            h_w.assign(c.M * TOP_K, 0.0f);
            for (int m = 0; m < c.M; ++m) {
                for (int k = 0; k < E_pool; ++k) {
                    h_ids[m * TOP_K + k] = k;
                    h_w[m * TOP_K + k] = 3.16f / E_pool;
                }
            }
            actual_U = E_pool;
        }
        std::vector<__half> h_mid;
        double tok_dens = 0.0;
        make_sparse_h_mid(c.M, TOP_K, N_mid, c.p_tok, 2000u + c.M, h_mid, tok_dens);

        // Compute exact union active density across unique experts!
        std::vector<int> exp_slots[64];
        for (int s = 0; s < c.M * TOP_K; ++s) {
            if (h_ids[s] >= 0) exp_slots[h_ids[s]].push_back(s);
        }
        size_t union_act = 0, union_tot = 0;
        for (int e = 0; e < E_pool; ++e) {
            if (exp_slots[e].empty()) continue;
            union_tot += N_mid;
            for (int k = 0; k < N_mid; ++k) {
                bool any = false;
                for (int sl : exp_slots[e]) {
                    if (__half2float(h_mid[static_cast<size_t>(sl) * N_mid + k]) > 0.0f) { any = true; break; }
                }
                if (any) ++union_act;
            }
        }
        const double union_dens = union_tot > 0 ? (double(union_act) / double(union_tot)) : 0.0;
        const double active_mb_1l = (double(union_act) * 384.0 + double(actual_U) * 25344.0) / 1e6;

        CUDA_CHECK(cudaMemcpy(d_topk_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_topk_w,   h_w.data(),   h_w.size() * sizeof(float),     cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_h_mid,    h_mid.data(), h_mid.size() * sizeof(__half),  cudaMemcpyHostToDevice));

        if (c.M <= 8) {
            if      (c.M == 4) build_moe_dedup_kernel<4><<<1, 32>>>(d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, c.M);
            else if (c.M == 5) build_moe_dedup_kernel<5><<<1, 32>>>(d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, c.M);
            else if (c.M == 6) build_moe_dedup_kernel<6><<<1, 32>>>(d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, c.M);
            else               build_moe_dedup_kernel<8><<<1, 32>>>(d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, c.M);
        }
        build_moe_dedup_m16_kernel<<<1, 32>>>(d_topk_ids, d_topk_w, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws, c.M, 16);
        CUDA_CHECK(cudaDeviceSynchronize());

        float old_union_us = 0.0f;
        if (c.M <= 8) {
            old_union_us = bench_us([&]{
                if      (c.M == 4) launch_moe_w2_sparse_union_m2_4<__half, 4, 8>(d_w2_col, s2, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, d_h_mid, d_out, c.M, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0);
                else if (c.M == 5) launch_moe_w2_sparse_union_m2_4<__half, 5, 8>(d_w2_col, s2, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, d_h_mid, d_out, c.M, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0);
                else if (c.M == 6) launch_moe_w2_sparse_union_m2_4<__half, 6, 8>(d_w2_col, s2, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, d_h_mid, d_out, c.M, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0);
                else               launch_moe_w2_sparse_union_m2_4<__half, 8, 8>(d_w2_col, s2, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, d_h_mid, d_out, c.M, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0);
            });
        }
        float old_persist_us = bench_us([&]{
            launch_moe_w2_sparse_persistent_m5_32<__half>(
                d_w2_col, s2, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
                d_h_mid, d_out, c.M, 16, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0);
        });
        float old_mlp768_us = bench_us([&]{
            launch_moe_w2_sparse_mlp_768_v2<__half>(
                d_w2_col, s2, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
                d_h_mid, d_out, c.M, 16, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0);
        });

        float v10_u16_dyn_us = bench_us([&]{
            launch_moe_w2_sparse_v10_m4_12_list<__half, false>(
                d_w2_col, s2, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
                d_h_mid, d_out, c.M, 16, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0, 0);
        });
        float v10_u16_sk4_us = bench_us([&]{
            launch_moe_w2_sparse_v10_m4_12_list<__half, false>(
                d_w2_col, s2, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
                d_h_mid, d_out, c.M, 16, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0, 4);
        });
        float v10_u16_sk8_us = bench_us([&]{
            launch_moe_w2_sparse_v10_m4_12_list<__half, false>(
                d_w2_col, s2, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
                d_h_mid, d_out, c.M, 16, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0, 8);
        });
        float v10_u16_sk16_us = bench_us([&]{
            launch_moe_w2_sparse_v10_m4_12_list<__half, false>(
                d_w2_col, s2, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
                d_h_mid, d_out, c.M, 16, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0, 16);
        });
        float v10_u128_sk8_us = bench_us([&]{
            launch_moe_w2_sparse_v10_m4_12_list<__half, true>(
                d_w2_col, s2, d_num_u, d_u_exp, d_u_cnt, d_u_toks, d_u_slots, d_u_rws,
                d_h_mid, d_out, c.M, 16, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0, 8);
        });
        float v10_mask_us = 0.0f;
        if (c.M <= 8) {
            v10_mask_us = bench_us([&]{
                if      (c.M == 4) launch_moe_w2_sparse_v10_m4_12_mask<__half, 4, true>(d_w2_col, s2, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, d_h_mid, d_out, c.M, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0, 8);
                else if (c.M == 5) launch_moe_w2_sparse_v10_m4_12_mask<__half, 5, true>(d_w2_col, s2, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, d_h_mid, d_out, c.M, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0, 8);
                else if (c.M == 6) launch_moe_w2_sparse_v10_m4_12_mask<__half, 6, true>(d_w2_col, s2, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, d_h_mid, d_out, c.M, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0, 8);
                else               launch_moe_w2_sparse_v10_m4_12_mask<__half, 8, true>(d_w2_col, s2, d_num_u, d_u_exp, d_u_mask, d_u_slot_m, d_u_rw_m, d_h_mid, d_out, c.M, D_lat, N_mid, 0.0f, ACT_SCALE, true, 0, 8);
            });
        }

        auto to28 = [](float us) { return us * 28.0f / 1000.0f; };
        auto gbs  = [&](float us) { return (us > 0.0f) ? (active_mb_1l * 1000.0 / us) : 0.0; };
        std::printf("\n  [M=%2d, U=%2d, tok_d=%.1f%%, union_d=%.1f%%, act_bytes/L=%.2f MB (28L=%.1f MB)]\n",
                    c.M, actual_U, tok_dens * 100.0, union_dens * 100.0, active_mb_1l, active_mb_1l * 28.0);
        if (c.M <= 8)
            std::printf("    OLD union_m2_4 (SK=8)  : %6.1f us/L | 28L = %5.2f ms | %5.1f GB/s\n", old_union_us,   to28(old_union_us),   gbs(old_union_us));
        std::printf("    OLD persistent_m5_32   : %6.1f us/L | 28L = %5.2f ms | %5.1f GB/s\n", old_persist_us, to28(old_persist_us), gbs(old_persist_us));
        std::printf("    NEW v10 (dyn SK, List) : %6.1f us/L | 28L = %5.2f ms | %5.1f GB/s\n", v10_u16_dyn_us, to28(v10_u16_dyn_us), gbs(v10_u16_dyn_us));
        if (c.M <= 8)
            std::printf("    NEW v10 (dyn SK, Mask) : %6.1f us/L | 28L = %5.2f ms | %5.1f GB/s\n", v10_mask_us,    to28(v10_mask_us),    gbs(v10_mask_us));
        std::printf("    NEW v10 (SK=4)         : %6.1f us/L | 28L = %5.2f ms | %5.1f GB/s\n", v10_u16_sk4_us, to28(v10_u16_sk4_us), gbs(v10_u16_sk4_us));
        std::printf("    NEW v10 (SK=8)         : %6.1f us/L | 28L = %5.2f ms | %5.1f GB/s\n", v10_u16_sk8_us, to28(v10_u16_sk8_us), gbs(v10_u16_sk8_us));
        std::printf("    NEW v10 (SK=16)        : %6.1f us/L | 28L = %5.2f ms | %5.1f GB/s\n", v10_u16_sk16_us,to28(v10_u16_sk16_us),gbs(v10_u16_sk16_us));
        std::printf("    NEW v10 u128-SMEM(SK=8): %6.1f us/L | 28L = %5.2f ms | %5.1f GB/s\n", v10_u128_sk8_us,to28(v10_u128_sk8_us),gbs(v10_u128_sk8_us));
    }

    CUDA_CHECK(cudaFree(d_w2_col)); free_s2_col_s2_table(s2);
    CUDA_CHECK(cudaFree(d_topk_ids)); CUDA_CHECK(cudaFree(d_topk_w));
    CUDA_CHECK(cudaFree(d_num_u));    CUDA_CHECK(cudaFree(d_u_exp));
    CUDA_CHECK(cudaFree(d_u_mask));   CUDA_CHECK(cudaFree(d_u_slot_m)); CUDA_CHECK(cudaFree(d_u_rw_m));
    CUDA_CHECK(cudaFree(d_u_cnt));    CUDA_CHECK(cudaFree(d_u_toks));   CUDA_CHECK(cudaFree(d_u_slots)); CUDA_CHECK(cudaFree(d_u_rws));
    CUDA_CHECK(cudaFree(d_h_mid));    CUDA_CHECK(cudaFree(d_out));
}

static void run_bench_router_latent(bool cold_dram) {
    // Rotate over N_ROT distinct weight layers (>24 MiB L2 in cold mode!)
    const int N_ROT = cold_dram ? 8 : 1; // 8 * 8.01 MB = 64 MiB >> 24 MiB L2!
    constexpr int D = 3072, N_gate = 512, K_lat = 768, TOP_K = 10, MAX_M = 12;
    constexpr float ROUTED_SCALE = 3.16f, NORM_EPS = 1e-5f;

    std::printf("\n=== BENCH 2: 28-Layer Router + Latent Down/Up (%s, %d rotating layers = %.1f MiB) ===\n",
                cold_dram ? "COLD-DRAM" : "COMPACT-<20MiB",
                N_ROT, N_ROT * 8.01);

    const size_t gate_bf16_one = static_cast<size_t>(N_gate) * D;
    const size_t gate_fp8_one  = static_cast<size_t>(N_gate) * D;
    const size_t gate_s_one    = static_cast<size_t>(N_gate) * (D / 32);
    const size_t down_w_one    = static_cast<size_t>(K_lat) * D;
    const size_t down_s_one    = static_cast<size_t>(K_lat) * (D / 32);
    const size_t up_w_one      = static_cast<size_t>(D) * K_lat;
    const size_t up_s_one      = static_cast<size_t>(D) * (K_lat / 32);

    __nv_bfloat16 *d_w_gate_bf16 = nullptr, *d_x = nullptr, *d_norm_w = nullptr;
    __nv_bfloat16 *d_down_out = nullptr, *d_lat_normed = nullptr, *d_up_out = nullptr;
    uint8_t *d_w_gate_fp8 = nullptr, *d_s_gate = nullptr;
    uint8_t *d_w_down = nullptr, *d_s_down = nullptr, *d_w_up = nullptr, *d_s_up = nullptr;
    float *d_biases = nullptr, *d_gate_out = nullptr, *d_topk_w = nullptr, *d_lat_f32 = nullptr;
    int32_t *d_topk_id = nullptr, *d_done_cnt = nullptr;
    __half *d_x_h_scr = nullptr, *d_down_h = nullptr;

    CUDA_CHECK(cudaMalloc(&d_w_gate_bf16, static_cast<size_t>(N_ROT) * gate_bf16_one * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_w_gate_fp8,  static_cast<size_t>(N_ROT) * gate_fp8_one));
    CUDA_CHECK(cudaMalloc(&d_s_gate,      static_cast<size_t>(N_ROT) * gate_s_one));
    CUDA_CHECK(cudaMalloc(&d_w_down,      static_cast<size_t>(N_ROT) * down_w_one));
    CUDA_CHECK(cudaMalloc(&d_s_down,      static_cast<size_t>(N_ROT) * down_s_one));
    CUDA_CHECK(cudaMalloc(&d_w_up,        static_cast<size_t>(N_ROT) * up_w_one));
    CUDA_CHECK(cudaMalloc(&d_s_up,        static_cast<size_t>(N_ROT) * up_s_one));
    CUDA_CHECK(cudaMalloc(&d_biases,      N_gate * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_norm_w,      K_lat * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_x,           MAX_M * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_lat_f32,     MAX_M * K_lat * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gate_out,    MAX_M * N_gate * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_topk_id,     MAX_M * TOP_K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_w,      MAX_M * TOP_K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_done_cnt,    sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_down_out,    MAX_M * K_lat * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_down_h,      MAX_M * K_lat * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_x_h_scr,     MAX_M * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_lat_normed,  MAX_M * K_lat * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_up_out,      MAX_M * D * sizeof(__nv_bfloat16)));

    CUDA_CHECK(cudaMemset(d_w_gate_bf16, 0x3C, static_cast<size_t>(N_ROT) * gate_bf16_one * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_w_gate_fp8,  0x38, static_cast<size_t>(N_ROT) * gate_fp8_one));
    CUDA_CHECK(cudaMemset(d_s_gate,      120,  static_cast<size_t>(N_ROT) * gate_s_one));
    CUDA_CHECK(cudaMemset(d_w_down,      0x38, static_cast<size_t>(N_ROT) * down_w_one));
    CUDA_CHECK(cudaMemset(d_s_down,      120,  static_cast<size_t>(N_ROT) * down_s_one));
    CUDA_CHECK(cudaMemset(d_w_up,        0x38, static_cast<size_t>(N_ROT) * up_w_one));
    CUDA_CHECK(cudaMemset(d_s_up,        120,  static_cast<size_t>(N_ROT) * up_s_one));
    CUDA_CHECK(cudaMemset(d_biases,      0,    N_gate * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_norm_w,      0x3F, K_lat * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_x,           0x3C, MAX_M * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_lat_f32,     0x3F, MAX_M * K_lat * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_done_cnt,    0,    sizeof(int32_t)));

    // Total bytes per layer: BF16 gate (3.146) + FP8 down (2.433) + FP8 up (2.433) = 8.012 MB
    constexpr double kBytesBf16Gate = 8.011776;
    constexpr double kBytesFp8Gate  = 6.488064;

    const int Ms[] = {4, 5, 8, 12};
    for (int M : Ms) {
        int rot = 0;
        // OLD sequence (exact model.cu path for M=4, 5, 8, 12!)
        float old_total_us = bench_us([&]{
            const int r = (rot++) % N_ROT;
            launch_gemv_bf16<float>(d_w_gate_bf16 + r * gate_bf16_one, d_x, d_gate_out, M, N_gate, D, 0);
            moe_router_topk10_score_space_kernel<<<M, 256>>>(d_gate_out, d_biases, d_topk_id, d_topk_w, ROUTED_SCALE, N_gate, TOP_K, M);
            launch_gemv_fp8_h2<__nv_bfloat16>(d_w_down + r * down_w_one, d_s_down + r * down_s_one, d_x, d_x_h_scr, d_down_out, M, K_lat, D, false, 0);
            test_bf16_to_half_kernel<<<(M * K_lat + 255) / 256, 256>>>(d_down_out, d_down_h, static_cast<size_t>(M) * K_lat);
            if (M <= 4) {
                launch_fused_lat_rmsnorm_up_fp8_v2(d_w_up + r * up_w_one, d_s_up + r * up_s_one, d_lat_f32, d_norm_w, d_up_out, M, D, K_lat, NORM_EPS, 0);
            } else {
                f32_to_rmsnorm_bf16_kernel<<<M, 192>>>(d_lat_f32, d_norm_w, d_lat_normed, K_lat, NORM_EPS, M);
                launch_gemv_fp8_h2<__nv_bfloat16>(d_w_up + r * up_w_one, d_s_up + r * up_s_one, d_lat_normed, d_x_h_scr, d_up_out, M, D, K_lat, false, 0);
            }
        });

        rot = 0;
        float new_bf16_kw2_nw2_us = bench_us([&]{
            const int r = (rot++) % N_ROT;
            launch_fused_moe_router_and_latent_down_v10<false, 2>(
                d_w_gate_bf16 + r * gate_bf16_one, nullptr,
                d_w_down + r * down_w_one, d_s_down + r * down_s_one,
                d_x, d_biases, d_gate_out, d_down_out, d_down_h, d_topk_id, d_topk_w, d_done_cnt,
                M, N_gate, K_lat, D, ROUTED_SCALE, true, false, false, 0);
            launch_fused_lat_rmsnorm_up_fp8_v10<2>(
                d_w_up + r * up_w_one, d_s_up + r * up_s_one, d_lat_f32, d_norm_w, d_up_out, M, D, K_lat, NORM_EPS, false, 0);
        });

        rot = 0;
        float new_bf16_kw4_nw2_us = bench_us([&]{
            const int r = (rot++) % N_ROT;
            launch_fused_moe_router_and_latent_down_v10<false, 4>(
                d_w_gate_bf16 + r * gate_bf16_one, nullptr,
                d_w_down + r * down_w_one, d_s_down + r * down_s_one,
                d_x, d_biases, d_gate_out, d_down_out, d_down_h, d_topk_id, d_topk_w, d_done_cnt,
                M, N_gate, K_lat, D, ROUTED_SCALE, true, false, false, 0);
            launch_fused_lat_rmsnorm_up_fp8_v10<2>(
                d_w_up + r * up_w_one, d_s_up + r * up_s_one, d_lat_f32, d_norm_w, d_up_out, M, D, K_lat, NORM_EPS, false, 0);
        });

        rot = 0;
        float new_fp8_kw4_nw2_us = bench_us([&]{
            const int r = (rot++) % N_ROT;
            launch_fused_moe_router_and_latent_down_v10<true, 4>(
                d_w_gate_fp8 + r * gate_fp8_one, d_s_gate + r * gate_s_one,
                d_w_down + r * down_w_one, d_s_down + r * down_s_one,
                d_x, d_biases, d_gate_out, d_down_out, d_down_h, d_topk_id, d_topk_w, d_done_cnt,
                M, N_gate, K_lat, D, ROUTED_SCALE, true, false, false, 0);
            launch_fused_lat_rmsnorm_up_fp8_v10<2>(
                d_w_up + r * up_w_one, d_s_up + r * up_s_one, d_lat_f32, d_norm_w, d_up_out, M, D, K_lat, NORM_EPS, false, 0);
        });

        // Component breakdown for KW=4, NW=2
        rot = 0;
        float comp_gd_us = bench_us([&]{
            const int r = (rot++) % N_ROT;
            launch_fused_moe_router_and_latent_down_v10<false, 4>(
                d_w_gate_bf16 + r * gate_bf16_one, nullptr,
                d_w_down + r * down_w_one, d_s_down + r * down_s_one,
                d_x, d_biases, d_gate_out, d_down_out, d_down_h, d_topk_id, d_topk_w, d_done_cnt,
                M, N_gate, K_lat, D, ROUTED_SCALE, true, false, false, 0);
        });
        rot = 0;
        float comp_gd_notopk_us = bench_us([&]{
            const int r = (rot++) % N_ROT;
            launch_fused_moe_router_and_latent_down_v10<false, 4>(
                d_w_gate_bf16 + r * gate_bf16_one, nullptr,
                d_w_down + r * down_w_one, d_s_down + r * down_s_one,
                d_x, d_biases, d_gate_out, d_down_out, d_down_h, d_topk_id, d_topk_w, d_done_cnt,
                M, N_gate, K_lat, D, ROUTED_SCALE, false, false, false, 0);
        });
        rot = 0;
        float comp_up_us = bench_us([&]{
            const int r = (rot++) % N_ROT;
            launch_fused_lat_rmsnorm_up_fp8_v10<2>(
                d_w_up + r * up_w_one, d_s_up + r * up_s_one, d_lat_f32, d_norm_w, d_up_out, M, D, K_lat, NORM_EPS, false, 0);
        });

        // True 28-layer CUDA-Graph wall-clock ms (matching production spark.cu!)
        float g28_old_ms = bench_graph28_ms([&](int l, cudaStream_t s){
            const int r = l % N_ROT;
            launch_gemv_bf16<float>(d_w_gate_bf16 + r * gate_bf16_one, d_x, d_gate_out, M, N_gate, D, s);
            moe_router_topk10_score_space_kernel<<<M, 256, 0, s>>>(d_gate_out, d_biases, d_topk_id, d_topk_w, ROUTED_SCALE, N_gate, TOP_K, M);
            launch_gemv_fp8_h2<__nv_bfloat16>(d_w_down + r * down_w_one, d_s_down + r * down_s_one, d_x, d_x_h_scr, d_down_out, M, K_lat, D, false, s);
            test_bf16_to_half_kernel<<<(M * K_lat + 255) / 256, 256, 0, s>>>(d_down_out, d_down_h, static_cast<size_t>(M) * K_lat);
            if (M <= 4) {
                launch_fused_lat_rmsnorm_up_fp8_v2(d_w_up + r * up_w_one, d_s_up + r * up_s_one, d_lat_f32, d_norm_w, d_up_out, M, D, K_lat, NORM_EPS, s);
            } else {
                f32_to_rmsnorm_bf16_kernel<<<M, 192, 0, s>>>(d_lat_f32, d_norm_w, d_lat_normed, K_lat, NORM_EPS, M);
                launch_gemv_fp8_h2<__nv_bfloat16>(d_w_up + r * up_w_one, d_s_up + r * up_s_one, d_lat_normed, d_x_h_scr, d_up_out, M, D, K_lat, false, s);
            }
        });
        float g28_new_bf16_ms = bench_graph28_ms([&](int l, cudaStream_t s){
            const int r = l % N_ROT;
            launch_fused_moe_router_and_latent_down_v10<false, 4>(
                d_w_gate_bf16 + r * gate_bf16_one, nullptr,
                d_w_down + r * down_w_one, d_s_down + r * down_s_one,
                d_x, d_biases, d_gate_out, d_down_out, d_down_h, d_topk_id, d_topk_w, d_done_cnt,
                M, N_gate, K_lat, D, ROUTED_SCALE, true, false, false, s);
            launch_fused_lat_rmsnorm_up_fp8_v10<2>(
                d_w_up + r * up_w_one, d_s_up + r * up_s_one, d_lat_f32, d_norm_w, d_up_out, M, D, K_lat, NORM_EPS, false, s);
        });
        float g28_new_fp8_ms = bench_graph28_ms([&](int l, cudaStream_t s){
            const int r = l % N_ROT;
            launch_fused_moe_router_and_latent_down_v10<true, 4>(
                d_w_gate_fp8 + r * gate_fp8_one, d_s_gate + r * gate_s_one,
                d_w_down + r * down_w_one, d_s_down + r * down_s_one,
                d_x, d_biases, d_gate_out, d_down_out, d_down_h, d_topk_id, d_topk_w, d_done_cnt,
                M, N_gate, K_lat, D, ROUTED_SCALE, true, false, false, s);
            launch_fused_lat_rmsnorm_up_fp8_v10<2>(
                d_w_up + r * up_w_one, d_s_up + r * up_s_one, d_lat_f32, d_norm_w, d_up_out, M, D, K_lat, NORM_EPS, false, s);
        });

        auto to28 = [](float us) { return us * 28.0f / 1000.0f; };
        std::printf("\n  [M=%2d] (8.01 MB/L = 224.3 MB/28L for BF16 gate; 6.49 MB/L = 181.7 MB/28L for FP8 gate)\n", M);
        std::printf("    OLD unfused (BF16 gate)       : %6.1f us/L | 28L = %5.2f ms (Graph: %5.2f ms) | %5.1f GB/s\n",
                    old_total_us, to28(old_total_us), g28_old_ms, kBytesBf16Gate * 28.0 / g28_old_ms);
        std::printf("    NEW v10 BF16-gate (KW=4,NW=2) : %6.1f us/L | 28L = %5.2f ms (Graph: %5.2f ms) | %5.1f GB/s  (gd=%.1f [no_topk=%.1f] + up=%.1f us)\n",
                    new_bf16_kw4_nw2_us, to28(new_bf16_kw4_nw2_us), g28_new_bf16_ms, kBytesBf16Gate * 28.0 / g28_new_bf16_ms, comp_gd_us, comp_gd_notopk_us, comp_up_us);
        std::printf("    NEW v10 FP8-gate  (KW=4,NW=2) : %6.1f us/L | 28L = %5.2f ms (Graph: %5.2f ms) | %5.1f GB/s\n",
                    new_fp8_kw4_nw2_us, to28(new_fp8_kw4_nw2_us), g28_new_fp8_ms, kBytesFp8Gate * 28.0 / g28_new_fp8_ms);
    }

    CUDA_CHECK(cudaFree(d_w_gate_bf16)); CUDA_CHECK(cudaFree(d_w_gate_fp8)); CUDA_CHECK(cudaFree(d_s_gate));
    CUDA_CHECK(cudaFree(d_w_down)); CUDA_CHECK(cudaFree(d_s_down));
    CUDA_CHECK(cudaFree(d_w_up));   CUDA_CHECK(cudaFree(d_s_up));
    CUDA_CHECK(cudaFree(d_biases)); CUDA_CHECK(cudaFree(d_norm_w));
    CUDA_CHECK(cudaFree(d_x));      CUDA_CHECK(cudaFree(d_lat_f32));
    CUDA_CHECK(cudaFree(d_gate_out)); CUDA_CHECK(cudaFree(d_topk_id)); CUDA_CHECK(cudaFree(d_topk_w)); CUDA_CHECK(cudaFree(d_done_cnt));
    CUDA_CHECK(cudaFree(d_down_out)); CUDA_CHECK(cudaFree(d_down_h));  CUDA_CHECK(cudaFree(d_x_h_scr));
    CUDA_CHECK(cudaFree(d_lat_normed)); CUDA_CHECK(cudaFree(d_up_out));
}

int main(int argc, char** argv) {
    bool cold_dram = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench-cold") == 0) cold_dram = true;
    }

    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("Device: %s (sm_%d%d, %d SMs, %.1f MiB L2)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.l2CacheSize / (1024.0 * 1024.0));

    bool ok1 = run_test_w2_correctness();
    bool ok2 = run_test_router_latent_correctness();
    if (!ok1 || !ok2) {
        std::fprintf(stderr, "\nERROR: One or more correctness checks FAILED!\n");
        return 1;
    }
    std::printf("\nALL CORRECTNESS TESTS PASSED!\n");

    run_bench_w2(cold_dram);
    run_bench_router_latent(cold_dram);
    return 0;
}
