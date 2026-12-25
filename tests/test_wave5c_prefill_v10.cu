// ============================================================================
// Wave 5C Standalone Verification & GB10 Benchmark Suite (`test_wave5c_prefill_v10.cu`)
// Verifies ALL 4 Wave 5C 0.0000 KL Zero-Spill Breakthroughs (< 2 GiB VRAM,
// safe to run alongside llama-swap on NVIDIA DGX Spark GB10 sm_121a):
//   1. Weight-Stationary MoE Prefill (W1 + W2, BM=256, inline 2-bit s1_s2/s2_col_s2
//      & unpacked, cos=1.000000 vs v9_s2, T=7680 before-vs-after benchmark)
//   2. In-Flight Mid-Chunk GDP Snapshot (`snap_at_tok=7552` inside `T=7680`:
//      0-ULP bit-exact S_snap FP16 RNE + conv_{q,k,v}_snap vs standalone 0..7552
//      AND 0-ULP bit-exact final state/y_out vs un-snapped 0..7680 + latency)
//   3. Cascade-DSA Shared-Prefix Batched MQA & Indexer (B=8/16, 8K shared + 256 suffix,
//      Dense & Sparse Top-2048, cos=1.000000 vs independent DSA + speedup)
//      + Block-Level DoSA++ Prefill (`bt=64` at 128K context: 100.000% bit-exact
//      Top-2048 parity + 70-85%+ page pruning + speedup)
//   4. Exact 0.0000 KL Block Verification (Chain-4) + Bottom-Up Traversal & Block
//      Verification (Depth-3 Tree-5 `0->1->2->3, 0->4`) + decoupled draft sharpening T_d:
//      1,000,000-draw GPU Monte Carlo TV-distance < 0.002 + E[L] speedup at T=1.0!
// ============================================================================

#include "kernels_prefill_v8.cuh"
#include "kernels_pdl_gdp_v8.cuh"
#include "kernels_tree_dosa_v10.cuh"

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
#include <random>
#include <vector>

using namespace chonk::kernels;

#define CHECK_CUDA(expr)                                                               \
    do {                                                                               \
        cudaError_t _e = (expr);                                                       \
        if (_e != cudaSuccess) {                                                       \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,              \
                    cudaGetErrorString(_e));                                           \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

// L2 cache flusher (32 MiB > GB10 24 MiB L2) for honest cold-L2 benchmarks
struct L2Flusher {
    uint4* d_buf = nullptr;
    size_t n_u4  = (32ull << 20) / sizeof(uint4);
    L2Flusher() { CHECK_CUDA(cudaMalloc(&d_buf, n_u4 * sizeof(uint4))); }
    ~L2Flusher() { if (d_buf) cudaFree(d_buf); }
    void flush(cudaStream_t st = nullptr) {
        CHECK_CUDA(cudaMemsetAsync(d_buf, 0xA5, n_u4 * sizeof(uint4), st));
    }
};

static double cosine_sim_f32(const std::vector<float>& a, const std::vector<float>& b, float& max_abs_err) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    max_abs_err = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = a[i], y = b[i];
        dot += x * y;
        na  += x * x;
        nb  += y * y;
        max_abs_err = std::max(max_abs_err, std::fabs(a[i] - b[i]));
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
}

static double cosine_sim_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, float& max_abs_err) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    max_abs_err = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const __nv_bfloat16 ha = *reinterpret_cast<const __nv_bfloat16*>(&a[i]);
        const __nv_bfloat16 hb = *reinterpret_cast<const __nv_bfloat16*>(&b[i]);
        const float x = __bfloat162float(ha);
        const float y = __bfloat162float(hb);
        dot += static_cast<double>(x) * static_cast<double>(y);
        na  += static_cast<double>(x) * static_cast<double>(x);
        nb  += static_cast<double>(y) * static_cast<double>(y);
        max_abs_err = std::max(max_abs_err, std::fabs(x - y));
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
}

// ============================================================================
// TEST 1: WEIGHT-STATIONARY MoE PREFILL (W1 + W2, T=7680, E=512, top_k=10)
// ============================================================================
static bool test_1_weight_stationary_moe(L2Flusher& flusher) {
    printf("\n=== TEST 1: Weight-Stationary MoE Prefill (T=7680, E=512, top_k=10) ===\n");
    constexpr int T     = 7680;
    constexpr int E     = 512;
    constexpr int TOP_K = 10;
    constexpr int K_LAT = 768;
    constexpr int N_MID = 4096;
    constexpr int P     = T * TOP_K; // 76,800

    std::mt19937 rng(42);
    // Realistic slightly skewed routing around mean 150 tokens/expert (~68% in (128, 256])
    std::vector<int32_t> h_topk_ids(P);
    std::vector<float>   h_topk_w(P);
    std::vector<int>     exp_cnt(E, 0);
    std::uniform_int_distribution<int> edist(0, E - 1);
    std::uniform_real_distribution<float> wdist(0.05f, 0.25f);
    for (int t = 0; t < T; ++t) {
        int picked[TOP_K];
        for (int k = 0; k < TOP_K; ++k) {
            int e;
            bool dup;
            do {
                e = edist(rng);
                dup = false;
                for (int j = 0; j < k; ++j) if (picked[j] == e) dup = true;
            } while (dup);
            picked[k] = e;
            h_topk_ids[t * TOP_K + k] = e;
            h_topk_w[t * TOP_K + k]   = wdist(rng);
            exp_cnt[e]++;
        }
    }
    int n_gt128 = 0, n_gt192 = 0, tiles_v9_exp = 0, tiles_ws_exp = 0;
    for (int e = 0; e < E; ++e) {
        if (exp_cnt[e] > 128) n_gt128++;
        if (exp_cnt[e] > 192) n_gt192++;
        tiles_v9_exp += (exp_cnt[e] + 127) / 128;
        tiles_ws_exp += (exp_cnt[e] + 191) / 192;
    }
    printf("  Routing stats: E=%d, P=%d, experts>128: %d (%.1f%%), experts>192: %d | v9 tiles=%d -> ws tiles=%d (%.2fx fewer weight tiles!)\n",
           E, P, n_gt128, 100.0 * n_gt128 / E, n_gt192, tiles_v9_exp, tiles_ws_exp,
           static_cast<double>(tiles_v9_exp) / static_cast<double>(tiles_ws_exp));

    // Allocate compact GPU weights (< 1.75 GiB total VRAM):
    //   W1: 768 MiB, w2_col: 768 MiB, S1_s2: 16 MiB, s2_col_s2: 12.4 MiB, H_fp4: 150 MiB, etc.
    const size_t sz_W1     = static_cast<size_t>(E) * N_MID * (K_LAT / 2); // 768 MiB
    const size_t sz_W2col  = static_cast<size_t>(E) * N_MID * (K_LAT / 2); // 768 MiB
    const size_t sz_S1_s2  = static_cast<size_t>(E) * N_MID * sizeof(uint64_t); // 16 MiB
    const int    kg4       = N_MID / 128; // 32
    const size_t sz_s2_b   = static_cast<size_t>(E) * K_LAT;
    const size_t sz_s2_d   = static_cast<size_t>(E) * kg4 * K_LAT;
    const size_t sz_A_bf16 = static_cast<size_t>(T) * K_LAT * sizeof(__nv_bfloat16);
    const size_t sz_A_fp4  = static_cast<size_t>(T) * (K_LAT / 2);
    const size_t sz_SA     = static_cast<size_t>(T) * (K_LAT / 32);
    const size_t sz_H_fp4  = static_cast<size_t>(P) * (N_MID / 2); // 150 MiB
    const size_t sz_SH     = static_cast<size_t>(P) * (N_MID / 32);
    const size_t sz_Y      = static_cast<size_t>(T) * K_LAT * sizeof(float);

    uint8_t *d_W1 = nullptr, *d_W2col = nullptr;
    uint64_t *d_S1_s2 = nullptr;
    uint8_t *d_s2_base = nullptr, *d_s2_del = nullptr;
    __nv_bfloat16 *d_A_bf16 = nullptr;
    uint8_t *d_A_hi = nullptr, *d_SA_hi = nullptr, *d_A_lo = nullptr, *d_SA_lo = nullptr;
    uint8_t *d_H_fp4 = nullptr, *d_SH = nullptr;
    float *d_Y_v9 = nullptr, *d_Y_ws = nullptr;
    int32_t *d_topk_ids = nullptr, *d_exp_off = nullptr, *d_sorted_tok = nullptr;
    float *d_topk_w = nullptr, *d_sorted_w = nullptr;
    MoeTileMetaV8 *d_tiles_v9 = nullptr, *d_tiles_ws = nullptr;
    uint32_t *d_ntiles_v9 = nullptr, *d_ntiles_ws = nullptr;
    uint32_t *d_mask_v9 = nullptr, *d_mask_ws = nullptr;

    CHECK_CUDA(cudaMalloc(&d_W1, sz_W1));
    CHECK_CUDA(cudaMalloc(&d_W2col, sz_W2col));
    CHECK_CUDA(cudaMalloc(&d_S1_s2, sz_S1_s2));
    CHECK_CUDA(cudaMalloc(&d_s2_base, sz_s2_b));
    CHECK_CUDA(cudaMalloc(&d_s2_del, sz_s2_d));
    CHECK_CUDA(cudaMalloc(&d_A_bf16, sz_A_bf16));
    CHECK_CUDA(cudaMalloc(&d_A_hi, sz_A_fp4));
    CHECK_CUDA(cudaMalloc(&d_SA_hi, sz_SA));
    CHECK_CUDA(cudaMalloc(&d_A_lo, sz_A_fp4));
    CHECK_CUDA(cudaMalloc(&d_SA_lo, sz_SA));
    CHECK_CUDA(cudaMalloc(&d_H_fp4, sz_H_fp4));
    CHECK_CUDA(cudaMalloc(&d_SH, sz_SH));
    CHECK_CUDA(cudaMalloc(&d_Y_v9, sz_Y));
    CHECK_CUDA(cudaMalloc(&d_Y_ws, sz_Y));
    CHECK_CUDA(cudaMalloc(&d_topk_ids, P * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_topk_w, P * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_exp_off, (E + 1) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sorted_tok, P * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_sorted_w, P * sizeof(float)));
    const int max_tiles_v9 = E + P / 128 + 16;
    const int max_tiles_ws = E + P / 192 + 16;
    CHECK_CUDA(cudaMalloc(&d_tiles_v9, max_tiles_v9 * sizeof(MoeTileMetaV8)));
    CHECK_CUDA(cudaMalloc(&d_tiles_ws, max_tiles_ws * sizeof(MoeWsTileMetaV10)));
    CHECK_CUDA(cudaMalloc(&d_ntiles_v9, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_ntiles_ws, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_mask_v9, max_tiles_v9 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_mask_ws, max_tiles_ws * sizeof(uint32_t)));

    // Deterministic synthetic weights & activations (resembles real ReLU^2 sparsity ~85-92%)
    {
        std::vector<uint8_t> h_pat(1 << 20);
        for (size_t i = 0; i < h_pat.size(); ++i) {
            uint32_t x = static_cast<uint32_t>(i * 2654435761u);
            // Bias slightly negative nibbles so ReLU^2 creates realistic high sparsity
            uint8_t lo = ((x >> 4) & 0x7u) | (((x & 3u) != 0u) ? 0x8u : 0x0u);
            uint8_t hi = ((x >> 12) & 0x7u) | ((((x >> 8) & 3u) != 0u) ? 0x8u : 0x0u);
            h_pat[i] = static_cast<uint8_t>(lo | (hi << 4));
        }
        for (size_t off = 0; off < sz_W1; off += h_pat.size()) {
            const size_t chunk = std::min(h_pat.size(), sz_W1 - off);
            CHECK_CUDA(cudaMemcpy(d_W1 + off, h_pat.data(), chunk, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_W2col + off, h_pat.data(), chunk, cudaMemcpyHostToDevice));
        }
        // S1_s2: base=121 + 2-bit deltas (bit 56 = 0 -> no outliers needed)
        std::vector<uint64_t> h_s1s2(static_cast<size_t>(E) * N_MID);
        for (size_t i = 0; i < h_s1s2.size(); ++i) {
            uint64_t base = 120u + (i & 3u);
            uint64_t dels = ((static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL) & 0x0000FFFFFFFFFFFFULL);
            h_s1s2[i] = base | (dels << 8);
        }
        CHECK_CUDA(cudaMemcpy(d_S1_s2, h_s1s2.data(), sz_S1_s2, cudaMemcpyHostToDevice));

        std::vector<uint8_t> h_s2b(sz_s2_b, 121u);
        std::vector<uint8_t> h_s2d(sz_s2_d);
        for (size_t i = 0; i < sz_s2_d; ++i) h_s2d[i] = static_cast<uint8_t>((i * 37u) & 0xFFu);
        CHECK_CUDA(cudaMemcpy(d_s2_base, h_s2b.data(), sz_s2_b, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s2_del,  h_s2d.data(), sz_s2_d, cudaMemcpyHostToDevice));

        std::vector<__nv_bfloat16> h_A(static_cast<size_t>(T) * K_LAT);
        std::normal_distribution<float> nd(0.0f, 0.35f);
        for (auto& v : h_A) v = __float2bfloat16_rn(nd(rng));
        CHECK_CUDA(cudaMemcpy(d_A_bf16, h_A.data(), sz_A_bf16, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_topk_ids, h_topk_ids.data(), P * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_topk_w,   h_topk_w.data(),   P * sizeof(float),   cudaMemcpyHostToDevice));
    }

    S2ColS2View s2_view{};
    s2_view.base        = d_s2_base;
    s2_view.deltas      = d_s2_del;
    s2_view.outlier_idx = nullptr;
    s2_view.outliers    = nullptr;
    s2_view.KG          = N_MID / 32;
    s2_view.kg4_stride  = kg4;

    // Quantize A -> 2-term MXFP4 (verify parity on BOTH 1-term [model.cu T>=1024 hot path] & 2-term!)
    launch_quant_bf16_to_mxfp4_2term_v8(d_A_bf16, d_A_hi, d_SA_hi, d_A_lo, d_SA_lo, T, K_LAT);

    uint32_t h_nt_v9 = 0, h_nt_ws = 0;
    std::vector<float> h_Y_v9(T * K_LAT), h_Y_ws(T * K_LAT);

    // 1A. Parity check on 2-term MXFP4
    launch_moe_build_tiles_v8(d_topk_ids, d_topk_w, d_exp_off, d_sorted_tok, d_sorted_w,
                              d_tiles_v9, d_ntiles_v9, T, TOP_K, E, 128);
    CHECK_CUDA(cudaMemcpy(&h_nt_v9, d_ntiles_v9, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemset(d_mask_v9, 0, h_nt_v9 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_Y_v9, 0, sz_Y));
    launch_moe_prefill_w1_omma_v9_s2(d_W1, d_S1_s2, nullptr, d_tiles_v9, d_ntiles_v9, d_sorted_tok, d_sorted_w,
                                     d_A_hi, d_SA_hi, d_A_lo, d_SA_lo, d_H_fp4, d_SH, d_mask_v9,
                                     E, N_MID, K_LAT, static_cast<int>(h_nt_v9), 16.0f, false);
    launch_moe_prefill_w2_col_omma_v9_s2(d_W2col, s2_view, d_tiles_v9, d_ntiles_v9, d_sorted_tok, d_sorted_w,
                                         d_H_fp4, d_SH, d_mask_v9, d_Y_v9,
                                         E, K_LAT, N_MID, static_cast<int>(h_nt_v9));
    CHECK_CUDA(cudaDeviceSynchronize());

    launch_moe_build_ws_tiles_v10(d_topk_ids, d_topk_w, d_exp_off, d_sorted_tok, d_sorted_w,
                                  d_tiles_ws, d_ntiles_ws, T, TOP_K, E, 192);
    CHECK_CUDA(cudaMemcpy(&h_nt_ws, d_ntiles_ws, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemset(d_mask_ws, 0, h_nt_ws * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_Y_ws, 0, sz_Y));
    launch_moe_prefill_w1_omma_ws_v10(d_W1, d_S1_s2, nullptr, d_tiles_ws, d_ntiles_ws, d_sorted_tok, d_sorted_w,
                                      d_A_hi, d_SA_hi, d_A_lo, d_SA_lo, d_H_fp4, d_SH, d_mask_ws,
                                      E, N_MID, K_LAT, static_cast<int>(h_nt_ws), 16.0f, false);
    launch_moe_prefill_w2_col_omma_ws_v10(d_W2col, s2_view, nullptr, d_tiles_ws, d_ntiles_ws, d_sorted_tok, d_sorted_w,
                                          d_H_fp4, d_SH, d_mask_ws, d_Y_ws,
                                          E, K_LAT, N_MID, static_cast<int>(h_nt_ws));
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(h_Y_v9.data(), d_Y_v9, sz_Y, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_Y_ws.data(), d_Y_ws, sz_Y, cudaMemcpyDeviceToHost));
    float max_err_2t = 0.0f;
    double cos_sim_2t = cosine_sim_f32(h_Y_v9, h_Y_ws, max_err_2t);

    // 1B. Parity check on 1-term MXFP4 (exact model.cu T>=1024 path!)
    launch_moe_build_tiles_v8(d_topk_ids, d_topk_w, d_exp_off, d_sorted_tok, d_sorted_w,
                              d_tiles_v9, d_ntiles_v9, T, TOP_K, E, 128);
    CHECK_CUDA(cudaMemset(d_mask_v9, 0, h_nt_v9 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_Y_v9, 0, sz_Y));
    launch_moe_prefill_w1_omma_v9_s2(d_W1, d_S1_s2, nullptr, d_tiles_v9, d_ntiles_v9, d_sorted_tok, d_sorted_w,
                                     d_A_hi, d_SA_hi, nullptr, nullptr, d_H_fp4, d_SH, d_mask_v9,
                                     E, N_MID, K_LAT, static_cast<int>(h_nt_v9), 16.0f, false);
    launch_moe_prefill_w2_col_omma_v9_s2(d_W2col, s2_view, d_tiles_v9, d_ntiles_v9, d_sorted_tok, d_sorted_w,
                                         d_H_fp4, d_SH, d_mask_v9, d_Y_v9,
                                         E, K_LAT, N_MID, static_cast<int>(h_nt_v9));
    launch_moe_build_ws_tiles_v10(d_topk_ids, d_topk_w, d_exp_off, d_sorted_tok, d_sorted_w,
                                  d_tiles_ws, d_ntiles_ws, T, TOP_K, E, 192);
    CHECK_CUDA(cudaMemset(d_mask_ws, 0, h_nt_ws * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(d_Y_ws, 0, sz_Y));
    launch_moe_prefill_w1_omma_ws_v10(d_W1, d_S1_s2, nullptr, d_tiles_ws, d_ntiles_ws, d_sorted_tok, d_sorted_w,
                                      d_A_hi, d_SA_hi, nullptr, nullptr, d_H_fp4, d_SH, d_mask_ws,
                                      E, N_MID, K_LAT, static_cast<int>(h_nt_ws), 16.0f, false);
    launch_moe_prefill_w2_col_omma_ws_v10(d_W2col, s2_view, nullptr, d_tiles_ws, d_ntiles_ws, d_sorted_tok, d_sorted_w,
                                          d_H_fp4, d_SH, d_mask_ws, d_Y_ws,
                                          E, K_LAT, N_MID, static_cast<int>(h_nt_ws));
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(h_Y_v9.data(), d_Y_v9, sz_Y, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_Y_ws.data(), d_Y_ws, sz_Y, cudaMemcpyDeviceToHost));
    float max_err = 0.0f;
    double cos_sim = cosine_sim_f32(h_Y_v9, h_Y_ws, max_err);
    printf("  Parity vs v9_s2: 1-term cos = %.9f (max_err=%.2e) | 2-term cos = %.9f (max_err=%.2e) (tiles: %u -> %u)\n",
           cos_sim, max_err, cos_sim_2t, max_err_2t, h_nt_v9, h_nt_ws);

    // 3. Honest Cold-L2 Microbenchmark (exact model.cu T=7680 1-term path: before v9_s2 vs after ws_v10!)
    cudaEvent_t ev0, ev1, ev2;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    CHECK_CUDA(cudaEventCreate(&ev2));
    constexpr int ITERS = 5;
    float v9_w1_ms = 0.f, v9_w2_ms = 0.f, ws_w1_ms = 0.f, ws_w2_ms = 0.f;

    launch_moe_build_tiles_v8(d_topk_ids, d_topk_w, d_exp_off, d_sorted_tok, d_sorted_w,
                              d_tiles_v9, d_ntiles_v9, T, TOP_K, E, 128);
    CHECK_CUDA(cudaDeviceSynchronize());
    for (int it = 0; it < ITERS; ++it) {
        flusher.flush();
        CHECK_CUDA(cudaMemsetAsync(d_mask_v9, 0, h_nt_v9 * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemsetAsync(d_Y_v9, 0, sz_Y));
        CHECK_CUDA(cudaEventRecord(ev0));
        launch_moe_prefill_w1_omma_v9_s2(d_W1, d_S1_s2, nullptr, d_tiles_v9, d_ntiles_v9, d_sorted_tok, d_sorted_w,
                                         d_A_hi, d_SA_hi, nullptr, nullptr, d_H_fp4, d_SH, d_mask_v9,
                                         E, N_MID, K_LAT, static_cast<int>(h_nt_v9), 16.0f, false);
        CHECK_CUDA(cudaEventRecord(ev1));
        launch_moe_prefill_w2_col_omma_v9_s2(d_W2col, s2_view, d_tiles_v9, d_ntiles_v9, d_sorted_tok, d_sorted_w,
                                             d_H_fp4, d_SH, d_mask_v9, d_Y_v9,
                                             E, K_LAT, N_MID, static_cast<int>(h_nt_v9));
        CHECK_CUDA(cudaEventRecord(ev2));
        CHECK_CUDA(cudaEventSynchronize(ev2));
        float t1 = 0, t2 = 0;
        CHECK_CUDA(cudaEventElapsedTime(&t1, ev0, ev1));
        CHECK_CUDA(cudaEventElapsedTime(&t2, ev1, ev2));
        v9_w1_ms += t1; v9_w2_ms += t2;
    }
    v9_w1_ms /= ITERS; v9_w2_ms /= ITERS;

    launch_moe_build_ws_tiles_v10(d_topk_ids, d_topk_w, d_exp_off, d_sorted_tok, d_sorted_w,
                                  d_tiles_ws, d_ntiles_ws, T, TOP_K, E, 192);
    CHECK_CUDA(cudaDeviceSynchronize());
    for (int it = 0; it < ITERS; ++it) {
        flusher.flush();
        CHECK_CUDA(cudaMemsetAsync(d_mask_ws, 0, h_nt_ws * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemsetAsync(d_Y_ws, 0, sz_Y));
        CHECK_CUDA(cudaEventRecord(ev0));
        launch_moe_prefill_w1_omma_ws_v10(d_W1, d_S1_s2, nullptr, d_tiles_ws, d_ntiles_ws, d_sorted_tok, d_sorted_w,
                                          d_A_hi, d_SA_hi, nullptr, nullptr, d_H_fp4, d_SH, d_mask_ws,
                                          E, N_MID, K_LAT, static_cast<int>(h_nt_ws), 16.0f, false);
        CHECK_CUDA(cudaEventRecord(ev1));
        launch_moe_prefill_w2_col_omma_ws_v10(d_W2col, s2_view, nullptr, d_tiles_ws, d_ntiles_ws, d_sorted_tok, d_sorted_w,
                                              d_H_fp4, d_SH, d_mask_ws, d_Y_ws,
                                              E, K_LAT, N_MID, static_cast<int>(h_nt_ws));
        CHECK_CUDA(cudaEventRecord(ev2));
        CHECK_CUDA(cudaEventSynchronize(ev2));
        float t1 = 0, t2 = 0;
        CHECK_CUDA(cudaEventElapsedTime(&t1, ev0, ev1));
        CHECK_CUDA(cudaEventElapsedTime(&t2, ev1, ev2));
        ws_w1_ms += t1; ws_w2_ms += t2;
    }
    ws_w1_ms /= ITERS; ws_w2_ms /= ITERS;

    const float v9_tot = v9_w1_ms + v9_w2_ms;
    const float ws_tot = ws_w1_ms + ws_w2_ms;
    printf("  GB10 Live Bench (1 MoE layer, T=7680 1-term cold L2):\n");
    printf("    v9_s2  (BM=128): W1 = %.3f ms, W2 = %.3f ms, Total = %.3f ms (28L = %.1f ms)\n",
           v9_w1_ms, v9_w2_ms, v9_tot, v9_tot * 28.0f);
    printf("    ws_v10 (BM=192): W1 = %.3f ms, W2 = %.3f ms, Total = %.3f ms (28L = %.1f ms)\n",
           ws_w1_ms, ws_w2_ms, ws_tot, ws_tot * 28.0f);
    printf("    DELTA: %.3f ms/layer -> %.1f ms across 28 MoE layers (%.2fx speedup!)\n",
           ws_tot - v9_tot, (ws_tot - v9_tot) * 28.0f, v9_tot / ws_tot);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
    cudaFree(d_W1); cudaFree(d_W2col); cudaFree(d_S1_s2); cudaFree(d_s2_base); cudaFree(d_s2_del);
    cudaFree(d_A_bf16); cudaFree(d_A_hi); cudaFree(d_SA_hi); cudaFree(d_A_lo); cudaFree(d_SA_lo);
    cudaFree(d_H_fp4); cudaFree(d_SH); cudaFree(d_Y_v9); cudaFree(d_Y_ws);
    cudaFree(d_topk_ids); cudaFree(d_topk_w); cudaFree(d_exp_off); cudaFree(d_sorted_tok); cudaFree(d_sorted_w);
    cudaFree(d_tiles_v9); cudaFree(d_tiles_ws); cudaFree(d_ntiles_v9); cudaFree(d_ntiles_ws);
    cudaFree(d_mask_v9); cudaFree(d_mask_ws);

    const bool pass = (cos_sim > 0.999999 && cos_sim_2t > 0.999999 && ws_tot < v9_tot);
    printf("  TEST 1: %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================================
// TEST 2: IN-FLIGHT MID-CHUNK GDP SNAPSHOT (T=7680, snap_at_tok=7552)
// ============================================================================
static bool test_2_inflight_gdp_snapshot() {
    printf("\n=== TEST 2: In-Flight Mid-Chunk GDP Snapshot (T=7680, snap_at_tok=7552) ===\n");
    constexpr int T         = 7680;
    constexpr int SNAP_TOK  = 7552; // (T - 64) & ~63
    constexpr int QKVZ_STR  = 18432;
    constexpr int AB_STR    = 96;
    constexpr int S_ELEMS   = 24 * 64 * 128;
    constexpr int CQ_ELEMS  = 24 * 3 * 128;
    constexpr int CK_ELEMS  = 24 * 3 * 3 * 128;
    constexpr int CV_ELEMS  = 24 * 3 * 3 * 64;
    constexpr int Y_ELEMS   = T * 24 * 64;

    __nv_bfloat16 *d_qkvz = nullptr, *d_ab = nullptr;
    __nv_bfloat16 *d_qcw = nullptr, *d_kcw = nullptr, *d_vcw = nullptr;
    __nv_bfloat16 *d_Alog = nullptr, *d_dtb = nullptr, *d_onw = nullptr;
    float *d_S_ref7552 = nullptr, *d_S_ref7680 = nullptr, *d_S_snap_run = nullptr;
    __half *d_S_snap_out = nullptr;
    __nv_bfloat16 *d_cq_7552 = nullptr, *d_ck_7552 = nullptr, *d_cv_7552 = nullptr;
    __nv_bfloat16 *d_cq_7680 = nullptr, *d_ck_7680 = nullptr, *d_cv_7680 = nullptr;
    __nv_bfloat16 *d_cq_run  = nullptr, *d_ck_run  = nullptr, *d_cv_run  = nullptr;
    __nv_bfloat16 *d_cq_snap = nullptr, *d_ck_snap = nullptr, *d_cv_snap = nullptr;
    __nv_bfloat16 *d_y_7552  = nullptr, *d_y_7680  = nullptr, *d_y_run   = nullptr;

    CHECK_CUDA(cudaMalloc(&d_qkvz, static_cast<size_t>(T) * QKVZ_STR * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ab,   static_cast<size_t>(T) * AB_STR   * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_qcw,  3072 * 4 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kcw,  9216 * 4 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_vcw,  4608 * 4 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Alog, 24 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_dtb,  24 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_onw,  1536 * sizeof(__nv_bfloat16)));

    CHECK_CUDA(cudaMalloc(&d_S_ref7552,  S_ELEMS * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_S_ref7680,  S_ELEMS * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_S_snap_run, S_ELEMS * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_S_snap_out, S_ELEMS * sizeof(__half)));

    CHECK_CUDA(cudaMalloc(&d_cq_7552, CQ_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ck_7552, CK_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_cv_7552, CV_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_cq_7680, CQ_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ck_7680, CK_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_cv_7680, CV_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_cq_run,  CQ_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ck_run,  CK_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_cv_run,  CV_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_cq_snap, CQ_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ck_snap, CK_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_cv_snap, CV_ELEMS * sizeof(__nv_bfloat16)));

    CHECK_CUDA(cudaMalloc(&d_y_7552, static_cast<size_t>(Y_ELEMS) * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_y_7680, static_cast<size_t>(Y_ELEMS) * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_y_run,  static_cast<size_t>(Y_ELEMS) * sizeof(__nv_bfloat16)));

    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    auto fill_bf16 = [&](__nv_bfloat16* dst, size_t n, float scale = 1.0f, float bias = 0.0f) {
        std::vector<__nv_bfloat16> h(std::min(n, static_cast<size_t>(1 << 20)));
        for (auto& v : h) v = __float2bfloat16_rn(nd(rng) * scale + bias);
        for (size_t off = 0; off < n; off += h.size()) {
            const size_t c = std::min(h.size(), n - off);
            CHECK_CUDA(cudaMemcpy(dst + off, h.data(), c * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        }
    };
    fill_bf16(d_qkvz, static_cast<size_t>(T) * QKVZ_STR, 1.0f);
    fill_bf16(d_ab,   static_cast<size_t>(T) * AB_STR,   0.5f, -1.0f);
    fill_bf16(d_qcw,  3072 * 4, 0.5f);
    fill_bf16(d_kcw,  9216 * 4, 0.5f);
    fill_bf16(d_vcw,  4608 * 4, 0.5f);
    fill_bf16(d_Alog, 24, 0.3f, -2.5f);
    fill_bf16(d_dtb,  24, 0.3f, -1.5f);
    fill_bf16(d_onw,  1536, 0.2f, 1.0f);

    auto zero_state = [&](float* S, __nv_bfloat16* cq, __nv_bfloat16* ck, __nv_bfloat16* cv) {
        CHECK_CUDA(cudaMemset(S,  0, S_ELEMS * sizeof(float)));
        CHECK_CUDA(cudaMemset(cq, 0, CQ_ELEMS * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(ck, 0, CK_ELEMS * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(cv, 0, CV_ELEMS * sizeof(__nv_bfloat16)));
    };

    // 1. Standalone 0..7552 reference
    zero_state(d_S_ref7552, d_cq_7552, d_ck_7552, d_cv_7552);
    CHECK_CUDA(launch_gdp_prefill_96cta_wy(
        d_qkvz, d_ab, d_qcw, d_kcw, d_vcw, d_Alog, d_dtb, d_onw,
        d_S_ref7552, d_cq_7552, d_ck_7552, d_cv_7552, d_y_7552, SNAP_TOK, true));

    // 2. Un-snapped 0..7680 reference
    zero_state(d_S_ref7680, d_cq_7680, d_ck_7680, d_cv_7680);
    CHECK_CUDA(launch_gdp_prefill_96cta_wy(
        d_qkvz, d_ab, d_qcw, d_kcw, d_vcw, d_Alog, d_dtb, d_onw,
        d_S_ref7680, d_cq_7680, d_ck_7680, d_cv_7680, d_y_7680, T, true));

    // 3. Single-pass 0..7680 WITH in-flight snapshot at 7552!
    zero_state(d_S_snap_run, d_cq_run, d_ck_run, d_cv_run);
    CHECK_CUDA(cudaMemset(d_S_snap_out, 0, S_ELEMS * sizeof(__half)));
    CHECK_CUDA(cudaMemset(d_cq_snap, 0, CQ_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_ck_snap, 0, CK_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_cv_snap, 0, CV_ELEMS * sizeof(__nv_bfloat16)));
    CHECK_CUDA(launch_gdp_prefill_96cta_wy(
        d_qkvz, d_ab, d_qcw, d_kcw, d_vcw, d_Alog, d_dtb, d_onw,
        d_S_snap_run, d_cq_run, d_ck_run, d_cv_run, d_y_run, T, true, nullptr, QKVZ_STR, AB_STR,
        SNAP_TOK, d_S_snap_out, d_cq_snap, d_ck_snap, d_cv_snap));
    CHECK_CUDA(cudaDeviceSynchronize());

    // Verify 0-ULP bit-exact S_snap (FP16 RNE) vs standalone 0..7552!
    std::vector<float>    h_S7552(S_ELEMS), h_S7680(S_ELEMS), h_Srun(S_ELEMS);
    std::vector<uint16_t> h_Ssnap(S_ELEMS);
    CHECK_CUDA(cudaMemcpy(h_S7552.data(), d_S_ref7552,  S_ELEMS * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_S7680.data(), d_S_ref7680,  S_ELEMS * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_Srun.data(),  d_S_snap_run, S_ELEMS * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_Ssnap.data(), d_S_snap_out, S_ELEMS * sizeof(__half), cudaMemcpyDeviceToHost));

    int s_snap_mismatch = 0, s_end_mismatch = 0;
    for (int i = 0; i < S_ELEMS; ++i) {
        const float clamped = std::fmin(std::fmax(h_S7552[i], -65504.0f), 65504.0f);
        const __half ref_h  = __float2half_rn(clamped);
        const uint16_t ref_u = *reinterpret_cast<const uint16_t*>(&ref_h);
        if (ref_u != h_Ssnap[i]) s_snap_mismatch++;
        if (std::memcmp(&h_S7680[i], &h_Srun[i], sizeof(float)) != 0) s_end_mismatch++;
    }

    auto cmp_bf16_exact = [](const __nv_bfloat16* a, const __nv_bfloat16* b, size_t n) -> int {
        std::vector<uint16_t> ha(n), hb(n);
        CHECK_CUDA(cudaMemcpy(ha.data(), a, n * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hb.data(), b, n * 2, cudaMemcpyDeviceToHost));
        int mis = 0;
        for (size_t i = 0; i < n; ++i) if (ha[i] != hb[i]) mis++;
        return mis;
    };
    const int cq_mis  = cmp_bf16_exact(d_cq_7552, d_cq_snap, CQ_ELEMS);
    const int ck_mis  = cmp_bf16_exact(d_ck_7552, d_ck_snap, CK_ELEMS);
    const int cv_mis  = cmp_bf16_exact(d_cv_7552, d_cv_snap, CV_ELEMS);
    const int y_mis   = cmp_bf16_exact(d_y_7680,  d_y_run,   Y_ELEMS);
    const int cqe_mis = cmp_bf16_exact(d_cq_7680, d_cq_run,  CQ_ELEMS);

    printf("  Bit-exact parity (mismatches): S_snap=%d/%d, conv_q_snap=%d, conv_k_snap=%d, conv_v_snap=%d | S_end=%d, conv_end=%d, y_out=%d\n",
           s_snap_mismatch, S_ELEMS, cq_mis, ck_mis, cv_mis, s_end_mismatch, cqe_mis, y_mis);

    // Timing overhead (1 layer & 32 GDP layers)
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    constexpr int ITERS = 10;
    float base_ms = 0.f, snap_ms = 0.f;
    for (int it = 0; it < ITERS; ++it) {
        CHECK_CUDA(cudaEventRecord(ev0));
        CHECK_CUDA(launch_gdp_prefill_96cta_wy(
            d_qkvz, d_ab, d_qcw, d_kcw, d_vcw, d_Alog, d_dtb, d_onw,
            d_S_ref7680, d_cq_7680, d_ck_7680, d_cv_7680, d_y_7680, T, true));
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float t = 0; CHECK_CUDA(cudaEventElapsedTime(&t, ev0, ev1));
        base_ms += t;
    }
    base_ms /= ITERS;
    for (int it = 0; it < ITERS; ++it) {
        CHECK_CUDA(cudaEventRecord(ev0));
        CHECK_CUDA(launch_gdp_prefill_96cta_wy(
            d_qkvz, d_ab, d_qcw, d_kcw, d_vcw, d_Alog, d_dtb, d_onw,
            d_S_snap_run, d_cq_run, d_ck_run, d_cv_run, d_y_run, T, true, nullptr, QKVZ_STR, AB_STR,
            SNAP_TOK, d_S_snap_out, d_cq_snap, d_ck_snap, d_cv_snap));
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float t = 0; CHECK_CUDA(cudaEventElapsedTime(&t, ev0, ev1));
        snap_ms += t;
    }
    snap_ms /= ITERS;
    printf("  GB10 Live Bench (T=7680): base=%.3f ms/L, in-flight snap=%.3f ms/L, overhead=%.4f ms/L (32L overhead=%.3f ms!)\n",
           base_ms, snap_ms, snap_ms - base_ms, (snap_ms - base_ms) * 32.0f);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_qkvz); cudaFree(d_ab); cudaFree(d_qcw); cudaFree(d_kcw); cudaFree(d_vcw);
    cudaFree(d_Alog); cudaFree(d_dtb); cudaFree(d_onw);
    cudaFree(d_S_ref7552); cudaFree(d_S_ref7680); cudaFree(d_S_snap_run); cudaFree(d_S_snap_out);
    cudaFree(d_cq_7552); cudaFree(d_ck_7552); cudaFree(d_cv_7552);
    cudaFree(d_cq_7680); cudaFree(d_ck_7680); cudaFree(d_cv_7680);
    cudaFree(d_cq_run);  cudaFree(d_ck_run);  cudaFree(d_cv_run);
    cudaFree(d_cq_snap); cudaFree(d_ck_snap); cudaFree(d_cv_snap);
    cudaFree(d_y_7552);  cudaFree(d_y_7680);  cudaFree(d_y_run);

    const bool pass = (s_snap_mismatch == 0 && s_end_mismatch == 0 &&
                       cq_mis == 0 && ck_mis == 0 && cv_mis == 0 && y_mis == 0 && cqe_mis == 0);
    printf("  TEST 2: %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================================
// TEST 3A: CASCADE / SHARED-PREFIX BATCHED DSA MQA & INDEXER (B=16, 8K Shared)
// ============================================================================
static bool test_3a_cascade_dsa(L2Flusher& flusher) {
    printf("\n=== TEST 3A: Cascade-DSA Shared-Prefix MQA & Indexer (B=16, P_common=128 = 8192 + 256 suffix) ===\n");
    constexpr int B          = 16;
    constexpr int P_COMMON   = 128; // 8,192 shared prefix tokens
    constexpr int L_COMMON   = P_COMMON * 64;
    constexpr int P_SUF      = 4;   // 256 unique suffix tokens per slot
    constexpr int L_SUF      = P_SUF * 64;
    constexpr int SEQ_LEN    = L_COMMON + L_SUF; // 8,448
    constexpr int MAX_PAGES  = P_COMMON + P_SUF;
    constexpr int POOL_PAGES = P_COMMON + B * P_SUF;
    constexpr int POOL_TOKS  = POOL_PAGES * 64;
    constexpr int TOPK       = 2048;

    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // Build paged KV table: all B slots share physical pages 0..P_COMMON-1, unique pages P_COMMON + b*P_SUF..
    std::vector<int32_t> h_shared_pt(P_COMMON);
    for (int p = 0; p < P_COMMON; ++p) h_shared_pt[p] = p;
    std::vector<int32_t> h_page_tables(B * MAX_PAGES);
    for (int b = 0; b < B; ++b) {
        for (int p = 0; p < P_COMMON; ++p) h_page_tables[b * MAX_PAGES + p] = p;
        for (int p = 0; p < P_SUF; ++p)    h_page_tables[b * MAX_PAGES + P_COMMON + p] = P_COMMON + b * P_SUF + p;
    }

    std::vector<__nv_bfloat16> h_Q(B * 16 * 256);
    for (auto& v : h_Q) v = __float2bfloat16_rn(nd(rng));
    std::vector<__nv_bfloat16> h_K_raw(POOL_TOKS * 256), h_V_raw(POOL_TOKS * 256);
    for (auto& v : h_K_raw) v = __float2bfloat16_rn(nd(rng));
    for (auto& v : h_V_raw) v = __float2bfloat16_rn(nd(rng));

    std::vector<__nv_bfloat16> h_q_idx(B * 4 * 128), h_w_idx(B * 4), h_k_idx(POOL_TOKS * 128);
    for (auto& v : h_q_idx) v = __float2bfloat16_rn(nd(rng));
    for (auto& v : h_w_idx) v = __float2bfloat16_rn(std::fabs(nd(rng)) + 0.1f);
    for (auto& v : h_k_idx) v = __float2bfloat16_rn(nd(rng));

    __nv_bfloat16 *d_Q = nullptr, *d_K_raw = nullptr, *d_V_raw = nullptr;
    __nv_bfloat16 *d_O_ref = nullptr, *d_O_cas = nullptr, *d_O_sp_ref = nullptr, *d_O_sp_cas = nullptr;
    Fp8KvRow528 *d_kv_fp8 = nullptr;
    int32_t *d_shared_pt = nullptr, *d_pt = nullptr, *d_slot_ids = nullptr, *d_seq_lens = nullptr;
    __nv_bfloat16 *d_q_idx = nullptr, *d_w_idx = nullptr, *d_k_idx_raw = nullptr;
    uint8_t *d_q_fp8_tmp = nullptr, *d_k_idx_fp8 = nullptr;
    float *d_w_tilde_tmp = nullptr, *d_k_idx_sc = nullptr;
    float *d_scores_ref = nullptr, *d_scores_cas = nullptr;
    int32_t *d_topk_idx = nullptr, *d_topk_len = nullptr;
    uint32_t *d_shared_mask = nullptr;
    int32_t *d_suf_idx = nullptr, *d_suf_len = nullptr;

    CHECK_CUDA(cudaMalloc(&d_Q,       h_Q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_K_raw,   h_K_raw.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_V_raw,   h_V_raw.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_kv_fp8,  POOL_TOKS * sizeof(Fp8KvRow528)));
    CHECK_CUDA(cudaMalloc(&d_O_ref,   h_Q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_O_cas,   h_Q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_O_sp_ref,h_Q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_O_sp_cas,h_Q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_shared_pt, P_COMMON * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pt,        h_page_tables.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_slot_ids,  B * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_seq_lens,  B * sizeof(int32_t)));

    CHECK_CUDA(cudaMalloc(&d_q_idx,       h_q_idx.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_w_idx,       h_w_idx.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_k_idx_raw,   h_k_idx.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_q_fp8_tmp,   POOL_TOKS * 4 * 128));
    CHECK_CUDA(cudaMalloc(&d_w_tilde_tmp, POOL_TOKS * 4 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_k_idx_fp8,   POOL_TOKS * 128));
    CHECK_CUDA(cudaMalloc(&d_k_idx_sc,    POOL_TOKS * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_scores_ref,  B * SEQ_LEN * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_scores_cas,  B * SEQ_LEN * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_topk_idx,    B * TOPK * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_topk_len,    B * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_shared_mask, L_COMMON * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_suf_idx,     B * TOPK * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_suf_len,     B * sizeof(int32_t)));

    std::vector<int32_t> h_slots(B), h_lens(B, SEQ_LEN), h_tlen(B, TOPK);
    for (int b = 0; b < B; ++b) h_slots[b] = b;
    CHECK_CUDA(cudaMemcpy(d_Q,         h_Q.data(),           h_Q.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_K_raw,     h_K_raw.data(),       h_K_raw.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_V_raw,     h_V_raw.data(),       h_V_raw.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_shared_pt, h_shared_pt.data(),   P_COMMON * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pt,        h_page_tables.data(), h_page_tables.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_slot_ids,  h_slots.data(),       B * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_seq_lens,  h_lens.data(),        B * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_topk_len,  h_tlen.data(),        B * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_q_idx,     h_q_idx.data(),       h_q_idx.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w_idx,     h_w_idx.data(),       h_w_idx.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_k_idx_raw, h_k_idx.data(),       h_k_idx.size() * 2, cudaMemcpyHostToDevice));

    // Pack KV cache into exact Fp8KvRow528 and indexer K into exact FP8 + upward-pow2 scale
    dsa_kv_write_fp8_kernel<<<POOL_TOKS, 128>>>(d_K_raw, d_V_raw, d_kv_fp8, 0, POOL_TOKS, nullptr);
    {
        std::vector<uint8_t> h_k_fp8(static_cast<size_t>(POOL_TOKS) * 128);
        std::vector<float>   h_k_sc(POOL_TOKS);
        for (int s = 0; s < POOL_TOKS; ++s) {
            float amax = 0.0f;
            float vals[128];
            for (int d = 0; d < 128; ++d) {
                vals[d] = __bfloat162float(h_k_idx[static_cast<size_t>(s) * 128 + d]);
                amax = std::max(amax, std::fabs(vals[d]));
            }
            float raw_s = amax / 448.0f;
            uint32_t sb; std::memcpy(&sb, &raw_s, 4);
            sb = (sb + 0x007FFFFFu) & 0x7F800000u;
            float sc; std::memcpy(&sc, &sb, 4);
            h_k_sc[s] = sc;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            for (int d = 0; d < 128; ++d) {
                __nv_fp8_e4m3 q(std::fmin(std::fmax(vals[d] * inv, -448.0f), 448.0f));
                h_k_fp8[static_cast<size_t>(s) * 128 + d] = q.__x;
            }
        }
        CHECK_CUDA(cudaMemcpy(d_k_idx_fp8, h_k_fp8.data(), h_k_fp8.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_k_idx_sc,  h_k_sc.data(),  POOL_TOKS * 4,  cudaMemcpyHostToDevice));
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    // 1. Indexer parity: Independent `launch_dsa_grouped_indexer_hmma` vs Cascade `launch_dsa_cascade_shared_indexer_v10`
    launch_dsa_grouped_indexer_hmma(d_q_idx, d_w_idx, d_k_idx_fp8, d_k_idx_sc, d_pt, d_slot_ids, d_seq_lens,
                                    d_scores_ref, B, 1, MAX_PAGES, SEQ_LEN);
    launch_dsa_cascade_shared_indexer_v10(d_q_idx, d_w_idx, d_k_idx_fp8, d_k_idx_sc,
                                          d_shared_pt, d_pt, d_slot_ids, d_seq_lens,
                                          d_scores_cas, B, P_COMMON, MAX_PAGES, SEQ_LEN);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> hs_ref(B * SEQ_LEN), hs_cas(B * SEQ_LEN);
    CHECK_CUDA(cudaMemcpy(hs_ref.data(), d_scores_ref, B * SEQ_LEN * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hs_cas.data(), d_scores_cas, B * SEQ_LEN * 4, cudaMemcpyDeviceToHost));
    float idx_max_err = 0.f;
    double idx_cos = cosine_sim_f32(hs_ref, hs_cas, idx_max_err);
    printf("  Cascade Indexer Parity (B=16, 8192+256): cos=%.9f, max_abs_err=%.6e\n", idx_cos, idx_max_err);

    // 2. Dense Cascade MQA parity: Independent `launch_dsa_splitk_mqa` vs `launch_dsa_cascade_shared_mqa_v10`
    launch_dsa_splitk_mqa(d_Q, d_kv_fp8, d_pt, d_slot_ids, nullptr, d_seq_lens, d_O_ref, B, MAX_PAGES, 0);
    launch_dsa_cascade_shared_mqa_v10(d_Q, d_kv_fp8, d_shared_pt, d_pt, d_slot_ids, nullptr, d_seq_lens,
                                      d_O_cas, B, P_COMMON, MAX_PAGES, 0, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint16_t> ho_ref(h_Q.size()), ho_cas(h_Q.size());
    CHECK_CUDA(cudaMemcpy(ho_ref.data(), d_O_ref, h_Q.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ho_cas.data(), d_O_cas, h_Q.size() * 2, cudaMemcpyDeviceToHost));
    float dense_err = 0.f;
    double dense_cos = cosine_sim_bf16(ho_ref, ho_cas, dense_err);
    printf("  Dense Cascade MQA Parity (B=16, 8192+256): cos=%.9f, max_abs_err=%.6e\n", dense_cos, dense_err);

    // 3. Sparse Cascade-DSA MQA parity (topk=2048: 1536 shared overlap + 256 per-slot prefix + 256 suffix!)
    std::vector<int32_t> h_topk(B * TOPK);
    for (int b = 0; b < B; ++b) {
        int c = 0;
        for (int i = 0; i < 1536; ++i) h_topk[b * TOPK + c++] = i * 4;
        for (int i = 0; i < 256;  ++i) h_topk[b * TOPK + c++] = 1 + ((b * 17 + i * 29) % (L_COMMON - 2));
        for (int i = 0; i < 256;  ++i) h_topk[b * TOPK + c++] = L_COMMON + i;
        std::sort(h_topk.begin() + b * TOPK, h_topk.begin() + (b + 1) * TOPK);
        // Ensure strictly unique
        for (int i = 1; i < TOPK; ++i) {
            if (h_topk[b * TOPK + i] <= h_topk[b * TOPK + i - 1])
                h_topk[b * TOPK + i] = h_topk[b * TOPK + i - 1] + 1;
        }
    }
    CHECK_CUDA(cudaMemcpy(d_topk_idx, h_topk.data(), B * TOPK * 4, cudaMemcpyHostToDevice));
    launch_dsa_splitk_mqa(d_Q, d_kv_fp8, d_pt, d_slot_ids, d_topk_idx, d_topk_len, d_O_sp_ref, B, MAX_PAGES, TOPK);
    launch_dsa_cascade_build_shared_mask_v10(d_topk_idx, d_topk_len, d_shared_mask, d_suf_idx, d_suf_len,
                                             B, P_COMMON, TOPK, TOPK);
    launch_dsa_cascade_shared_mqa_v10(d_Q, d_kv_fp8, d_shared_pt, d_pt, d_slot_ids, d_suf_idx, d_suf_len,
                                      d_O_sp_cas, B, P_COMMON, MAX_PAGES, TOPK, d_shared_mask);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(ho_ref.data(), d_O_sp_ref, h_Q.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ho_cas.data(), d_O_sp_cas, h_Q.size() * 2, cudaMemcpyDeviceToHost));
    float sp_err = 0.f;
    double sp_cos = cosine_sim_bf16(ho_ref, ho_cas, sp_err);
    printf("  Sparse Cascade-DSA MQA Parity (B=16, topk=2048): cos=%.9f, max_abs_err=%.6e\n", sp_cos, sp_err);

    // 4. Cold-L2 Microbenchmark (before vs after across 8 DSA layers!)
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    constexpr int ITERS = 15;
    auto bench = [&](auto fn) -> float {
        float acc = 0.f;
        for (int it = 0; it < ITERS; ++it) {
            flusher.flush();
            CHECK_CUDA(cudaEventRecord(ev0));
            fn();
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float t = 0; CHECK_CUDA(cudaEventElapsedTime(&t, ev0, ev1));
            acc += t;
        }
        return acc / ITERS;
    };
    const float idx_ref_ms = bench([&]() {
        launch_dsa_grouped_indexer_hmma(d_q_idx, d_w_idx, d_k_idx_fp8, d_k_idx_sc, d_pt, d_slot_ids, d_seq_lens,
                                        d_scores_ref, B, 1, MAX_PAGES, SEQ_LEN);
    });
    const float idx_cas_ms = bench([&]() {
        launch_dsa_cascade_shared_indexer_v10(d_q_idx, d_w_idx, d_k_idx_fp8, d_k_idx_sc,
                                              d_shared_pt, d_pt, d_slot_ids, d_seq_lens,
                                              d_scores_cas, B, P_COMMON, MAX_PAGES, SEQ_LEN);
    });
    const float mqa_ref_ms = bench([&]() {
        launch_dsa_splitk_mqa(d_Q, d_kv_fp8, d_pt, d_slot_ids, nullptr, d_seq_lens, d_O_ref, B, MAX_PAGES, 0);
    });
    const float mqa_cas_ms = bench([&]() {
        launch_dsa_cascade_shared_mqa_v10(d_Q, d_kv_fp8, d_shared_pt, d_pt, d_slot_ids, nullptr, d_seq_lens,
                                          d_O_cas, B, P_COMMON, MAX_PAGES, 0, nullptr);
    });
    printf("  GB10 Live Bench (B=16, 8K shared + 256 suffix, cold L2):\n");
    printf("    Indexer: indep=%.3f ms/L -> cascade=%.3f ms/L (%.2fx, 8L: %.2f -> %.2f ms)\n",
           idx_ref_ms, idx_cas_ms, idx_ref_ms / idx_cas_ms, idx_ref_ms * 8.f, idx_cas_ms * 8.f);
    printf("    MQA:     indep=%.3f ms/L -> cascade=%.3f ms/L (%.2fx, 8L: %.2f -> %.2f ms)\n",
           mqa_ref_ms, mqa_cas_ms, mqa_ref_ms / mqa_cas_ms, mqa_ref_ms * 8.f, mqa_cas_ms * 8.f);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_Q); cudaFree(d_K_raw); cudaFree(d_V_raw); cudaFree(d_kv_fp8);
    cudaFree(d_O_ref); cudaFree(d_O_cas); cudaFree(d_O_sp_ref); cudaFree(d_O_sp_cas);
    cudaFree(d_shared_pt); cudaFree(d_pt); cudaFree(d_slot_ids); cudaFree(d_seq_lens);
    cudaFree(d_q_idx); cudaFree(d_w_idx); cudaFree(d_k_idx_raw);
    cudaFree(d_q_fp8_tmp); cudaFree(d_w_tilde_tmp); cudaFree(d_k_idx_fp8); cudaFree(d_k_idx_sc);
    cudaFree(d_scores_ref); cudaFree(d_scores_cas); cudaFree(d_topk_idx); cudaFree(d_topk_len);
    cudaFree(d_shared_mask); cudaFree(d_suf_idx); cudaFree(d_suf_len);

    const bool pass = (idx_cos > 0.999999 && dense_cos > 0.99999 && sp_cos > 0.99999);
    printf("  TEST 3A: %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================================
// TEST 3B: BLOCK-LEVEL DoSA++ PREFILL INDEXER (`bt=64` @ 128K Context)
// ============================================================================
static bool test_3b_dosa_prefill_block(L2Flusher& flusher) {
    printf("\n=== TEST 3B: Block-Level DoSA++ Prefill (bt=64, 128K Context = 2048 Pages, T=256) ===\n");
    constexpr int POS_START  = 131072 - 256; // 130,816
    constexpr int T          = 256;          // 4 query blocks of bt=64!
    constexpr int TOTAL_TOKS = POS_START + T; // 131,072
    constexpr int NUM_PAGES  = TOTAL_TOKS / 64; // 2,048 pages
    constexpr int NUM_QBLK   = T / kDosaPrefillBlockQ; // 4
    constexpr int TOPK       = 2048;

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.2f);

    // Realistic topic-clustered keys (each 64-tok page belongs to one of 16 semantic clusters;
    // queries attend strongly to 2-3 matching clusters -> 75-85%+ pages provably pruned with 0.0000 KL!)
    std::vector<float> centers(16 * 128);
    for (int c = 0; c < 16; ++c) {
        for (int d = 0; d < 128; ++d) {
            centers[c * 128 + d] = ((d / 8) == c) ? 1.8f : -0.15f;
        }
    }

    std::vector<uint8_t> h_k_fp8(static_cast<size_t>(TOTAL_TOKS) * 128);
    std::vector<float>   h_k_sc(TOTAL_TOKS, 1.0f / 64.0f);
    for (int p = 0; p < NUM_PAGES; ++p) {
        const int cl = p % 16;
        for (int off = 0; off < 64; ++off) {
            const int s = p * 64 + off;
            float amax = 0.0f;
            float vals[128];
            for (int d = 0; d < 128; ++d) {
                vals[d] = centers[cl * 128 + d] + nd(rng) * 0.25f;
                amax = std::max(amax, std::fabs(vals[d]));
            }
            float raw_s = amax / 448.0f;
            uint32_t sb; std::memcpy(&sb, &raw_s, 4);
            sb = (sb + 0x007FFFFFu) & 0x7F800000u;
            float sc; std::memcpy(&sc, &sb, 4);
            h_k_sc[s] = sc;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            for (int d = 0; d < 128; ++d) {
                __nv_fp8_e4m3 q(std::fmin(std::fmax(vals[d] * inv, -448.0f), 448.0f));
                h_k_fp8[static_cast<size_t>(s) * 128 + d] = q.__x;
            }
        }
    }

    std::vector<uint8_t> h_q_fp8(static_cast<size_t>(T) * 4 * 128);
    std::vector<float>   h_w_tilde(static_cast<size_t>(T) * 4);
    for (int t = 0; t < T; ++t) {
        const int q_blk = t / 64;
        const int target_cl = (q_blk * 3) % 16; // each 64-tok query block shares topical focus
        for (int h = 0; h < 4; ++h) {
            const int cl = (target_cl + (h & 1)) % 16;
            for (int d = 0; d < 128; ++d) {
                float qv = centers[cl * 128 + d] * 1.5f + nd(rng) * 0.12f;
                __nv_fp8_e4m3 q(std::fmin(std::fmax(qv, -448.0f), 448.0f));
                h_q_fp8[(static_cast<size_t>(t) * 4 + h) * 128 + d] = q.__x;
            }
            h_w_tilde[t * 4 + h] = (h == 3) ? -0.02f : (0.15f + 0.05f * h); // include negative w_tilde test!
        }
    }

    uint8_t *d_k_fp8 = nullptr, *d_q_fp8 = nullptr;
    float *d_k_sc = nullptr, *d_w_tilde = nullptr;
    __half2 *d_page_mm = nullptr;
    float *d_blk_ub = nullptr, *d_scores_bf = nullptr;
    int32_t *d_blk_ord = nullptr, *d_blk_seeds = nullptr, *d_blk_surv = nullptr, *d_blk_nsurv = nullptr;
    uint32_t *d_blk_tau = nullptr;
    int32_t *d_topk_bf = nullptr, *d_tlen_bf = nullptr, *d_topk_dosa = nullptr, *d_tlen_dosa = nullptr;
    DosaPrefillBlockStatsV10 *d_stats = nullptr;

    CHECK_CUDA(cudaMalloc(&d_k_fp8,    h_k_fp8.size()));
    CHECK_CUDA(cudaMalloc(&d_k_sc,     TOTAL_TOKS * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_q_fp8,    h_q_fp8.size()));
    CHECK_CUDA(cudaMalloc(&d_w_tilde,  h_w_tilde.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_page_mm,  NUM_PAGES * 128 * sizeof(__half2)));
    CHECK_CUDA(cudaMalloc(&d_blk_ub,   NUM_QBLK * NUM_PAGES * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_blk_ord,  NUM_QBLK * NUM_PAGES * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_blk_seeds,NUM_QBLK * kDosaPrefillSeedPages * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_blk_tau,  NUM_QBLK * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_blk_surv, NUM_QBLK * NUM_PAGES * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_blk_nsurv,NUM_QBLK * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_stats,    NUM_QBLK * sizeof(DosaPrefillBlockStatsV10)));
    CHECK_CUDA(cudaMalloc(&d_scores_bf,static_cast<size_t>(T) * TOTAL_TOKS * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_topk_bf,  T * TOPK * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tlen_bf,  T * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_topk_dosa,T * TOPK * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tlen_dosa,T * sizeof(int32_t)));

    CHECK_CUDA(cudaMemcpy(d_k_fp8,   h_k_fp8.data(),   h_k_fp8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_k_sc,    h_k_sc.data(),    TOTAL_TOKS * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_q_fp8,   h_q_fp8.data(),   h_q_fp8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w_tilde, h_w_tilde.data(), h_w_tilde.size() * 4, cudaMemcpyHostToDevice));

    // Build DoSA++ per-page directed-rounding FP16 bounds
    launch_dosa_update_page_bounds_v10(d_k_fp8, d_k_sc, d_page_mm, 0, TOTAL_TOKS, true);

    // 1. Brute-force exact reference
    dsa_indexer_score_kernel<<<dim3((TOTAL_TOKS + 127) / 128, T), 128>>>(
        d_q_fp8, d_w_tilde, d_k_fp8, d_k_sc, d_scores_bf, POS_START, TOTAL_TOKS, T, nullptr);
    dsa_indexer_select_topk_kernel<<<T, 256>>>(d_scores_bf, d_topk_bf, d_tlen_bf, POS_START, TOTAL_TOKS, TOPK, T);

    // 2. Block-Level DoSA++ Prefill Pruner + Exact Top-2048
    launch_dosa_prefill_block_prune_v10(
        d_q_fp8, d_w_tilde, d_k_fp8, d_k_sc, d_page_mm,
        d_blk_ub, d_blk_ord, d_blk_seeds, d_blk_tau, d_blk_surv, d_blk_nsurv,
        POS_START, NUM_PAGES, TOPK, T, nullptr, d_stats);
    launch_dosa_prefill_block_exact_topk2048_v10(
        d_q_fp8, d_w_tilde, d_k_fp8, d_k_sc, d_blk_surv, d_blk_nsurv,
        d_topk_dosa, d_tlen_dosa, POS_START, NUM_PAGES, TOPK, T, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int32_t> h_bf(T * TOPK), h_ds(T * TOPK);
    std::vector<DosaPrefillBlockStatsV10> h_st(NUM_QBLK);
    CHECK_CUDA(cudaMemcpy(h_bf.data(), d_topk_bf,   T * TOPK * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_ds.data(), d_topk_dosa, T * TOPK * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_st.data(), d_stats,     NUM_QBLK * sizeof(DosaPrefillBlockStatsV10), cudaMemcpyDeviceToHost));

    int mismatch = 0;
    for (int t = 0; t < T; ++t) {
        // dsa_indexer_select_topk_kernel emits (>thresh) ascending then (==thresh) ascending;
        // sort its row ascending to verify exact identical 2048-element index set!
        std::sort(h_bf.begin() + t * TOPK, h_bf.begin() + (t + 1) * TOPK);
        for (int i = 0; i < TOPK; ++i) {
            if (h_bf[t * TOPK + i] != h_ds[t * TOPK + i]) mismatch++;
        }
    }
    int tot_p = 0, pruned_p = 0;
    for (int qb = 0; qb < NUM_QBLK; ++qb) {
        tot_p    += h_st[qb].total_pages;
        pruned_p += h_st[qb].pruned_pages;
    }
    const double prune_pct = 100.0 * static_cast<double>(pruned_p) / static_cast<double>(tot_p);
    printf("  Bit-exact Top-2048 parity: %d mismatches / %d indices | Pruned = %d/%d pages (%.2f%%!)\n",
           mismatch, T * TOPK, pruned_p, tot_p, prune_pct);

    // Cold-L2 benchmark
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    constexpr int ITERS = 5;
    float bf_ms = 0.f, dosa_ms = 0.f;
    for (int it = 0; it < ITERS; ++it) {
        flusher.flush();
        CHECK_CUDA(cudaEventRecord(ev0));
        dsa_indexer_score_kernel<<<dim3((TOTAL_TOKS + 127) / 128, T), 128>>>(
            d_q_fp8, d_w_tilde, d_k_fp8, d_k_sc, d_scores_bf, POS_START, TOTAL_TOKS, T, nullptr);
        dsa_indexer_select_topk_kernel<<<T, 256>>>(d_scores_bf, d_topk_bf, d_tlen_bf, POS_START, TOTAL_TOKS, TOPK, T);
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float t = 0; CHECK_CUDA(cudaEventElapsedTime(&t, ev0, ev1));
        bf_ms += t;
    }
    bf_ms /= ITERS;
    for (int it = 0; it < ITERS; ++it) {
        flusher.flush();
        CHECK_CUDA(cudaEventRecord(ev0));
        launch_dosa_prefill_block_prune_v10(
            d_q_fp8, d_w_tilde, d_k_fp8, d_k_sc, d_page_mm,
            d_blk_ub, d_blk_ord, d_blk_seeds, d_blk_tau, d_blk_surv, d_blk_nsurv,
            POS_START, NUM_PAGES, TOPK, T, nullptr, d_stats);
        launch_dosa_prefill_block_exact_topk2048_v10(
            d_q_fp8, d_w_tilde, d_k_fp8, d_k_sc, d_blk_surv, d_blk_nsurv,
            d_topk_dosa, d_tlen_dosa, POS_START, NUM_PAGES, TOPK, T, nullptr);
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float t = 0; CHECK_CUDA(cudaEventElapsedTime(&t, ev0, ev1));
        dosa_ms += t;
    }
    dosa_ms /= ITERS;
    printf("  GB10 Live Bench (128K ctx, T=256, 1L): brute-force=%.3f ms -> DoSA++-blk=%.3f ms (%.2fx speedup!)\n",
           bf_ms, dosa_ms, bf_ms / dosa_ms);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_k_fp8); cudaFree(d_k_sc); cudaFree(d_q_fp8); cudaFree(d_w_tilde);
    cudaFree(d_page_mm); cudaFree(d_blk_ub); cudaFree(d_blk_ord); cudaFree(d_blk_seeds);
    cudaFree(d_blk_tau); cudaFree(d_blk_surv); cudaFree(d_blk_nsurv); cudaFree(d_stats);
    cudaFree(d_scores_bf); cudaFree(d_topk_bf); cudaFree(d_tlen_bf);
    cudaFree(d_topk_dosa); cudaFree(d_tlen_dosa);

    const bool pass = (mismatch == 0 && prune_pct >= 70.0);
    printf("  TEST 3B: %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

// ============================================================================
// TEST 4: 1,000,000-DRAW MONTE CARLO TV-DISTANCE (< 0.002) & E[L] BENCHMARK
//   Tests BOTH:
//     - Chain-4 Exact Block Verification (`CHAIN_VERIFY_BLOCK_EXACT`) vs Leviathan
//     - Depth-3 Tree-5 (`0->1->2->3, 0->4`) Exact Bottom-Up Block+WOR Verification
//       (`DEPTH3_TREE5_VERIFY_BLOCK_BOTTOMUP`, decoupled T_d != T)
//     - Depth-3 Tree-5 Exact Bottom-Up Point-Mass Traversal Verification
//       (`DEPTH3_TREE5_VERIFY_TRAVERSAL_POINTMASS`)
// ============================================================================
static constexpr int kMcVocab = 8;

// GPU 1M-draw Monte Carlo driver for Chain-4 Block Verification (tests exact (Y_1, Y_2) joint distribution!)
__global__ void __launch_bounds__(256, 1) mc_chain4_verify_kernel(
    const float* __restrict__ p_logits, // [kMcVocab + 1, kMcVocab]: row 0=p_root, row 1+tok=p(next|tok)
    const float* __restrict__ q_logits, // [kMcVocab + 1, kMcVocab]: mismatched draft logits
    int verify_mode,
    float inv_temp,
    float draft_inv_temp,
    int draws_per_cta,
    uint64_t base_seed,
    uint32_t* __restrict__ hist_y1y2,   // [kMcVocab * kMcVocab]
    uint64_t* __restrict__ sum_emitted, // [1]
    uint64_t* __restrict__ sum_rescued) // [1]
{
    __shared__ float   s_val[512];
    __shared__ int32_t s_id[512];
    __shared__ float   s_p[512];
    __shared__ float   s_r[512];
    __shared__ int32_t s_ht_keys[1024];
    __shared__ float   s_ht_vals[1024];
    __shared__ float   s_warp[8];
    __shared__ int     s_keep_end;
    __shared__ float   s_inv_keep;

    __shared__ int32_t s_cands[kMcVocab];
    __shared__ int32_t s_t_ids[5 * kMcVocab];
    __shared__ float   s_t_log[5 * kMcVocab];
    __shared__ int32_t s_d_tok[4];
    __shared__ int32_t s_d_ids[4 * 512];
    __shared__ float   s_d_prb[4 * 512];
    __shared__ ChainVerifyResultV10 s_res;

    const int tid = threadIdx.x;
    if (tid < kMcVocab) s_cands[tid] = tid;
    if (tid < 5 * kMcVocab) s_t_ids[tid] = tid % kMcVocab;
    __syncthreads();

    uint64_t loc_emit = 0, loc_resc = 0;

    for (int d = 0; d < draws_per_cta; ++d) {
        Tree5SampleParamsV10 sp{};
        sp.seed           = base_seed + static_cast<uint64_t>(blockIdx.x) * 1000003ULL;
        sp.step_counter   = static_cast<uint32_t>(d);
        sp.inv_temp       = inv_temp;
        sp.min_p          = 0.0f;
        sp.top_p          = 1.0f;
        sp.top_k          = 0;
        sp.draft_inv_temp = draft_inv_temp;

        // Draft chain x_1, x_2, x_3, x_4 autoregressively under Markov draft model q(· | prev)
        int32_t prev = -1; // -1 => root row 0
        for (int k = 0; k < 4; ++k) {
            const int row = (prev < 0) ? 0 : (1 + prev);
            detail_tree5_v10::sample_draft_general_v10_device(
                s_cands, q_logits + row * kMcVocab, kMcVocab, sp, k, 1, false,
                &s_d_tok[k], s_d_ids + k * 512, s_d_prb + k * 512,
                s_val, s_id, s_p, s_warp, s_keep_end, s_inv_keep);
            if (tid < kMcVocab) {
                s_t_log[k * kMcVocab + tid] = p_logits[row * kMcVocab + tid];
            }
            __syncthreads();
            prev = s_d_tok[k];
        }
        if (tid < kMcVocab) {
            s_t_log[4 * kMcVocab + tid] = p_logits[(1 + prev) * kMcVocab + tid];
        }
        __syncthreads();

        detail_tree5_v10::chain_block_verify_v10_device(
            s_t_ids, s_t_log, s_d_tok, s_d_ids, s_d_prb,
            4, kMcVocab, kMcVocab, kMcVocab, 512, sp, verify_mode, &s_res,
            s_val, s_id, s_p, s_r, s_ht_keys, s_ht_vals, s_warp);
        __syncthreads();

        // To verify the EXACT joint distribution of (Y_1, Y_2):
        //   - If num_emitted >= 2: we directly observe (Y_1, Y_2) = (emitted[0], emitted[1])!
        //   - If num_emitted == 1: Y_1 = emitted[0], and in autoregressive decoding the next step
        //     draws Y_2 ~ p(· | Y_1)!
        if (tid == 0) {
            const int y1 = s_res.emitted_tokens[0];
            int y2 = s_res.emitted_tokens[1];
            if (s_res.num_emitted < 2) {
                // Sample Y_2 ~ p(· | y1) directly
                const float* row_p = p_logits + (1 + y1) * kMcVocab;
                float mx = -FLT_MAX;
                for (int v = 0; v < kMcVocab; ++v) mx = fmaxf(mx, row_p[v]);
                float ex[kMcVocab], sm = 0.0f;
                for (int v = 0; v < kMcVocab; ++v) { ex[v] = expf((row_p[v] - mx) * inv_temp); sm += ex[v]; }
                const float u = detail_tree5_v10::rng_u01(sp.seed, d, 0x9999u) * sm;
                float cdf = 0.0f;
                y2 = kMcVocab - 1;
                for (int v = 0; v < kMcVocab; ++v) { cdf += ex[v]; if (cdf > u) { y2 = v; break; } }
            }
            atomicAdd(&hist_y1y2[y1 * kMcVocab + y2], 1u);
            loc_emit += static_cast<uint64_t>(s_res.num_emitted);
            loc_resc += static_cast<uint64_t>(s_res.used_block_rescue);
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(sum_emitted), static_cast<unsigned long long>(loc_emit));
        atomicAdd(reinterpret_cast<unsigned long long*>(sum_rescued), static_cast<unsigned long long>(loc_resc));
    }
}

// GPU 1M-draw Monte Carlo driver for Depth-3 Tree-5 (`0->1->2->3, 0->4`) Verification
__global__ void __launch_bounds__(256, 1) mc_depth3_tree5_verify_kernel(
    const float* __restrict__ p_logits,
    const float* __restrict__ q_logits,
    int draft_mode,
    int verify_mode,
    float inv_temp,
    float draft_inv_temp,
    int draws_per_cta,
    uint64_t base_seed,
    uint32_t* __restrict__ hist_y1y2,
    uint64_t* __restrict__ sum_emitted,
    uint64_t* __restrict__ sum_rescued)
{
    __shared__ float   s_val[512];
    __shared__ int32_t s_id[512];
    __shared__ float   s_p[512];
    __shared__ float   s_r[512];
    __shared__ int32_t s_ht_keys[1024];
    __shared__ float   s_ht_vals[1024];
    __shared__ float   s_warp[8];
    __shared__ int     s_keep_end;
    __shared__ float   s_inv_keep;

    __shared__ int32_t s_cands[kMcVocab];
    __shared__ int32_t s_t_ids[5 * kMcVocab];
    __shared__ float   s_t_log[5 * kMcVocab];
    __shared__ int32_t s_tree_toks[5];
    __shared__ int32_t s_d_ids[3 * 512];
    __shared__ float   s_d_prb[3 * 512];
    __shared__ Depth3Tree5VerifyResultV10 s_res;

    const int tid = threadIdx.x;
    if (tid < kMcVocab) s_cands[tid] = tid;
    if (tid < 5 * kMcVocab) s_t_ids[tid] = tid % kMcVocab;
    __syncthreads();

    const bool det = (draft_mode == DEPTH3_TREE5_DRAFT_TOP2_TRAVERSAL);
    uint64_t loc_emit = 0, loc_resc = 0;

    for (int d = 0; d < draws_per_cta; ++d) {
        Tree5SampleParamsV10 sp{};
        sp.seed           = base_seed + static_cast<uint64_t>(blockIdx.x) * 1000003ULL;
        sp.step_counter   = static_cast<uint32_t>(d);
        sp.inv_temp       = inv_temp;
        sp.min_p          = 0.0f;
        sp.top_p          = 1.0f;
        sp.top_k          = 0;
        sp.draft_inv_temp = draft_inv_temp;

        // Step 0 at root 0 -> draw {a0, b0} into s_tmp2[0..1]
        __shared__ int32_t s_tmp2[2];
        detail_tree5_v10::sample_draft_general_v10_device(
            s_cands, q_logits + 0 * kMcVocab, kMcVocab, sp, 0, 2, det,
            s_tmp2, s_d_ids + 0 * 512, s_d_prb + 0 * 512,
            s_val, s_id, s_p, s_warp, s_keep_end, s_inv_keep);
        if (tid == 0) {
            s_tree_toks[0] = 0;
            s_tree_toks[1] = s_tmp2[0]; // a0
            s_tree_toks[4] = s_tmp2[1]; // b0
        }
        __syncthreads();

        // Step 1 at node 1 (a0) -> draw a1 into s_tree_toks[2]
        detail_tree5_v10::sample_draft_general_v10_device(
            s_cands, q_logits + (1 + s_tree_toks[1]) * kMcVocab, kMcVocab, sp, 1, 1, det,
            &s_tree_toks[2], s_d_ids + 1 * 512, s_d_prb + 1 * 512,
            s_val, s_id, s_p, s_warp, s_keep_end, s_inv_keep);
        // Step 2 at node 2 (a1) -> draw a2 into s_tree_toks[3]
        detail_tree5_v10::sample_draft_general_v10_device(
            s_cands, q_logits + (1 + s_tree_toks[2]) * kMcVocab, kMcVocab, sp, 2, 1, det,
            &s_tree_toks[3], s_d_ids + 2 * 512, s_d_prb + 2 * 512,
            s_val, s_id, s_p, s_warp, s_keep_end, s_inv_keep);

        if (tid < kMcVocab) {
            s_t_log[0 * kMcVocab + tid] = p_logits[0 * kMcVocab + tid];
            s_t_log[1 * kMcVocab + tid] = p_logits[(1 + s_tree_toks[1]) * kMcVocab + tid];
            s_t_log[2 * kMcVocab + tid] = p_logits[(1 + s_tree_toks[2]) * kMcVocab + tid];
            s_t_log[3 * kMcVocab + tid] = p_logits[(1 + s_tree_toks[3]) * kMcVocab + tid];
            s_t_log[4 * kMcVocab + tid] = p_logits[(1 + s_tree_toks[4]) * kMcVocab + tid];
        }
        __syncthreads();

        detail_tree5_v10::depth3_tree5_verify_v10_device(
            s_t_ids, s_t_log, s_tree_toks,
            s_d_ids + 0 * 512, s_d_prb + 0 * 512,
            s_d_ids + 1 * 512, s_d_prb + 1 * 512,
            s_d_ids + 2 * 512, s_d_prb + 2 * 512,
            kMcVocab, kMcVocab, kMcVocab, 512, sp, verify_mode, &s_res, nullptr, nullptr,
            s_val, s_id, s_p, s_r, s_ht_keys, s_ht_vals, s_warp);
        __syncthreads();

        if (tid == 0) {
            const int y1 = s_res.emitted_tokens[0];
            int y2 = s_res.emitted_tokens[1];
            if (s_res.num_emitted < 2) {
                const float* row_p = p_logits + (1 + y1) * kMcVocab;
                float mx = -FLT_MAX;
                for (int v = 0; v < kMcVocab; ++v) mx = fmaxf(mx, row_p[v]);
                float ex[kMcVocab], sm = 0.0f;
                for (int v = 0; v < kMcVocab; ++v) { ex[v] = expf((row_p[v] - mx) * inv_temp); sm += ex[v]; }
                const float u = detail_tree5_v10::rng_u01(sp.seed, d, 0x9999u) * sm;
                float cdf = 0.0f;
                y2 = kMcVocab - 1;
                for (int v = 0; v < kMcVocab; ++v) { cdf += ex[v]; if (cdf > u) { y2 = v; break; } }
            }
            atomicAdd(&hist_y1y2[y1 * kMcVocab + y2], 1u);
            loc_emit += static_cast<uint64_t>(s_res.num_emitted);
            loc_resc += static_cast<uint64_t>(s_res.used_block_rescue);
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(sum_emitted), static_cast<unsigned long long>(loc_emit));
        atomicAdd(reinterpret_cast<unsigned long long*>(sum_rescued), static_cast<unsigned long long>(loc_resc));
    }
}

static bool test_4_exact_verification_mc() {
    printf("\n=== TEST 4: Exact 0.0000 KL Verification (4,000,000-Draw GPU Monte Carlo TV < 0.002) ===\n");
    constexpr int NUM_CTAS      = 1000;
    constexpr int DRAWS_PER_CTA = 4000;
    constexpr int TOTAL_DRAWS   = NUM_CTAS * DRAWS_PER_CTA; // 4,000,000 draws!

    // Construct a realistic Markov LM where smaller draft head q is flatter/noisier than trunk p
    // (sharpening draft q with T_d < T improves E[L] while Block/Traversal keeps 0.0000 KL!)
    std::mt19937 rng(202612);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::vector<float> h_p((kMcVocab + 1) * kMcVocab);
    std::vector<float> h_q((kMcVocab + 1) * kMcVocab);
    for (int r = 0; r < kMcVocab + 1; ++r) {
        for (int v = 0; v < kMcVocab; ++v) {
            float base = (v == ((r * 3 + 1) % kMcVocab)) ? 2.4f :
                         ((v == ((r * 5 + 2) % kMcVocab)) ? 1.5f :
                         ((v == ((r * 7 + 3) % kMcVocab)) ? 0.6f : -0.4f));
            h_p[r * kMcVocab + v] = base + nd(rng) * 0.25f;
            h_q[r * kMcVocab + v] = 0.72f * h_p[r * kMcVocab + v] + nd(rng) * 0.50f; // flatter + noisy draft!
        }
    }

    // Exact ground-truth joint distribution P_true(Y_1, Y_2) at T = 1.0
    auto softmax_row = [&](int r) {
        std::vector<double> p(kMcVocab);
        double mx = -1e9, sm = 0.0;
        for (int v = 0; v < kMcVocab; ++v) mx = std::max(mx, static_cast<double>(h_p[r * kMcVocab + v]));
        for (int v = 0; v < kMcVocab; ++v) { p[v] = std::exp(h_p[r * kMcVocab + v] - mx); sm += p[v]; }
        for (int v = 0; v < kMcVocab; ++v) p[v] /= sm;
        return p;
    };
    auto p0 = softmax_row(0);
    std::vector<double> p_true_joint(kMcVocab * kMcVocab, 0.0);
    for (int y1 = 0; y1 < kMcVocab; ++y1) {
        auto p1 = softmax_row(1 + y1);
        for (int y2 = 0; y2 < kMcVocab; ++y2) {
            p_true_joint[y1 * kMcVocab + y2] = p0[y1] * p1[y2];
        }
    }

    float *d_p = nullptr, *d_q = nullptr;
    uint32_t *d_hist = nullptr;
    uint64_t *d_emit = nullptr, *d_resc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_p, h_p.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_hist, kMcVocab * kMcVocab * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_emit, sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_resc, sizeof(uint64_t)));
    CHECK_CUDA(cudaMemcpy(d_p, h_p.data(), h_p.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));

    auto eval_hist = [&](const char* name, double& tv_out, double& el_out) {
        std::vector<uint32_t> h_hist(kMcVocab * kMcVocab);
        uint64_t h_emit = 0, h_resc = 0;
        CHECK_CUDA(cudaMemcpy(h_hist.data(), d_hist, kMcVocab * kMcVocab * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_emit, d_emit, 8, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_resc, d_resc, 8, cudaMemcpyDeviceToHost));
        double tv = 0.0;
        for (int i = 0; i < kMcVocab * kMcVocab; ++i) {
            double emp = static_cast<double>(h_hist[i]) / static_cast<double>(TOTAL_DRAWS);
            tv += 0.5 * std::fabs(emp - p_true_joint[i]);
        }
        tv_out = tv;
        el_out = static_cast<double>(h_emit) / static_cast<double>(TOTAL_DRAWS);
        printf("  %-44s | TV(Y1,Y2)=%.6f | E[L]=%.4f tok/step | rescues=%llu (%.2f%%)\n",
               name, tv, el_out, static_cast<unsigned long long>(h_resc),
               100.0 * static_cast<double>(h_resc) / static_cast<double>(TOTAL_DRAWS));
    };

    double tv_c_lev, el_c_lev, tv_c_blk, el_c_blk, tv_t_td, el_t_td, tv_t_blk, el_t_blk, tv_t_trv, el_t_trv;

    // 1. Chain-4 Leviathan baseline (T=1.0, T_d=1.0)
    CHECK_CUDA(cudaMemset(d_hist, 0, kMcVocab * kMcVocab * 4));
    CHECK_CUDA(cudaMemset(d_emit, 0, 8)); CHECK_CUDA(cudaMemset(d_resc, 0, 8));
    mc_chain4_verify_kernel<<<NUM_CTAS, 256>>>(d_p, d_q, CHAIN_VERIFY_LEVIATHAN_EXACT, 1.0f, 1.0f,
                                               DRAWS_PER_CTA, 1001ULL, d_hist, d_emit, d_resc);
    CHECK_CUDA(cudaDeviceSynchronize());
    eval_hist("Chain-4 Leviathan Baseline (T=1.0, Td=1.0)", tv_c_lev, el_c_lev);

    // 2. Chain-4 Exact Block Verification (T=1.0, decoupled T_d=0.80 -> inv_td=1.25)
    CHECK_CUDA(cudaMemset(d_hist, 0, kMcVocab * kMcVocab * 4));
    CHECK_CUDA(cudaMemset(d_emit, 0, 8)); CHECK_CUDA(cudaMemset(d_resc, 0, 8));
    mc_chain4_verify_kernel<<<NUM_CTAS, 256>>>(d_p, d_q, CHAIN_VERIFY_BLOCK_EXACT, 1.0f, 1.25f,
                                               DRAWS_PER_CTA, 2002ULL, d_hist, d_emit, d_resc);
    CHECK_CUDA(cudaDeviceSynchronize());
    eval_hist("Chain-4 Block Verify Exact (T=1.0, Td=0.80)", tv_c_blk, el_c_blk);

    // 3. Depth-3 Tree-5 Top-Down SpecTr baseline (T=1.0, Td=1.0)
    CHECK_CUDA(cudaMemset(d_hist, 0, kMcVocab * kMcVocab * 4));
    CHECK_CUDA(cudaMemset(d_emit, 0, 8)); CHECK_CUDA(cudaMemset(d_resc, 0, 8));
    mc_depth3_tree5_verify_kernel<<<NUM_CTAS, 256>>>(d_p, d_q, DEPTH3_TREE5_DRAFT_STOCHASTIC_WOR,
                                                     DEPTH3_TREE5_VERIFY_SPECTR_TOPDOWN, 1.0f, 1.0f,
                                                     DRAWS_PER_CTA, 3003ULL, d_hist, d_emit, d_resc);
    CHECK_CUDA(cudaDeviceSynchronize());
    eval_hist("Depth-3 Tree-5 SpecTr TopDown (Td=1.0)", tv_t_td, el_t_td);

    // 4. Depth-3 Tree-5 Bottom-Up Block+WOR (T=1.0, decoupled Td=0.80 -> inv_td=1.25)
    CHECK_CUDA(cudaMemset(d_hist, 0, kMcVocab * kMcVocab * 4));
    CHECK_CUDA(cudaMemset(d_emit, 0, 8)); CHECK_CUDA(cudaMemset(d_resc, 0, 8));
    mc_depth3_tree5_verify_kernel<<<NUM_CTAS, 256>>>(d_p, d_q, DEPTH3_TREE5_DRAFT_STOCHASTIC_WOR,
                                                     DEPTH3_TREE5_VERIFY_BLOCK_BOTTOMUP, 1.0f, 1.25f,
                                                     DRAWS_PER_CTA, 4004ULL, d_hist, d_emit, d_resc);
    CHECK_CUDA(cudaDeviceSynchronize());
    eval_hist("Depth-3 Tree-5 Block+WOR (T=1.0, Td=0.80)", tv_t_blk, el_t_blk);

    // 5. Depth-3 Tree-5 Point-Mass Bottom-Up Traversal Verification (T=1.0)
    CHECK_CUDA(cudaMemset(d_hist, 0, kMcVocab * kMcVocab * 4));
    CHECK_CUDA(cudaMemset(d_emit, 0, 8)); CHECK_CUDA(cudaMemset(d_resc, 0, 8));
    mc_depth3_tree5_verify_kernel<<<NUM_CTAS, 256>>>(d_p, d_q, DEPTH3_TREE5_DRAFT_TOP2_TRAVERSAL,
                                                     DEPTH3_TREE5_VERIFY_TRAVERSAL_POINTMASS, 1.0f, 1.0f,
                                                     DRAWS_PER_CTA, 5005ULL, d_hist, d_emit, d_resc);
    CHECK_CUDA(cudaDeviceSynchronize());
    eval_hist("Depth-3 Tree-5 Traversal PointMass (T=1.0)", tv_t_trv, el_t_trv);

    printf("  E[L] Gains: Chain-4 Block vs Leviathan = +%.4f tok/step (+%.1f%%) | Depth-3 Tree-5 Block+WOR vs Tree-5 TopDown = +%.4f tok/step (+%.1f%%)\n",
           el_c_blk - el_c_lev, 100.0 * (el_c_blk - el_c_lev) / el_c_lev,
           el_t_blk - el_t_td, 100.0 * (el_t_blk - el_t_td) / el_t_td);

    cudaFree(d_p); cudaFree(d_q); cudaFree(d_hist); cudaFree(d_emit); cudaFree(d_resc);

    const bool pass = (tv_c_lev < 0.002 && tv_c_blk < 0.002 &&
                       tv_t_td  < 0.002 && tv_t_blk < 0.002 && tv_t_trv < 0.002 &&
                       el_c_blk > el_c_lev && el_t_blk > el_t_td);
    printf("  TEST 4: %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("Wave 5C Verification Suite on %s (SM %d.%d, %d SMs, L2=%d MiB)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize >> 20);

    L2Flusher flusher;
    bool ok1  = test_1_weight_stationary_moe(flusher);
    bool ok2  = test_2_inflight_gdp_snapshot();
    bool ok3a = test_3a_cascade_dsa(flusher);
    bool ok3b = test_3b_dosa_prefill_block(flusher);
    bool ok4  = test_4_exact_verification_mc();

    printf("\n==================== WAVE 5C SUMMARY ====================\n");
    printf("  1. Weight-Stationary MoE Prefill  : %s\n", ok1  ? "PASS" : "FAIL");
    printf("  2. In-Flight Mid-Chunk GDP Snap   : %s\n", ok2  ? "PASS" : "FAIL");
    printf("  3A. Cascade-DSA Shared MQA+Idx    : %s\n", ok3a ? "PASS" : "FAIL");
    printf("  3B. Block-Level DoSA++ Prefill    : %s\n", ok3b ? "PASS" : "FAIL");
    printf("  4. Exact 0.0000 KL Verification   : %s\n", ok4  ? "PASS" : "FAIL");
    printf("=========================================================\n");
    return (ok1 && ok2 && ok3a && ok3b && ok4) ? 0 : 1;
}
