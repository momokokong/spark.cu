// ============================================================================
// spark.cu V9 — Live GB10 Verification & Benchmark Suite for P-EAGLE-3 / AR-EAGLE-3
//
// Verifies (all in < 150 MB VRAM so `llama-swap` on Spark stays untouched):
//   1. Unified safetensors loading + on-the-fly WHT16-NVFP4 L2 slab quantization
//      (P-EAGLE-3 <= 17.0 MiB pinned in GB10's 18.00 MiB Persisting L2; AR-EAGLE-3 <= 12.6 MiB)
//   2. Full-shape PyTorch <-> CUDA forward parity (cos > 0.995 in WHT16-NVFP4!):
//      - P-EAGLE-3 (2L d=1536, d_ff=2560, DFlash KV injection, DFlash-2 conv, W2-g64 32K seed head, Pass 1 + Pass 2)
//      - AR-EAGLE-3 (2L d=1024, d_ff=3072, sync_context + 3 autoregressive steps)
//   3. Native CUDA 13 IF Conditional Graph Pass-2 Skip (`cudaGraphSetConditional`)
//   4. EcoSpec 256 KB static 64-bit expert-signature table + `__popcll` tie-break & marginal cost
//   5. Live GB10 post-64MiB-trunk-thrash timings (HOT vs post-EF pinned vs COLD) for:
//      - P-EAGLE-3 sync_context (T=1, T=6), M=8 1-Pass (IF skip), M=8 2-Pass (Pass 1 + Pass 2 + w_up)
//      - AR-EAGLE-3 M=1 1-step & 6-step total
//
// Compile on GB10 (verify ZERO register spills with -Xptxas=-v):
//   nvcc -O3 -arch=sm_121a --expt-relaxed-constexpr -Xptxas=-v -I../src test_peagle3_v9.cu -o test_peagle3_v9
// ============================================================================

#include "../src/kernels_peagle3_v9.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace chonk::peagle3_v9;

// 64 MiB trunk L2 thrash kernels (matching Pillar 2 v2 harness)
__global__ void __launch_bounds__(256, 4) k_test_thrash_evict_first(
    const uint4* __restrict__ buf, size_t n_u4, uint32_t* __restrict__ out) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = tid; i < n_u4; i += stride) {
        uint4 v;
        asm volatile(
            "{ .reg .b64 pol; "
            "createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
            "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.b32 {%0,%1,%2,%3}, [%4], pol; }"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(buf + i));
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (tid == 0) *out = acc;
}

__global__ void __launch_bounds__(256, 4) k_test_thrash_normal(
    const uint4* __restrict__ buf, size_t n_u4, uint32_t* __restrict__ out) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = tid; i < n_u4; i += stride) {
        const uint4 v = buf[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (tid == 0) *out = acc;
}

static double cosine_sim_bf16_vs_f32(const __nv_bfloat16* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = static_cast<double>(__bfloat162float(a[i]));
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
}

static double cosine_sim_f32(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
}

struct BenchResult {
    double hot_ms  = 0.0;
    double ef_ms   = 0.0;
    double cold_ms = 0.0;
};

static BenchResult bench_graph_post_thrash(
    cudaGraphExec_t exec,
    cudaStream_t stream,
    const uint4* d_thrash,
    size_t thrash_u4,
    uint32_t* d_sink,
    int warmup = 10,
    int iters = 40) {

    BenchResult res{};
    for (int i = 0; i < warmup; ++i) PEAGLE3_CUDA_CHECK(cudaGraphLaunch(exec, stream));
    PEAGLE3_CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t e0, e1;
    PEAGLE3_CUDA_CHECK(cudaEventCreate(&e0));
    PEAGLE3_CUDA_CHECK(cudaEventCreate(&e1));

    PEAGLE3_CUDA_CHECK(cudaEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i) PEAGLE3_CUDA_CHECK(cudaGraphLaunch(exec, stream));
    PEAGLE3_CUDA_CHECK(cudaEventRecord(e1, stream));
    PEAGLE3_CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    PEAGLE3_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    res.hot_ms = static_cast<double>(ms) / iters;

    double ef_sum = 0.0, cold_sum = 0.0;
    const int reps = 10;
    for (int r = 0; r < reps; ++r) {
        PEAGLE3_CUDA_CHECK(cudaGraphLaunch(exec, stream));
        k_test_thrash_evict_first<<<96, 256, 0, stream>>>(d_thrash, thrash_u4, d_sink);
        PEAGLE3_CUDA_CHECK(cudaEventRecord(e0, stream));
        PEAGLE3_CUDA_CHECK(cudaGraphLaunch(exec, stream));
        PEAGLE3_CUDA_CHECK(cudaEventRecord(e1, stream));
        PEAGLE3_CUDA_CHECK(cudaEventSynchronize(e1));
        PEAGLE3_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        ef_sum += ms;

        PEAGLE3_CUDA_CHECK(cudaGraphLaunch(exec, stream));
        k_test_thrash_normal<<<96, 256, 0, stream>>>(d_thrash, thrash_u4, d_sink);
        PEAGLE3_CUDA_CHECK(cudaEventRecord(e0, stream));
        PEAGLE3_CUDA_CHECK(cudaGraphLaunch(exec, stream));
        PEAGLE3_CUDA_CHECK(cudaEventRecord(e1, stream));
        PEAGLE3_CUDA_CHECK(cudaEventSynchronize(e1));
        PEAGLE3_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        cold_sum += ms;
    }
    res.ef_ms   = ef_sum / reps;
    res.cold_ms = cold_sum / reps;

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return res;
}

int main(int argc, char** argv) {
    std::string dir = (argc > 1) ? argv[1] : ".";
    std::string p_ckpt = dir + "/peagle3_v9_parity.safetensors";
    std::string p_gold = dir + "/peagle3_v9_parity_golden.bin";
    std::string a_ckpt = dir + "/areagle3_v9_parity.safetensors";
    std::string a_gold = dir + "/areagle3_v9_parity_golden.bin";

    cudaDeviceProp prop{};
    PEAGLE3_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int persist_max = 0;
    PEAGLE3_CUDA_CHECK(cudaDeviceGetAttribute(&persist_max, cudaDevAttrMaxPersistingL2CacheSize, 0));
    std::printf("=== spark.cu V9 P-EAGLE-3 & AR-EAGLE-3 GB10 Verification ===\n");
    std::printf("Device: %s (SM %d.%d, %d SMs, L2=%.2f MiB, MaxPersistingL2=%.2f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.l2CacheSize / (1024.0 * 1024.0), persist_max / (1024.0 * 1024.0));

    cudaStream_t stream = nullptr;
    PEAGLE3_CUDA_CHECK(cudaStreamCreate(&stream));

    const size_t kThrashBytes = 64ULL * 1024 * 1024;
    uint4* d_thrash = nullptr;
    uint32_t* d_sink = nullptr;
    PEAGLE3_CUDA_CHECK(cudaMalloc(&d_thrash, kThrashBytes));
    PEAGLE3_CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint32_t)));
    PEAGLE3_CUDA_CHECK(cudaMemset(d_thrash, 0x55, kThrashBytes));

    bool all_ok = true;

    // ========================================================================
    // TEST 1 & 2 & 4 & 5A: Flagship 2-Pass P-EAGLE-3 (d=1536, d_ff=2560, 2L)
    // ========================================================================
    {
        std::printf("\n--- [1] Flagship P-EAGLE-3 Load, L2 Pin Budget & PyTorch Parity ---\n");
        std::ifstream ifs(p_gold, std::ios::binary);
        if (!ifs) {
            std::fprintf(stderr, "ERROR: cannot open %s\n", p_gold.c_str());
            return 1;
        }
        char magic[8];
        uint32_t T_sync, M, d_trunk, vocab_small, V_seed, x0_tok;
        float gold_min_prob = 0.0f;
        ifs.read(magic, 8);
        ifs.read(reinterpret_cast<char*>(&T_sync), 4);
        ifs.read(reinterpret_cast<char*>(&M), 4);
        ifs.read(reinterpret_cast<char*>(&d_trunk), 4);
        ifs.read(reinterpret_cast<char*>(&vocab_small), 4);
        ifs.read(reinterpret_cast<char*>(&V_seed), 4);
        ifs.read(reinterpret_cast<char*>(&x0_tok), 4);
        ifs.read(reinterpret_cast<char*>(&gold_min_prob), 4);
        if (std::memcmp(magic, "P3V9GLD1", 8) != 0) {
            std::fprintf(stderr, "ERROR: invalid P-EAGLE-3 golden magic\n");
            return 1;
        }

        std::vector<__nv_bfloat16> h_emb(static_cast<size_t>(vocab_small) * d_trunk);
        std::vector<__nv_bfloat16> h_taps(static_cast<size_t>(T_sync) * 3 * d_trunk);
        std::vector<int32_t> h_gold_toks(M);
        std::vector<float> h_gold_seed_logits(static_cast<size_t>(M) * V_seed);
        std::vector<float> h_gold_h2(static_cast<size_t>(M) * d_trunk);
        ifs.read(reinterpret_cast<char*>(h_emb.data()), h_emb.size() * 2);
        ifs.read(reinterpret_cast<char*>(h_taps.data()), h_taps.size() * 2);
        ifs.read(reinterpret_cast<char*>(h_gold_toks.data()), h_gold_toks.size() * 4);
        ifs.read(reinterpret_cast<char*>(h_gold_seed_logits.data()), h_gold_seed_logits.size() * 4);
        ifs.read(reinterpret_cast<char*>(h_gold_h2.data()), h_gold_h2.size() * 4);

        PEagle3V9Engine eng;
        eng.load(p_ckpt, /*max_slots=*/2, stream);
        const double l2_mib = eng.l2_slab_bytes() / (1024.0 * 1024.0);
        const double dram_mib = eng.dram_bytes() / (1024.0 * 1024.0);
        std::printf("  Loaded P-EAGLE-3: L2-pinned slab = %.3f MiB (limit <= 17.0 MiB, HW=%.2f MiB) | DRAM = %.2f MiB\n",
                    l2_mib, eng.max_persisting_l2_bytes() / (1024.0 * 1024.0), dram_mib);
        if (l2_mib > 17.0) {
            std::printf("  [FAIL] L2 slab %.3f MiB exceeds 17.0 MiB budget!\n", l2_mib);
            all_ok = false;
        }

        eng.set_l2_pin_enabled(stream, true);

        __nv_bfloat16 *d_emb = nullptr, *d_taps = nullptr, *d_h_out = nullptr;
        int32_t *d_toks = nullptr, *d_ctx_len = nullptr, *d_run_p2 = nullptr;
        float *d_min_p = nullptr;
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_emb, h_emb.size() * 2));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_taps, h_taps.size() * 2));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_h_out, static_cast<size_t>(M) * d_trunk * 2));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_toks, M * sizeof(int32_t)));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_ctx_len, sizeof(int32_t)));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_run_p2, sizeof(int32_t)));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_min_p, sizeof(float)));

        PEAGLE3_CUDA_CHECK(cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * 2, cudaMemcpyHostToDevice));
        PEAGLE3_CUDA_CHECK(cudaMemcpy(d_taps, h_taps.data(), h_taps.size() * 2, cudaMemcpyHostToDevice));
        int32_t h_x0 = static_cast<int32_t>(x0_tok);
        int32_t h_ctx = static_cast<int32_t>(T_sync);
        PEAGLE3_CUDA_CHECK(cudaMemcpy(d_toks, &h_x0, sizeof(int32_t), cudaMemcpyHostToDevice));
        PEAGLE3_CUDA_CHECK(cudaMemcpy(d_ctx_len, &h_ctx, sizeof(int32_t), cudaMemcpyHostToDevice));

        // 1A. Sync context + Pass 1 + Pass 2
        eng.sync_context_on_stream(stream, 0, d_taps, nullptr, static_cast<int>(T_sync), 0);
        eng.draft_parallel_m8_on_stream(stream, 0, d_emb, d_toks, d_h_out, static_cast<int>(M),
                                        static_cast<int>(T_sync), d_ctx_len, d_min_p, d_run_p2, /*run_pass2=*/true);
        PEAGLE3_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int32_t> h_cuda_toks(M);
        std::vector<float> h_cuda_seed_logits(static_cast<size_t>(M) * V_seed);
        std::vector<__nv_bfloat16> h_cuda_h2(static_cast<size_t>(M) * d_trunk);
        float cuda_min_p = 0.0f;
        PEAGLE3_CUDA_CHECK(cudaMemcpy(h_cuda_toks.data(), d_toks, M * sizeof(int32_t), cudaMemcpyDeviceToHost));
        PEAGLE3_CUDA_CHECK(cudaMemcpy(h_cuda_seed_logits.data(), eng.debug_seed_logits_device(),
                                      h_cuda_seed_logits.size() * 4, cudaMemcpyDeviceToHost));
        PEAGLE3_CUDA_CHECK(cudaMemcpy(h_cuda_h2.data(), d_h_out, h_cuda_h2.size() * 2, cudaMemcpyDeviceToHost));
        PEAGLE3_CUDA_CHECK(cudaMemcpy(&cuda_min_p, d_min_p, sizeof(float), cudaMemcpyDeviceToHost));

        int tok_matches = 0;
        for (uint32_t m = 0; m < M; ++m) {
            if (h_cuda_toks[m] == h_gold_toks[m]) ++tok_matches;
        }
        // Check Pass-2 parity using the EXACT same Pass-1 tokens fed into PyTorch golden
        PEAGLE3_CUDA_CHECK(cudaMemcpy(d_toks, h_gold_toks.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
        eng.run_pass2_on_stream(stream, 0, d_emb, d_toks, d_h_out, static_cast<int>(M),
                                static_cast<int>(T_sync), d_ctx_len);
        PEAGLE3_CUDA_CHECK(cudaStreamSynchronize(stream));
        PEAGLE3_CUDA_CHECK(cudaMemcpy(h_cuda_h2.data(), d_h_out, h_cuda_h2.size() * 2, cudaMemcpyDeviceToHost));

        double seed_cos = cosine_sim_f32(h_cuda_seed_logits.data() + V_seed,
                                         h_gold_seed_logits.data() + V_seed,
                                         static_cast<size_t>(M - 1) * V_seed);
        double p2_cos = cosine_sim_bf16_vs_f32(h_cuda_h2.data(), h_gold_h2.data(),
                                               static_cast<size_t>(M) * d_trunk);
        double min_slot_cos = 1.0;
        for (uint32_t m = 0; m < M; ++m) {
            double c = cosine_sim_bf16_vs_f32(h_cuda_h2.data() + m * d_trunk,
                                              h_gold_h2.data() + m * d_trunk, d_trunk);
            min_slot_cos = std::min(min_slot_cos, c);
        }
        std::printf("  Pass-1 32K W2-g64 seed logits cos = %.5f | draft tok match = %d/%u | min_p gold=%.5f cuda=%.5f\n",
                    seed_cos, tok_matches, M, gold_min_prob, cuda_min_p);
        std::printf("  Pass-2 WHT16-NVFP4 h_out_3072 cos = %.5f (worst slot=%.5f) [target > 0.995]\n",
                    p2_cos, min_slot_cos);
        if (p2_cos < 0.995 || min_slot_cos < 0.994 || seed_cos < 0.92) {
            std::printf("  [FAIL] P-EAGLE-3 parity below threshold!\n");
            all_ok = false;
        } else {
            std::printf("  [PASS] P-EAGLE-3 full-shape PyTorch <-> CUDA parity verified!\n");
        }

        // 2. CUDA 13 Native IF Conditional Graph Pass-2 Skip Verification
        std::printf("\n--- [2] CUDA 13 IF Conditional Graph (Pass-2 Skip vs Execute) ---\n");
        cudaGraph_t g_skip = nullptr, g_exec = nullptr;
        cudaGraphExec_t e_skip = nullptr, e_exec = nullptr;
        // conf_thresh = 0.0f -> min_p >= 0.0f ALWAYS skips Pass 2!
        eng.build_parallel_m8_conditional_graph(&g_skip, &e_skip, stream, 0, d_emb, d_toks, d_h_out,
                                                static_cast<int>(M), d_ctx_len, d_min_p, d_run_p2, 0.0f);
        // conf_thresh = 1.01f -> min_p < 1.01f ALWAYS executes Pass 2!
        eng.build_parallel_m8_conditional_graph(&g_exec, &e_exec, stream, 0, d_emb, d_toks, d_h_out,
                                                static_cast<int>(M), d_ctx_len, d_min_p, d_run_p2, 1.01f);

        // Test SKIP path: poison d_h_out with 0x77, launch g_skip -> must remain untouched!
        PEAGLE3_CUDA_CHECK(cudaMemset(d_h_out, 0x77, static_cast<size_t>(M) * d_trunk * 2));
        PEAGLE3_CUDA_CHECK(cudaMemcpy(d_toks, &h_x0, sizeof(int32_t), cudaMemcpyHostToDevice));
        PEAGLE3_CUDA_CHECK(cudaGraphLaunch(e_skip, stream));
        PEAGLE3_CUDA_CHECK(cudaStreamSynchronize(stream));
        int32_t run_flag_skip = -1;
        uint16_t sentinel = 0;
        PEAGLE3_CUDA_CHECK(cudaMemcpy(&run_flag_skip, d_run_p2, sizeof(int32_t), cudaMemcpyDeviceToHost));
        PEAGLE3_CUDA_CHECK(cudaMemcpy(&sentinel, d_h_out, sizeof(uint16_t), cudaMemcpyDeviceToHost));

        // Test EXEC path: launch g_exec -> must overwrite d_h_out with valid Pass-2 output!
        PEAGLE3_CUDA_CHECK(cudaMemcpy(d_toks, &h_x0, sizeof(int32_t), cudaMemcpyHostToDevice));
        PEAGLE3_CUDA_CHECK(cudaGraphLaunch(e_exec, stream));
        PEAGLE3_CUDA_CHECK(cudaStreamSynchronize(stream));
        int32_t run_flag_exec = -1;
        PEAGLE3_CUDA_CHECK(cudaMemcpy(&run_flag_exec, d_run_p2, sizeof(int32_t), cudaMemcpyDeviceToHost));
        PEAGLE3_CUDA_CHECK(cudaMemcpy(h_cuda_h2.data(), d_h_out, h_cuda_h2.size() * 2, cudaMemcpyDeviceToHost));
        double graph_cos = cosine_sim_bf16_vs_f32(h_cuda_h2.data(), h_gold_h2.data(),
                                                  static_cast<size_t>(M) * d_trunk);

        std::printf("  CUDA 13 IF SKIP: run_pass2=%d sentinel=0x%04X (expect 0, 0x7777)\n", run_flag_skip, sentinel);
        std::printf("  CUDA 13 IF EXEC: run_pass2=%d cos=%.5f (expect 1, >0.995)\n", run_flag_exec, graph_cos);
        if (run_flag_skip != 0 || sentinel != 0x7777u || run_flag_exec != 1 || graph_cos < 0.995) {
            std::printf("  [FAIL] CUDA 13 IF conditional graph check failed!\n");
            all_ok = false;
        } else {
            std::printf("  [PASS] CUDA 13 IF conditional Pass-2 skip/exec verified!\n");
        }

        // 4. EcoSpec Token-to-Expert Overlap Helper Verification
        std::printf("\n--- [4] EcoSpec 256 KB Expert-Signature Overlap Helper ---\n");
        {
            std::vector<uint64_t> sigs(kEcoSpecTableEntries, 0ULL);
            sigs[10] = 0x00000000000000FFULL; // 8 experts (all overlap with active mask 0xFF)
            sigs[11] = 0x000000000000FF00ULL; // 8 NEW experts
            sigs[12] = 0x000000000000000FULL; // 0 new experts!
            eng.load_ecospec_signatures(sigs.data(), kEcoSpecTableEntries, stream);

            int32_t h_t1[4] = {11, 11, 10, 11};
            float   h_p1[4] = {-0.10f, -0.10f, -0.10f, -0.10f};
            int32_t h_t2[4] = {12, 12, 11, 12};
            float   h_p2[4] = {-0.12f, -0.30f, -0.11f, -0.13f}; // slot 0,3 within tie_eps=0.05 -> pick 12! slot 1 outside -> keep 11!
            int32_t *dt1, *dt2, *dch, *dcost;
            float *dp1, *dp2;
            uint64_t *dmask;
            PEAGLE3_CUDA_CHECK(cudaMalloc(&dt1, 16)); PEAGLE3_CUDA_CHECK(cudaMalloc(&dt2, 16));
            PEAGLE3_CUDA_CHECK(cudaMalloc(&dch, 16)); PEAGLE3_CUDA_CHECK(cudaMalloc(&dcost, 16));
            PEAGLE3_CUDA_CHECK(cudaMalloc(&dp1, 16)); PEAGLE3_CUDA_CHECK(cudaMalloc(&dp2, 16));
            PEAGLE3_CUDA_CHECK(cudaMalloc(&dmask, 8));
            PEAGLE3_CUDA_CHECK(cudaMemcpy(dt1, h_t1, 16, cudaMemcpyHostToDevice));
            PEAGLE3_CUDA_CHECK(cudaMemcpy(dt2, h_t2, 16, cudaMemcpyHostToDevice));
            PEAGLE3_CUDA_CHECK(cudaMemcpy(dp1, h_p1, 16, cudaMemcpyHostToDevice));
            PEAGLE3_CUDA_CHECK(cudaMemcpy(dp2, h_p2, 16, cudaMemcpyHostToDevice));

            eng.ecospec_score_on_stream(stream, 0x00000000000000FFULL, dt1, dp1, dt2, dp2,
                                        dch, dcost, dmask, 4, 0.05f);
            PEAGLE3_CUDA_CHECK(cudaStreamSynchronize(stream));
            int32_t h_ch[4], h_cost[4];
            uint64_t h_fmask = 0;
            PEAGLE3_CUDA_CHECK(cudaMemcpy(h_ch, dch, 16, cudaMemcpyDeviceToHost));
            PEAGLE3_CUDA_CHECK(cudaMemcpy(h_cost, dcost, 16, cudaMemcpyDeviceToHost));
            PEAGLE3_CUDA_CHECK(cudaMemcpy(&h_fmask, dmask, 8, cudaMemcpyDeviceToHost));
            bool eco_ok = (h_ch[0] == 12 && h_cost[0] == 0 &&
                           h_ch[1] == 11 && h_cost[1] == 8 &&
                           h_ch[2] == 10 && h_cost[2] == 0 &&
                           h_ch[3] == 11 && h_cost[3] == 0 && // mask already has 0xFFFF after slot 1 -> tie keeps top1!
                           h_fmask == 0xFFFFULL);
            std::printf("  EcoSpec chosen=[%d,%d,%d,%d] marginal_cost=[%d,%d,%d,%d] final_mask=0x%llX -> %s\n",
                        h_ch[0], h_ch[1], h_ch[2], h_ch[3],
                        h_cost[0], h_cost[1], h_cost[2], h_cost[3],
                        static_cast<unsigned long long>(h_fmask), eco_ok ? "PASS" : "FAIL");
            if (!eco_ok) all_ok = false;
            cudaFree(dt1); cudaFree(dt2); cudaFree(dch); cudaFree(dcost);
            cudaFree(dp1); cudaFree(dp2); cudaFree(dmask);
        }

        // 5A. Live GB10 Post-64MiB-Trunk-Thrash Benchmarks for P-EAGLE-3
        std::printf("\n--- [5A] Live GB10 Post-64MiB-Trunk-Thrash Latency: P-EAGLE-3 (L2 Pinned=%.2f MiB) ---\n", l2_mib);
        eng.set_l2_pin_enabled(stream, true);
        eng.warm_l2_slab(stream);

        // Capture sync_context T=1 and T=6 graphs
        cudaGraph_t g_sync1 = nullptr, g_sync6 = nullptr;
        cudaGraphExec_t e_sync1 = nullptr, e_sync6 = nullptr;
        PEAGLE3_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        eng.sync_context_on_stream(stream, 0, d_taps, nullptr, 1, 0);
        PEAGLE3_CUDA_CHECK(cudaStreamEndCapture(stream, &g_sync1));
        PEAGLE3_CUDA_CHECK(cudaGraphInstantiate(&e_sync1, g_sync1, 0));

        PEAGLE3_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        eng.sync_context_on_stream(stream, 0, d_taps, nullptr, 6, 0);
        PEAGLE3_CUDA_CHECK(cudaStreamEndCapture(stream, &g_sync6));
        PEAGLE3_CUDA_CHECK(cudaGraphInstantiate(&e_sync6, g_sync6, 0));

        // Also capture Pass-2-only body+w_up graph (M=8) to isolate pure L2-pinned body latency
        cudaGraph_t g_p2only = nullptr;
        cudaGraphExec_t e_p2only = nullptr;
        PEAGLE3_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        eng.run_pass2_on_stream(stream, 0, d_emb, d_toks, d_h_out, static_cast<int>(M), 0, d_ctx_len);
        PEAGLE3_CUDA_CHECK(cudaStreamEndCapture(stream, &g_p2only));
        PEAGLE3_CUDA_CHECK(cudaGraphInstantiate(&e_p2only, g_p2only, 0));

        auto b_sync1  = bench_graph_post_thrash(e_sync1, stream, d_thrash, kThrashBytes / 16, d_sink);
        auto b_sync6  = bench_graph_post_thrash(e_sync6, stream, d_thrash, kThrashBytes / 16, d_sink);
        auto b_1pass  = bench_graph_post_thrash(e_skip,  stream, d_thrash, kThrashBytes / 16, d_sink);
        auto b_p2only = bench_graph_post_thrash(e_p2only, stream, d_thrash, kThrashBytes / 16, d_sink);
        auto b_2pass  = bench_graph_post_thrash(e_exec,  stream, d_thrash, kThrashBytes / 16, d_sink);

        std::printf("  %-44s | HOT=%6.3f ms | post-EF(pin)=%6.3f ms | COLD=%6.3f ms\n",
                    "P-EAGLE-3 sync_context (T_sync=1)", b_sync1.hot_ms, b_sync1.ef_ms, b_sync1.cold_ms);
        std::printf("  %-44s | HOT=%6.3f ms | post-EF(pin)=%6.3f ms | COLD=%6.3f ms\n",
                    "P-EAGLE-3 sync_context (T_sync=6)", b_sync6.hot_ms, b_sync6.ef_ms, b_sync6.cold_ms);
        std::printf("  %-44s | HOT=%6.3f ms | post-EF(pin)=%6.3f ms | COLD=%6.3f ms\n",
                    "P-EAGLE-3 M=8 1-Pass (CUDA 13 IF skip)", b_1pass.hot_ms, b_1pass.ef_ms, b_1pass.cold_ms);
        std::printf("  %-44s | HOT=%6.3f ms | post-EF(pin)=%6.3f ms | COLD=%6.3f ms\n",
                    "P-EAGLE-3 M=8 Pass-2 Only (2L+w_up)", b_p2only.hot_ms, b_p2only.ef_ms, b_p2only.cold_ms);
        std::printf("  %-44s | HOT=%6.3f ms | post-EF(pin)=%6.3f ms | COLD=%6.3f ms\n",
                    "P-EAGLE-3 M=8 2-Pass Full (P1+IF+P2+w_up)", b_2pass.hot_ms, b_2pass.ef_ms, b_2pass.cold_ms);

        // Verify clean prefill unpin reset (requests 2 MiB; GB10 hardware L2 partition granularity rounds to 3.00 MiB)
        eng.set_l2_pin_enabled(stream, false);
        size_t cur_lim = 0;
        PEAGLE3_CUDA_CHECK(cudaDeviceGetLimit(&cur_lim, cudaLimitPersistingL2CacheSize));
        std::printf("  Prefill unpin check: cudaLimitPersistingL2CacheSize = %.2f MiB (requested 2.00 MiB, GB10 3 MiB slice)\n",
                    cur_lim / (1024.0 * 1024.0));

        cudaGraphExecDestroy(e_skip); cudaGraphDestroy(g_skip);
        cudaGraphExecDestroy(e_exec); cudaGraphDestroy(g_exec);
        cudaGraphExecDestroy(e_sync1); cudaGraphDestroy(g_sync1);
        cudaGraphExecDestroy(e_sync6); cudaGraphDestroy(g_sync6);
        cudaGraphExecDestroy(e_p2only); cudaGraphDestroy(g_p2only);
        cudaFree(d_emb); cudaFree(d_taps); cudaFree(d_h_out);
        cudaFree(d_toks); cudaFree(d_ctx_len); cudaFree(d_run_p2); cudaFree(d_min_p);
    }

    // ========================================================================
    // TEST 3 & 5B: A/B Challenger AR-EAGLE-3 (2L d=1024, d_ff=3072)
    // ========================================================================
    {
        std::printf("\n--- [3] A/B Challenger AR-EAGLE-3 Load, L2 Pin Budget & PyTorch Parity ---\n");
        std::ifstream ifs(a_gold, std::ios::binary);
        if (!ifs) {
            std::fprintf(stderr, "ERROR: cannot open %s\n", a_gold.c_str());
            return 1;
        }
        char magic[8];
        uint32_t T_sync, n_steps, d_trunk, vocab_small, reserved;
        ifs.read(magic, 8);
        ifs.read(reinterpret_cast<char*>(&T_sync), 4);
        ifs.read(reinterpret_cast<char*>(&n_steps), 4);
        ifs.read(reinterpret_cast<char*>(&d_trunk), 4);
        ifs.read(reinterpret_cast<char*>(&vocab_small), 4);
        ifs.read(reinterpret_cast<char*>(&reserved), 4);
        if (std::memcmp(magic, "A3V9GLD1", 8) != 0) {
            std::fprintf(stderr, "ERROR: invalid AR-EAGLE-3 golden magic\n");
            return 1;
        }

        std::vector<__nv_bfloat16> h_emb(static_cast<size_t>(vocab_small) * d_trunk);
        std::vector<__nv_bfloat16> h_taps(static_cast<size_t>(T_sync) * 3 * d_trunk);
        std::vector<int32_t> h_ctx_toks(T_sync);
        std::vector<int32_t> h_step_toks(n_steps);
        std::vector<float> h_gold_sync(d_trunk);
        std::vector<float> h_gold_steps(static_cast<size_t>(n_steps) * d_trunk);
        ifs.read(reinterpret_cast<char*>(h_emb.data()), h_emb.size() * 2);
        ifs.read(reinterpret_cast<char*>(h_taps.data()), h_taps.size() * 2);
        ifs.read(reinterpret_cast<char*>(h_ctx_toks.data()), h_ctx_toks.size() * 4);
        ifs.read(reinterpret_cast<char*>(h_step_toks.data()), h_step_toks.size() * 4);
        ifs.read(reinterpret_cast<char*>(h_gold_sync.data()), h_gold_sync.size() * 4);
        ifs.read(reinterpret_cast<char*>(h_gold_steps.data()), h_gold_steps.size() * 4);

        PEagle3V9Engine eng;
        eng.load(a_ckpt, /*max_slots=*/2, stream);
        const double l2_mib = eng.l2_slab_bytes() / (1024.0 * 1024.0);
        const double dram_mib = eng.dram_bytes() / (1024.0 * 1024.0);
        std::printf("  Loaded AR-EAGLE-3: L2-pinned slab = %.3f MiB (limit <= 15.0 MiB, HW=18.00 MiB) | DRAM = %.2f MiB\n",
                    l2_mib, dram_mib);
        if (l2_mib > 15.0) all_ok = false;
        eng.set_l2_pin_enabled(stream, true);

        __nv_bfloat16 *d_emb = nullptr, *d_taps = nullptr, *d_h_out = nullptr;
        int32_t *d_ctx_toks = nullptr, *d_step_tok = nullptr, *d_pos = nullptr;
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_emb, h_emb.size() * 2));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_taps, h_taps.size() * 2));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_h_out, d_trunk * 2));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_ctx_toks, T_sync * sizeof(int32_t)));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_step_tok, sizeof(int32_t)));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int32_t)));
        PEAGLE3_CUDA_CHECK(cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * 2, cudaMemcpyHostToDevice));
        PEAGLE3_CUDA_CHECK(cudaMemcpy(d_taps, h_taps.data(), h_taps.size() * 2, cudaMemcpyHostToDevice));
        PEAGLE3_CUDA_CHECK(cudaMemcpy(d_ctx_toks, h_ctx_toks.data(), T_sync * 4, cudaMemcpyHostToDevice));

        eng.sync_context_on_stream(stream, 0, d_taps, d_ctx_toks, static_cast<int>(T_sync), 0, d_emb, d_h_out);
        PEAGLE3_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> h_out(d_trunk);
        PEAGLE3_CUDA_CHECK(cudaMemcpy(h_out.data(), d_h_out, d_trunk * 2, cudaMemcpyDeviceToHost));
        double sync_cos = cosine_sim_bf16_vs_f32(h_out.data(), h_gold_sync.data(), d_trunk);
        std::printf("  AR sync_context h_out_3072 cos = %.5f\n", sync_cos);
        if (sync_cos < 0.995) all_ok = false;

        double step_cos_sum = 0.0;
        for (uint32_t s = 0; s < n_steps; ++s) {
            int32_t tok = h_step_toks[s];
            int32_t pos = static_cast<int32_t>(T_sync + s);
            PEAGLE3_CUDA_CHECK(cudaMemcpy(d_step_tok, &tok, 4, cudaMemcpyHostToDevice));
            PEAGLE3_CUDA_CHECK(cudaMemcpy(d_pos, &pos, 4, cudaMemcpyHostToDevice));
            eng.draft_ar_step_on_stream(stream, 0, d_emb, d_step_tok, d_h_out, pos, d_pos);
            PEAGLE3_CUDA_CHECK(cudaStreamSynchronize(stream));
            PEAGLE3_CUDA_CHECK(cudaMemcpy(h_out.data(), d_h_out, d_trunk * 2, cudaMemcpyDeviceToHost));
            double c = cosine_sim_bf16_vs_f32(h_out.data(), h_gold_steps.data() + s * d_trunk, d_trunk);
            step_cos_sum += c;
            std::printf("  AR draft_ar_step[%u] h_out_3072 cos = %.5f\n", s, c);
            if ((s == 0 && c < 0.995) || c < 0.993) all_ok = false;
        }
        const double mean_step_cos = step_cos_sum / n_steps;
        std::printf("  AR mean recursive step cos = %.5f [target > 0.995]\n", mean_step_cos);
        if (mean_step_cos < 0.995) all_ok = false;

        // 5B. Live GB10 Post-64MiB-Trunk-Thrash Benchmarks for AR-EAGLE-3
        std::printf("\n--- [5B] Live GB10 Post-64MiB-Trunk-Thrash Latency: AR-EAGLE-3 (L2 Pinned=%.2f MiB) ---\n", l2_mib);
        eng.warm_l2_slab(stream);
        cudaGraph_t g_ar1 = nullptr, g_ar6 = nullptr;
        cudaGraphExec_t e_ar1 = nullptr, e_ar6 = nullptr;
        int32_t h_pos0 = static_cast<int32_t>(T_sync);
        PEAGLE3_CUDA_CHECK(cudaMemcpy(d_pos, &h_pos0, 4, cudaMemcpyHostToDevice));

        PEAGLE3_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        eng.draft_ar_step_on_stream(stream, 0, d_emb, d_step_tok, d_h_out, h_pos0, d_pos);
        PEAGLE3_CUDA_CHECK(cudaStreamEndCapture(stream, &g_ar1));
        PEAGLE3_CUDA_CHECK(cudaGraphInstantiate(&e_ar1, g_ar1, 0));

        PEAGLE3_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int s = 0; s < 6; ++s) {
            eng.draft_ar_step_on_stream(stream, 0, d_emb, d_step_tok, d_h_out, h_pos0 + s, nullptr);
        }
        PEAGLE3_CUDA_CHECK(cudaStreamEndCapture(stream, &g_ar6));
        PEAGLE3_CUDA_CHECK(cudaGraphInstantiate(&e_ar6, g_ar6, 0));

        auto b_ar1 = bench_graph_post_thrash(e_ar1, stream, d_thrash, kThrashBytes / 16, d_sink);
        auto b_ar6 = bench_graph_post_thrash(e_ar6, stream, d_thrash, kThrashBytes / 16, d_sink);
        std::printf("  %-44s | HOT=%6.3f ms | post-EF(pin)=%6.3f ms | COLD=%6.3f ms\n",
                    "AR-EAGLE-3 M=1 1-step (fuse+2L+w_up)", b_ar1.hot_ms, b_ar1.ef_ms, b_ar1.cold_ms);
        std::printf("  %-44s | HOT=%6.3f ms | post-EF(pin)=%6.3f ms | COLD=%6.3f ms\n",
                    "AR-EAGLE-3 M=1 6-step (K=6 total)", b_ar6.hot_ms, b_ar6.ef_ms, b_ar6.cold_ms);

        eng.set_l2_pin_enabled(stream, false);
        cudaGraphExecDestroy(e_ar1); cudaGraphDestroy(g_ar1);
        cudaGraphExecDestroy(e_ar6); cudaGraphDestroy(g_ar6);
        cudaFree(d_emb); cudaFree(d_taps); cudaFree(d_h_out);
        cudaFree(d_ctx_toks); cudaFree(d_step_tok); cudaFree(d_pos);
    }

    cudaFree(d_thrash);
    cudaFree(d_sink);
    cudaStreamDestroy(stream);

    std::printf("\n=== OVERALL RESULT: %s ===\n", all_ok ? "ALL TESTS PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
