// ============================================================================
// Standalone Unit Test & GB10 Microbenchmark for spark.cu v8:
//   - SM121 PDL primitives (pdl_wait / pdl_launch_dependents / launch_pdl)
//   - 48-CTA Deferred-Commit Ping-Pong GDP Decode (Chain, Batch, Tree-6)
//   - 48-CTA 32-Layer GDP-Only Catchup Replay (Chain, Tree, Big-Jump)
//   - 96-CTA 3.56 MiB L2-Ring WY GDP Prefill (T = 16, 64, 77, 512, 4096)
//   - CUDA 13 Hardware Conditional WHILE Confidence-Gated Draft Controller
//
// Build on Spark GB10:
//   /usr/local/cuda/bin/nvcc -gencode arch=compute_121a,code=sm_121a -O3 \
//     -std=c++17 -Xptxas -v -Isrc tests/test_gdp_v8.cu -o /tmp/test_gdp_v8
// ============================================================================

#include "../src/kernels_gdp.cuh"
#include "../src/kernels_pdl_gdp_v8.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace chonk::kernels;

#define CHECK_CUDA(expr) do {                                              \
    cudaError_t _e = (expr);                                               \
    if (_e != cudaSuccess) {                                               \
        fprintf(stderr, "CUDA error %d (%s) at %s:%d: %s\n",               \
                (int)_e, cudaGetErrorString(_e), __FILE__, __LINE__, #expr); \
        std::exit(1);                                                      \
    }                                                                      \
} while (0)

static constexpr int H_HEADS = 24;
static constexpr int D_QK    = 128;
static constexpr int D_V     = 64;
static constexpr int P_HH    = 3;
static constexpr int QKVZ_STRIDE = 18432;
static constexpr int AB_STRIDE   = 96;

static constexpr size_t S_ELEMS  = H_HEADS * D_V * D_QK;       // 196,608 floats (768 KiB)
static constexpr size_t CQ_ELEMS = H_HEADS * 3 * D_QK;         // 9,216 bf16
static constexpr size_t CK_ELEMS = H_HEADS * 3 * P_HH * D_QK;  // 27,648 bf16
static constexpr size_t CV_ELEMS = H_HEADS * 3 * P_HH * D_V;   // 13,824 bf16

static void fill_rand_bf16(std::vector<__nv_bfloat16>& v, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& x : v) x = __float2bfloat16_rn(dist(rng));
}

static void fill_rand_f32(std::vector<float>& v, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& x : v) x = dist(rng);
}

static float max_abs_diff_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float d = fabsf(__bfloat162float(a[i]) - __bfloat162float(b[i]));
        if (d > mx) mx = d;
    }
    return mx;
}

static float max_abs_diff_f32(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

struct LayerWeightsDev {
    __nv_bfloat16 *q_conv_w = nullptr, *k_conv_w = nullptr, *v_conv_w = nullptr;
    __nv_bfloat16 *A_log = nullptr, *dt_bias = nullptr, *o_norm_w = nullptr;

    void alloc_init(std::mt19937& rng) {
        std::vector<__nv_bfloat16> h_qc(H_HEADS * D_QK * 4), h_kc(H_HEADS * P_HH * D_QK * 4), h_vc(H_HEADS * P_HH * D_V * 4);
        std::vector<__nv_bfloat16> h_A(H_HEADS), h_dt(H_HEADS), h_on(H_HEADS * D_V);
        fill_rand_bf16(h_qc, rng, -0.35f, 0.35f);
        fill_rand_bf16(h_kc, rng, -0.35f, 0.35f);
        fill_rand_bf16(h_vc, rng, -0.35f, 0.35f);
        fill_rand_bf16(h_A,  rng, -2.5f, -0.5f);   // realistic Mistral 5 Nano A_log range
        fill_rand_bf16(h_dt, rng, -1.5f,  0.5f);   // realistic dt_bias
        fill_rand_bf16(h_on, rng,  0.5f,  1.5f);

        CHECK_CUDA(cudaMalloc(&q_conv_w, h_qc.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&k_conv_w, h_kc.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&v_conv_w, h_vc.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&A_log,    h_A.size()  * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&dt_bias,  h_dt.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&o_norm_w, h_on.size() * sizeof(__nv_bfloat16)));

        CHECK_CUDA(cudaMemcpy(q_conv_w, h_qc.data(), h_qc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(k_conv_w, h_kc.data(), h_kc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(v_conv_w, h_vc.data(), h_vc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(A_log,    h_A.data(),  h_A.size()  * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dt_bias,  h_dt.data(), h_dt.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(o_norm_w, h_on.data(), h_on.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }

    void free_all() {
        cudaFree(q_conv_w); cudaFree(k_conv_w); cudaFree(v_conv_w);
        cudaFree(A_log); cudaFree(dt_bias); cudaFree(o_norm_w);
    }
};

struct GdpStateDev {
    float* S = nullptr;
    __nv_bfloat16 *cq = nullptr, *ck = nullptr, *cv = nullptr;

    void alloc() {
        CHECK_CUDA(cudaMalloc(&S,  S_ELEMS  * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&cq, CQ_ELEMS * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&ck, CK_ELEMS * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&cv, CV_ELEMS * sizeof(__nv_bfloat16)));
    }
    void upload(const std::vector<float>& hS,
                const std::vector<__nv_bfloat16>& hcq,
                const std::vector<__nv_bfloat16>& hck,
                const std::vector<__nv_bfloat16>& hcv) {
        CHECK_CUDA(cudaMemcpy(S,  hS.data(),  S_ELEMS  * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(cq, hcq.data(), CQ_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ck, hck.data(), CK_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(cv, hcv.data(), CV_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }
    void download(std::vector<float>& hS,
                  std::vector<__nv_bfloat16>& hcq,
                  std::vector<__nv_bfloat16>& hck,
                  std::vector<__nv_bfloat16>& hcv) const {
        hS.resize(S_ELEMS); hcq.resize(CQ_ELEMS); hck.resize(CK_ELEMS); hcv.resize(CV_ELEMS);
        CHECK_CUDA(cudaMemcpy(hS.data(),  S,  S_ELEMS  * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hcq.data(), cq, CQ_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hck.data(), ck, CK_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hcv.data(), cv, CV_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    }
    void free_all() {
        cudaFree(S); cudaFree(cq); cudaFree(ck); cudaFree(cv);
    }
};

static GdpDeltaCache alloc_delta_cache(int T_max) {
    GdpDeltaCache c{};
    CHECK_CUDA(cudaMalloc(&c.k_post, static_cast<size_t>(T_max) * H_HEADS * P_HH * D_QK * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&c.v_post, static_cast<size_t>(T_max) * H_HEADS * P_HH * D_V  * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&c.decay,  static_cast<size_t>(T_max) * H_HEADS * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&c.beta,   static_cast<size_t>(T_max) * H_HEADS * P_HH * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&c.q_post, static_cast<size_t>(T_max) * H_HEADS * D_QK * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&c.raw_q,  static_cast<size_t>(T_max) * H_HEADS * D_QK * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&c.raw_k,  static_cast<size_t>(T_max) * H_HEADS * P_HH * D_QK * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&c.raw_v,  static_cast<size_t>(T_max) * H_HEADS * P_HH * D_V  * sizeof(__nv_bfloat16)));
    return c;
}

static void free_delta_cache(GdpDeltaCache& c) {
    cudaFree(c.k_post); cudaFree(c.v_post); cudaFree(c.decay); cudaFree(c.beta);
    cudaFree(c.q_post); cudaFree(c.raw_q);  cudaFree(c.raw_k); cudaFree(c.raw_v);
    c = GdpDeltaCache{};
}

// ============================================================================
// Test 1: 48-CTA Ping-Pong GDP (Chain, Batch, Tree-6, Multi-Branch Tree-8, Catchup Replay)
// ============================================================================
static bool test_48cta_pingpong_and_catchup(std::mt19937& rng) {
    printf("=== Test 1: 48-CTA Ping-Pong GDP Decode (Chain, Batch, Tree, Catchup Replay) ===\n");
    LayerWeightsDev w;
    w.alloc_init(rng);

    std::vector<float> hS0(S_ELEMS);
    std::vector<__nv_bfloat16> hcq0(CQ_ELEMS), hck0(CK_ELEMS), hcv0(CV_ELEMS);
    fill_rand_f32(hS0, rng, -0.25f, 0.25f);
    fill_rand_bf16(hcq0, rng, -0.5f, 0.5f);
    fill_rand_bf16(hck0, rng, -0.5f, 0.5f);
    fill_rand_bf16(hcv0, rng, -0.5f, 0.5f);

    GdpStateDev st_ref, st_live, st_shadow, st_catch;
    st_ref.alloc(); st_live.alloc(); st_shadow.alloc(); st_catch.alloc();

    bool all_ok = true;

    // 1a. Chain T = 1, 4, 8 (with PDL on & off) + Catchup Replay at k = 0..T-2 (and Big-Jump T=16 k=11!)
    const int test_Ts[] = {1, 4, 8, 16};
    for (int T : test_Ts) {
        std::vector<__nv_bfloat16> h_qkvz(static_cast<size_t>(T) * QKVZ_STRIDE);
        std::vector<__nv_bfloat16> h_ab(static_cast<size_t>(T) * AB_STRIDE);
        fill_rand_bf16(h_qkvz, rng, -0.8f, 0.8f);
        fill_rand_bf16(h_ab,   rng, -1.5f, 1.5f);

        __nv_bfloat16 *d_qkvz = nullptr, *d_ab = nullptr, *d_y_ref = nullptr, *d_y_v8 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_qkvz,  h_qkvz.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_ab,    h_ab.size()   * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y_ref, static_cast<size_t>(T) * H_HEADS * D_V * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y_v8,  static_cast<size_t>(T) * H_HEADS * D_V * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(d_qkvz, h_qkvz.data(), h_qkvz.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ab,   h_ab.data(),   h_ab.size()   * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        // Reference checkpoints for catchup verification
        float* d_S_ckpt = nullptr;
        __nv_bfloat16 *d_cq_ckpt = nullptr, *d_ck_ckpt = nullptr, *d_cv_ckpt = nullptr;
        if (T > 1) {
            CHECK_CUDA(cudaMalloc(&d_S_ckpt,  static_cast<size_t>(T) * S_ELEMS  * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_cq_ckpt, static_cast<size_t>(T) * CQ_ELEMS * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_ck_ckpt, static_cast<size_t>(T) * CK_ELEMS * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_cv_ckpt, static_cast<size_t>(T) * CV_ELEMS * sizeof(__nv_bfloat16)));
        }

        st_ref.upload(hS0, hcq0, hck0, hcv0);
        gdp_fused_recurrence_kernel<<<H_HEADS, 256>>>(
            d_qkvz + 0, d_qkvz + 3072, d_qkvz + 12288, d_qkvz + 16896,
            d_ab + 0, d_ab + 24,
            w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
            st_ref.S, st_ref.cq, st_ref.ck, st_ref.cv, d_y_ref,
            d_S_ckpt, d_cq_ckpt, d_ck_ckpt, d_cv_ckpt, T, QKVZ_STRIDE, AB_STRIDE);
        CHECK_CUDA(cudaDeviceSynchronize());

        GdpDeltaCache cache = alloc_delta_cache(T);
        for (int pdl = 0; pdl <= 1; ++pdl) {
            st_live.upload(hS0, hcq0, hck0, hcv0);
            CHECK_CUDA(cudaMemset(st_shadow.S, 0, S_ELEMS * sizeof(float)));
            CHECK_CUDA(launch_gdp_decode_48cta_pingpong(
                d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
                st_live.S, st_live.cq, st_live.ck, st_live.cv,
                st_shadow.S, st_shadow.cq, st_shadow.ck, st_shadow.cv,
                d_y_v8, T, 0u, &cache, (pdl == 1), nullptr, QKVZ_STRIDE, AB_STRIDE));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> hy_ref(static_cast<size_t>(T) * H_HEADS * D_V);
            std::vector<__nv_bfloat16> hy_v8(static_cast<size_t>(T) * H_HEADS * D_V);
            CHECK_CUDA(cudaMemcpy(hy_ref.data(), d_y_ref, hy_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hy_v8.data(),  d_y_v8,  hy_v8.size()  * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

            std::vector<float> hS_ref, hS_v8, hS_live_chk;
            std::vector<__nv_bfloat16> hcq_ref, hck_ref, hcv_ref, hcq_v8, hck_v8, hcv_v8, hcq_l, hck_l, hcv_l;
            st_ref.download(hS_ref, hcq_ref, hck_ref, hcv_ref);
            st_shadow.download(hS_v8, hcq_v8, hck_v8, hcv_v8);
            st_live.download(hS_live_chk, hcq_l, hck_l, hcv_l);

            float ey = max_abs_diff_bf16(hy_ref, hy_v8);
            float eS = max_abs_diff_f32(hS_ref, hS_v8);
            float ec = fmaxf(max_abs_diff_bf16(hcq_ref, hcq_v8),
                       fmaxf(max_abs_diff_bf16(hck_ref, hck_v8), max_abs_diff_bf16(hcv_ref, hcv_v8)));
            float eLive = max_abs_diff_f32(hS0, hS_live_chk);
            bool ok = (ey < 1e-3f && eS < 1e-3f && ec == 0.0f && eLive == 0.0f);
            printf("  [Chain T=%2d pdl=%d] y_err=%.2e  S_err=%.2e  conv_err=%.2e  S_live_intact=%.2e  %s\n",
                   T, pdl, ey, eS, ec, eLive, ok ? "PASS" : "FAIL");
            all_ok &= ok;
        }

        // Catchup replay test at arbitrary reject indices k
        if (T > 1) {
            std::vector<int> ks;
            if (T == 8) ks = {0, 1, 2, 3, 4, 5, 6};
            else if (T == 16) ks = {0, 2, 7, 11, 14};
            else ks = {0, 1, 2};

            float worst_S = 0.0f, worst_c = 0.0f;
            for (int k : ks) {
                CHECK_CUDA(launch_gdp_catchup_replay_48cta(
                    st_live.S, st_catch.S,
                    st_live.cq, st_live.ck, st_live.cv,
                    st_catch.cq, st_catch.ck, st_catch.cv,
                    cache, k + 1, 0u, true, nullptr));
                CHECK_CUDA(cudaDeviceSynchronize());

                std::vector<float> hS_ck(S_ELEMS), hS_ca;
                std::vector<__nv_bfloat16> hcq_ck(CQ_ELEMS), hck_ck(CK_ELEMS), hcv_ck(CV_ELEMS);
                std::vector<__nv_bfloat16> hcq_ca, hck_ca, hcv_ca;
                CHECK_CUDA(cudaMemcpy(hS_ck.data(),  d_S_ckpt  + static_cast<size_t>(k) * S_ELEMS,  S_ELEMS  * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hcq_ck.data(), d_cq_ckpt + static_cast<size_t>(k) * CQ_ELEMS, CQ_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hck_ck.data(), d_ck_ckpt + static_cast<size_t>(k) * CK_ELEMS, CK_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hcv_ck.data(), d_cv_ckpt + static_cast<size_t>(k) * CV_ELEMS, CV_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                st_catch.download(hS_ca, hcq_ca, hck_ca, hcv_ca);

                worst_S = fmaxf(worst_S, max_abs_diff_f32(hS_ck, hS_ca));
                worst_c = fmaxf(worst_c, fmaxf(max_abs_diff_bf16(hcq_ck, hcq_ca),
                                         fmaxf(max_abs_diff_bf16(hck_ck, hck_ca), max_abs_diff_bf16(hcv_ck, hcv_ca))));
            }
            bool ok = (worst_S < 1e-4f && worst_c == 0.0f);
            printf("  [Catchup T=%2d all k] max_S_err=%.2e  max_conv_err=%.2e  %s\n",
                   T, worst_S, worst_c, ok ? "PASS" : "FAIL");
            all_ok &= ok;
        }

        free_delta_cache(cache);
        cudaFree(d_S_ckpt); cudaFree(d_cq_ckpt); cudaFree(d_ck_ckpt); cudaFree(d_cv_ckpt);
        cudaFree(d_qkvz); cudaFree(d_ab); cudaFree(d_y_ref); cudaFree(d_y_v8);
    }

    // 1b. Tree-6 (0->1->2->3, 0->4->5; packed_parents = 0x0040210Fu) + Tree-8 (3 branch points!) + Tree Catchup!
    struct TreeCase {
        const char* name;
        int T;
        uint32_t packed_parents;
        int win_node;
        int win_len;
        uint32_t win_path; // 4 bits per step
    };
    const TreeCase trees[] = {
        {"Tree-6 (0->1->2->3, 0->4->5) win=5", 6, 0x0040210Fu, 5, 3, 0x00000540u},
        {"Tree-6 (0->1->2->3, 0->4->5) win=3", 6, 0x0040210Fu, 3, 4, 0x00003210u},
        {"Tree-8 (3 branches)          win=7", 8, 0x2211000Fu, 7, 3, 0x00000720u},
    };
    for (const auto& tc : trees) {
        std::vector<__nv_bfloat16> h_qkvz(static_cast<size_t>(tc.T) * QKVZ_STRIDE);
        std::vector<__nv_bfloat16> h_ab(static_cast<size_t>(tc.T) * AB_STRIDE);
        fill_rand_bf16(h_qkvz, rng, -0.8f, 0.8f);
        fill_rand_bf16(h_ab,   rng, -1.5f, 1.5f);

        __nv_bfloat16 *d_qkvz = nullptr, *d_ab = nullptr, *d_y_ref = nullptr, *d_y_v8 = nullptr;
        float* d_S_ckpt = nullptr;
        __nv_bfloat16 *d_cq_ckpt = nullptr, *d_ck_ckpt = nullptr, *d_cv_ckpt = nullptr;
        CHECK_CUDA(cudaMalloc(&d_qkvz,    h_qkvz.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_ab,      h_ab.size()   * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y_ref,   static_cast<size_t>(tc.T) * H_HEADS * D_V * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y_v8,    static_cast<size_t>(tc.T) * H_HEADS * D_V * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_S_ckpt,  static_cast<size_t>(tc.T) * S_ELEMS  * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_cq_ckpt, static_cast<size_t>(tc.T) * CQ_ELEMS * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_ck_ckpt, static_cast<size_t>(tc.T) * CK_ELEMS * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_cv_ckpt, static_cast<size_t>(tc.T) * CV_ELEMS * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(d_qkvz, h_qkvz.data(), h_qkvz.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ab,   h_ab.data(),   h_ab.size()   * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        st_ref.upload(hS0, hcq0, hck0, hcv0);
        gdp_fused_tree_kernel<<<H_HEADS, 256>>>(
            d_qkvz + 0, d_qkvz + 3072, d_qkvz + 12288, d_qkvz + 16896,
            d_ab + 0, d_ab + 24,
            w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
            st_ref.S, st_ref.cq, st_ref.ck, st_ref.cv, d_y_ref,
            d_S_ckpt, d_cq_ckpt, d_ck_ckpt, d_cv_ckpt,
            tc.T, tc.packed_parents, QKVZ_STRIDE, AB_STRIDE);
        CHECK_CUDA(cudaDeviceSynchronize());

        GdpDeltaCache cache = alloc_delta_cache(tc.T);
        st_live.upload(hS0, hcq0, hck0, hcv0);
        CHECK_CUDA(launch_gdp_decode_48cta_pingpong(
            d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
            st_live.S, st_live.cq, st_live.ck, st_live.cv,
            st_shadow.S, st_shadow.cq, st_shadow.ck, st_shadow.cv,
            d_y_v8, tc.T, tc.packed_parents, &cache, true, nullptr, QKVZ_STRIDE, AB_STRIDE));
        CHECK_CUDA(launch_gdp_catchup_replay_48cta(
            st_live.S, st_catch.S,
            st_live.cq, st_live.ck, st_live.cv,
            st_catch.cq, st_catch.ck, st_catch.cv,
            cache, tc.win_len, tc.win_path, true, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hy_ref(static_cast<size_t>(tc.T) * H_HEADS * D_V), hy_v8(static_cast<size_t>(tc.T) * H_HEADS * D_V);
        CHECK_CUDA(cudaMemcpy(hy_ref.data(), d_y_ref, hy_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hy_v8.data(),  d_y_v8,  hy_v8.size()  * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        std::vector<float> hS_ck(S_ELEMS), hS_ca;
        std::vector<__nv_bfloat16> hcq_ck(CQ_ELEMS), hck_ck(CK_ELEMS), hcv_ck(CV_ELEMS);
        std::vector<__nv_bfloat16> hcq_ca, hck_ca, hcv_ca;
        CHECK_CUDA(cudaMemcpy(hS_ck.data(),  d_S_ckpt  + static_cast<size_t>(tc.win_node) * S_ELEMS,  S_ELEMS  * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hcq_ck.data(), d_cq_ckpt + static_cast<size_t>(tc.win_node) * CQ_ELEMS, CQ_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hck_ck.data(), d_ck_ckpt + static_cast<size_t>(tc.win_node) * CK_ELEMS, CK_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hcv_ck.data(), d_cv_ckpt + static_cast<size_t>(tc.win_node) * CV_ELEMS, CV_ELEMS * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        st_catch.download(hS_ca, hcq_ca, hck_ca, hcv_ca);

        float ey = max_abs_diff_bf16(hy_ref, hy_v8);
        float eS = max_abs_diff_f32(hS_ck, hS_ca);
        float ec = fmaxf(max_abs_diff_bf16(hcq_ck, hcq_ca),
                   fmaxf(max_abs_diff_bf16(hck_ck, hck_ca), max_abs_diff_bf16(hcv_ck, hcv_ca)));
        bool ok = (ey < 1e-3f && eS < 1e-4f && ec == 0.0f);
        printf("  [%s] y_err=%.2e  catchup_S_err=%.2e  catchup_conv_err=%.2e  %s\n",
               tc.name, ey, eS, ec, ok ? "PASS" : "FAIL");
        all_ok &= ok;

        free_delta_cache(cache);
        cudaFree(d_qkvz); cudaFree(d_ab); cudaFree(d_y_ref); cudaFree(d_y_v8);
        cudaFree(d_S_ckpt); cudaFree(d_cq_ckpt); cudaFree(d_ck_ckpt); cudaFree(d_cv_ckpt);
    }

    // 1c. Batched B=4, T_per_seq=4 parity against gdp_fused_recurrence_batch_kernel
    {
        const int B = 4, Tps = 4;
        std::vector<__nv_bfloat16> h_qkvz(static_cast<size_t>(B * Tps) * QKVZ_STRIDE);
        std::vector<__nv_bfloat16> h_ab(static_cast<size_t>(B * Tps) * AB_STRIDE);
        fill_rand_bf16(h_qkvz, rng, -0.8f, 0.8f);
        fill_rand_bf16(h_ab,   rng, -1.5f, 1.5f);

        __nv_bfloat16 *d_qkvz = nullptr, *d_ab = nullptr, *d_y_ref = nullptr, *d_y_v8 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_qkvz,  h_qkvz.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_ab,    h_ab.size()   * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y_ref, static_cast<size_t>(B * Tps) * H_HEADS * D_V * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y_v8,  static_cast<size_t>(B * Tps) * H_HEADS * D_V * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(d_qkvz, h_qkvz.data(), h_qkvz.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ab,   h_ab.data(),   h_ab.size()   * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        GdpStateDev b_ref[4], b_in[4], b_out[4];
        float *h_S_ref[4], *h_S_in[4], *h_S_out[4];
        __nv_bfloat16 *h_cq_ref[4], *h_ck_ref[4], *h_cv_ref[4];
        __nv_bfloat16 *h_cq_in[4],  *h_ck_in[4],  *h_cv_in[4];
        __nv_bfloat16 *h_cq_out[4], *h_ck_out[4], *h_cv_out[4];
        for (int b = 0; b < B; ++b) {
            b_ref[b].alloc(); b_in[b].alloc(); b_out[b].alloc();
            fill_rand_f32(hS0, rng, -0.2f, 0.2f);
            b_ref[b].upload(hS0, hcq0, hck0, hcv0);
            b_in[b].upload(hS0, hcq0, hck0, hcv0);
            h_S_ref[b] = b_ref[b].S; h_cq_ref[b] = b_ref[b].cq; h_ck_ref[b] = b_ref[b].ck; h_cv_ref[b] = b_ref[b].cv;
            h_S_in[b]  = b_in[b].S;  h_cq_in[b]  = b_in[b].cq;  h_ck_in[b]  = b_in[b].ck;  h_cv_in[b]  = b_in[b].cv;
            h_S_out[b] = b_out[b].S; h_cq_out[b] = b_out[b].cq; h_ck_out[b] = b_out[b].ck; h_cv_out[b] = b_out[b].cv;
        }
        int32_t h_slots[4] = {2, 0, 3, 1};
        int32_t* d_slots = nullptr;
        float **d_S_ref = nullptr, **d_S_in = nullptr, **d_S_out = nullptr;
        __nv_bfloat16 **d_cq_ref = nullptr, **d_ck_ref = nullptr, **d_cv_ref = nullptr;
        __nv_bfloat16 **d_cq_in = nullptr,  **d_ck_in = nullptr,  **d_cv_in = nullptr;
        __nv_bfloat16 **d_cq_out = nullptr, **d_ck_out = nullptr, **d_cv_out = nullptr;
        CHECK_CUDA(cudaMalloc(&d_slots,  4 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_S_ref,  4 * sizeof(float*)));
        CHECK_CUDA(cudaMalloc(&d_cq_ref, 4 * sizeof(__nv_bfloat16*)));
        CHECK_CUDA(cudaMalloc(&d_ck_ref, 4 * sizeof(__nv_bfloat16*)));
        CHECK_CUDA(cudaMalloc(&d_cv_ref, 4 * sizeof(__nv_bfloat16*)));
        CHECK_CUDA(cudaMalloc(&d_S_in,   4 * sizeof(float*)));
        CHECK_CUDA(cudaMalloc(&d_cq_in,  4 * sizeof(__nv_bfloat16*)));
        CHECK_CUDA(cudaMalloc(&d_ck_in,  4 * sizeof(__nv_bfloat16*)));
        CHECK_CUDA(cudaMalloc(&d_cv_in,  4 * sizeof(__nv_bfloat16*)));
        CHECK_CUDA(cudaMalloc(&d_S_out,  4 * sizeof(float*)));
        CHECK_CUDA(cudaMalloc(&d_cq_out, 4 * sizeof(__nv_bfloat16*)));
        CHECK_CUDA(cudaMalloc(&d_ck_out, 4 * sizeof(__nv_bfloat16*)));
        CHECK_CUDA(cudaMalloc(&d_cv_out, 4 * sizeof(__nv_bfloat16*)));
        CHECK_CUDA(cudaMemcpy(d_slots,  h_slots,  4 * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_S_ref,  h_S_ref,  4 * sizeof(float*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cq_ref, h_cq_ref, 4 * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ck_ref, h_ck_ref, 4 * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cv_ref, h_cv_ref, 4 * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_S_in,   h_S_in,   4 * sizeof(float*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cq_in,  h_cq_in,  4 * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ck_in,  h_ck_in,  4 * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cv_in,  h_cv_in,  4 * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_S_out,  h_S_out,  4 * sizeof(float*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cq_out, h_cq_out, 4 * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ck_out, h_ck_out, 4 * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cv_out, h_cv_out, 4 * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));

        gdp_fused_recurrence_batch_kernel<<<dim3(H_HEADS, B), 256>>>(
            d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
            d_slots, d_S_ref, d_cq_ref, d_ck_ref, d_cv_ref, d_y_ref,
            nullptr, nullptr, nullptr, nullptr, Tps);
        CHECK_CUDA(launch_gdp_decode_48cta_pingpong_batch(
            d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
            d_slots, d_S_in, d_cq_in, d_ck_in, d_cv_in,
            d_S_out, d_cq_out, d_ck_out, d_cv_out,
            d_y_v8, B, Tps, nullptr, true, nullptr, QKVZ_STRIDE, AB_STRIDE));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hy_ref(static_cast<size_t>(B * Tps) * H_HEADS * D_V);
        std::vector<__nv_bfloat16> hy_v8(static_cast<size_t>(B * Tps) * H_HEADS * D_V);
        CHECK_CUDA(cudaMemcpy(hy_ref.data(), d_y_ref, hy_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hy_v8.data(),  d_y_v8,  hy_v8.size()  * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        float ey = max_abs_diff_bf16(hy_ref, hy_v8);
        float eS = 0.0f;
        for (int b = 0; b < B; ++b) {
            std::vector<float> sr, sv;
            std::vector<__nv_bfloat16> cqr, ckr, cvr, cqv, ckv, cvv;
            b_ref[b].download(sr, cqr, ckr, cvr);
            b_out[b].download(sv, cqv, ckv, cvv);
            eS = fmaxf(eS, max_abs_diff_f32(sr, sv));
            b_ref[b].free_all(); b_in[b].free_all(); b_out[b].free_all();
        }
        bool ok = (ey < 1e-3f && eS < 1e-4f);
        printf("  [Batch B=%d T=%d shuffled slots] y_err=%.2e  S_err=%.2e  %s\n", B, Tps, ey, eS, ok ? "PASS" : "FAIL");
        all_ok &= ok;

        cudaFree(d_slots); cudaFree(d_S_ref); cudaFree(d_cq_ref); cudaFree(d_ck_ref); cudaFree(d_cv_ref);
        cudaFree(d_S_in);  cudaFree(d_cq_in);  cudaFree(d_ck_in);  cudaFree(d_cv_in);
        cudaFree(d_S_out); cudaFree(d_cq_out); cudaFree(d_ck_out); cudaFree(d_cv_out);
        cudaFree(d_qkvz);  cudaFree(d_ab);     cudaFree(d_y_ref);  cudaFree(d_y_v8);
    }

    st_ref.free_all(); st_live.free_all(); st_shadow.free_all(); st_catch.free_all();
    w.free_all();
    return all_ok;
}

// ============================================================================
// Test 2: 96-CTA 3.56 MiB L2-Ring WY GDP Prefill Parity (T = 16, 64, 77, 512, 4096)
// ============================================================================
static bool test_96cta_wy_prefill(std::mt19937& rng) {
    printf("\n=== Test 2: 96-CTA 3.56 MiB L2-Ring WY GDP Prefill Parity ===\n");
    LayerWeightsDev w;
    w.alloc_init(rng);

    std::vector<float> hS0(S_ELEMS);
    std::vector<__nv_bfloat16> hcq0(CQ_ELEMS), hck0(CK_ELEMS), hcv0(CV_ELEMS);
    fill_rand_f32(hS0, rng, -0.2f, 0.2f);
    fill_rand_bf16(hcq0, rng, -0.5f, 0.5f);
    fill_rand_bf16(hck0, rng, -0.5f, 0.5f);
    fill_rand_bf16(hcv0, rng, -0.5f, 0.5f);

    GdpStateDev st_ref, st_wy;
    st_ref.alloc(); st_wy.alloc();

    bool all_ok = true;
    const int test_Ts[] = {16, 64, 77, 512, 4096};
    for (int T : test_Ts) {
        std::vector<__nv_bfloat16> h_qkvz(static_cast<size_t>(T) * QKVZ_STRIDE);
        std::vector<__nv_bfloat16> h_ab(static_cast<size_t>(T) * AB_STRIDE);
        fill_rand_bf16(h_qkvz, rng, -0.6f, 0.6f);
        fill_rand_bf16(h_ab,   rng, -1.5f, 1.5f);

        __nv_bfloat16 *d_qkvz = nullptr, *d_ab = nullptr, *d_y_ref = nullptr, *d_y_wy = nullptr;
        CHECK_CUDA(cudaMalloc(&d_qkvz,  h_qkvz.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_ab,    h_ab.size()   * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y_ref, static_cast<size_t>(T) * H_HEADS * D_V * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y_wy,  static_cast<size_t>(T) * H_HEADS * D_V * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(d_qkvz, h_qkvz.data(), h_qkvz.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ab,   h_ab.data(),   h_ab.size()   * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        st_ref.upload(hS0, hcq0, hck0, hcv0);
        gdp_fused_recurrence_kernel<<<H_HEADS, 256>>>(
            d_qkvz + 0, d_qkvz + 3072, d_qkvz + 12288, d_qkvz + 16896,
            d_ab + 0, d_ab + 24,
            w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
            st_ref.S, st_ref.cq, st_ref.ck, st_ref.cv, d_y_ref,
            nullptr, nullptr, nullptr, nullptr, T, QKVZ_STRIDE, AB_STRIDE);
        CHECK_CUDA(cudaDeviceSynchronize());

        st_wy.upload(hS0, hcq0, hck0, hcv0);
        CHECK_CUDA(launch_gdp_prefill_96cta_wy(
            d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
            st_wy.S, st_wy.cq, st_wy.ck, st_wy.cv, d_y_wy, T, true, nullptr, QKVZ_STRIDE, AB_STRIDE));
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hy_ref(static_cast<size_t>(T) * H_HEADS * D_V);
        std::vector<__nv_bfloat16> hy_wy(static_cast<size_t>(T) * H_HEADS * D_V);
        CHECK_CUDA(cudaMemcpy(hy_ref.data(), d_y_ref, hy_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(hy_wy.data(),  d_y_wy,  hy_wy.size()  * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        std::vector<float> hS_ref, hS_wy;
        std::vector<__nv_bfloat16> hcq_ref, hck_ref, hcv_ref, hcq_wy, hck_wy, hcv_wy;
        st_ref.download(hS_ref, hcq_ref, hck_ref, hcv_ref);
        st_wy.download(hS_wy, hcq_wy, hck_wy, hcv_wy);

        float ey = max_abs_diff_bf16(hy_ref, hy_wy);
        float eS = max_abs_diff_f32(hS_ref, hS_wy);
        float ec = fmaxf(max_abs_diff_bf16(hcq_ref, hcq_wy),
                   fmaxf(max_abs_diff_bf16(hck_ref, hck_wy), max_abs_diff_bf16(hcv_ref, hcv_wy)));

        // Compute mean abs error too for diagnostics (BF16 ULP around 1.0 is ~7.8e-3, around 0.1 is ~7.8e-4)
        double sum_abs = 0.0;
        for (size_t i = 0; i < hy_ref.size(); ++i) {
            sum_abs += fabsf(__bfloat162float(hy_ref[i]) - __bfloat162float(hy_wy[i]));
        }
        double mae_y = sum_abs / static_cast<double>(hy_ref.size());
        double sum_S = 0.0;
        for (size_t i = 0; i < hS_ref.size(); ++i) sum_S += fabsf(hS_ref[i] - hS_wy[i]);
        double mae_S = sum_S / static_cast<double>(hS_ref.size());

        bool ok = (ey < 0.05f && mae_y < 1e-3 && eS < 1e-3f && ec == 0.0f);
        printf("  [WY Prefill T=%4d] y_max=%.2e  y_mae=%.2e  S_max=%.2e  S_mae=%.2e  conv=%.2e  %s\n",
               T, ey, mae_y, eS, mae_S, ec, ok ? "PASS" : "FAIL");
        all_ok &= ok;

        cudaFree(d_qkvz); cudaFree(d_ab); cudaFree(d_y_ref); cudaFree(d_y_wy);
    }

    st_ref.free_all(); st_wy.free_all();
    w.free_all();
    return all_ok;
}

// ============================================================================
// Test 3: CUDA 13 Hardware Conditional WHILE Confidence-Gated Draft Controller
// ============================================================================
__global__ static void k_mock_draft_step(
    const int32_t* __restrict__ d_step_idx,
    const int32_t* __restrict__ d_mtp_pos_cur,
    int32_t* __restrict__       d_draft_log_pos,
    int32_t* __restrict__       d_body_exec_count)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int s = *d_step_idx;
        d_draft_log_pos[s] = *d_mtp_pos_cur;
        atomicAdd(d_body_exec_count, 1);
    }
}

static bool test_cuda13_while_controller() {
    printf("\n=== Test 3: CUDA 13 Hardware Conditional WHILE Draft Controller ===\n");
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    constexpr int MAX_K = 7;
    constexpr float THRESH = 0.50f;

    float*   d_probs      = nullptr;
    int32_t* d_step_idx   = nullptr;
    int32_t* d_actual_k   = nullptr;
    int32_t* d_mtp_pos    = nullptr;
    int32_t* d_start_pos  = nullptr;
    int32_t* d_log_pos    = nullptr;
    int32_t* d_exec_cnt   = nullptr;
    CHECK_CUDA(cudaMalloc(&d_probs,     MAX_K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_step_idx,  sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_actual_k,  sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_mtp_pos,   sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_start_pos, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_log_pos,   MAX_K * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_exec_cnt,  sizeof(int32_t)));

    Cuda13WhileController ctrl;
    CHECK_CUDA(ctrl.create_with_init(d_step_idx, d_actual_k, d_mtp_pos, d_start_pos, MAX_K));
    CHECK_CUDA(ctrl.begin_body_capture(stream));
    k_mock_draft_step<<<1, 32, 0, stream>>>(d_step_idx, d_mtp_pos, d_log_pos, d_exec_cnt);
    k_while_draft_gate<<<1, 32, 0, stream>>>(
        ctrl.handle(), d_probs, d_step_idx, d_actual_k, d_mtp_pos, MAX_K, THRESH, true);
    CHECK_CUDA(ctrl.end_body_capture(stream));
    CHECK_CUDA(ctrl.instantiate());

    struct Case {
        const char* name;
        int32_t start_pos;
        float probs[MAX_K];
        int32_t expect_k;
    };
    const Case cases[] = {
        {"Full max_k=7 (all p >= 0.50)",   100, {0.95f, 0.90f, 0.85f, 0.80f, 0.75f, 0.70f, 0.65f}, 7},
        {"Early stop at step 2 (p=0.25)",  200, {0.92f, 0.81f, 0.25f, 0.99f, 0.99f, 0.99f, 0.99f}, 3},
        {"Immediate stop step 0 (p=0.12)", 300, {0.12f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f}, 1},
        {"Exact threshold boundary",       400, {0.50f, 0.499f, 0.90f, 0.90f, 0.90f, 0.90f, 0.90f}, 2},
    };

    bool all_ok = true;
    for (const auto& c : cases) {
        int32_t init_log[MAX_K];
        for (int i = 0; i < MAX_K; ++i) init_log[i] = -1;
        int32_t zero = 0;
        CHECK_CUDA(cudaMemcpyAsync(d_probs,     c.probs,       MAX_K * sizeof(float), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_start_pos, &c.start_pos,  sizeof(int32_t),       cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_log_pos,   init_log,      MAX_K * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_exec_cnt,  &zero,         sizeof(int32_t),       cudaMemcpyHostToDevice, stream));

        CHECK_CUDA(ctrl.launch(stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        int32_t h_actual_k = -1, h_pos = -1, h_exec = -1;
        int32_t h_log[MAX_K];
        CHECK_CUDA(cudaMemcpy(&h_actual_k, d_actual_k, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_pos,      d_mtp_pos,  sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&h_exec,     d_exec_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_log,       d_log_pos,  MAX_K * sizeof(int32_t), cudaMemcpyDeviceToHost));

        bool ok = (h_actual_k == c.expect_k) && (h_exec == c.expect_k) && (h_pos == c.start_pos + c.expect_k);
        for (int i = 0; i < MAX_K; ++i) {
            int32_t exp_p = (i < c.expect_k) ? (c.start_pos + i) : -1;
            if (h_log[i] != exp_p) ok = false;
        }
        printf("  [%s] actual_k=%d (exp %d) exec=%d pos=%d (exp %d)  %s\n",
               c.name, h_actual_k, c.expect_k, h_exec, h_pos, c.start_pos + c.expect_k,
               ok ? "PASS" : "FAIL");
        all_ok &= ok;
    }

    ctrl.destroy();
    cudaFree(d_probs); cudaFree(d_step_idx); cudaFree(d_actual_k);
    cudaFree(d_mtp_pos); cudaFree(d_start_pos); cudaFree(d_log_pos); cudaFree(d_exec_cnt);
    cudaStreamDestroy(stream);
    return all_ok;
}

// ============================================================================
// Benchmark 4: GB10 32-Layer Microbenchmarks (VRAM < 220 MB!)
// ============================================================================
static void run_benchmarks(std::mt19937& rng) {
    printf("\n=== Benchmark 4: GB10 32-Layer Microbenchmarks (with & without PDL) ===\n");
    constexpr int NUM_LAYERS = 32;
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    LayerWeightsDev w;
    w.alloc_init(rng);

    // 4a. 32-Layer 48-CTA GDP Decode (M=1,4,6) & 32-Layer Fused Catchup Replay (k=3, k=11)
    {
        constexpr int T_MAX_CACHE = 16;
        std::vector<GdpStateDev> st_live(NUM_LAYERS), st_shadow(NUM_LAYERS);
        std::vector<GdpDeltaCache> h_caches(NUM_LAYERS);
        std::vector<const float*> h_Sin(NUM_LAYERS);
        std::vector<float*> h_Sout(NUM_LAYERS);
        std::vector<const __nv_bfloat16*> h_cqin(NUM_LAYERS), h_ckin(NUM_LAYERS), h_cvin(NUM_LAYERS);
        std::vector<__nv_bfloat16*> h_cqout(NUM_LAYERS), h_ckout(NUM_LAYERS), h_cvout(NUM_LAYERS);

        for (int l = 0; l < NUM_LAYERS; ++l) {
            st_live[l].alloc();
            st_shadow[l].alloc();
            CHECK_CUDA(cudaMemset(st_live[l].S,   0, S_ELEMS  * sizeof(float)));
            CHECK_CUDA(cudaMemset(st_live[l].cq,  0, CQ_ELEMS * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMemset(st_live[l].ck,  0, CK_ELEMS * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMemset(st_live[l].cv,  0, CV_ELEMS * sizeof(__nv_bfloat16)));
            h_caches[l] = alloc_delta_cache(T_MAX_CACHE);
            h_Sin[l]   = st_live[l].S;   h_Sout[l]  = st_shadow[l].S;
            h_cqin[l]  = st_live[l].cq;  h_cqout[l] = st_shadow[l].cq;
            h_ckin[l]  = st_live[l].ck;  h_ckout[l] = st_shadow[l].ck;
            h_cvin[l]  = st_live[l].cv;  h_cvout[l] = st_shadow[l].cv;
        }

        __nv_bfloat16 *d_qkvz = nullptr, *d_ab = nullptr, *d_y = nullptr;
        CHECK_CUDA(cudaMalloc(&d_qkvz, static_cast<size_t>(T_MAX_CACHE) * QKVZ_STRIDE * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_ab,   static_cast<size_t>(T_MAX_CACHE) * AB_STRIDE   * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y,    static_cast<size_t>(T_MAX_CACHE) * H_HEADS * D_V * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_qkvz, 0, static_cast<size_t>(T_MAX_CACHE) * QKVZ_STRIDE * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_ab,   0, static_cast<size_t>(T_MAX_CACHE) * AB_STRIDE   * sizeof(__nv_bfloat16)));

        const float** d_Sin = nullptr; float** d_Sout = nullptr;
        const __nv_bfloat16 **d_cqin = nullptr, **d_ckin = nullptr, **d_cvin = nullptr;
        __nv_bfloat16 **d_cqout = nullptr, **d_ckout = nullptr, **d_cvout = nullptr;
        GdpDeltaCache* d_caches = nullptr;
        CHECK_CUDA(cudaMalloc(&d_Sin,    NUM_LAYERS * sizeof(float*)));
        CHECK_CUDA(cudaMalloc(&d_Sout,   NUM_LAYERS * sizeof(float*)));
        CHECK_CUDA(cudaMalloc(&d_cqin,   NUM_LAYERS * sizeof(__nv_bfloat16*)));
        CHECK_CUDA(cudaMalloc(&d_ckin,   NUM_LAYERS * sizeof(__nv_bfloat16*)));
        CHECK_CUDA(cudaMalloc(&d_cvin,   NUM_LAYERS * sizeof(__nv_bfloat16*)));
        CHECK_CUDA(cudaMalloc(&d_cqout,  NUM_LAYERS * sizeof(__nv_bfloat16*)));
        CHECK_CUDA(cudaMalloc(&d_ckout,  NUM_LAYERS * sizeof(__nv_bfloat16*)));
        CHECK_CUDA(cudaMalloc(&d_cvout,  NUM_LAYERS * sizeof(__nv_bfloat16*)));
        CHECK_CUDA(cudaMalloc(&d_caches, NUM_LAYERS * sizeof(GdpDeltaCache)));
        CHECK_CUDA(cudaMemcpy(d_Sin,    h_Sin.data(),    NUM_LAYERS * sizeof(float*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_Sout,   h_Sout.data(),   NUM_LAYERS * sizeof(float*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cqin,   h_cqin.data(),   NUM_LAYERS * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ckin,   h_ckin.data(),   NUM_LAYERS * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cvin,   h_cvin.data(),   NUM_LAYERS * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cqout,  h_cqout.data(),  NUM_LAYERS * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ckout,  h_ckout.data(),  NUM_LAYERS * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cvout,  h_cvout.data(),  NUM_LAYERS * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_caches, h_caches.data(), NUM_LAYERS * sizeof(GdpDeltaCache), cudaMemcpyHostToDevice));

        auto bench_ms = [&](auto fn, int warmup, int iters) -> float {
            for (int i = 0; i < warmup; ++i) fn();
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            for (int i = 0; i < iters; ++i) fn();
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            return ms / static_cast<float>(iters);
        };

        const int Ms[] = {1, 4, 6};
        for (int M : Ms) {
            float ms_v7 = bench_ms([&]() {
                for (int l = 0; l < NUM_LAYERS; ++l) {
                    gdp_fused_recurrence_kernel<<<H_HEADS, 256, 0, stream>>>(
                        d_qkvz, d_qkvz + 3072, d_qkvz + 12288, d_qkvz + 16896,
                        d_ab, d_ab + 24,
                        w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
                        st_shadow[l].S, st_shadow[l].cq, st_shadow[l].ck, st_shadow[l].cv,
                        d_y, nullptr, nullptr, nullptr, nullptr, M, QKVZ_STRIDE, AB_STRIDE);
                }
            }, 5, 25);

            float ms_nopdl = bench_ms([&]() {
                for (int l = 0; l < NUM_LAYERS; ++l) {
                    launch_gdp_decode_48cta_pingpong(
                        d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
                        st_live[l].S, st_live[l].cq, st_live[l].ck, st_live[l].cv,
                        st_shadow[l].S, st_shadow[l].cq, st_shadow[l].ck, st_shadow[l].cv,
                        d_y, M, 0u, (M > 1) ? &h_caches[l] : nullptr, false, stream, QKVZ_STRIDE, AB_STRIDE);
                }
            }, 5, 25);

            float ms_pdl = bench_ms([&]() {
                for (int l = 0; l < NUM_LAYERS; ++l) {
                    launch_gdp_decode_48cta_pingpong(
                        d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
                        st_live[l].S, st_live[l].cq, st_live[l].ck, st_live[l].cv,
                        st_shadow[l].S, st_shadow[l].cq, st_shadow[l].ck, st_shadow[l].cv,
                        d_y, M, 0u, (M > 1) ? &h_caches[l] : nullptr, true, stream, QKVZ_STRIDE, AB_STRIDE);
                }
            }, 5, 25);

            printf("  32L Decode M=%d:  v7_24CTA=%.3f ms | v8_48CTA(noPDL)=%.3f ms | v8_48CTA(PDL)=%.3f ms  (%.2fx vs v7)\n",
                   M, ms_v7, ms_nopdl, ms_pdl, ms_v7 / ms_pdl);
        }

        // Tree-6 32L (zero S_ckpt!)
        {
            float ms_tree_nopdl = bench_ms([&]() {
                for (int l = 0; l < NUM_LAYERS; ++l) {
                    launch_gdp_decode_48cta_pingpong(
                        d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
                        st_live[l].S, st_live[l].cq, st_live[l].ck, st_live[l].cv,
                        st_shadow[l].S, st_shadow[l].cq, st_shadow[l].ck, st_shadow[l].cv,
                        d_y, 6, 0x0040210Fu, &h_caches[l], false, stream, QKVZ_STRIDE, AB_STRIDE);
                }
            }, 5, 25);
            float ms_tree_pdl = bench_ms([&]() {
                for (int l = 0; l < NUM_LAYERS; ++l) {
                    launch_gdp_decode_48cta_pingpong(
                        d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
                        st_live[l].S, st_live[l].cq, st_live[l].ck, st_live[l].cv,
                        st_shadow[l].S, st_shadow[l].cq, st_shadow[l].ck, st_shadow[l].cv,
                        d_y, 6, 0x0040210Fu, &h_caches[l], true, stream, QKVZ_STRIDE, AB_STRIDE);
                }
            }, 5, 25);
            printf("  32L Tree-6 (0 S_ckpt): v8_48CTA(noPDL)=%.3f ms | v8_48CTA(PDL)=%.3f ms\n",
                   ms_tree_nopdl, ms_tree_pdl);
        }

        // 32-Layer Fused Catchup Replay (k=3 => 4 steps, and Big-Jump k=11 => 12 steps)
        for (int k : {3, 11}) {
            float ms_cu_nopdl = bench_ms([&]() {
                launch_gdp_catchup_replay_48cta(
                    d_Sin, d_Sout, d_cqin, d_ckin, d_cvin, d_cqout, d_ckout, d_cvout,
                    d_caches, NUM_LAYERS, k + 1, 0u, nullptr, nullptr, false, stream);
            }, 5, 30);
            float ms_cu_pdl = bench_ms([&]() {
                launch_gdp_catchup_replay_48cta(
                    d_Sin, d_Sout, d_cqin, d_ckin, d_cvin, d_cqout, d_ckout, d_cvout,
                    d_caches, NUM_LAYERS, k + 1, 0u, nullptr, nullptr, true, stream);
            }, 5, 30);
            printf("  32L Fused Catchup Replay (k=%2d, %2d steps): noPDL=%.3f ms | PDL=%.3f ms\n",
                   k, k + 1, ms_cu_nopdl, ms_cu_pdl);
        }

        // Free 32-layer decode buffers BEFORE allocating T=4096 prefill buffer (keeps VRAM < 200 MB!)
        for (int l = 0; l < NUM_LAYERS; ++l) {
            st_live[l].free_all(); st_shadow[l].free_all(); free_delta_cache(h_caches[l]);
        }
        cudaFree(d_Sin); cudaFree(d_Sout); cudaFree(d_cqin); cudaFree(d_ckin); cudaFree(d_cvin);
        cudaFree(d_cqout); cudaFree(d_ckout); cudaFree(d_cvout); cudaFree(d_caches);
        cudaFree(d_qkvz); cudaFree(d_ab); cudaFree(d_y);
    }

    // 4b. 32-Layer 96-CTA 3.56 MiB L2-Ring WY Prefill (T = 4096) with & without PDL!
    {
        constexpr int T_PREFILL = 4096;
        __nv_bfloat16 *d_qkvz = nullptr, *d_ab = nullptr, *d_y = nullptr;
        CHECK_CUDA(cudaMalloc(&d_qkvz, static_cast<size_t>(T_PREFILL) * QKVZ_STRIDE * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_ab,   static_cast<size_t>(T_PREFILL) * AB_STRIDE   * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y,    static_cast<size_t>(T_PREFILL) * H_HEADS * D_V * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_qkvz, 0, static_cast<size_t>(T_PREFILL) * QKVZ_STRIDE * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_ab,   0, static_cast<size_t>(T_PREFILL) * AB_STRIDE   * sizeof(__nv_bfloat16)));

        GdpStateDev st;
        st.alloc();
        CHECK_CUDA(cudaMemset(st.S,  0, S_ELEMS  * sizeof(float)));
        CHECK_CUDA(cudaMemset(st.cq, 0, CQ_ELEMS * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(st.ck, 0, CK_ELEMS * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(st.cv, 0, CV_ELEMS * sizeof(__nv_bfloat16)));

        auto bench_ms = [&](auto fn, int warmup, int iters) -> float {
            for (int i = 0; i < warmup; ++i) fn();
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            for (int i = 0; i < iters; ++i) fn();
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            return ms / static_cast<float>(iters);
        };

        float ms_v7_seq = bench_ms([&]() {
            for (int l = 0; l < NUM_LAYERS; ++l) {
                gdp_fused_recurrence_kernel<<<H_HEADS, 256, 0, stream>>>(
                    d_qkvz, d_qkvz + 3072, d_qkvz + 12288, d_qkvz + 16896,
                    d_ab, d_ab + 24,
                    w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
                    st.S, st.cq, st.ck, st.cv, d_y,
                    nullptr, nullptr, nullptr, nullptr, T_PREFILL, QKVZ_STRIDE, AB_STRIDE);
            }
        }, 1, 3);

        float ms_wy_nopdl = bench_ms([&]() {
            for (int l = 0; l < NUM_LAYERS; ++l) {
                launch_gdp_prefill_96cta_wy(
                    d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
                    st.S, st.cq, st.ck, st.cv, d_y, T_PREFILL, false, stream, QKVZ_STRIDE, AB_STRIDE);
            }
        }, 2, 5);

        float ms_wy_pdl = bench_ms([&]() {
            for (int l = 0; l < NUM_LAYERS; ++l) {
                launch_gdp_prefill_96cta_wy(
                    d_qkvz, d_ab, w.q_conv_w, w.k_conv_w, w.v_conv_w, w.A_log, w.dt_bias, w.o_norm_w,
                    st.S, st.cq, st.ck, st.cv, d_y, T_PREFILL, true, stream, QKVZ_STRIDE, AB_STRIDE);
            }
        }, 2, 5);

        printf("  32L Prefill T=4096: v7_24CTA_seq=%.2f ms | v8_96CTA_WY(noPDL)=%.2f ms | v8_96CTA_WY(PDL)=%.2f ms  (%.2fx vs seq)\n",
               ms_v7_seq, ms_wy_nopdl, ms_wy_pdl, ms_v7_seq / ms_wy_pdl);

        st.free_all();
        cudaFree(d_qkvz); cudaFree(d_ab); cudaFree(d_y);
    }

    w.free_all();
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaStreamDestroy(stream);
}

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s (sm_%d%d, %d SMs, L2=%.1f MiB, SMEM/SM=%.0f KiB)\n\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.l2CacheSize / (1024.0 * 1024.0),
           prop.sharedMemPerMultiprocessor / 1024.0);

    std::mt19937 rng(20261222u);
    bool ok1 = test_48cta_pingpong_and_catchup(rng);
    bool ok2 = test_96cta_wy_prefill(rng);
    bool ok3 = test_cuda13_while_controller();

    run_benchmarks(rng);

    printf("\nSUMMARY: Test1=%s  Test2=%s  Test3=%s\n",
           ok1 ? "PASS" : "FAIL", ok2 ? "PASS" : "FAIL", ok3 ? "PASS" : "FAIL");
    return (ok1 && ok2 && ok3) ? 0 : 1;
}
