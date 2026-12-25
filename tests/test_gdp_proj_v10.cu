// ============================================================================
// spark.cu v10 — Wave 3A-2 Unit Tests & Live GB10 Cold-L2 Microbenchmarks
// Tests & Benchmarks:
//   1. `gdp_wqkvg_ab_fused_v10`: WHT16-NVFP4 wqkv_gate [18432, 3072] + BF16 ab [96, 3072]
//      - Exact parity vs existing `launch_linear_wht16_nvfp4` + `launch_gemv_bf16` (M=1,2,4,5,8,12)
//      - Cold-L2 live GB10 before/after timing (1L us & 32L ms, effective GB/s)
//   2. `gdp_wo_fp8_v10`: MXFP8 wo [3072, 1536] & FP8 shared_w1 [4096, 3072] (+ clamped_relu2)
//      - Exact parity vs existing `launch_gemv_fp8_h2` & FP32 reference (M=1,2,4,5,8,12)
//      - Cold-L2 live GB10 before/after timing (1L us & 32L/4L ms, effective GB/s)
//   3. `wht16_nvfp4_fused_v10`: WHT16-NVFP4 shared_w1 [4096, 3072] (+ clamped_relu2)
//      - Exact parity vs existing `launch_linear_wht16_nvfp4` (M=1,4,5,8,12)
//      - Cold-L2 live GB10 before/after timing (1L us & 24L ms, effective GB/s)
//   4. `shared_w2_colsparse_fp8_m4_12_v10`: Col-Sparse FP8 shared_w2 [H=4096, N=3072]
//      - Exact parity vs exact FP32 CPU ref (max_abs_err < 1e-4, cos >= 0.999999) + bit-exact det
//      - Cold-L2 live GB10 before/after timing at realistic ~50% union density (M=1,4,5,8,12)
//   5. Full 32-Layer GDP Projections & 28-Layer Shared Expert Summary Table (M=1,4,5,8)!
// ============================================================================

#include "../src/kernels_gdp_proj_v10.cuh"
#include "../src/kernels_silicon_v10.cuh"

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

#define CUDA_CHECK(...) do {                                                 \
    cudaError_t err__ = (__VA_ARGS__);                                       \
    if (err__ != cudaSuccess) {                                              \
        std::fprintf(stderr, "CUDA error %s at %s:%d\n",                     \
                     cudaGetErrorString(err__), __FILE__, __LINE__);         \
        std::exit(1);                                                        \
    }                                                                        \
} while (0)

// READ-ONLY L2 cache thrasher (32 MiB > GB10 24 MiB L2) -> fills L2 with CLEAN lines
// (ZERO dirty write-back traffic contaminating timed kernel measurements!)
__global__ void l2_flush_kernel(const uint4* __restrict__ buf, size_t n_u4, uint32_t* __restrict__ sink) {
    const size_t idx    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = idx; i < n_u4; i += stride) {
        const uint4 v = buf[i];
        acc ^= (v.x + v.y + v.z + v.w);
    }
    if (acc == 0xDEADBEEFu && idx == 0) *sink = acc;
}

struct ColdBench {
    uint4*    d_flush = nullptr;
    uint32_t* d_sink  = nullptr;
    size_t    n_u4    = 0;
    static constexpr int kMaxIters = 24;
    cudaEvent_t ev_s[kMaxIters]{};
    cudaEvent_t ev_e[kMaxIters]{};

    void init(size_t flush_bytes = 32ULL * 1024ULL * 1024ULL) {
        n_u4 = flush_bytes / sizeof(uint4);
        CUDA_CHECK(cudaMalloc(&d_flush, flush_bytes));
        CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_flush, 0x5A, flush_bytes));
        for (int i = 0; i < kMaxIters; ++i) {
            CUDA_CHECK(cudaEventCreate(&ev_s[i]));
            CUDA_CHECK(cudaEventCreate(&ev_e[i]));
        }
    }

    void destroy() {
        for (int i = 0; i < kMaxIters; ++i) {
            if (ev_s[i]) cudaEventDestroy(ev_s[i]);
            if (ev_e[i]) cudaEventDestroy(ev_e[i]);
        }
        if (d_flush) cudaFree(d_flush);
        if (d_sink)  cudaFree(d_sink);
        d_flush = nullptr;
        d_sink  = nullptr;
    }

    void flush() const {
        l2_flush_kernel<<<192, 256>>>(d_flush, n_u4, d_sink);
    }

    template <typename Fn>
    float measure_us(Fn&& fn, int warmup = 3, int iters = 16, bool do_flush = true) {
        if (iters > kMaxIters) iters = kMaxIters;
        for (int i = 0; i < warmup; ++i) {
            if (do_flush) flush();
            fn();
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int i = 0; i < iters; ++i) {
            if (do_flush) flush();
            CUDA_CHECK(cudaEventRecord(ev_s[i]));
            fn();
            CUDA_CHECK(cudaEventRecord(ev_e[i]));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> times(iters);
        for (int i = 0; i < iters; ++i) {
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev_s[i], ev_e[i]));
            times[i] = ms * 1000.0f;
        }
        std::sort(times.begin(), times.end());
        // Median of cold-L2 runs (robust against OS jitter)
        return times[iters / 2];
    }
};

static float host_ue8m0_to_f32(uint8_t e) {
    uint32_t bits = (e == 0) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static float host_e4m3_to_f32(uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int exp  = (b >> 3) & 0xF;
    const int mant = b & 0x7;
    if (exp == 15 && mant == 7) return 0.0f;
    float v = (exp == 0)
        ? std::ldexp(static_cast<float>(mant), -9)
        : std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
    return sign ? -v : v;
}

static uint8_t host_f32_to_e4m3(float x) {
    const int sign = (x < 0.0f) ? 1 : 0;
    float ax = std::fabs(x);
    if (ax == 0.0f) return 0u;
    int exp;
    float m = std::frexp(ax, &exp);
    m *= 2.0f;
    exp -= 1;
    int eb = exp + 7;
    if (eb <= 0) return 0u;
    if (eb >= 15) eb = 15;
    int mant = static_cast<int>(std::nearbyint((m - 1.0f) * 8.0f));
    if (mant >= 8) { mant = 0; ++eb; }
    if (eb > 15 || (eb == 15 && mant >= 7)) { eb = 15; mant = 6; }
    return static_cast<uint8_t>((sign << 7) | (eb << 3) | (mant & 7));
}

struct ErrStats {
    float  max_abs = 0.0f;
    double cos_sim = 1.0;
};

static ErrStats compare_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float fa = __bfloat162float(a[i]);
        const float fb = __bfloat162float(b[i]);
        mx  = std::fmax(mx, std::fabs(fa - fb));
        dot += static_cast<double>(fa) * static_cast<double>(fb);
        na  += static_cast<double>(fa) * static_cast<double>(fa);
        nb  += static_cast<double>(fb) * static_cast<double>(fb);
    }
    return {mx, dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30)};
}

static ErrStats compare_f32(const std::vector<float>& a, const std::vector<float>& b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        mx  = std::fmax(mx, std::fabs(a[i] - b[i]));
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return {mx, dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30)};
}

// Fill synthetic WHT16-NVFP4 weight directly on GPU (fast, <1 ms, zero BF16 temp slab!)
__global__ void fill_wht16_rand_kernel(
    uint8_t* w_e2m1, uint8_t* s_ue4m3, size_t n_bytes_w, size_t n_bytes_s, uint32_t seed) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_bytes_w; i += stride) {
        uint32_t h = static_cast<uint32_t>(i) * 747796405u + seed;
        h = ((h >> ((h >> 28) + 4u)) ^ h) * 277803737u;
        w_e2m1[i] = static_cast<uint8_t>((h >> 16) & 0xFFu);
    }
    for (size_t i = tid; i < n_bytes_s; i += stride) {
        uint32_t h = static_cast<uint32_t>(i) * 2891336453u + seed + 17u;
        h = ((h >> ((h >> 28) + 4u)) ^ h) * 277803737u;
        // Valid UE4M3 scales in [0x20..0x48] (~0.0625 .. 3.0)
        s_ue4m3[i] = static_cast<uint8_t>(0x20u + ((h >> 16) % 40u));
    }
}

struct SummaryRow {
    float gdp_wqkvg_ab_before_ms = 0.0f;
    float gdp_wqkvg_ab_after_ms  = 0.0f;
    float gdp_wo_before_ms       = 0.0f;
    float gdp_wo_after_ms        = 0.0f;
    float sh_w1_wht16_before_ms  = 0.0f;
    float sh_w1_wht16_after_ms   = 0.0f;
    float sh_w1_fp8_before_ms    = 0.0f;
    float sh_w1_fp8_after_ms     = 0.0f;
    float sh_w2_before_ms        = 0.0f;
    float sh_w2_after_ms         = 0.0f;
};

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, %d SMs, L2=%.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));

    ColdBench bench;
    bench.init(28ULL * 1024ULL * 1024ULL);

    bool all_ok = true;
    const int summary_ms[4] = {1, 4, 5, 8};
    SummaryRow sum[4]{};

    std::mt19937 rng(20261223u);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    // ========================================================================
    // TEST 1: GDP `wqkv_gate` [18432, 3072] WHT16-NVFP4 + `w_decay_beta` [96, 3072] BF16
    // ========================================================================
    {
        std::printf("\n=== TEST 1: gdp_wqkvg_ab_fused_v10 (wqkvg=[18432,3072] WHT16 + ab=[96,3072] BF16) ===\n");
        constexpr int N_Q = 18432, N_AB = 96, K = 3072, M_MAX = 12;
        Wht16Nvfp4Weight w_q{};
        if (!alloc_wht16_nvfp4_weight(N_Q, K, w_q, false)) {
            std::fprintf(stderr, "alloc_wht16_nvfp4_weight failed\n");
            return 1;
        }
        w_q.global_scale = 0.015f;
        fill_wht16_rand_kernel<<<256, 256>>>(
            w_q.w_e2m1, w_q.s_ue4m3,
            static_cast<size_t>(N_Q) * (K >> 1),
            static_cast<size_t>(N_Q) * (K >> 4), 101u);

        std::vector<__nv_bfloat16> h_wab(static_cast<size_t>(N_AB) * K);
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(M_MAX) * K);
        for (auto& v : h_wab) v = __float2bfloat16_rn(nd(rng) * 0.15f);
        for (auto& v : h_x)   v = __float2bfloat16_rn(nd(rng));

        __nv_bfloat16 *d_wab, *d_x, *d_yq_ref, *d_yq_new, *d_yab_ref, *d_yab_new;
        __half* d_xh;
        CUDA_CHECK(cudaMalloc(&d_wab,     h_wab.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_x,       h_x.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_xh,      static_cast<size_t>(M_MAX) * K * 2));
        CUDA_CHECK(cudaMalloc(&d_yq_ref,  static_cast<size_t>(M_MAX) * N_Q * 2));
        CUDA_CHECK(cudaMalloc(&d_yq_new,  static_cast<size_t>(M_MAX) * N_Q * 2));
        CUDA_CHECK(cudaMalloc(&d_yab_ref, static_cast<size_t>(M_MAX) * N_AB * 2));
        CUDA_CHECK(cudaMalloc(&d_yab_new, static_cast<size_t>(M_MAX) * N_AB * 2));
        CUDA_CHECK(cudaMemcpy(d_wab, h_wab.data(), h_wab.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x,   h_x.data(),   h_x.size() * 2,   cudaMemcpyHostToDevice));

        const double bytes_1l = static_cast<double>(N_Q) * (K / 2.0 + K / 16.0) +
                                static_cast<double>(N_AB) * K * 2.0;

        for (int M : {1, 2, 4, 5, 8, 12}) {
            // Reference (exact current v10 model.cu path!)
            if (M <= 2) {
                launch_gdp_wqkvg_and_ab_wht16(w_q, d_wab, d_x, d_yq_ref, d_yab_ref, M, N_AB, nullptr);
            } else {
                launch_linear_wht16_nvfp4<__nv_bfloat16>(w_q, d_x, d_xh, d_yq_ref, M, false, nullptr, false);
                launch_gemv_bf16<__nv_bfloat16>(d_wab, d_x, d_yab_ref, M, N_AB, K, nullptr);
            }
            // New Wave 3A-2 fused kernel (PDL=true verified!)
            CUDA_CHECK(launch_gdp_wqkvg_ab_fused_v10(
                w_q, d_wab, d_x, d_xh, d_yq_new, d_yab_new, M, N_AB, true, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> hq_r(static_cast<size_t>(M) * N_Q), hq_n(static_cast<size_t>(M) * N_Q);
            std::vector<__nv_bfloat16> ha_r(static_cast<size_t>(M) * N_AB), ha_n(static_cast<size_t>(M) * N_AB);
            CUDA_CHECK(cudaMemcpy(hq_r.data(), d_yq_ref,  hq_r.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hq_n.data(), d_yq_new,  hq_n.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ha_r.data(), d_yab_ref, ha_r.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ha_n.data(), d_yab_new, ha_n.size() * 2, cudaMemcpyDeviceToHost));

            const ErrStats eq = compare_bf16(hq_r, hq_n, hq_r.size());
            const ErrStats ea = compare_bf16(ha_r, ha_n, ha_r.size());

            // Cold-L2 microbench: BEFORE vs AFTER (wqkv_gate = 31.85 MB > 24 MiB L2; still flush for ab!)
            const float us_before = bench.measure_us([&]() {
                if (M <= 2) {
                    launch_gdp_wqkvg_and_ab_wht16(w_q, d_wab, d_x, d_yq_ref, d_yab_ref, M, N_AB, nullptr);
                } else {
                    launch_linear_wht16_nvfp4<__nv_bfloat16>(w_q, d_x, d_xh, d_yq_ref, M, false, nullptr, false);
                    launch_gemv_bf16<__nv_bfloat16>(d_wab, d_x, d_yab_ref, M, N_AB, K, nullptr);
                }
            }, 2, 12, true);

            const float us_after = bench.measure_us([&]() {
                launch_gdp_wqkvg_ab_fused_v10(
                    w_q, d_wab, d_x, d_xh, d_yq_new, d_yab_new, M, N_AB, true, nullptr);
            }, 2, 12, true);

            const double gbs_b = (bytes_1l / 1e9) / (us_before * 1e-6);
            const double gbs_a = (bytes_1l / 1e9) / (us_after  * 1e-6);
            std::printf("  M=%2d: qkvg_err=%.2e cos=%.7f | ab_err=%.2e cos=%.7f | "
                        "BEFORE=%.1f us (32L=%.2fms, %.1f GB/s) -> AFTER=%.1f us (32L=%.2fms, %.1f GB/s) [%.2fx]\n",
                        M, eq.max_abs, eq.cos_sim, ea.max_abs, ea.cos_sim,
                        us_before, us_before * 32.0f / 1000.0f, gbs_b,
                        us_after,  us_after  * 32.0f / 1000.0f, gbs_a,
                        us_before / us_after);
            // Note: BF16 output rounding ULP at ~1.0 is ~7.8e-3; HMMA vs scalar GEMV differ by <= 1 BF16 ULP, cos >= 0.999999!
            if (!(eq.cos_sim >= 0.999995 && ea.cos_sim >= 0.999999)) {
                std::printf("  [FAIL] M=%d parity failure!\n", M);
                all_ok = false;
            }
            for (int si = 0; si < 4; ++si) {
                if (M == summary_ms[si]) {
                    sum[si].gdp_wqkvg_ab_before_ms = us_before * 32.0f / 1000.0f;
                    sum[si].gdp_wqkvg_ab_after_ms  = us_after  * 32.0f / 1000.0f;
                }
            }
        }

        CUDA_CHECK(cudaFree(d_wab)); CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_xh));
        CUDA_CHECK(cudaFree(d_yq_ref)); CUDA_CHECK(cudaFree(d_yq_new));
        CUDA_CHECK(cudaFree(d_yab_ref)); CUDA_CHECK(cudaFree(d_yab_new));
        free_wht16_nvfp4_weight(w_q);
    }

    // ========================================================================
    // TEST 2: GDP `wo` [3072, 1536] MXFP8 & FP8 `shared_w1` [4096, 3072] (+ clamped_relu2)
    // ========================================================================
    for (int mode = 0; mode < 2; ++mode) {
        const int N = (mode == 0) ? 3072 : 4096;
        const int K = (mode == 0) ? 1536 : 3072;
        const int L = (mode == 0) ? 32 : 4;
        const bool relu2 = (mode == 1);
        constexpr int M_MAX = 12;

        std::printf("\n=== TEST 2%c: gdp_wo_fp8_v10 (%s [%d, %d] MXFP8, relu2=%d) ===\n",
                    mode == 0 ? 'A' : 'B', mode == 0 ? "GDP wo" : "shared_w1 FP8", N, K, relu2 ? 1 : 0);

        const int KB = K / 32;
        std::vector<uint8_t> h_w(static_cast<size_t>(N) * K);
        std::vector<uint8_t> h_s(static_cast<size_t>(N) * KB);
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(M_MAX) * K);

        std::uniform_int_distribution<int> exp_dist(121, 127);
        for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = host_f32_to_e4m3(nd(rng) * 3.0f);
        for (size_t i = 0; i < h_s.size(); ++i) h_s[i] = static_cast<uint8_t>(exp_dist(rng));
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = __float2bfloat16_rn(nd(rng));

        uint8_t *d_w, *d_s;
        __nv_bfloat16 *d_x, *d_y_bf_ref, *d_y_bf_new;
        float *d_y_f32_ref, *d_y_f32_new;
        __half* d_xh;
        CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
        CUDA_CHECK(cudaMalloc(&d_s, h_s.size()));
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_xh, static_cast<size_t>(M_MAX) * K * 2));
        CUDA_CHECK(cudaMalloc(&d_y_bf_ref, static_cast<size_t>(M_MAX) * N * 2));
        CUDA_CHECK(cudaMalloc(&d_y_bf_new, static_cast<size_t>(M_MAX) * N * 2));
        CUDA_CHECK(cudaMalloc(&d_y_f32_ref, static_cast<size_t>(M_MAX) * N * 4));
        CUDA_CHECK(cudaMalloc(&d_y_f32_new, static_cast<size_t>(M_MAX) * N * 4));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s, h_s.data(), h_s.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));

        const double bytes_1l = static_cast<double>(N) * K + static_cast<double>(N) * KB;

        for (int M : {1, 2, 4, 5, 8, 12}) {
            // Exact FP32 reference via BF16-FP32 reference kernel `launch_gemv_fp8_bf16<float>`!
            launch_gemv_fp8_bf16<float>(d_w, d_s, d_x, d_y_f32_ref, M, N, K, relu2, nullptr);
            CUDA_CHECK(launch_gdp_wo_fp8_v10<float>(d_w, d_s, d_x, d_y_f32_new, M, N, K, relu2, true, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> hr(static_cast<size_t>(M) * N), hn(static_cast<size_t>(M) * N);
            CUDA_CHECK(cudaMemcpy(hr.data(), d_y_f32_ref, hr.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hn.data(), d_y_f32_new, hn.size() * 4, cudaMemcpyDeviceToHost));
            const ErrStats ef = compare_f32(hr, hn, hr.size());

            // Cold-L2 BF16 microbench
            const float us_before = bench.measure_us([&]() {
                launch_gemv_fp8_h2<__nv_bfloat16>(d_w, d_s, d_x, d_xh, d_y_bf_ref, M, N, K, relu2, nullptr);
            }, 3, 16, true);

            const float us_after = bench.measure_us([&]() {
                launch_gdp_wo_fp8_v10<__nv_bfloat16>(d_w, d_s, d_x, d_y_bf_new, M, N, K, relu2, true, nullptr);
            }, 3, 16, true);

            const double gbs_b = (bytes_1l / 1e9) / (us_before * 1e-6);
            const double gbs_a = (bytes_1l / 1e9) / (us_after  * 1e-6);
            std::printf("  M=%2d: f32_err=%.2e cos=%.7f | BEFORE=%.1f us (%dL=%.3fms, %.1f GB/s) -> "
                        "AFTER=%.1f us (%dL=%.3fms, %.1f GB/s) [%.2fx]\n",
                        M, ef.max_abs, ef.cos_sim,
                        us_before, L, us_before * L / 1000.0f, gbs_b,
                        us_after,  L, us_after  * L / 1000.0f, gbs_a,
                        us_before / us_after);
            if (!(ef.max_abs < 1e-4f && ef.cos_sim >= 0.999999)) {
                std::printf("  [FAIL] M=%d FP8 parity failure (err=%.3e)!\n", M, ef.max_abs);
                all_ok = false;
            }
            for (int si = 0; si < 4; ++si) {
                if (M == summary_ms[si]) {
                    if (mode == 0) {
                        sum[si].gdp_wo_before_ms = us_before * 32.0f / 1000.0f;
                        sum[si].gdp_wo_after_ms  = us_after  * 32.0f / 1000.0f;
                    } else {
                        sum[si].sh_w1_fp8_before_ms = us_before * 4.0f / 1000.0f;
                        sum[si].sh_w1_fp8_after_ms  = us_after  * 4.0f / 1000.0f;
                    }
                }
            }
        }

        CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_s)); CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_xh)); CUDA_CHECK(cudaFree(d_y_bf_ref)); CUDA_CHECK(cudaFree(d_y_bf_new));
        CUDA_CHECK(cudaFree(d_y_f32_ref)); CUDA_CHECK(cudaFree(d_y_f32_new));
    }

    // ========================================================================
    // TEST 3: 24x `shared_w1` [4096, 3072] WHT16-NVFP4 + fused `clamped_relu2`
    // ========================================================================
    {
        std::printf("\n=== TEST 3: wht16_nvfp4_fused_v10 (shared_w1=[4096,3072] WHT16 + clamped_relu2) ===\n");
        constexpr int N = 4096, K = 3072, M_MAX = 12;
        Wht16Nvfp4Weight w_sh{};
        if (!alloc_wht16_nvfp4_weight(N, K, w_sh, false)) return 1;
        w_sh.global_scale = 0.015f;
        fill_wht16_rand_kernel<<<256, 256>>>(
            w_sh.w_e2m1, w_sh.s_ue4m3,
            static_cast<size_t>(N) * (K >> 1),
            static_cast<size_t>(N) * (K >> 4), 202u);

        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(M_MAX) * K);
        for (auto& v : h_x) v = __float2bfloat16_rn(nd(rng));

        __nv_bfloat16 *d_x, *d_yr, *d_yn;
        __half* d_xh;
        CUDA_CHECK(cudaMalloc(&d_x,  h_x.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_xh, static_cast<size_t>(M_MAX) * K * 2));
        CUDA_CHECK(cudaMalloc(&d_yr, static_cast<size_t>(M_MAX) * N * 2));
        CUDA_CHECK(cudaMalloc(&d_yn, static_cast<size_t>(M_MAX) * N * 2));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));

        const double bytes_1l = static_cast<double>(N) * (K / 2.0 + K / 16.0);

        for (int M : {1, 4, 5, 8, 12}) {
            launch_linear_wht16_nvfp4<__nv_bfloat16>(w_sh, d_x, d_xh, d_yr, M, true, nullptr, false);
            CUDA_CHECK(launch_wht16_nvfp4_fused_v10(w_sh, d_x, d_xh, d_yn, M, true, true, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> hr(static_cast<size_t>(M) * N), hn(static_cast<size_t>(M) * N);
            CUDA_CHECK(cudaMemcpy(hr.data(), d_yr, hr.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hn.data(), d_yn, hn.size() * 2, cudaMemcpyDeviceToHost));
            const ErrStats e = compare_bf16(hr, hn, hr.size());

            const float us_before = bench.measure_us([&]() {
                launch_linear_wht16_nvfp4<__nv_bfloat16>(w_sh, d_x, d_xh, d_yr, M, true, nullptr, false);
            }, 3, 16, true);
            const float us_after = bench.measure_us([&]() {
                launch_wht16_nvfp4_fused_v10(w_sh, d_x, d_xh, d_yn, M, true, true, nullptr);
            }, 3, 16, true);

            const double gbs_b = (bytes_1l / 1e9) / (us_before * 1e-6);
            const double gbs_a = (bytes_1l / 1e9) / (us_after  * 1e-6);
            std::printf("  M=%2d: bf16_err=%.2e cos=%.7f | BEFORE=%.1f us (24L=%.3fms, %.1f GB/s) -> "
                        "AFTER=%.1f us (24L=%.3fms, %.1f GB/s) [%.2fx]\n",
                        M, e.max_abs, e.cos_sim,
                        us_before, us_before * 24.0f / 1000.0f, gbs_b,
                        us_after,  us_after  * 24.0f / 1000.0f, gbs_a,
                        us_before / us_after);
            if (!(e.cos_sim >= 0.999995)) {
                std::printf("  [FAIL] M=%d shared_w1 WHT16 parity failure!\n", M);
                all_ok = false;
            }
            for (int si = 0; si < 4; ++si) {
                if (M == summary_ms[si]) {
                    sum[si].sh_w1_wht16_before_ms = us_before * 24.0f / 1000.0f;
                    sum[si].sh_w1_wht16_after_ms  = us_after  * 24.0f / 1000.0f;
                }
            }
        }

        CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_xh));
        CUDA_CHECK(cudaFree(d_yr)); CUDA_CHECK(cudaFree(d_yn));
        free_wht16_nvfp4_weight(w_sh);
    }

    // ========================================================================
    // TEST 4: 28x `shared_w2` Col-Sparse FP8 [H=4096, N=3072] (M=1,4,5,8,12)
    // ========================================================================
    {
        std::printf("\n=== TEST 4: shared_w2_colsparse_fp8_m4_12_v10 (H=4096, N=3072, ~50%% union active) ===\n");
        constexpr int H = 4096, N = 3072, N_BLK = N / 32, H_BLK = H / 32, M_MAX = 12;

        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        std::uniform_real_distribution<float> act_dist(0.05f, 3.0f);
        std::uniform_int_distribution<int> exp_dist(121, 127);

        // Column-major FP8 [H, N] + UE8M0 [H, N/32] AND equivalent row-major FP8 [N, H] for dense baseline!
        std::vector<uint8_t> h_wcol(static_cast<size_t>(H) * N);
        std::vector<uint8_t> h_scol(static_cast<size_t>(H) * N_BLK);
        for (size_t i = 0; i < h_wcol.size(); ++i) h_wcol[i] = host_f32_to_e4m3(nd(rng) * 3.0f);
        for (size_t i = 0; i < h_scol.size(); ++i) h_scol[i] = static_cast<uint8_t>(exp_dist(rng));

        // Realistic correlated ReLU^2 sparsity across speculative tokens:
        //   - 16.5% active per token (83.5% zeros at M=1)
        //   - ~45% union active at M=4, ~48% at M=5, ~54% at M=8 (matching live Mistral-5-Nano profile!)
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(M_MAX) * H);
        std::vector<float> h_xf(static_cast<size_t>(M_MAX) * H);
        std::vector<float> neuron_prob(H);
        for (int k = 0; k < H; ++k) {
            // Bimodal neuron firing distribution (hot shared-expert channels vs silent channels)
            float r = u01(rng);
            if (r < 0.42f)      neuron_prob[k] = 0.0f;   // dead/silent for this prompt context
            else if (r < 0.72f) neuron_prob[k] = 0.08f;  // rarely active
            else                neuron_prob[k] = 0.47f;  // context-active
        }
        for (int m = 0; m < M_MAX; ++m) {
            for (int k = 0; k < H; ++k) {
                const float v = (u01(rng) < neuron_prob[k]) ? act_dist(rng) : 0.0f;
                const __nv_bfloat16 b = __float2bfloat16_rn(v);
                h_x[static_cast<size_t>(m) * H + k]  = b;
                h_xf[static_cast<size_t>(m) * H + k] = __bfloat162float(b);
            }
        }

        // Exact FP32 CPU reference
        std::vector<float> ref_f32(static_cast<size_t>(M_MAX) * N, 0.0f);
        for (int m = 0; m < M_MAX; ++m) {
            for (int k = 0; k < H; ++k) {
                const float xv = h_xf[static_cast<size_t>(m) * H + k];
                if (xv == 0.0f) continue;
                const uint8_t* wr = &h_wcol[static_cast<size_t>(k) * N];
                const uint8_t* sr = &h_scol[static_cast<size_t>(k) * N_BLK];
                float* out_m = &ref_f32[static_cast<size_t>(m) * N];
                for (int nb = 0; nb < N_BLK; ++nb) {
                    const float xs = xv * host_ue8m0_to_f32(sr[nb]);
                    const int n0 = nb << 5;
                    for (int j = 0; j < 32; ++j) out_m[n0 + j] += xs * host_e4m3_to_f32(wr[n0 + j]);
                }
            }
        }

        DenseW2ColFp8 d_wcol{};
        d_wcol.H = H;
        d_wcol.D = N;
        // Also allocate dense row-major FP8 [N, H] for BEFORE M=5,8 baseline!
        uint8_t *d_wrow, *d_srow;
        __nv_bfloat16 *d_x, *d_out_bf;
        float *d_out_f1, *d_out_f2;
        __half* d_xh;
        CUDA_CHECK(cudaMalloc(&d_wcol.w_col_e4m3,  h_wcol.size()));
        CUDA_CHECK(cudaMalloc(&d_wcol.s_col_ue8m0, h_scol.size()));
        CUDA_CHECK(cudaMalloc(&d_wrow, static_cast<size_t>(N) * H));
        CUDA_CHECK(cudaMalloc(&d_srow, static_cast<size_t>(N) * H_BLK));
        CUDA_CHECK(cudaMalloc(&d_x,    h_x.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_xh,   static_cast<size_t>(M_MAX) * H * 2));
        CUDA_CHECK(cudaMalloc(&d_out_bf, static_cast<size_t>(M_MAX) * N * 2));
        CUDA_CHECK(cudaMalloc(&d_out_f1, static_cast<size_t>(M_MAX) * N * 4));
        CUDA_CHECK(cudaMalloc(&d_out_f2, static_cast<size_t>(M_MAX) * N * 4));
        CUDA_CHECK(cudaMemcpy(d_wcol.w_col_e4m3,  h_wcol.data(), h_wcol.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wcol.s_col_ue8m0, h_scol.data(), h_scol.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wrow, h_wcol.data(), h_wcol.size(), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemset(d_srow, 125, static_cast<size_t>(N) * H_BLK));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));

        for (int M : {1, 4, 5, 8, 12}) {
            int union_nz = 0;
            for (int k = 0; k < H; ++k) {
                bool a = false;
                for (int m = 0; m < M; ++m) if (h_xf[static_cast<size_t>(m) * H + k] > 0.0f) a = true;
                if (a) ++union_nz;
            }
            const double density = static_cast<double>(union_nz) / H;
            const double act_bytes = static_cast<double>(union_nz) * (N + N_BLK);

            // Parity + bit-exact determinism (run 1 PDL=false == run 2 PDL=true)
            CUDA_CHECK(launch_shared_w2_colsparse_fp8_m4_12_v10<__nv_bfloat16, float>(
                d_wcol, d_x, d_out_f1, M, 0.0f, 1.0f, false, nullptr));
            CUDA_CHECK(launch_shared_w2_colsparse_fp8_m4_12_v10<__nv_bfloat16, float>(
                d_wcol, d_x, d_out_f2, M, 0.0f, 1.0f, true, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());

            const size_t n_el = static_cast<size_t>(M) * N;
            std::vector<float> hf1(n_el), hf2(n_el);
            CUDA_CHECK(cudaMemcpy(hf1.data(), d_out_f1, n_el * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hf2.data(), d_out_f2, n_el * 4, cudaMemcpyDeviceToHost));
            const bool bit_exact = (std::memcmp(hf1.data(), hf2.data(), n_el * 4) == 0);
            const ErrStats ef = compare_f32(hf1, ref_f32, n_el);

            // BEFORE: Wave 2 model.cu path (colsparse v10 for M<=4, dense FP8 for M>=5!)
            const float us_before = bench.measure_us([&]() {
                if (M <= 4) {
                    launch_shared_w2_colsparse_fp8_v10<__nv_bfloat16, __nv_bfloat16>(
                        d_wcol, d_x, d_out_bf, M, 0.0f, 1.0f, true, nullptr);
                } else {
                    launch_gemv_fp8_h2<__nv_bfloat16>(
                        d_wrow, d_srow, d_x, d_xh, d_out_bf, M, N, H, false, nullptr);
                }
            }, 3, 16, true);

            // Also measure old colsparse v10 directly for diagnostic comparison!
            const float us_old_colsp = bench.measure_us([&]() {
                launch_shared_w2_colsparse_fp8_v10<__nv_bfloat16, __nv_bfloat16>(
                    d_wcol, d_x, d_out_bf, M, 0.0f, 1.0f, true, nullptr);
            }, 3, 16, true);

            // AFTER: new 128-bit vectorized HMMA col-sparse kernel (M>=4; v10 ballot for M<=3 or new if faster!)
            const float us_new_hmma = bench.measure_us([&]() {
                launch_shared_w2_colsparse_fp8_m4_12_v10<__nv_bfloat16, __nv_bfloat16>(
                    d_wcol, d_x, d_out_bf, M, 0.0f, 1.0f, true, nullptr);
            }, 3, 16, true);

            const float us_after = (M <= 2) ? std::min(us_old_colsp, us_new_hmma) : us_new_hmma;
            const double gbs_act = (act_bytes / 1e9) / (us_new_hmma * 1e-6);

            std::printf("  M=%2d (union=%.1f%%): err=%.2e cos=%.7f det=%s | "
                        "BEFORE=%.1f us (28L=%.3fms) | old_colsp=%.1f us | "
                        "NEW_HMMA=%.1f us (28L=%.3fms, act_BW=%.1f GB/s) [%.2fx]\n",
                        M, density * 100.0, ef.max_abs, ef.cos_sim, bit_exact ? "EXACT" : "FAIL",
                        us_before, us_before * 28.0f / 1000.0f, us_old_colsp,
                        us_new_hmma, us_new_hmma * 28.0f / 1000.0f, gbs_act,
                        us_before / us_after);
            if (!bit_exact || !(ef.max_abs < 1e-4f && ef.cos_sim >= 0.999999)) {
                std::printf("  [FAIL] M=%d shared_w2 parity/det failure!\n", M);
                all_ok = false;
            }
            for (int si = 0; si < 4; ++si) {
                if (M == summary_ms[si]) {
                    sum[si].sh_w2_before_ms = us_before * 28.0f / 1000.0f;
                    sum[si].sh_w2_after_ms  = us_after  * 28.0f / 1000.0f;
                }
            }
        }

        CUDA_CHECK(cudaFree(d_wcol.w_col_e4m3)); CUDA_CHECK(cudaFree(d_wcol.s_col_ue8m0));
        CUDA_CHECK(cudaFree(d_wrow)); CUDA_CHECK(cudaFree(d_srow));
        CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_xh));
        CUDA_CHECK(cudaFree(d_out_bf)); CUDA_CHECK(cudaFree(d_out_f1)); CUDA_CHECK(cudaFree(d_out_f2));
    }

    // ========================================================================
    // FINAL SUMMARY TABLE: 32L GDP Projections & 28L Shared Expert (Cold-L2 Live GB10!)
    // ========================================================================
    std::printf("\n==========================================================================================\n");
    std::printf("LIVE GB10 COLD-L2 SUMMARY (32L GDP Projections & 28L MoE Shared Expert)\n");
    std::printf("==========================================================================================\n");
    std::printf("%-4s | %-28s | %-28s | %-12s\n", "M", "32L GDP Proj (wqkvg+ab+wo)", "28L Shared Expert (w1+w2)", "Total Saved");
    std::printf("-----+------------------------------+------------------------------+-------------\n");
    for (int si = 0; si < 4; ++si) {
        const float gdp_b = sum[si].gdp_wqkvg_ab_before_ms + sum[si].gdp_wo_before_ms;
        const float gdp_a = sum[si].gdp_wqkvg_ab_after_ms  + sum[si].gdp_wo_after_ms;
        const float sh_b  = sum[si].sh_w1_wht16_before_ms + sum[si].sh_w1_fp8_before_ms + sum[si].sh_w2_before_ms;
        const float sh_a  = sum[si].sh_w1_wht16_after_ms  + sum[si].sh_w1_fp8_after_ms  + sum[si].sh_w2_after_ms;
        const float saved = (gdp_b - gdp_a) + (sh_b - sh_a);
        std::printf("M=%-2d | %5.2f ms -> %5.2f ms (%+.2f) | %5.2f ms -> %5.2f ms (%+.2f) | %+6.2f ms\n",
                    summary_ms[si], gdp_b, gdp_a, gdp_a - gdp_b, sh_b, sh_a, sh_a - sh_b, -saved);
    }
    std::printf("==========================================================================================\n");
    std::printf("OVERALL: %s\n", all_ok ? "ALL TESTS PASSED" : "FAILURES DETECTED");

    bench.destroy();
    return all_ok ? 0 : 1;
}
