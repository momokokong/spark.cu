// ============================================================================
// spark.cu v10 — Unit & PTX Register-Spill Verification Suite for:
//   1. `dflash_add_pos_and_dwconv_v10_kernel` (pos_embed [12, 3072] + causal dwconv k=4)
//   2. `dflash_bidir_block_attn_v10_kernel` (16Q/1KV NoPE DSA hd=256 bidirectional block attn)
//   3. `dspark_l2_refine_v10_kernel` + `DSparkL2RefinerV10` (12 MiB Persisting-L2 2L SwiGLU/MHA)
//   4. `dflash_conf_schedule_mver_v10_kernel` (Dynamic M_ver in {4, 6, 8, 12} utility scheduler)
//
// Compile on GB10 (confirm ZERO register spills on sm_121a):
//   nvcc -O3 -std=c++17 -arch=sm_121a --ptxas-options=-v -I../src test_dflash_dspark_v10.cu -o test_dflash_dspark_v10
// ============================================================================

#include "../src/kernels_dflash_dspark_v10.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace chonk::dflash_v10;

static float pseudo_rand(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return (static_cast<float>((state >> 8) & 0xFFFFu) / 32768.0f) - 1.0f;
}

static bool verify_pos_dwconv(cudaStream_t stream) {
    const int M = 8;
    const int D = kTrunkDim;
    uint32_t rng = 12345u;

    std::vector<__nv_bfloat16> h_x(M * D), h_pos(kMaxDraftSlots * D), h_w(kDwConvTaps * D), h_out(M * D);
    for (auto& v : h_x)   v = __float2bfloat16_rn(pseudo_rand(rng) * 0.5f);
    for (auto& v : h_pos) v = __float2bfloat16_rn(pseudo_rand(rng) * 0.2f);
    for (auto& v : h_w)   v = __float2bfloat16_rn(pseudo_rand(rng) * 0.3f);

    __nv_bfloat16 *d_x, *d_pos, *d_w, *d_out;
    DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_x,   h_x.size() * 2));
    DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_pos, h_pos.size() * 2));
    DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_w,   h_w.size() * 2));
    DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_out, h_out.size() * 2));

    DFLASH_V10_CUDA_CHECK(cudaMemcpyAsync(d_x,   h_x.data(),   h_x.size() * 2,   cudaMemcpyHostToDevice, stream));
    DFLASH_V10_CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos.data(), h_pos.size() * 2, cudaMemcpyHostToDevice, stream));
    DFLASH_V10_CUDA_CHECK(cudaMemcpyAsync(d_w,   h_w.data(),   h_w.size() * 2,   cudaMemcpyHostToDevice, stream));

    dflash_add_pos_and_dwconv_v10_kernel<<<(D + 255) / 256, 256, 0, stream>>>(
        d_x, d_pos, d_w, d_out, M, D);
    DFLASH_V10_CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost, stream));
    DFLASH_V10_CUDA_CHECK(cudaStreamSynchronize(stream));

    float max_err = 0.0f;
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < D; ++c) {
            float ref = 0.0f;
            for (int tap = 0; tap < kDwConvTaps; ++tap) {
                if (m - tap < 0) continue;
                const float z = __bfloat162float(h_x[(m - tap) * D + c]) +
                                __bfloat162float(h_pos[(m - tap) * D + c]);
                ref += __bfloat162float(h_w[tap * D + c]) * z;
            }
            const float got = __bfloat162float(h_out[m * D + c]);
            max_err = fmaxf(max_err, fabsf(got - ref));
        }
    }

    cudaFree(d_x); cudaFree(d_pos); cudaFree(d_w); cudaFree(d_out);
    std::printf("  [1] dflash_add_pos_and_dwconv_v10_kernel (M=%d, D=%d): max_err=%.5f -> %s\n",
                M, D, max_err, max_err < 1e-2f ? "PASS" : "FAIL");
    return max_err < 1e-2f;
}

static bool verify_bidir_block_attn(cudaStream_t stream) {
    const int M = 8;
    const int ctx_len = 16;
    uint32_t rng = 54321u;

    std::vector<__nv_bfloat16> h_q(M * kDsaNumQHeads * kDsaHeadDim);
    std::vector<__nv_bfloat16> h_kctx(ctx_len * kDsaHeadDim), h_vctx(ctx_len * kDsaHeadDim);
    std::vector<__nv_bfloat16> h_kblk(M * kDsaHeadDim), h_vblk(M * kDsaHeadDim);
    std::vector<__nv_bfloat16> h_out(M * kDsaNumQHeads * kDsaHeadDim);

    for (auto& v : h_q)    v = __float2bfloat16_rn(pseudo_rand(rng) * 0.3f);
    for (auto& v : h_kctx) v = __float2bfloat16_rn(pseudo_rand(rng) * 0.3f);
    for (auto& v : h_vctx) v = __float2bfloat16_rn(pseudo_rand(rng) * 0.3f);
    for (auto& v : h_kblk) v = __float2bfloat16_rn(pseudo_rand(rng) * 0.3f);
    for (auto& v : h_vblk) v = __float2bfloat16_rn(pseudo_rand(rng) * 0.3f);

    __nv_bfloat16 *d_q, *d_kc, *d_vc, *d_kb, *d_vb, *d_out;
    DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_q,   h_q.size() * 2));
    DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_kc,  h_kctx.size() * 2));
    DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_vc,  h_vctx.size() * 2));
    DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_kb,  h_kblk.size() * 2));
    DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_vb,  h_vblk.size() * 2));
    DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_out, h_out.size() * 2));

    DFLASH_V10_CUDA_CHECK(cudaMemcpyAsync(d_q,  h_q.data(),    h_q.size() * 2,    cudaMemcpyHostToDevice, stream));
    DFLASH_V10_CUDA_CHECK(cudaMemcpyAsync(d_kc, h_kctx.data(), h_kctx.size() * 2, cudaMemcpyHostToDevice, stream));
    DFLASH_V10_CUDA_CHECK(cudaMemcpyAsync(d_vc, h_vctx.data(), h_vctx.size() * 2, cudaMemcpyHostToDevice, stream));
    DFLASH_V10_CUDA_CHECK(cudaMemcpyAsync(d_kb, h_kblk.data(), h_kblk.size() * 2, cudaMemcpyHostToDevice, stream));
    DFLASH_V10_CUDA_CHECK(cudaMemcpyAsync(d_vb, h_vblk.data(), h_vblk.size() * 2, cudaMemcpyHostToDevice, stream));

    dflash_bidir_block_attn_v10_kernel<<<dim3(kDsaNumQHeads, M), 128, 0, stream>>>(
        d_q, d_kc, d_vc, d_kb, d_vb, d_out, M, ctx_len, nullptr, nullptr, 0, 0);
    DFLASH_V10_CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost, stream));
    DFLASH_V10_CUDA_CHECK(cudaStreamSynchronize(stream));

    // Exact CPU reference for head=0..15, slot=0..M-1
    const int tot_k = ctx_len + M;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDsaHeadDim));
    float max_err = 0.0f;
    std::vector<float> scores(tot_k);

    for (int b = 0; b < M; ++b) {
        for (int h = 0; h < kDsaNumQHeads; ++h) {
            float mx = -1e30f;
            for (int k = 0; k < tot_k; ++k) {
                const __nv_bfloat16* kp = (k < ctx_len)
                    ? (h_kctx.data() + k * kDsaHeadDim)
                    : (h_kblk.data() + (k - ctx_len) * kDsaHeadDim);
                float dot = 0.0f;
                for (int d = 0; d < kDsaHeadDim; ++d) {
                    dot += __bfloat162float(h_q[(b * kDsaNumQHeads + h) * kDsaHeadDim + d]) *
                           __bfloat162float(kp[d]);
                }
                scores[k] = dot * scale;
                mx = fmaxf(mx, scores[k]);
            }
            float sum = 0.0f;
            for (int k = 0; k < tot_k; ++k) { scores[k] = std::exp(scores[k] - mx); sum += scores[k]; }
            for (int d = 0; d < kDsaHeadDim; ++d) {
                float acc = 0.0f;
                for (int k = 0; k < tot_k; ++k) {
                    const __nv_bfloat16* vp = (k < ctx_len)
                        ? (h_vctx.data() + k * kDsaHeadDim)
                        : (h_vblk.data() + (k - ctx_len) * kDsaHeadDim);
                    acc += (scores[k] / sum) * __bfloat162float(vp[d]);
                }
                const float got = __bfloat162float(h_out[(b * kDsaNumQHeads + h) * kDsaHeadDim + d]);
                max_err = fmaxf(max_err, fabsf(got - acc));
            }
        }
    }

    cudaFree(d_q); cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_kb); cudaFree(d_vb); cudaFree(d_out);
    std::printf("  [2] dflash_bidir_block_attn_v10_kernel (16Q/1KV NoPE hd=256, ctx=%d+M=%d): max_err=%.5f -> %s\n",
                ctx_len, M, max_err, max_err < 1e-2f ? "PASS" : "FAIL");
    return max_err < 1e-2f;
}

static bool verify_dspark_l2_refiner(cudaStream_t stream) {
    DSparkL2RefinerV10 refiner;
    refiner.allocate_and_init_identity(stream);
    const double slab_mib = refiner.l2_slab_bytes() / (1024.0 * 1024.0);
    const bool budget_ok = (refiner.l2_slab_bytes() <= kDSparkL2LimitBytes);

    refiner.set_l2_pin_enabled(stream, true);

    // Also instantiate quantizer kernel so nvcc reports its PTX register/spill stats
    {
        __nv_bfloat16* d_tmp_w = nullptr;
        uint8_t *d_q = nullptr, *d_s = nullptr;
        DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_tmp_w, 64 * 64 * 2));
        DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_q, 64 * 32));
        DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_s, 64 * 4));
        DFLASH_V10_CUDA_CHECK(cudaMemsetAsync(d_tmp_w, 0, 64 * 64 * 2, stream));
        dspark_quantize_wht16_nvfp4_v10_kernel<<<1, 256, 0, stream>>>(d_tmp_w, d_q, d_s, 64, 64, 1.0f);
        DFLASH_V10_CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaFree(d_tmp_w); cudaFree(d_q); cudaFree(d_s);
    }

    // With zero-init dspark_alpha, refine_slots_on_stream MUST preserve h_backbone bit-for-bit!
    const int M = 8;
    std::vector<__nv_bfloat16> h_in(M * kTrunkDim), h_out(M * kTrunkDim);
    uint32_t rng = 999u;
    for (auto& v : h_in) v = __float2bfloat16_rn(pseudo_rand(rng));

    __nv_bfloat16 *d_in, *d_out;
    DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_in,  h_in.size() * 2));
    DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_out, h_out.size() * 2));
    DFLASH_V10_CUDA_CHECK(cudaMemcpyAsync(d_in, h_in.data(), h_in.size() * 2, cudaMemcpyHostToDevice, stream));

    refiner.refine_slots_on_stream(stream, d_in, d_in, d_out, M);
    DFLASH_V10_CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost, stream));
    DFLASH_V10_CUDA_CHECK(cudaStreamSynchronize(stream));

    float max_diff = 0.0f;
    for (size_t i = 0; i < h_in.size(); ++i) {
        max_diff = fmaxf(max_diff, fabsf(__bfloat162float(h_out[i]) - __bfloat162float(h_in[i])));
    }

    refiner.set_l2_pin_enabled(stream, false);
    cudaFree(d_in); cudaFree(d_out);
    const bool ok = budget_ok && (max_diff == 0.0f);
    std::printf("  [3] dspark_l2_refine_v10_kernel + DSparkL2RefinerV10: slab=%.3f MiB (<=12.0 MiB) zero-alpha diff=%.1e -> %s\n",
                slab_mib, max_diff, ok ? "PASS" : "FAIL");
    return ok;
}

static bool verify_conf_schedule_mver(cudaStream_t stream) {
    float* d_probs = nullptr;
    int32_t* d_mver = nullptr;
    float *d_el = nullptr, *d_tps = nullptr;
    DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_probs, 11 * sizeof(float)));
    DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_mver,  sizeof(int32_t)));
    DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_el,    sizeof(float)));
    DFLASH_V10_CUDA_CHECK(cudaMalloc(&d_tps,   sizeof(float)));

    ConfScheduleParamsV10 params{};
    cudaGraphConditionalHandle dummy_h{};

    auto run_case = [&](const char* label, const float p_val, int32_t expect_m) -> bool {
        std::vector<float> hp(11, p_val);
        DFLASH_V10_CUDA_CHECK(cudaMemcpyAsync(d_probs, hp.data(), 11 * sizeof(float), cudaMemcpyHostToDevice, stream));
        dflash_conf_schedule_mver_v10_kernel<<<1, 32, 0, stream>>>(
            d_probs, 11, params, d_mver, d_el, d_tps, 0, dummy_h, dummy_h, dummy_h, dummy_h);
        int32_t got_m = 0;
        float got_el = 0.0f, got_tps = 0.0f;
        DFLASH_V10_CUDA_CHECK(cudaMemcpyAsync(&got_m,   d_mver, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        DFLASH_V10_CUDA_CHECK(cudaMemcpyAsync(&got_el,  d_el,   sizeof(float),   cudaMemcpyDeviceToHost, stream));
        DFLASH_V10_CUDA_CHECK(cudaMemcpyAsync(&got_tps, d_tps,  sizeof(float),   cudaMemcpyDeviceToHost, stream));
        DFLASH_V10_CUDA_CHECK(cudaStreamSynchronize(stream));
        const bool ok = (got_m == expect_m);
        std::printf("      %-24s (p=%.2f) -> M_ver=%2d (expect %2d), E[L]=%.2f, est=%.1f tok/s -> %s\n",
                    label, p_val, got_m, expect_m, got_el, got_tps, ok ? "PASS" : "FAIL");
        return ok;
    };

    std::printf("  [4] dflash_conf_schedule_mver_v10_kernel:\n");
    bool ok = true;
    ok &= run_case("Hard prose",      0.50f,  4);
    ok &= run_case("Medium text",     0.78f,  6);
    ok &= run_case("Structured code", 0.85f,  8);
    ok &= run_case("Easy math/JSON",  0.94f, 12);

    cudaFree(d_probs); cudaFree(d_mver); cudaFree(d_el); cudaFree(d_tps);
    return ok;
}

int main() {
    std::printf("=== spark.cu v10 DFlash-MTP + 12 MiB DSpark CUDA Verification ===\n");
    cudaStream_t stream = nullptr;
    DFLASH_V10_CUDA_CHECK(cudaStreamCreate(&stream));

    bool all_ok = true;
    all_ok &= verify_pos_dwconv(stream);
    all_ok &= verify_bidir_block_attn(stream);
    all_ok &= verify_dspark_l2_refiner(stream);
    all_ok &= verify_conf_schedule_mver(stream);

    DFLASH_V10_CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("=== V10 CUDA Test Suite: %s ===\n", all_ok ? "ALL PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
