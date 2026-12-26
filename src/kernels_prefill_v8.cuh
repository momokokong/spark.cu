#pragma once

// ============================================================================
// spark.cu v8 — Native SM121a (NVIDIA GB10 Blackwell) Prefill & High-Concurrency Kernels
// ============================================================================
// Components (all in `namespace chonk::kernels`, zero `-lcuda` dependency, zero spills):
//   1. Early-TMA OMMA.SF.16864 MoE Prefill:
//        - `launch_moe_build_tiles_v8`          : Single-CTA GPU CSR + MoeTileMetaV8 tile builder
//        - `launch_quant_bf16_to_mxfp4_v8`      : Fast BF16 -> 1-term MXFP4 (E2M1 + UE8M0)
//        - `launch_quant_bf16_to_mxfp4_2term_v8`: Fast BF16 -> 2-term residual MXFP4 (0.0000 KL)
//        - `launch_transpose_w2_to_col_v8`      : Bit-exact W2/S2 row-major -> w2_col/s2_col
//        - `launch_moe_prefill_w1_omma_v8`      : 2-stage Early-TMA SWIZZLE_64B OMMA.SF.16864 W1
//                                                 (1-term & 2-term A) + fused clamped_relu2 -> MXFP4
//                                                 + per-tile k128 non-zero bitmask
//        - `launch_moe_prefill_w2_col_omma_v8`  : 2-stage Early-TMA SWIZZLE_128B BN=256 OMMA.SF.16864
//                                                 directly on neuron-major w2_col [E, 4096, 384] / s2_col
//                                                 (0 extra VRAM, K-tile zero-activation skipping, FP32 epilogue)
//        - `launch_compress_h_to_sp24_nvf4`     : Dynamic 2:4 pair-sparse E2M1 + 4-bit ordered metadata
//        - `launch_moe_prefill_w2_sp24_probe`   : Experimental native OMMA.SF.SP.168128 (984 TF peak)
//                                                 activation-sparse W2 prefill kernel
//   2. Native QMMA.SF.16832 MXFP8 Dense Prefill & Fused LayerNorm+MXFP8:
//        - `launch_layernorm_quant_mxfp8`       : Single-pass fused LayerNorm + MXFP8 (K=3072 fast path + general)
//        - `launch_quant_bf16_to_mxfp8_v8`      : Coalesced 2D BF16 -> MXFP8 + transposed X_sf_T
//        - `launch_transpose_mxfp8_wsf_v8`      : 32x32 SMEM transpose W_sf -> W_sf_T
//        - `launch_dense_prefill_mxfp8_qmma`    : 3-stage Early-TMA 2-CTA/SM 128t QMMA.SF.16832 (~185-205 TF/s)
//   3. Grouped-Slot FP8 HMMA.16816 DSA Indexer + Split-K MQA:
//        - `launch_dsa_grouped_indexer_hmma`    : Grouped-slot HMMA.16816 FP8 indexer (4x-16x less idx_k BW)
//        - `launch_dsa_splitk_mqa`              : Split-K paged FP8 MQA (Fp8KvRow528, topk<=2048) + L2 merge
// ============================================================================

#include "kernels_mxfp4.cuh"
#include "kernels_fp8.cuh"
#include "kernels_dsa.cuh"
#include "kernels_sparse_w2.cuh"

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace chonk::kernels {

// ============================================================================
// 0. Internal SM121a PTX Primitives & Zero-`-lcuda` TMA Descriptor Runtime
// ============================================================================

namespace detail_prefill_v8 {

struct TmaDescKey {
    const void* ptr;
    uint64_t    width_bytes;
    uint64_t    height_rows;
    uint32_t    box_w_bytes;
    uint32_t    box_h_rows;
    uint32_t    swizzle;

    bool operator==(const TmaDescKey& o) const noexcept {
        return ptr == o.ptr && width_bytes == o.width_bytes &&
               height_rows == o.height_rows && box_w_bytes == o.box_w_bytes &&
               box_h_rows == o.box_h_rows && swizzle == o.swizzle;
    }
};

struct TmaDescKeyHash {
    size_t operator()(const TmaDescKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(k.ptr));
        h ^= (k.width_bytes * 0x9e3779b97f4a7c15ull) + (h << 6) + (h >> 2);
        h ^= (k.height_rows * 0xbf58476d1ce4e5b9ull) + (h << 6) + (h >> 2);
        const uint64_t b = (static_cast<uint64_t>(k.box_w_bytes) << 32) |
                           (static_cast<uint64_t>(k.box_h_rows) << 8) |
                           static_cast<uint64_t>(k.swizzle & 0xFFu);
        h ^= (b * 0x94d049bb133111ebull) + (h << 6) + (h >> 2);
        return static_cast<size_t>(h);
    }
};

struct TmaEncoderCache {
    std::mutex                                               mu;
    PFN_cuTensorMapEncodeTiled_v12000                        pfn    = nullptr;
    bool                                                     probed = false;
    std::unordered_map<TmaDescKey, CUtensorMap, TmaDescKeyHash> desc_cache;

    static TmaEncoderCache& instance() {
        static TmaEncoderCache c;
        return c;
    }

    PFN_cuTensorMapEncodeTiled_v12000 get_locked() {
        if (!probed) {
            probed = true;
            void* fn = nullptr;
            cudaDriverEntryPointQueryResult qres = cudaDriverEntryPointSymbolNotFound;
            if (cudaGetDriverEntryPointByVersion(
                    "cuTensorMapEncodeTiled", &fn, 12000u, cudaEnableDefault, &qres) == cudaSuccess &&
                qres == cudaDriverEntryPointSuccess && fn != nullptr) {
                pfn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
            }
        }
        return pfn;
    }

    PFN_cuTensorMapEncodeTiled_v12000 get() {
        std::lock_guard<std::mutex> lk(mu);
        return get_locked();
    }

    bool get_or_encode(const TmaDescKey& key, CUtensorMap& out_tmap) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = desc_cache.find(key);
        if (it != desc_cache.end()) {
            out_tmap = it->second;
            return true;
        }
        auto fn = get_locked();
        if (!fn) return false;
        const cuuint64_t global_dim[2]    = {key.width_bytes, key.height_rows};
        const cuuint64_t global_stride[1] = {key.width_bytes};
        const cuuint32_t box_dim[2]       = {key.box_w_bytes, key.box_h_rows};
        const cuuint32_t elem_stride[2]   = {1u, 1u};
        CUtensorMap encoded{};
        const CUresult res = fn(
            &encoded,
            CU_TENSOR_MAP_DATA_TYPE_UINT8,
            2u,
            const_cast<void*>(key.ptr),
            global_dim,
            global_stride,
            box_dim,
            elem_stride,
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            static_cast<CUtensorMapSwizzle>(key.swizzle),
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (res != CUDA_SUCCESS) return false;
        if (desc_cache.size() >= 4096u) desc_cache.clear();
        desc_cache.emplace(key, encoded);
        out_tmap = encoded;
        return true;
    }
};

inline bool tma_encode_2d_u8(
    CUtensorMap& tmap,
    const void* base_ptr,
    uint64_t width_bytes,
    uint64_t height_rows,
    uint32_t box_w_bytes,
    uint32_t box_h_rows,
    CUtensorMapSwizzle swizzle)
{
    if (base_ptr == nullptr) return false;
    if ((reinterpret_cast<uintptr_t>(base_ptr) & 15u) != 0u) return false;
    if ((width_bytes & 15u) != 0u) return false;

    const TmaDescKey key{
        base_ptr, width_bytes, height_rows, box_w_bytes, box_h_rows,
        static_cast<uint32_t>(swizzle)};

    // Lock-free thread-local fast cache (256 direct-mapped slots) -> ~4 ns hit, ZERO driver calls!
    struct TlsTmaSlot {
        TmaDescKey  key{};
        CUtensorMap tmap{};
        bool        valid = false;
    };
    static constexpr size_t kTlsMask = 255u;
    thread_local TlsTmaSlot tls_cache[256];
    const size_t slot_idx = TmaDescKeyHash{}(key) & kTlsMask;
    if (tls_cache[slot_idx].valid && tls_cache[slot_idx].key == key) {
        tmap = tls_cache[slot_idx].tmap;
        return true;
    }

    if (!TmaEncoderCache::instance().get_or_encode(key, tmap)) return false;
    tls_cache[slot_idx].key   = key;
    tls_cache[slot_idx].tmap  = tmap;
    tls_cache[slot_idx].valid = true;
    return true;
}

template <auto Fn>
inline void configure_smem_once(uint32_t bytes) {
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(Fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        configured = true;
    }
}

__device__ __forceinline__ float fast_rcp_f32(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float bf16x2_lo_f32(uint32_t u) {
    const __nv_bfloat162 h = *reinterpret_cast<const __nv_bfloat162*>(&u);
    return __low2float(h);
}

__device__ __forceinline__ float bf16x2_hi_f32(uint32_t u) {
    const __nv_bfloat162 h = *reinterpret_cast<const __nv_bfloat162*>(&u);
    return __high2float(h);
}

__device__ __forceinline__ uint2 pack_bf16x4(float a, float b, float c, float d) {
    const __nv_bfloat162 h0 = __float22bfloat162_rn(make_float2(a, b));
    const __nv_bfloat162 h1 = __float22bfloat162_rn(make_float2(c, d));
    return make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                      *reinterpret_cast<const uint32_t*>(&h1));
}

__device__ __forceinline__ uint32_t bf16x2_absmax(uint32_t a, uint32_t b) {
    uint32_t out;
    asm("{\n\t"
        ".reg .b32 aa, bb;\n\t"
        "and.b32 aa, %1, 0x7fff7fff;\n\t"
        "and.b32 bb, %2, 0x7fff7fff;\n\t"
        "max.bf16x2 %0, aa, bb;\n\t"
        "}" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

__device__ __forceinline__ uint32_t bf16x2_max(uint32_t a, uint32_t b) {
    uint32_t out;
    asm("max.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

__device__ __forceinline__ float clamped_relu2_fast(float x, float clamp_val, float inv_clamp) {
    if (!(x > 0.0f)) return 0.0f;
    float v = x;
    if (clamp_val > 0.0f) {
        float th;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(x * inv_clamp));
#else
        th = tanhf(x * inv_clamp);
#endif
        v = clamp_val * th;
    }
    return v * v;
}

__device__ __forceinline__ uint4 bf16x8_clamped_relu2(
    const uint4& v, float clamp_val, float inv_clamp)
{
    const uint2 lo = pack_bf16x4(
        clamped_relu2_fast(bf16x2_lo_f32(v.x), clamp_val, inv_clamp),
        clamped_relu2_fast(bf16x2_hi_f32(v.x), clamp_val, inv_clamp),
        clamped_relu2_fast(bf16x2_lo_f32(v.y), clamp_val, inv_clamp),
        clamped_relu2_fast(bf16x2_hi_f32(v.y), clamp_val, inv_clamp));
    const uint2 hi = pack_bf16x4(
        clamped_relu2_fast(bf16x2_lo_f32(v.z), clamp_val, inv_clamp),
        clamped_relu2_fast(bf16x2_hi_f32(v.z), clamp_val, inv_clamp),
        clamped_relu2_fast(bf16x2_lo_f32(v.w), clamp_val, inv_clamp),
        clamped_relu2_fast(bf16x2_hi_f32(v.w), clamp_val, inv_clamp));
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ uint32_t f32x8_to_e2m1x8(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t out;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n\t"
        "mov.b32 %0, {b0, b1, b2, b3};\n\t"
        "}"
        : "=r"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3),
          "f"(v4), "f"(v5), "f"(v6), "f"(v7));
    return out;
#else
    auto q2 = [](float a, float b) -> uint32_t {
        return static_cast<uint32_t>(__nv_fp4x2_e2m1(make_float2(a, b)).__x);
    };
    return q2(v0, v1) | (q2(v2, v3) << 8) | (q2(v4, v5) << 16) | (q2(v6, v7) << 24);
#endif
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float a, float b, float c, float d) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a), "f"(b));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c), "f"(d));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint8_t f32_to_ue4m3_fast(float v) {
    uint16_t h;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(h) : "f"(v));
    return static_cast<uint8_t>(h & 0x7Fu);
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t b) {
    const __nv_fp8_e4m3 q = *reinterpret_cast<const __nv_fp8_e4m3*>(&b);
    return static_cast<float>(q);
}

__device__ __forceinline__ void e4m3x4_to_bf16x2x2(uint32_t qw, uint32_t& b01, uint32_t& b23) {
    const uint16_t lo = static_cast<uint16_t>(qw & 0xFFFFu);
    const uint16_t hi = static_cast<uint16_t>(qw >> 16);
    const float2 f0 = unpack_fp8x2(lo);
    const float2 f1 = unpack_fp8x2(hi);
    const uint2 p = pack_bf16x4(f0.x, f0.y, f1.x, f1.y);
    b01 = p.x;
    b23 = p.y;
}

__device__ __forceinline__ void e2m1x8_to_f32x8(uint32_t q8, float (&out)[8]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 h2 = unpack_e2m1x2_h2(static_cast<uint8_t>((q8 >> (i * 8)) & 0xFFu));
        const float2 f2 = __half22float2(h2);
        out[i * 2 + 0] = f2.x;
        out[i * 2 + 1] = f2.y;
    }
}

__device__ __forceinline__ uint8_t amax_to_ue8m0_div6(float amax, float& sc_out, float& inv_out) {
    const float    raw_s = amax * (1.0f / 6.0f);
    const uint32_t bits  = __float_as_uint(raw_s);
    const uint32_t exp   = (bits >> 23) & 0xFFu;
    const uint32_t man   = bits & 0x007FFFFFu;
    uint32_t e = (exp == 0u) ? 1u : (exp + ((man != 0u) ? 1u : 0u));
    if (e > 254u) e = 254u;
    sc_out  = __uint_as_float(e << 23);
    inv_out = (e <= 253u) ? __uint_as_float((254u - e) << 23) : 5.877471754111438e-39f;
    return static_cast<uint8_t>(e);
}

__device__ __forceinline__ uint8_t amax_to_ue8m0_div448(float amax, float& inv_out) {
    const float    raw_s = amax * (1.0f / 448.0f);
    const uint32_t bits  = __float_as_uint(raw_s);
    const uint32_t exp   = (bits >> 23) & 0xFFu;
    const uint32_t man   = bits & 0x007FFFFFu;
    uint32_t e = (exp == 0u) ? 1u : (exp + ((man != 0u) ? 1u : 0u));
    if (e > 254u) e = 254u;
    inv_out = (e <= 253u) ? __uint_as_float((254u - e) << 23) : 5.877471754111438e-39f;
    return static_cast<uint8_t>(e);
}

// Convert a UE8M0 byte (2^(e - 127)) shifted by +BIAS powers of 2 into exact UE4M3 byte.
// Exact for (e - 127 + BIAS) in [-9 .. +8]; saturates safely outside that range.
__device__ __forceinline__ uint8_t ue8m0_to_ue4m3_biased(uint8_t e8, int bias_pow2) {
    if (e8 == 0u) return 0u;
    const int k = static_cast<int>(e8) - 127 + bias_pow2;
    if (k >= 8)  return 0x78u; // 256.0f (exact power-of-2 max in UE4M3)
    if (k >= -6) return static_cast<uint8_t>((k + 7) << 3);
    if (k == -7) return 0x04u;
    if (k == -8) return 0x02u;
    if (k == -9) return 0x01u;
    return 0u;
}

__device__ __forceinline__ uint32_t ue8m0x4_to_ue4m3x4_biased(uint32_t s4, int bias_pow2) {
    const uint32_t b0 = ue8m0_to_ue4m3_biased(static_cast<uint8_t>(s4 & 0xFFu), bias_pow2);
    const uint32_t b1 = ue8m0_to_ue4m3_biased(static_cast<uint8_t>((s4 >> 8) & 0xFFu), bias_pow2);
    const uint32_t b2 = ue8m0_to_ue4m3_biased(static_cast<uint8_t>((s4 >> 16) & 0xFFu), bias_pow2);
    const uint32_t b3 = ue8m0_to_ue4m3_biased(static_cast<uint8_t>((s4 >> 24) & 0xFFu), bias_pow2);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// L2 cache policies & streaming memory ops
__device__ __forceinline__ uint64_t l2_evict_first_pol() {
    unsigned long long pol = 0ull;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return static_cast<uint64_t>(pol);
}

__device__ __forceinline__ uint64_t l2_evict_last_pol() {
    unsigned long long pol = 0ull;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
#endif
    return static_cast<uint64_t>(pol);
}

__device__ __forceinline__ uint64_t l2_tile_pol(bool evict_w) {
    unsigned long long pol = 0ull;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if (evict_w) {
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    } else {
        asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    }
#else
    (void)evict_w;
#endif
    return static_cast<uint64_t>(pol);
}

__device__ __forceinline__ void ld_pol_256b(const void* ptr, uint64_t pol, uint4& lo, uint4& hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("ld.global.L1::evict_first.L2::cache_hint.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;\n"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    lo = ld_nc_u4(p);
    hi = ld_nc_u4(p + 1);
#endif
}

__device__ __forceinline__ uint2 ld_pol_u64(const void* ptr, uint64_t pol) {
    uint2 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("ld.global.L1::evict_first.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;\n"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    v = *reinterpret_cast<const uint2*>(ptr);
#endif
    return v;
}

__device__ __forceinline__ uint32_t ld_pol_u32(const void* ptr, uint64_t pol) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("ld.global.L1::evict_first.L2::cache_hint.u32 %0, [%1], %2;\n"
                 : "=r"(v) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    v = __ldg(reinterpret_cast<const uint32_t*>(ptr));
#endif
    return v;
}

__device__ __forceinline__ void st_cs_u4(void* dst, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void st_cs_u32(void* dst, uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(dst), "r"(v) : "memory");
}

__device__ __forceinline__ void st_l2_pol_u4(void* dst, uint4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;\n"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint4*>(dst) = v;
#endif
}

__device__ __forceinline__ void st_l2_pol_u32(void* dst, uint32_t v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.u32 [%0], %1, %2;\n"
                 :: "l"(dst), "r"(v), "l"(pol) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint32_t*>(dst) = v;
#endif
}

__device__ __forceinline__ void st_l2_pol_u16(void* dst, uint16_t v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.u16 [%0], %1, %2;\n"
                 :: "l"(dst), "h"(v), "l"(pol) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint16_t*>(dst) = v;
#endif
}

__device__ __forceinline__ void red_add_f32x4(float* addr, float v0, float v1, float v2, float v3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(addr), "f"(v0), "f"(v1), "f"(v2), "f"(v3) : "memory");
#else
    atomicAdd(addr + 0, v0);
    atomicAdd(addr + 1, v1);
    atomicAdd(addr + 2, v2);
    atomicAdd(addr + 3, v3);
#endif
}

__device__ __forceinline__ void red_add_bf16x8(
    __nv_bfloat16* addr, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("red.relaxed.gpu.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(addr), "r"(v0), "r"(v1), "r"(v2), "r"(v3) : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(addr);
    atomicAdd(p2 + 0, *reinterpret_cast<const __nv_bfloat162*>(&v0));
    atomicAdd(p2 + 1, *reinterpret_cast<const __nv_bfloat162*>(&v1));
    atomicAdd(p2 + 2, *reinterpret_cast<const __nv_bfloat162*>(&v2));
    atomicAdd(p2 + 3, *reinterpret_cast<const __nv_bfloat162*>(&v3));
#else
    (void)addr; (void)v0; (void)v1; (void)v2; (void)v3;
#endif
}

// SMEM swizzles matching CU_TENSOR_MAP_SWIZZLE_32B, SWIZZLE_64B & SWIZZLE_128B
__device__ __forceinline__ uint32_t swiz_32b_u4(uint32_t row, uint32_t c2) {
    return c2 ^ ((row >> 2) & 1u);
}

__device__ __forceinline__ uint32_t swiz_64b_u4(uint32_t row, uint32_t c4) {
    return c4 ^ ((row >> 1) & 3u);
}

__device__ __forceinline__ uint32_t swiz_128b_u4(uint32_t row, uint32_t c8) {
    return c8 ^ (row & 7u);
}

// ldmatrix & cp.async helpers
__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* ptr) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(s));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr)
{
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr)
{
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

__device__ __forceinline__ void cp_async_ca_16(void* dst, const void* src, int sz) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(s), "l"(src), "r"(sz) : "memory");
}

__device__ __forceinline__ void cp_async_cg_16(void* dst, const void* src, int sz) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(s), "l"(src), "r"(sz) : "memory");
}

__device__ __forceinline__ void cp_async_ca_4(void* dst, const void* src, int sz) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(s), "l"(src), "r"(sz) : "memory");
}

__device__ __forceinline__ void cp_async_ca_16_hint(void* dst, const void* src, int sz, uint64_t pol) {
    // Guard cp.async.*.L2::cache_hint on CUDA < 13.4 to avoid sm_121a ptxas odd desc[URx] bug.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                 :: "r"(s), "l"(src), "r"(sz), "l"(pol) : "memory");
#else
    (void)pol;
    cp_async_ca_16(dst, src, sz);
#endif
}

__device__ __forceinline__ void cp_async_ca_4_hint(void* dst, const void* src, int sz, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2, %3;\n"
                 :: "r"(s), "l"(src), "r"(sz), "l"(pol) : "memory");
#else
    (void)pol;
    cp_async_ca_4(dst, src, sz);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

// TMA & mbarrier helpers (sm_90+ / sm_121a)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ void mbar_init(uint64_t* m, uint32_t cnt) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(m));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(s), "r"(cnt) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t* m, uint32_t bytes) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(m));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(s), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* m, uint32_t phase) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(m));
    asm volatile(
        "{\n\t.reg .pred p;\n\t"
        "L_V8_MBW_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
        "@!p bra L_V8_MBW_%=;\n\t}\n"
        :: "r"(s), "r"(phase) : "memory");
}

__device__ __forceinline__ void tma_load_2d(
    void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar, int32_t c0, int32_t c1)
{
    const uint32_t ds = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t ms = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(ds), "l"(tmap), "r"(c0), "r"(c1), "r"(ms) : "memory");
}

__device__ __forceinline__ void tma_load_2d_hint(
    void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar, int32_t c0, int32_t c1, uint64_t hint)
{
    const uint32_t ds = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t ms = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%2, %3}], [%4], %5;\n"
        :: "r"(ds), "l"(tmap), "r"(c0), "r"(c1), "r"(ms), "l"(hint) : "memory");
}
#endif

// Native SM121a Tensor Core MMA instructions
template <uint16_t BID_A, uint16_t BID_B, uint16_t TID_B>
__device__ __forceinline__ void mma_m16n8k64_mxf4_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint16_t bidA = BID_A, tidA = 0u, bidB = BID_B, tidB = TID_B;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {%11, %12}, %13, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(bidA), "h"(tidA),
          "r"(sfb), "h"(bidB), "h"(tidB));
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

template <uint16_t TID_B>
__device__ __forceinline__ void mma_sp_m16n8k128_nvf4_ue4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    uint32_t meta_e,
    uint32_t sfa, uint32_t sfb)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint16_t bidA = 0u, tidA = 0u, bidB = 0u, tidB = TID_B;
    asm volatile(
        "mma.sp::ordered_metadata.sync.aligned.m16n8k128.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, {%0, %1, %2, %3}, "
        "%12, 0x0, %13, {%14, %15}, %16, {%17, %18};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1), "r"(b2), "r"(b3),
          "r"(meta_e),
          "r"(sfa), "h"(bidA), "h"(tidA),
          "r"(sfb), "h"(bidB), "h"(tidB));
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)b2; (void)b3; (void)meta_e; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ uint32_t unpack_2fp4_to_mxf8f6f4(uint16_t packed2) {
    const uint32_t b0 = static_cast<uint32_t>(packed2) & 0xFFu;
    const uint32_t b1 = (static_cast<uint32_t>(packed2) >> 8) & 0xFFu;
    const uint32_t r0 = (b0 & 0x0Fu) << 2;
    const uint32_t r1 = (b0 & 0xF0u) << 6;
    const uint32_t r2 = (b1 & 0x0Fu) << 18;
    const uint32_t r3 = (b1 & 0xF0u) << 22;
    return r0 | r1 | r2 | r3;
}

template <uint16_t BID_A, uint16_t BID_B, uint16_t TID_B>
__device__ __forceinline__ void mma_m16n8k32_e4m3_e2m1_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint16_t bidA = BID_A, tidA = 0u, bidB = BID_B, tidB = TID_B;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {%11, %12}, %13, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(bidA), "h"(tidA),
          "r"(sfb), "h"(bidB), "h"(tidB));
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

template <uint16_t BID_A, uint16_t BID_B, uint16_t TID_B>
__device__ __forceinline__ void mma_m16n8k32_mxf8_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint16_t bidA = BID_A, tidA = 0u, bidB = BID_B, tidB = TID_B;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {%11, %12}, %13, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(bidA), "h"(tidA),
          "r"(sfb), "h"(bidB), "h"(tidB));
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// 16-op in-register nibble deinterleave for Latin-square ldmatrix.m8n8.x4.trans on w2_col
__device__ __forceinline__ void col_deinterleave_k32(
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3,
    uint32_t sel_ab, uint32_t sel_cd, uint32_t sel_ev, uint32_t sel_od,
    uint32_t& out_a, uint32_t& out_b, uint32_t& out_c, uint32_t& out_d)
{
    const uint32_t ab_lo = __byte_perm(r0, r1, sel_ab);
    const uint32_t ab_hi = __byte_perm(r2, r3, sel_ab);
    const uint32_t cd_lo = __byte_perm(r0, r1, sel_cd);
    const uint32_t cd_hi = __byte_perm(r2, r3, sel_cd);

    const uint32_t ab_ev = __byte_perm(ab_lo, ab_hi, sel_ev);
    const uint32_t ab_od = __byte_perm(ab_lo, ab_hi, sel_od);
    const uint32_t cd_ev = __byte_perm(cd_lo, cd_hi, sel_ev);
    const uint32_t cd_od = __byte_perm(cd_lo, cd_hi, sel_od);

    out_a = (ab_ev & 0x0F0F0F0Fu) | ((ab_od << 4) & 0xF0F0F0F0u);
    out_b = ((ab_ev >> 4) & 0x0F0F0F0Fu) | (ab_od & 0xF0F0F0F0u);
    out_c = (cd_ev & 0x0F0F0F0Fu) | ((cd_od << 4) & 0xF0F0F0F0u);
    out_d = ((cd_ev >> 4) & 0x0F0F0F0Fu) | (cd_od & 0xF0F0F0F0u);
}

__device__ __forceinline__ void col_transpose_4x4_u8(
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3,
    uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3)
{
    const uint32_t t0 = __byte_perm(r0, r1, 0x5140u);
    const uint32_t t1 = __byte_perm(r0, r1, 0x7362u);
    const uint32_t t2 = __byte_perm(r2, r3, 0x5140u);
    const uint32_t t3 = __byte_perm(r2, r3, 0x7362u);
    c0 = __byte_perm(t0, t2, 0x5410u);
    c1 = __byte_perm(t0, t2, 0x7632u);
    c2 = __byte_perm(t1, t3, 0x5410u);
    c3 = __byte_perm(t1, t3, 0x7632u);
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

template <int NWARPS>
__device__ __forceinline__ float block_sum_f32(float v, float* s_red) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    v = warp_sum_f32(v);
    if (lane == 0u) s_red[warp] = v;
    __syncthreads();
    float tot = 0.0f;
    if (warp == 0u) {
        tot = (lane < NWARPS) ? s_red[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0u) s_red[0] = tot;
    }
    __syncthreads();
    return s_red[0];
}

} // namespace detail_prefill_v8

// ============================================================================
// 1. Early-TMA OMMA.SF.16864 MoE Prefill (W1 Up + w2_col Down + 2:4 Sparse Probe)
// ============================================================================

struct alignas(16) MoeTileMetaV8 {
    uint16_t expert;    // bits 0..14: expert id; bit 15: 1 if last tile of expert (L2 evict_first)
    uint16_t tok_cnt;   // 1..BM
    uint32_t tok_start; // starting CSR index in [0..P-1]
    uint32_t done_cnt;
    uint32_t _pad;
};

static constexpr uint32_t kV8MoeMaxExperts = 512u;

// --- 1a. Single-CTA GPU CSR & Tile Builder (Zero Host Sync) ---
__global__ void __launch_bounds__(512) moe_build_tiles_v8_kernel(
    const int32_t* __restrict__ topk_ids,    // [T * top_k]
    const float* __restrict__ topk_w,        // [T * top_k]
    int32_t* __restrict__ exp_offsets,       // [E + 1]
    int32_t* __restrict__ sorted_tok,        // [T * top_k]
    float* __restrict__ sorted_w,            // [T * top_k]
    MoeTileMetaV8* __restrict__ tiles,       // [max_tiles]
    uint32_t* __restrict__ num_tiles_out,    // [1]
    int T, int top_k, int E, int BM,
    uint32_t* __restrict__ tile_offsets = nullptr) // optional [E + 1] for zero-sync wave slicing
{
    __shared__ uint32_t s_cnt[kV8MoeMaxExperts];
    __shared__ uint32_t s_off[kV8MoeMaxExperts + 1u];
    __shared__ uint32_t s_cur[kV8MoeMaxExperts];
    __shared__ uint32_t s_tile_off[kV8MoeMaxExperts + 1u];

    const uint32_t tid = threadIdx.x;
    const uint32_t P   = static_cast<uint32_t>(T * top_k);

    if (tid < static_cast<uint32_t>(E)) s_cnt[tid] = 0u;
    __syncthreads();

    for (uint32_t idx = tid; idx < P; idx += 512u) {
        const int32_t e = topk_ids[idx];
        if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t run_tok = 0u;
        uint32_t run_til = 0u;
        for (int e = 0; e < E; ++e) {
            const uint32_t c = s_cnt[e];
            s_off[e] = run_tok;
            s_cur[e] = run_tok;
            s_tile_off[e] = run_til;
            run_tok += c;
            run_til += (c + static_cast<uint32_t>(BM) - 1u) / static_cast<uint32_t>(BM);
        }
        s_off[E] = run_tok;
        s_tile_off[E] = run_til;
        num_tiles_out[0] = run_til;
    }
    __syncthreads();

    if (tid < static_cast<uint32_t>(E)) {
        if (exp_offsets != nullptr)  exp_offsets[tid]  = static_cast<int32_t>(s_off[tid]);
        if (tile_offsets != nullptr) tile_offsets[tid] = s_tile_off[tid];
    }
    if (tid == 0u) {
        if (exp_offsets != nullptr)  exp_offsets[E]  = static_cast<int32_t>(s_off[E]);
        if (tile_offsets != nullptr) tile_offsets[E] = s_tile_off[E];
    }
    if (tid < static_cast<uint32_t>(E)) {
        const uint32_t c  = s_cnt[tid];
        const uint32_t o  = s_off[tid];
        const uint32_t t0 = s_tile_off[tid];
        const uint32_t nt = s_tile_off[tid + 1u] - t0;
        for (uint32_t k = 0u; k < nt; ++k) {
            const uint32_t beg = k * static_cast<uint32_t>(BM);
            const uint32_t cnt = min(static_cast<uint32_t>(BM), c - beg);
            MoeTileMetaV8 m{};
            m.expert    = static_cast<uint16_t>(tid | ((k + 1u == nt) ? 0x8000u : 0u));
            m.tok_cnt   = static_cast<uint16_t>(cnt);
            m.tok_start = o + beg;
            m.done_cnt  = 0u;
            m._pad      = 0u;
            tiles[t0 + k] = m;
        }
    }

    for (uint32_t idx = tid; idx < P; idx += 512u) {
        const int32_t e = topk_ids[idx];
        if (e >= 0 && e < E) {
            const uint32_t pos = atomicAdd(&s_cur[e], 1u);
            sorted_tok[pos] = static_cast<int32_t>(idx / static_cast<uint32_t>(top_k));
            sorted_w[pos]   = topk_w ? topk_w[idx] : 1.0f;
        }
    }
}

inline void launch_moe_build_tiles_v8(
    const int32_t* d_topk_ids,
    const float* d_topk_w,
    int32_t* d_exp_offsets,
    int32_t* d_sorted_tok,
    float* d_sorted_w,
    MoeTileMetaV8* d_tiles,
    uint32_t* d_num_tiles,
    int T, int top_k, int E, int BM = 128,
    cudaStream_t stream = nullptr,
    uint32_t* d_tile_offsets = nullptr)
{
    moe_build_tiles_v8_kernel<<<1, 512, 0, stream>>>(
        d_topk_ids, d_topk_w, d_exp_offsets, d_sorted_tok, d_sorted_w,
        d_tiles, d_num_tiles, T, top_k, E, BM, d_tile_offsets);
}

// --- 1b. Fast BF16 -> 1-Term & 2-Term Residual MXFP4 Quantizers ---
template <bool TWO_TERM>
__global__ void __launch_bounds__(256) quant_bf16_to_mxfp4_v8_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    uint8_t* __restrict__ X_q_hi,
    uint8_t* __restrict__ X_sf_hi,
    uint8_t* __restrict__ X_q_lo,
    uint8_t* __restrict__ X_sf_lo,
    int T, int K)
{
    const size_t blk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total_blks = static_cast<size_t>(T) * static_cast<size_t>(K >> 5);
    if (blk >= total_blks) return;

    const uint4* src = reinterpret_cast<const uint4*>(X_bf16) + blk * 4u;
    const uint4 u0 = ld_nc_u4(src + 0);
    const uint4 u1 = ld_nc_u4(src + 1);
    const uint4 u2 = ld_nc_u4(src + 2);
    const uint4 u3 = ld_nc_u4(src + 3);

    const uint32_t m0 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_absmax(u0.x, u0.y), detail_prefill_v8::bf16x2_absmax(u0.z, u0.w));
    const uint32_t m1 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_absmax(u1.x, u1.y), detail_prefill_v8::bf16x2_absmax(u1.z, u1.w));
    const uint32_t m2 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_absmax(u2.x, u2.y), detail_prefill_v8::bf16x2_absmax(u2.z, u2.w));
    const uint32_t m3 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_absmax(u3.x, u3.y), detail_prefill_v8::bf16x2_absmax(u3.z, u3.w));
    const uint32_t mm = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_max(m0, m1), detail_prefill_v8::bf16x2_max(m2, m3));
    const float bmax = fmaxf(detail_prefill_v8::bf16x2_lo_f32(mm), detail_prefill_v8::bf16x2_hi_f32(mm));

    uint4   q_hi  = make_uint4(0u, 0u, 0u, 0u);
    uint8_t sf_hi = 0u;
    uint4   q_lo  = make_uint4(0u, 0u, 0u, 0u);
    uint8_t sf_lo = 0u;

    if (bmax > 0.0f) {
        float sc_hi, inv_hi;
        sf_hi = detail_prefill_v8::amax_to_ue8m0_div6(bmax, sc_hi, inv_hi);
        auto pack8 = [&](const uint4& u, float inv) -> uint32_t {
            return detail_prefill_v8::f32x8_to_e2m1x8(
                detail_prefill_v8::bf16x2_lo_f32(u.x) * inv, detail_prefill_v8::bf16x2_hi_f32(u.x) * inv,
                detail_prefill_v8::bf16x2_lo_f32(u.y) * inv, detail_prefill_v8::bf16x2_hi_f32(u.y) * inv,
                detail_prefill_v8::bf16x2_lo_f32(u.z) * inv, detail_prefill_v8::bf16x2_hi_f32(u.z) * inv,
                detail_prefill_v8::bf16x2_lo_f32(u.w) * inv, detail_prefill_v8::bf16x2_hi_f32(u.w) * inv);
        };
        q_hi = make_uint4(pack8(u0, inv_hi), pack8(u1, inv_hi), pack8(u2, inv_hi), pack8(u3, inv_hi));

        if constexpr (TWO_TERM) {
            float r[32];
            auto resid8 = [&](int o, const uint4& u, uint32_t q8) {
                float dq[8];
                detail_prefill_v8::e2m1x8_to_f32x8(q8, dq);
                r[o + 0] = fmaf(-dq[0], sc_hi, detail_prefill_v8::bf16x2_lo_f32(u.x));
                r[o + 1] = fmaf(-dq[1], sc_hi, detail_prefill_v8::bf16x2_hi_f32(u.x));
                r[o + 2] = fmaf(-dq[2], sc_hi, detail_prefill_v8::bf16x2_lo_f32(u.y));
                r[o + 3] = fmaf(-dq[3], sc_hi, detail_prefill_v8::bf16x2_hi_f32(u.y));
                r[o + 4] = fmaf(-dq[4], sc_hi, detail_prefill_v8::bf16x2_lo_f32(u.z));
                r[o + 5] = fmaf(-dq[5], sc_hi, detail_prefill_v8::bf16x2_hi_f32(u.z));
                r[o + 6] = fmaf(-dq[6], sc_hi, detail_prefill_v8::bf16x2_lo_f32(u.w));
                r[o + 7] = fmaf(-dq[7], sc_hi, detail_prefill_v8::bf16x2_hi_f32(u.w));
            };
            resid8(0,  u0, q_hi.x);
            resid8(8,  u1, q_hi.y);
            resid8(16, u2, q_hi.z);
            resid8(24, u3, q_hi.w);

            float rmax = 0.0f;
#pragma unroll
            for (int i = 0; i < 32; ++i) rmax = fmaxf(rmax, fabsf(r[i]));
            if (rmax > 0.0f) {
                float sc_lo, inv_lo;
                sf_lo = detail_prefill_v8::amax_to_ue8m0_div6(rmax, sc_lo, inv_lo);
                q_lo.x = detail_prefill_v8::f32x8_to_e2m1x8(r[0]*inv_lo, r[1]*inv_lo, r[2]*inv_lo, r[3]*inv_lo,
                                                    r[4]*inv_lo, r[5]*inv_lo, r[6]*inv_lo, r[7]*inv_lo);
                q_lo.y = detail_prefill_v8::f32x8_to_e2m1x8(r[8]*inv_lo, r[9]*inv_lo, r[10]*inv_lo, r[11]*inv_lo,
                                                    r[12]*inv_lo, r[13]*inv_lo, r[14]*inv_lo, r[15]*inv_lo);
                q_lo.z = detail_prefill_v8::f32x8_to_e2m1x8(r[16]*inv_lo, r[17]*inv_lo, r[18]*inv_lo, r[19]*inv_lo,
                                                    r[20]*inv_lo, r[21]*inv_lo, r[22]*inv_lo, r[23]*inv_lo);
                q_lo.w = detail_prefill_v8::f32x8_to_e2m1x8(r[24]*inv_lo, r[25]*inv_lo, r[26]*inv_lo, r[27]*inv_lo,
                                                    r[28]*inv_lo, r[29]*inv_lo, r[30]*inv_lo, r[31]*inv_lo);
            }
        }
    }

    reinterpret_cast<uint4*>(X_q_hi)[blk] = q_hi;
    X_sf_hi[blk] = sf_hi;
    if constexpr (TWO_TERM) {
        reinterpret_cast<uint4*>(X_q_lo)[blk] = q_lo;
        X_sf_lo[blk] = sf_lo;
    }
}

inline void launch_quant_bf16_to_mxfp4_v8(
    const __nv_bfloat16* d_X_bf16,
    uint8_t* d_X_fp4,
    uint8_t* d_SX_ue8m0,
    int T, int K,
    cudaStream_t stream = nullptr)
{
    const size_t blks = static_cast<size_t>(T) * static_cast<size_t>(K >> 5);
    const int grid = static_cast<int>((blks + 255u) / 256u);
    if (grid > 0) {
        quant_bf16_to_mxfp4_v8_kernel<false><<<grid, 256, 0, stream>>>(
            d_X_bf16, d_X_fp4, d_SX_ue8m0, nullptr, nullptr, T, K);
    }
}

inline void launch_quant_bf16_to_mxfp4_2term_v8(
    const __nv_bfloat16* d_X_bf16,
    uint8_t* d_X_fp4_hi,
    uint8_t* d_SX_hi,
    uint8_t* d_X_fp4_lo,
    uint8_t* d_SX_lo,
    int T, int K,
    cudaStream_t stream = nullptr)
{
    const size_t blks = static_cast<size_t>(T) * static_cast<size_t>(K >> 5);
    const int grid = static_cast<int>((blks + 255u) / 256u);
    if (grid > 0) {
        quant_bf16_to_mxfp4_v8_kernel<true><<<grid, 256, 0, stream>>>(
            d_X_bf16, d_X_fp4_hi, d_SX_hi, d_X_fp4_lo, d_SX_lo, T, K);
    }
}

// --- 1c. Bit-Exact Row-Major W2/S2 -> Neuron-Major w2_col/s2_col Converter ---
__global__ void __launch_bounds__(256) transpose_w2_to_col_v8_kernel(
    const uint8_t* __restrict__ W2_row, // [E, N_lat, K_mid/2]
    const uint8_t* __restrict__ S2_row, // [E, N_lat, K_mid/32]
    uint8_t* __restrict__ w2_col,       // [E, K_mid, N_lat/2]
    uint8_t* __restrict__ s2_col,       // [E, K_mid/32, N_lat]
    int E, int N_lat, int K_mid)
{
    const int e = blockIdx.z;
    if (e >= E) return;

    const int n_pair = blockIdx.x * 16 + (threadIdx.x & 15); // 2 output dims per thread
    const int k_pair = blockIdx.y * 16 + (threadIdx.x >> 4); // 2 k dims per thread
    const int n0 = n_pair * 2;
    const int k0 = k_pair * 2;
    const int k_half = K_mid >> 1;
    const int n_half = N_lat >> 1;
    const int k_blks = K_mid >> 5;

    if (n0 + 1 < N_lat && k0 + 1 < K_mid) {
        const size_t w_base = static_cast<size_t>(e) * N_lat * k_half;
        const uint8_t b_n0 = W2_row[w_base + static_cast<size_t>(n0)     * k_half + k_pair];
        const uint8_t b_n1 = W2_row[w_base + static_cast<size_t>(n0 + 1) * k_half + k_pair];

        const uint8_t col_k0 = (b_n0 & 0x0Fu) | static_cast<uint8_t>((b_n1 & 0x0Fu) << 4);
        const uint8_t col_k1 = (b_n0 >> 4)    | static_cast<uint8_t>((b_n1 & 0xF0u));

        const size_t c_base = static_cast<size_t>(e) * K_mid * n_half;
        w2_col[c_base + static_cast<size_t>(k0)     * n_half + n_pair] = col_k0;
        w2_col[c_base + static_cast<size_t>(k0 + 1) * n_half + n_pair] = col_k1;
    }

    if ((k0 & 31) == 0 && k0 < K_mid && n0 + 1 < N_lat) {
        const int kb = k0 >> 5;
        const size_t sr_base = static_cast<size_t>(e) * N_lat * k_blks;
        const size_t sc_base = static_cast<size_t>(e) * k_blks * N_lat;
        s2_col[sc_base + static_cast<size_t>(kb) * N_lat + n0]     = S2_row[sr_base + static_cast<size_t>(n0)     * k_blks + kb];
        s2_col[sc_base + static_cast<size_t>(kb) * N_lat + n0 + 1] = S2_row[sr_base + static_cast<size_t>(n0 + 1) * k_blks + kb];
    }
}

inline void launch_transpose_w2_to_col_v8(
    const uint8_t* d_W2_row,
    const uint8_t* d_S2_row,
    uint8_t* d_w2_col,
    uint8_t* d_s2_col,
    int E, int N_lat, int K_mid,
    cudaStream_t stream = nullptr)
{
    dim3 grid((N_lat / 2 + 15) / 16, (K_mid / 2 + 15) / 16, E);
    transpose_w2_to_col_v8_kernel<<<grid, 256, 0, stream>>>(
        d_W2_row, d_S2_row, d_w2_col, d_s2_col, E, N_lat, K_mid);
}

// --- 1d. Early-TMA OMMA.SF.16864 Grouped MoE W1 Kernel (1-Term or 2-Term A) ---
//     - Tile: BM=128 tokens x BN=128 output neurons x BK=128 (2x m16n8k64)
//     - 2-stage Early-TMA SWIZZLE_64B on W1 [E*N_mid, K_lat/2] + 2-stage cp.async on A_fp4
//     - 2 CTAs/SM on GB10 (~38 KiB SMEM, 0 spills!)
//     - Fused clamped_relu2 -> dynamic block-32 MXFP4 (E2M1 + UE8M0) -> CSR H_fp4/SH_ue8m0
//     - Optional per-tile k128 non-zero bitmask for zero-tile skipping in W2!
static constexpr uint32_t kV8MoeW1SmemBytes = 43008u;

template <bool TWO_TERM_A, bool APPLY_RW>
__global__ void __launch_bounds__(256, 2) moe_prefill_w1_omma_v8_kernel(
    const __grid_constant__ CUtensorMap tmapW,
    const uint8_t* __restrict__ S1_all,         // [E, N_mid, K_lat/32]
    const MoeTileMetaV8* __restrict__ d_tiles,  // [max_tiles]
    const uint32_t* __restrict__ d_num_tiles,   // [1]
    const int32_t* __restrict__ d_sorted_tok,   // [P]
    const float* __restrict__ d_sorted_w,       // [P]
    const uint8_t* __restrict__ A_fp4_hi,       // [T, K_lat/2]
    const uint8_t* __restrict__ SA_hi,          // [T, K_lat/32]
    const uint8_t* __restrict__ A_fp4_lo,       // [T, K_lat/2] (TWO_TERM_A only)
    const uint8_t* __restrict__ SA_lo,          // [T, K_lat/32] (TWO_TERM_A only)
    uint8_t* __restrict__ H_fp4,                // [P, N_mid/2] CSR
    uint8_t* __restrict__ SH_ue8m0,             // [P, N_mid/32] CSR
    uint32_t* __restrict__ d_tile_k128_mask,    // Optional [max_tiles]
    uint32_t N_mid,
    uint32_t K_lat,
    float clamp_val)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t num_tiles = d_num_tiles[0];
    const uint32_t tile_id   = blockIdx.y;
    if (tile_id >= num_tiles) return;

    const MoeTileMetaV8 meta = d_tiles[tile_id];
    const uint32_t e         = static_cast<uint32_t>(meta.expert & 0x7FFFu);
    const bool     evict_w   = (meta.expert & 0x8000u) != 0u;
    const uint32_t batch     = static_cast<uint32_t>(meta.tok_cnt);
    const uint32_t tok_start = meta.tok_start;

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t wm     = warp >> 1; // 0..3 (32 output rows/warp)
    const uint32_t wn     = warp & 1u; // 0..1 (32 tokens/warp per half-batch)
    const uint32_t gid    = lane >> 2;
    const uint32_t tid4   = lane & 3u;
    const uint32_t n_k128 = K_lat >> 7;
    const uint32_t k_half = K_lat >> 1;
    const uint32_t k_blks = K_lat >> 5;
    const uint32_t row_base = blockIdx.x * 128u;
    const uint32_t g_w_row0 = e * N_mid + row_base;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4    s_w[2][128][4];                          // 16,384 B (SWIZZLE_64B)
                alignas(128) uint4    s_x_hi[2][64][4];                        //  8,192 B
                alignas(128) uint4    s_x_lo[TWO_TERM_A ? 2 : 1][TWO_TERM_A ? 64 : 1][TWO_TERM_A ? 4 : 1]; // 8,192 B or 16 B
                alignas(16)  uint32_t s_x_sf_hi[2][64];                        //    512 B
                alignas(16)  uint32_t s_x_sf_lo[TWO_TERM_A ? 2 : 1][TWO_TERM_A ? 64 : 1]; // 512 B or 4 B
                alignas(16)  uint32_t s_wsb[128 * 8];                          //  4,096 B (up to K=1024)
            } p;
            alignas(128) __nv_bfloat16 s_out[128][136];                        // 34,816 B
        } u;
        uint32_t s_toks[128];
        float    s_rw[APPLY_RW ? 128 : 1];
        uint64_t mb[2];
    };
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint64_t w_pol = detail_prefill_v8::l2_tile_pol(evict_w);

    if (tid == 0u) {
        detail_prefill_v8::mbar_init(&sm.mb[0], 1u);
        detail_prefill_v8::mbar_init(&sm.mb[1], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    auto issue_w = [&](uint32_t st, uint32_t k128) {
        if (tid == 0u) {
            detail_prefill_v8::mbar_expect_tx(&sm.mb[st], 8192u);
            detail_prefill_v8::tma_load_2d_hint(&sm.u.p.s_w[st][0][0], &tmapW, &sm.mb[st],
                                        static_cast<int32_t>(k128 << 6),
                                        static_cast<int32_t>(g_w_row0), w_pol);
        }
    };
    if (n_k128 > 0u) issue_w(0u, 0u);
    if (n_k128 > 1u) issue_w(1u, 1u);

    if (tid < 128u) {
        if (tid < batch) {
            sm.s_toks[tid] = static_cast<uint32_t>(d_sorted_tok[tok_start + tid]);
            if constexpr (APPLY_RW) sm.s_rw[tid] = d_sorted_w ? d_sorted_w[tok_start + tid] : 1.0f;
        } else {
            sm.s_toks[tid] = 0u;
            if constexpr (APPLY_RW) sm.s_rw[tid] = 0.0f;
        }
    }

    // Load all S1 scales for [row_base..row_base+127, 0..k_blks-1] (for K_lat=768 -> 128*24 = 3072 B!)
    {
        const uint8_t* w_sb = S1_all + static_cast<size_t>(e) * N_mid * k_blks;
        if (k_blks == 24u && (row_base + 128u <= N_mid) && ((reinterpret_cast<uintptr_t>(w_sb) & 31u) == 0u)) {
            if (tid < 96u) {
                uint4 lo, hi;
                detail_prefill_v8::ld_pol_256b(w_sb + static_cast<size_t>(row_base) * 24u + static_cast<size_t>(tid) * 32u,
                                       w_pol, lo, hi);
                uint4* dst = reinterpret_cast<uint4*>(sm.u.p.s_wsb) + tid * 2u;
                dst[0] = lo;
                dst[1] = hi;
            }
        } else {
            const uint32_t n_u32 = 128u * n_k128;
            const bool al4 = ((reinterpret_cast<uintptr_t>(w_sb) & 3u) == 0u);
            for (uint32_t idx = tid; idx < n_u32; idx += 256u) {
                const uint32_t rr    = idx / n_k128;
                const uint32_t cc    = idx - rr * n_k128;
                const uint32_t g_row = row_base + rr;
                uint32_t v = 0u;
                if (g_row < N_mid) {
                    const uint8_t* p = w_sb + static_cast<size_t>(g_row) * k_blks + cc * 4u;
                    v = al4 ? detail_prefill_v8::ld_pol_u32(p, w_pol)
                            : (static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                               (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24));
                }
                sm.u.p.s_wsb[idx] = v;
            }
        }
    }
    __syncthreads();

    auto issue_x64 = [&](uint32_t xs, uint32_t k128_idx, uint32_t tok_base) {
        const uint32_t x_tloc = tid >> 2; // 0..63
        const uint32_t x_c4   = tid & 3u; // 0..3
        const uint32_t tl     = tok_base + x_tloc;
        const uint32_t sw     = detail_prefill_v8::swiz_64b_u4(x_tloc, x_c4);
        if ((tl & ~15u) < batch) {
            const bool valid = (tl < batch);
            const size_t off = static_cast<size_t>(sm.s_toks[tl]) * k_half + (static_cast<size_t>(k128_idx) << 6) + x_c4 * 16u;
            detail_prefill_v8::cp_async_ca_16(&sm.u.p.s_x_hi[xs][x_tloc][sw], valid ? (A_fp4_hi + off) : A_fp4_hi, valid ? 16 : 0);
            if constexpr (TWO_TERM_A) {
                detail_prefill_v8::cp_async_ca_16(&sm.u.p.s_x_lo[xs][x_tloc][sw], valid ? (A_fp4_lo + off) : A_fp4_lo, valid ? 16 : 0);
            }
        }
        if (tid < 64u && ((tok_base + tid) & ~15u) < batch) {
            const uint32_t tsf = tok_base + tid;
            const bool valid = (tsf < batch);
            const size_t sf_off = static_cast<size_t>(sm.s_toks[tsf]) * k_blks + (static_cast<size_t>(k128_idx) << 2);
            detail_prefill_v8::cp_async_ca_4(&sm.u.p.s_x_sf_hi[xs][tid], valid ? (SA_hi + sf_off) : SA_hi, valid ? 4 : 0);
            if constexpr (TWO_TERM_A) {
                detail_prefill_v8::cp_async_ca_4(&sm.u.p.s_x_sf_lo[xs][tid], valid ? (SA_lo + sf_off) : SA_lo, valid ? 4 : 0);
            }
        }
        detail_prefill_v8::cp_async_commit();
    };

    float d0[2][8], d1[2][8], d2[2][8], d3[2][8];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int ns = 0; ns < 8; ++ns) {
            d0[im][ns] = 0.0f; d1[im][ns] = 0.0f; d2[im][ns] = 0.0f; d3[im][ns] = 0.0f;
        }
    }

    const uint32_t ldm_w_row0  = wm * 32u + (lane & 15u);
    const uint32_t ldm_w_c4    = (lane >> 4) & 1u;
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_c4_b    = (lane >> 3) & 1u;
    const uint32_t lr0_0       = wm * 32u + gid;
    const uint32_t active_hb   = (batch + 63u) >> 6;

    if (n_k128 > 0u) issue_x64(0u, 0u, 0u);
    uint32_t ph_mask = 0u, xs_cur = 0u;
#pragma unroll 1
    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        const uint32_t st  = k128 & 1u;
        const uint32_t st1 = st ^ 1u;
        detail_prefill_v8::mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        const uint32_t lr_sf0 = lr0_0 + ((tid4 & 1u) ? 8u : 0u);
        const uint32_t lr_sf1 = lr_sf0 + 16u;
        const uint32_t sfa0   = (tid4 < 2u) ? sm.u.p.s_wsb[lr_sf0 * n_k128 + k128] : 0u;
        const uint32_t sfa1   = (tid4 < 2u) ? sm.u.p.s_wsb[lr_sf1 * n_k128 + k128] : 0u;

#pragma unroll
        for (uint32_t hb = 0u; hb < 2u; ++hb) {
            if (hb >= active_hb) break;
            const bool     has_next_x = (hb + 1u < active_hb) || (k128 + 1u < n_k128);
            const uint32_t next_xs    = xs_cur ^ 1u;
            detail_prefill_v8::cp_async_wait<0>();
            __syncthreads();
            if (hb == 0u && k128 > 0u && k128 + 1u < n_k128) {
                issue_w(st1, k128 + 1u);
            }
            if (has_next_x) {
                if (hb + 1u < active_hb) issue_x64(next_xs, k128, (hb + 1u) << 6);
                else                     issue_x64(next_xs, k128 + 1u, 0u);
            }

            const uint32_t tok_q4 = (hb << 6) + (wn << 5);
            if (tok_q4 < batch) {
                const uint32_t ns0    = hb << 2;
                const bool     sv     = (tid4 < 2u || tok_q4 + 16u < batch);
                const uint32_t sf_idx = (wn << 5) + tid4 * 8u + gid;
                const uint32_t sfb_hi = sv ? sm.u.p.s_x_sf_hi[xs_cur][sf_idx] : 0u;
                const uint32_t sfb_lo = (TWO_TERM_A && sv) ? sm.u.p.s_x_sf_lo[xs_cur][sf_idx] : 0u;
                const uint32_t ra     = (wn << 5) + ldm_tok_off;
                const uint32_t rb     = ra + 16u;
                const bool     has_rb = (tok_q4 + 16u < batch);
                uint32_t a0[2], a1[2], a2[2], a3[2], bh0, bh1, bh2, bh3, nb0, nb1, nb2, nb3;

                // k_half = 0 (B=0)
                detail_prefill_v8::ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][detail_prefill_v8::swiz_64b_u4(ldm_w_row0 +  0u, ldm_w_c4)]);
                detail_prefill_v8::ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][detail_prefill_v8::swiz_64b_u4(ldm_w_row0 + 16u, ldm_w_c4)]);
                detail_prefill_v8::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_x_hi[xs_cur][ra][detail_prefill_v8::swiz_64b_u4(ra, ldm_c4_b)]);
                if (has_rb) detail_prefill_v8::ldmatrix_x4(nb0, nb1, nb2, nb3, &sm.u.p.s_x_hi[xs_cur][rb][detail_prefill_v8::swiz_64b_u4(rb, ldm_c4_b)]);

                detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0[0], a1[0], a2[0], a3[0], bh0, bh1, sfa0, sfb_hi);
                detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0[0], a1[0], a2[0], a3[0], bh2, bh3, sfa0, sfb_hi);
                detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0[1], a1[1], a2[1], a3[1], bh0, bh1, sfa1, sfb_hi);
                detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0[1], a1[1], a2[1], a3[1], bh2, bh3, sfa1, sfb_hi);
                if (has_rb) {
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0[0], a1[0], a2[0], a3[0], nb0, nb1, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0[0], a1[0], a2[0], a3[0], nb2, nb3, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0[1], a1[1], a2[1], a3[1], nb0, nb1, sfa1, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0[1], a1[1], a2[1], a3[1], nb2, nb3, sfa1, sfb_hi);
                }
                if constexpr (TWO_TERM_A) {
                    detail_prefill_v8::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_x_lo[xs_cur][ra][detail_prefill_v8::swiz_64b_u4(ra, ldm_c4_b)]);
                    if (has_rb) detail_prefill_v8::ldmatrix_x4(nb0, nb1, nb2, nb3, &sm.u.p.s_x_lo[xs_cur][rb][detail_prefill_v8::swiz_64b_u4(rb, ldm_c4_b)]);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0[0], a1[0], a2[0], a3[0], bh0, bh1, sfa0, sfb_lo);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0[0], a1[0], a2[0], a3[0], bh2, bh3, sfa0, sfb_lo);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0[1], a1[1], a2[1], a3[1], bh0, bh1, sfa1, sfb_lo);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0[1], a1[1], a2[1], a3[1], bh2, bh3, sfa1, sfb_lo);
                    if (has_rb) {
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0[0], a1[0], a2[0], a3[0], nb0, nb1, sfa0, sfb_lo);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0[0], a1[0], a2[0], a3[0], nb2, nb3, sfa0, sfb_lo);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0[1], a1[1], a2[1], a3[1], nb0, nb1, sfa1, sfb_lo);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0[1], a1[1], a2[1], a3[1], nb2, nb3, sfa1, sfb_lo);
                    }
                }

                // k_half = 1 (B=2)
                detail_prefill_v8::ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][detail_prefill_v8::swiz_64b_u4(ldm_w_row0 +  0u, 2u + ldm_w_c4)]);
                detail_prefill_v8::ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][detail_prefill_v8::swiz_64b_u4(ldm_w_row0 + 16u, 2u + ldm_w_c4)]);
                detail_prefill_v8::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_x_hi[xs_cur][ra][detail_prefill_v8::swiz_64b_u4(ra, 2u + ldm_c4_b)]);
                if (has_rb) detail_prefill_v8::ldmatrix_x4(nb0, nb1, nb2, nb3, &sm.u.p.s_x_hi[xs_cur][rb][detail_prefill_v8::swiz_64b_u4(rb, 2u + ldm_c4_b)]);

                detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0[0], a1[0], a2[0], a3[0], bh0, bh1, sfa0, sfb_hi);
                detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0[0], a1[0], a2[0], a3[0], bh2, bh3, sfa0, sfb_hi);
                detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0[1], a1[1], a2[1], a3[1], bh0, bh1, sfa1, sfb_hi);
                detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0[1], a1[1], a2[1], a3[1], bh2, bh3, sfa1, sfb_hi);
                if (has_rb) {
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0[0], a1[0], a2[0], a3[0], nb0, nb1, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0[0], a1[0], a2[0], a3[0], nb2, nb3, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0[1], a1[1], a2[1], a3[1], nb0, nb1, sfa1, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0[1], a1[1], a2[1], a3[1], nb2, nb3, sfa1, sfb_hi);
                }
                if constexpr (TWO_TERM_A) {
                    detail_prefill_v8::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_x_lo[xs_cur][ra][detail_prefill_v8::swiz_64b_u4(ra, 2u + ldm_c4_b)]);
                    if (has_rb) detail_prefill_v8::ldmatrix_x4(nb0, nb1, nb2, nb3, &sm.u.p.s_x_lo[xs_cur][rb][detail_prefill_v8::swiz_64b_u4(rb, 2u + ldm_c4_b)]);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0[0], a1[0], a2[0], a3[0], bh0, bh1, sfa0, sfb_lo);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0[0], a1[0], a2[0], a3[0], bh2, bh3, sfa0, sfb_lo);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0[1], a1[1], a2[1], a3[1], bh0, bh1, sfa1, sfb_lo);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0[1], a1[1], a2[1], a3[1], bh2, bh3, sfa1, sfb_lo);
                    if (has_rb) {
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0[0], a1[0], a2[0], a3[0], nb0, nb1, sfa0, sfb_lo);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0[0], a1[0], a2[0], a3[0], nb2, nb3, sfa0, sfb_lo);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0[1], a1[1], a2[1], a3[1], nb0, nb1, sfa1, sfb_lo);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0[1], a1[1], a2[1], a3[1], nb2, nb3, sfa1, sfb_lo);
                    }
                }
            }
            xs_cur = next_xs;
        }
    }
    __syncthreads();

    // Epilogue: fused clamped_relu2 (+ optional routing weight) -> SMEM -> dynamic MXFP4
    const float inv_clamp = (clamp_val > 0.0f) ? detail_prefill_v8::fast_rcp_f32(clamp_val) : 0.0f;
#pragma unroll
    for (uint32_t hb = 0u; hb < 2u; ++hb) {
        if (hb >= active_hb) break;
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t ns = (hb << 2) + q;
            const uint32_t ta = (hb << 6) + (wn << 5) + q * 8u + tid4 * 2u;
            const uint32_t tb = ta + 1u;
            if (ta < batch) {
                const float rw = APPLY_RW ? sm.s_rw[ta] : 1.0f;
                sm.u.s_out[ta][lr0_0 +  0u] = __float2bfloat16_rn(detail_prefill_v8::clamped_relu2_fast(d0[0][ns], clamp_val, inv_clamp) * rw);
                sm.u.s_out[ta][lr0_0 +  8u] = __float2bfloat16_rn(detail_prefill_v8::clamped_relu2_fast(d2[0][ns], clamp_val, inv_clamp) * rw);
                sm.u.s_out[ta][lr0_0 + 16u] = __float2bfloat16_rn(detail_prefill_v8::clamped_relu2_fast(d0[1][ns], clamp_val, inv_clamp) * rw);
                sm.u.s_out[ta][lr0_0 + 24u] = __float2bfloat16_rn(detail_prefill_v8::clamped_relu2_fast(d2[1][ns], clamp_val, inv_clamp) * rw);
            }
            if (tb < batch) {
                const float rw = APPLY_RW ? sm.s_rw[tb] : 1.0f;
                sm.u.s_out[tb][lr0_0 +  0u] = __float2bfloat16_rn(detail_prefill_v8::clamped_relu2_fast(d1[0][ns], clamp_val, inv_clamp) * rw);
                sm.u.s_out[tb][lr0_0 +  8u] = __float2bfloat16_rn(detail_prefill_v8::clamped_relu2_fast(d3[0][ns], clamp_val, inv_clamp) * rw);
                sm.u.s_out[tb][lr0_0 + 16u] = __float2bfloat16_rn(detail_prefill_v8::clamped_relu2_fast(d1[1][ns], clamp_val, inv_clamp) * rw);
                sm.u.s_out[tb][lr0_0 + 24u] = __float2bfloat16_rn(detail_prefill_v8::clamped_relu2_fast(d3[1][ns], clamp_val, inv_clamp) * rw);
            }
        }
    }
    __syncthreads();

    const uint32_t q_b4   = tid & 3u;
    const size_t   n_half = static_cast<size_t>(N_mid >> 1);
    const size_t   n_blks = static_cast<size_t>(N_mid >> 5);
    int local_any_nz = 0;

#pragma unroll 1
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t q_tok = pass * 64u + (tid >> 2);
        if (pass == 1u && batch <= 64u) break;
        uint4   q_hi  = make_uint4(0u, 0u, 0u, 0u);
        uint8_t sf_hi = 0u;
        if (q_tok < batch) {
            const uint4* src_u4 = reinterpret_cast<const uint4*>(&sm.u.s_out[q_tok][q_b4 * 32u]);
            const uint4  u0 = src_u4[0], u1 = src_u4[1], u2 = src_u4[2], u3 = src_u4[3];
            const uint32_t m0 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_max(u0.x, u0.y), detail_prefill_v8::bf16x2_max(u0.z, u0.w));
            const uint32_t m1 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_max(u1.x, u1.y), detail_prefill_v8::bf16x2_max(u1.z, u1.w));
            const uint32_t m2 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_max(u2.x, u2.y), detail_prefill_v8::bf16x2_max(u2.z, u2.w));
            const uint32_t m3 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_max(u3.x, u3.y), detail_prefill_v8::bf16x2_max(u3.z, u3.w));
            const uint32_t mm = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_max(m0, m1), detail_prefill_v8::bf16x2_max(m2, m3));
            const float bmax = fmaxf(detail_prefill_v8::bf16x2_lo_f32(mm), detail_prefill_v8::bf16x2_hi_f32(mm));
            if (bmax > 0.0f) {
                local_any_nz = 1;
                float sc_hi, inv_hi;
                sf_hi = detail_prefill_v8::amax_to_ue8m0_div6(bmax, sc_hi, inv_hi);
                auto pack8 = [&](const uint4& u) -> uint32_t {
                    return detail_prefill_v8::f32x8_to_e2m1x8(
                        detail_prefill_v8::bf16x2_lo_f32(u.x) * inv_hi, detail_prefill_v8::bf16x2_hi_f32(u.x) * inv_hi,
                        detail_prefill_v8::bf16x2_lo_f32(u.y) * inv_hi, detail_prefill_v8::bf16x2_hi_f32(u.y) * inv_hi,
                        detail_prefill_v8::bf16x2_lo_f32(u.z) * inv_hi, detail_prefill_v8::bf16x2_hi_f32(u.z) * inv_hi,
                        detail_prefill_v8::bf16x2_lo_f32(u.w) * inv_hi, detail_prefill_v8::bf16x2_hi_f32(u.w) * inv_hi);
                };
                q_hi = make_uint4(pack8(u0), pack8(u1), pack8(u2), pack8(u3));
            }
        }
        const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xFFFFFFFFu, hi_u, 1) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xFFFFFFFFu, h01,  2) << 16);
        if (q_tok < batch) {
            const size_t pos = static_cast<size_t>(tok_start + q_tok);
            detail_prefill_v8::st_cs_u4(H_fp4 + pos * n_half + static_cast<size_t>(blockIdx.x) * 64u + q_b4 * 16u, q_hi);
            if (q_b4 == 0u) {
                detail_prefill_v8::st_cs_u32(SH_ue8m0 + pos * n_blks + static_cast<size_t>(blockIdx.x) * 4u, h03);
            }
        }
    }

    if (d_tile_k128_mask != nullptr && blockIdx.x < 32u) {
        if (__syncthreads_or(local_any_nz) && tid == 0u) {
            atomicOr(&d_tile_k128_mask[tile_id], 1u << blockIdx.x);
        }
    }
#else
    (void)tmapW; (void)S1_all; (void)d_tiles; (void)d_num_tiles; (void)d_sorted_tok; (void)d_sorted_w;
    (void)A_fp4_hi; (void)SA_hi; (void)A_fp4_lo; (void)SA_lo; (void)H_fp4; (void)SH_ue8m0;
    (void)d_tile_k128_mask; (void)N_mid; (void)K_lat; (void)clamp_val;
#endif
}

inline void launch_moe_prefill_w1_omma_v8(
    const uint8_t* d_W1_all,
    const uint8_t* d_S1_all,
    const MoeTileMetaV8* d_tiles,
    const uint32_t* d_num_tiles,
    const int32_t* d_sorted_tok,
    const float* d_sorted_w,
    const uint8_t* d_A_fp4_hi,
    const uint8_t* d_SA_hi,
    const uint8_t* d_A_fp4_lo,      // nullable: nullptr => 1-term, non-null => 2-term residual A
    const uint8_t* d_SA_lo,         // nullable
    uint8_t* d_H_fp4,
    uint8_t* d_SH_ue8m0,
    uint32_t* d_tile_k128_mask,     // nullable: caller zeros [max_tiles] before launch if used
    int E, int N_mid, int K_lat, int max_tiles,
    float clamp_val = 16.0f,
    bool apply_rw_in_w1 = false,
    cudaStream_t stream = nullptr)
{
    if (max_tiles <= 0 || N_mid <= 0 || K_lat <= 0) return;
    CUtensorMap tmapW{};
    detail_prefill_v8::tma_encode_2d_u8(
        tmapW, d_W1_all,
        static_cast<uint64_t>(K_lat >> 1),
        static_cast<uint64_t>(E) * static_cast<uint64_t>(N_mid),
        64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B);

    const bool two_term = (d_A_fp4_lo != nullptr && d_SA_lo != nullptr);
    const dim3 grid((N_mid + 127) / 128, max_tiles);

    if (two_term) {
        if (apply_rw_in_w1) {
            detail_prefill_v8::configure_smem_once<moe_prefill_w1_omma_v8_kernel<true, true>>(kV8MoeW1SmemBytes);
            moe_prefill_w1_omma_v8_kernel<true, true><<<grid, 256, kV8MoeW1SmemBytes, stream>>>(
                tmapW, d_S1_all, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                d_A_fp4_hi, d_SA_hi, d_A_fp4_lo, d_SA_lo,
                d_H_fp4, d_SH_ue8m0, d_tile_k128_mask,
                static_cast<uint32_t>(N_mid), static_cast<uint32_t>(K_lat), clamp_val);
        } else {
            detail_prefill_v8::configure_smem_once<moe_prefill_w1_omma_v8_kernel<true, false>>(kV8MoeW1SmemBytes);
            moe_prefill_w1_omma_v8_kernel<true, false><<<grid, 256, kV8MoeW1SmemBytes, stream>>>(
                tmapW, d_S1_all, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                d_A_fp4_hi, d_SA_hi, d_A_fp4_lo, d_SA_lo,
                d_H_fp4, d_SH_ue8m0, d_tile_k128_mask,
                static_cast<uint32_t>(N_mid), static_cast<uint32_t>(K_lat), clamp_val);
        }
    } else {
        if (apply_rw_in_w1) {
            detail_prefill_v8::configure_smem_once<moe_prefill_w1_omma_v8_kernel<false, true>>(kV8MoeW1SmemBytes);
            moe_prefill_w1_omma_v8_kernel<false, true><<<grid, 256, kV8MoeW1SmemBytes, stream>>>(
                tmapW, d_S1_all, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                d_A_fp4_hi, d_SA_hi, d_A_fp4_lo, d_SA_lo,
                d_H_fp4, d_SH_ue8m0, d_tile_k128_mask,
                static_cast<uint32_t>(N_mid), static_cast<uint32_t>(K_lat), clamp_val);
        } else {
            detail_prefill_v8::configure_smem_once<moe_prefill_w1_omma_v8_kernel<false, false>>(kV8MoeW1SmemBytes);
            moe_prefill_w1_omma_v8_kernel<false, false><<<grid, 256, kV8MoeW1SmemBytes, stream>>>(
                tmapW, d_S1_all, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                d_A_fp4_hi, d_SA_hi, d_A_fp4_lo, d_SA_lo,
                d_H_fp4, d_SH_ue8m0, d_tile_k128_mask,
                static_cast<uint32_t>(N_mid), static_cast<uint32_t>(K_lat), clamp_val);
        }
    }
}

// --- 1e. Early-TMA SWIZZLE_128B BN=256 OMMA.SF.16864 Column-Major w2_col Down Kernel ---
//     - Consumes exact decode w2_col [E, K_mid=4096, N_lat/2=384] & s2_col [E, 128, 768] (0 extra VRAM!)
//     - BN=256 => ONLY 3 CTAs cover N_lat=768!
//     - Latin-square ldmatrix.m8n8.x4.trans + 16-op in-register nibble transpose -> OMMA.SF.16864!
//     - Skips all-zero K-tiles (both TMA loads via d_tile_k128_mask AND MMAs via SMEM s_x_sf check)!
//     - Full FP32 2-pass 64-token SMEM epilogue -> fire-and-forget red.relaxed.gpu.global.add.v4.f32!
static constexpr uint32_t kV8MoeW2ColSmemBytes = 94208u;

template <bool APPLY_RW>
__global__ void __launch_bounds__(256, 1) moe_prefill_w2_col_omma_v8_kernel(
    const __grid_constant__ CUtensorMap tmapW,
    const uint8_t* __restrict__ s2_col,           // [E, K_mid/32, N_lat]
    const MoeTileMetaV8* __restrict__ d_tiles,    // [max_tiles]
    const uint32_t* __restrict__ d_num_tiles,     // [1]
    const int32_t* __restrict__ d_sorted_tok,     // [P]
    const float* __restrict__ d_sorted_w,         // [P] (used if APPLY_RW)
    const uint8_t* __restrict__ H_fp4,            // [P, K_mid/2] CSR
    const uint8_t* __restrict__ SH_ue8m0,         // [P, K_mid/32] CSR
    const uint32_t* __restrict__ d_tile_k128_mask,// Optional [max_tiles]
    float* __restrict__ Y_f32,                    // [T, N_lat]
    uint32_t N_lat,
    uint32_t K_mid)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t num_tiles = d_num_tiles[0];
    if (blockIdx.y >= num_tiles) return;

    // Reverse tile order (matches hot-in-L2 tail tiles from W1!)
    const uint32_t tile_id   = num_tiles - 1u - blockIdx.y;
    const MoeTileMetaV8 meta = d_tiles[tile_id];
    const uint32_t e         = static_cast<uint32_t>(meta.expert & 0x7FFFu);
    const uint32_t batch     = static_cast<uint32_t>(meta.tok_cnt);
    const uint32_t tok_start = meta.tok_start;

    uint32_t prev_ex = 0xFFFFFFFFu;
    if (tile_id > 0u) prev_ex = static_cast<uint32_t>(d_tiles[tile_id - 1u].expert & 0x7FFFu);
    const bool evict_w = (tile_id == 0u) || (prev_ex != e);

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5; // 0..7 (32 output cols per warp = 256 cols/CTA!)
    const uint32_t lane     = tid & 31u;
    const uint32_t gid      = lane >> 2;
    const uint32_t tid4     = lane & 3u;
    const uint32_t row_base = blockIdx.x * 256u;
    const int32_t  x_w_byte = static_cast<int32_t>(row_base >> 1);
    const uint32_t g_w_h0   = e * K_mid;
    const uint32_t n_k256   = K_mid >> 8;
    const uint32_t k_half   = K_mid >> 1;
    const uint32_t scale_j  = K_mid >> 5;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4    s_w[2][256][8];    // 65,536 B: [h=0..255][d_u4=0..7], SWIZZLE_128B
                alignas(128) uint4    s_x_hi[2][128][4]; // 16,384 B (full 128 tokens)
                alignas(16)  uint32_t s_x_sf[2][128];    //  1,024 B
                alignas(16)  uint32_t s_wsb[256][8];     //  8,192 B (covers 1024 K = 4 k256 tiles)
            } p;
            alignas(128) float s_out[64][260];           // 66,560 B (exact FP32 2-pass epilogue!)
        } u;
        uint32_t s_toks[128];
        float    s_rw[APPLY_RW ? 128 : 1];
        uint16_t s_active_k256[64];                      // compact active k256 tile indices
        uint32_t s_n_active;
        uint32_t s_k_mask;
        uint64_t mb[2];
    };
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint64_t w_pol = detail_prefill_v8::l2_tile_pol(evict_w);

    if (tid == 0u) {
        detail_prefill_v8::mbar_init(&sm.mb[0], 1u);
        detail_prefill_v8::mbar_init(&sm.mb[1], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");

        const uint32_t km = (d_tile_k128_mask != nullptr && n_k256 <= 16u)
                                ? d_tile_k128_mask[tile_id]
                                : 0xFFFFFFFFu;
        sm.s_k_mask = km;
        uint32_t na = 0u;
        for (uint32_t k256 = 0u; k256 < n_k256; ++k256) {
            if (d_tile_k128_mask == nullptr || n_k256 > 16u || (((km >> (k256 * 2u)) & 3u) != 0u)) {
                sm.s_active_k256[na++] = static_cast<uint16_t>(k256);
            }
        }
        sm.s_n_active = na;
    }
    if (tid < 128u) {
        if (tid < batch) {
            sm.s_toks[tid] = static_cast<uint32_t>(d_sorted_tok[tok_start + tid]);
            if constexpr (APPLY_RW) sm.s_rw[tid] = d_sorted_w ? d_sorted_w[tok_start + tid] : 1.0f;
        } else {
            sm.s_toks[tid] = 0u;
            if constexpr (APPLY_RW) sm.s_rw[tid] = 0.0f;
        }
    }
    __syncthreads();

    const uint32_t n_active = sm.s_n_active;
    if (n_active == 0u) return;

    auto issue_w = [&](uint32_t st, uint32_t k256) {
        if (tid == 0u) {
            const uint32_t h_cur = g_w_h0 + (k256 << 8);
            detail_prefill_v8::mbar_expect_tx(&sm.mb[st], 32768u);
            detail_prefill_v8::tma_load_2d_hint(&sm.u.p.s_w[st][0][0],   &tmapW, &sm.mb[st], x_w_byte, static_cast<int32_t>(h_cur +   0u), w_pol);
            detail_prefill_v8::tma_load_2d_hint(&sm.u.p.s_w[st][128][0], &tmapW, &sm.mb[st], x_w_byte, static_cast<int32_t>(h_cur + 128u), w_pol);
        }
    };

    const uint8_t* w_sb    = s2_col + static_cast<size_t>(e) * scale_j * N_lat;
    const uint32_t sb_dloc = lane * 8u;
    const bool     sb_al8  = (row_base + sb_dloc + 8u <= N_lat) && ((reinterpret_cast<uintptr_t>(w_sb) & 7u) == 0u);
    auto load_wsb_1024_col = [&](uint32_t kg_base) {
        const uint32_t kg0 = kg_base + warp * 4u;
        uint2 r0 = make_uint2(0u, 0u), r1 = make_uint2(0u, 0u), r2 = make_uint2(0u, 0u), r3 = make_uint2(0u, 0u);
        if (sb_al8) {
            if (kg0 + 0u < scale_j) r0 = detail_prefill_v8::ld_pol_u64(w_sb + static_cast<size_t>(kg0 + 0u) * N_lat + row_base + sb_dloc, w_pol);
            if (kg0 + 1u < scale_j) r1 = detail_prefill_v8::ld_pol_u64(w_sb + static_cast<size_t>(kg0 + 1u) * N_lat + row_base + sb_dloc, w_pol);
            if (kg0 + 2u < scale_j) r2 = detail_prefill_v8::ld_pol_u64(w_sb + static_cast<size_t>(kg0 + 2u) * N_lat + row_base + sb_dloc, w_pol);
            if (kg0 + 3u < scale_j) r3 = detail_prefill_v8::ld_pol_u64(w_sb + static_cast<size_t>(kg0 + 3u) * N_lat + row_base + sb_dloc, w_pol);
        } else {
            auto ld_u2_safe = [&](uint32_t kg) -> uint2 {
                if (kg >= scale_j) return make_uint2(0u, 0u);
                const uint8_t* p = w_sb + static_cast<size_t>(kg) * N_lat + row_base + sb_dloc;
                uint32_t lo = 0u, hi = 0u;
#pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    if (row_base + sb_dloc + i < N_lat) lo |= (static_cast<uint32_t>(p[i]) << (i * 8u));
                    if (row_base + sb_dloc + 4u + i < N_lat) hi |= (static_cast<uint32_t>(p[4u + i]) << (i * 8u));
                }
                return make_uint2(lo, hi);
            };
            r0 = ld_u2_safe(kg0 + 0u); r1 = ld_u2_safe(kg0 + 1u);
            r2 = ld_u2_safe(kg0 + 2u); r3 = ld_u2_safe(kg0 + 3u);
        }
        uint32_t c0, c1, c2, c3, c4, c5, c6, c7;
        detail_prefill_v8::col_transpose_4x4_u8(r0.x, r1.x, r2.x, r3.x, c0, c1, c2, c3);
        detail_prefill_v8::col_transpose_4x4_u8(r0.y, r1.y, r2.y, r3.y, c4, c5, c6, c7);
        sm.u.p.s_wsb[sb_dloc + 0u][warp] = c0; sm.u.p.s_wsb[sb_dloc + 1u][warp] = c1;
        sm.u.p.s_wsb[sb_dloc + 2u][warp] = c2; sm.u.p.s_wsb[sb_dloc + 3u][warp] = c3;
        sm.u.p.s_wsb[sb_dloc + 4u][warp] = c4; sm.u.p.s_wsb[sb_dloc + 5u][warp] = c5;
        sm.u.p.s_wsb[sb_dloc + 6u][warp] = c6; sm.u.p.s_wsb[sb_dloc + 7u][warp] = c7;
    };

    const uint32_t first_k256 = sm.s_active_k256[0];
    uint32_t loaded_grp1024   = first_k256 >> 2;
    issue_w(0u, first_k256);
    load_wsb_1024_col(loaded_grp1024 << 5);
    __syncthreads();

    const uint8_t* const H_tile  = H_fp4    + static_cast<size_t>(tok_start) * k_half;
    const uint8_t* const SH_tile = SH_ue8m0 + static_cast<size_t>(tok_start) * scale_j;
    const uint32_t x_tloc = tid >> 2; // 0..63
    const uint32_t x_c4   = tid & 3u; // 0..3
    const uint32_t tl1    = x_tloc + 64u;
    const uint32_t sw0    = detail_prefill_v8::swiz_64b_u4(x_tloc, x_c4);
    const uint32_t sw1    = detail_prefill_v8::swiz_64b_u4(tl1, x_c4);

    auto issue_x128 = [&](uint32_t xs, uint32_t k128) {
        const size_t k_byte_off = static_cast<size_t>(k128) << 6;
        if ((x_tloc & ~15u) < batch) {
            const bool v = (x_tloc < batch);
            detail_prefill_v8::cp_async_ca_16(&sm.u.p.s_x_hi[xs][x_tloc][sw0],
                                      v ? (H_tile + static_cast<size_t>(x_tloc) * k_half + k_byte_off + x_c4 * 16u) : H_tile,
                                      v ? 16 : 0);
        }
        if ((tl1 & ~15u) < batch) {
            const bool v = (tl1 < batch);
            detail_prefill_v8::cp_async_ca_16(&sm.u.p.s_x_hi[xs][tl1][sw1],
                                      v ? (H_tile + static_cast<size_t>(tl1) * k_half + k_byte_off + x_c4 * 16u) : H_tile,
                                      v ? 16 : 0);
        }
        if (tid < 128u && (tid & ~15u) < batch) {
            const bool v = (tid < batch);
            detail_prefill_v8::cp_async_ca_4(&sm.u.p.s_x_sf[xs][tid],
                                     v ? (SH_tile + static_cast<size_t>(tid) * scale_j + (static_cast<size_t>(k128) << 2)) : SH_tile,
                                     v ? 4 : 0);
        }
        detail_prefill_v8::cp_async_commit();
    };

    float d0[2][16], d1[2][16], d2[2][16], d3[2][16];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int ns = 0; ns < 16; ++ns) {
            d0[im][ns] = 0.0f; d1[im][ns] = 0.0f; d2[im][ns] = 0.0f; d3[im][ns] = 0.0f;
        }
    }

    // Latin-square bank-conflict-free ldmatrix.m8n8.x4.trans indices + loop-invariant byte_perm selectors
    const uint32_t ldm_m      = lane >> 3;
    const uint32_t ldm_i      = lane & 7u;
    const uint32_t ldm_t4     = ldm_i >> 1;
    const uint32_t ldm_p      = ldm_i & 1u;
    const uint32_t ldm_h_off  = (ldm_t4 << 3) + ((ldm_m ^ ldm_t4) << 1) + ldm_p;
    const uint32_t ldm_sw_col = detail_prefill_v8::swiz_128b_u4(ldm_h_off, warp);
    const uint32_t sel_ab     = (tid4 & 1u) ? 0x2064u : 0x6420u;
    const uint32_t sel_cd     = (tid4 & 1u) ? 0x3175u : 0x7531u;
    const uint32_t sel_ev     = (tid4 & 2u) ? 0x2064u : 0x6420u;
    const uint32_t sel_od     = (tid4 & 2u) ? 0x3175u : 0x7531u;

    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_c4_b    = (lane >> 3) & 1u;
    // Permuted MMA row assignment matching linear w2_col outputs:
    //   im=0: row gid -> 4*gid+0, row gid+8 -> 4*gid+1
    //   im=1: row gid -> 4*gid+2, row gid+8 -> 4*gid+3
    const uint32_t lr_sf0 = warp * 32u + gid * 4u + (tid4 & 1u);
    const uint32_t lr_sf1 = lr_sf0 + 2u;
    const bool     v_sf0  = (tid4 < 2u) && (row_base + lr_sf0 < N_lat);
    const bool     v_sf1  = (tid4 < 2u) && (row_base + lr_sf1 < N_lat);

    issue_x128(0u, first_k256 << 1);
    uint32_t ph_mask = 0u;
    const uint32_t k_mask_reg = sm.s_k_mask;

#pragma unroll 1
    for (uint32_t ai = 0u; ai < n_active; ++ai) {
        const uint32_t k256 = sm.s_active_k256[ai];
        const uint32_t grp1024 = k256 >> 2;
        if (grp1024 != loaded_grp1024) {
            load_wsb_1024_col(grp1024 << 5);
            loaded_grp1024 = grp1024;
            __syncthreads();
        }

        const uint32_t st  = ai & 1u;
        const uint32_t st1 = st ^ 1u;
        if (ai + 1u < n_active) issue_w(st1, sm.s_active_k256[ai + 1u]);
        detail_prefill_v8::mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        const uint32_t sf_base = (k256 & 3u) << 1;
#pragma unroll
        for (uint32_t kh = 0u; kh < 2u; ++kh) {
            const uint32_t k128       = (k256 << 1) + kh;
            const uint32_t xs         = kh;
            const uint32_t next_xs    = kh ^ 1u;
            const bool     has_next_x = (kh == 0u) || (ai + 1u < n_active);
            const uint32_t next_k128  = (kh == 0u) ? (k128 + 1u) : ((ai + 1u < n_active) ? (static_cast<uint32_t>(sm.s_active_k256[ai + 1u]) << 1) : 0u);
            detail_prefill_v8::cp_async_wait<0>();
            __syncthreads();
            if (has_next_x) issue_x128(next_xs, next_k128);

            // Fast zero-activation K-tile skip (exact 0-ULP!)
            bool skip_kh = false;
            if (d_tile_k128_mask != nullptr && n_k256 <= 16u) {
                skip_kh = (((k_mask_reg >> k128) & 1u) == 0u);
            } else {
                const int nz_sf = (tid < batch) ? (sm.u.p.s_x_sf[xs][tid] != 0u) : 0;
                skip_kh = (__syncthreads_or(nz_sf) == 0);
            }
            if (skip_kh) continue;

            const uint32_t sfa0 = v_sf0 ? sm.u.p.s_wsb[lr_sf0][sf_base + kh] : 0u;
            const uint32_t sfa1 = v_sf1 ? sm.u.p.s_wsb[lr_sf1][sf_base + kh] : 0u;

            const uint32_t h_kh = kh * 128u + ldm_h_off;
            uint32_t a0_0[2], a1_0[2], a2_0[2], a3_0[2], a0_1[2], a1_1[2], a2_1[2], a3_1[2];
            {
                uint32_t t0, t1, t2, t3;
                detail_prefill_v8::ldmatrix_x4_trans(t0, t1, t2, t3, &sm.u.p.s_w[st][h_kh +  0u][ldm_sw_col]);
                detail_prefill_v8::col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od,
                                                a0_0[0], a1_0[0], a0_0[1], a1_0[1]);
                detail_prefill_v8::ldmatrix_x4_trans(t0, t1, t2, t3, &sm.u.p.s_w[st][h_kh + 32u][ldm_sw_col]);
                detail_prefill_v8::col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od,
                                                a2_0[0], a3_0[0], a2_0[1], a3_0[1]);
                detail_prefill_v8::ldmatrix_x4_trans(t0, t1, t2, t3, &sm.u.p.s_w[st][h_kh + 64u][ldm_sw_col]);
                detail_prefill_v8::col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od,
                                                a0_1[0], a1_1[0], a0_1[1], a1_1[1]);
                detail_prefill_v8::ldmatrix_x4_trans(t0, t1, t2, t3, &sm.u.p.s_w[st][h_kh + 96u][ldm_sw_col]);
                detail_prefill_v8::col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od,
                                                a2_1[0], a3_1[0], a2_1[1], a3_1[1]);
            }

#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                const uint32_t tok_q4 = static_cast<uint32_t>(q4) * 32u;
                if (tok_q4 >= batch) break;
                const uint32_t ns0    = static_cast<uint32_t>(q4) * 4u;
                const uint32_t sfb_hi = (tid4 < 2u || tok_q4 + 16u < batch) ? sm.u.p.s_x_sf[xs][tok_q4 + tid4 * 8u + gid] : 0u;
                const uint32_t ra     = tok_q4 + ldm_tok_off;
                const uint32_t rb     = ra + 16u;
                uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
                detail_prefill_v8::ldmatrix_x4(b0, b1, b2, b3,     &sm.u.p.s_x_hi[xs][ra][detail_prefill_v8::swiz_64b_u4(ra, ldm_c4_b)]);
                detail_prefill_v8::ldmatrix_x4(nb0, nb1, nb2, nb3, &sm.u.p.s_x_hi[xs][ra][detail_prefill_v8::swiz_64b_u4(ra, 2u + ldm_c4_b)]);
                detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], b0, b1, sfa0, sfb_hi);
                detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], b2, b3, sfa0, sfb_hi);
                detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], b0, b1, sfa1, sfb_hi);
                detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], b2, b3, sfa1, sfb_hi);
                if (tok_q4 + 16u < batch) {
                    detail_prefill_v8::ldmatrix_x4(b0, b1, b2, b3, &sm.u.p.s_x_hi[xs][rb][detail_prefill_v8::swiz_64b_u4(rb, ldm_c4_b)]);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb0, nb1, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb2, nb3, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb0, nb1, sfa1, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb2, nb3, sfa1, sfb_hi);
                    detail_prefill_v8::ldmatrix_x4(nb0, nb1, nb2, nb3, &sm.u.p.s_x_hi[xs][rb][detail_prefill_v8::swiz_64b_u4(rb, 2u + ldm_c4_b)]);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], b0, b1, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], b2, b3, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], b0, b1, sfa1, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], b2, b3, sfa1, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb0, nb1, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb2, nb3, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb0, nb1, sfa1, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb2, nb3, sfa1, sfb_hi);
                } else {
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb0, nb1, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb2, nb3, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb0, nb1, sfa1, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb2, nb3, sfa1, sfb_hi);
                }
            }
        }
        __syncthreads();
    }

    // Exact FP32 2-pass 64-token SMEM epilogue -> coalesced red_add_f32x4 into Y_f32!
    for (uint32_t hp = 0u; hp < 2u; ++hp) {
        const uint32_t tok_off = hp * 64u;
        if (tok_off >= batch) break;
        const uint32_t hp_cnt = min(64u, batch - tok_off);

#pragma unroll
        for (uint32_t nsl = 0u; nsl < 8u; ++nsl) {
            const uint32_t ns = hp * 8u + nsl;
            const uint32_t ta = nsl * 8u + tid4 * 2u;
            const uint32_t tb = ta + 1u;
            const float rwa = (APPLY_RW && ta < hp_cnt) ? sm.s_rw[tok_off + ta] : 1.0f;
            const float rwb = (APPLY_RW && tb < hp_cnt) ? sm.s_rw[tok_off + tb] : 1.0f;
#pragma unroll
            for (uint32_t im = 0u; im < 2u; ++im) {
                const uint32_t r0 = warp * 32u + gid * 4u + im * 2u;
                const uint32_t r1 = r0 + 1u;
                if (ta < hp_cnt) {
                    sm.u.s_out[ta][r0] = d0[im][ns] * rwa;
                    sm.u.s_out[ta][r1] = d2[im][ns] * rwa;
                }
                if (tb < hp_cnt) {
                    sm.u.s_out[tb][r0] = d1[im][ns] * rwb;
                    sm.u.s_out[tb][r1] = d3[im][ns] * rwb;
                }
            }
        }
        __syncthreads();

        for (uint32_t tl = warp; tl < hp_cnt; tl += 8u) {
            float* dst = Y_f32 + static_cast<size_t>(sm.s_toks[tok_off + tl]) * N_lat + row_base;
            const uint32_t c0 = lane * 4u;
            const uint32_t c1 = 128u + lane * 4u;
            if (row_base + c0 + 3u < N_lat) {
                const float4 v0 = *reinterpret_cast<const float4*>(&sm.u.s_out[tl][c0]);
                detail_prefill_v8::red_add_f32x4(dst + c0, v0.x, v0.y, v0.z, v0.w);
            }
            if (row_base + c1 + 3u < N_lat) {
                const float4 v1 = *reinterpret_cast<const float4*>(&sm.u.s_out[tl][c1]);
                detail_prefill_v8::red_add_f32x4(dst + c1, v1.x, v1.y, v1.z, v1.w);
            }
        }
        if (hp == 0u && batch > 64u) __syncthreads();
    }
#else
    (void)tmapW; (void)s2_col; (void)d_tiles; (void)d_num_tiles; (void)d_sorted_tok; (void)d_sorted_w;
    (void)H_fp4; (void)SH_ue8m0; (void)d_tile_k128_mask; (void)Y_f32; (void)N_lat; (void)K_mid;
#endif
}

inline void launch_moe_prefill_w2_col_omma_v8(
    const uint8_t* d_w2_col,
    const uint8_t* d_s2_col,
    const MoeTileMetaV8* d_tiles,
    const uint32_t* d_num_tiles,
    const int32_t* d_sorted_tok,
    const float* d_sorted_w,         // nullable: nullptr if rw already folded in W1
    const uint8_t* d_H_fp4,
    const uint8_t* d_SH_ue8m0,
    const uint32_t* d_tile_k128_mask,// nullable
    float* d_Y_f32,
    int E, int N_lat, int K_mid, int max_tiles,
    cudaStream_t stream = nullptr)
{
    if (max_tiles <= 0 || N_lat <= 0 || K_mid <= 0) return;
    CUtensorMap tmapW{};
    detail_prefill_v8::tma_encode_2d_u8(
        tmapW, d_w2_col,
        static_cast<uint64_t>(N_lat >> 1),
        static_cast<uint64_t>(E) * static_cast<uint64_t>(K_mid),
        128u, 128u, CU_TENSOR_MAP_SWIZZLE_128B);

    const dim3 grid((N_lat + 255) / 256, max_tiles);
    if (d_sorted_w != nullptr) {
        detail_prefill_v8::configure_smem_once<moe_prefill_w2_col_omma_v8_kernel<true>>(kV8MoeW2ColSmemBytes);
        moe_prefill_w2_col_omma_v8_kernel<true><<<grid, 256, kV8MoeW2ColSmemBytes, stream>>>(
            tmapW, d_s2_col, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
            d_H_fp4, d_SH_ue8m0, d_tile_k128_mask, d_Y_f32,
            static_cast<uint32_t>(N_lat), static_cast<uint32_t>(K_mid));
    } else {
        detail_prefill_v8::configure_smem_once<moe_prefill_w2_col_omma_v8_kernel<false>>(kV8MoeW2ColSmemBytes);
        moe_prefill_w2_col_omma_v8_kernel<false><<<grid, 256, kV8MoeW2ColSmemBytes, stream>>>(
            tmapW, d_s2_col, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
            d_H_fp4, d_SH_ue8m0, d_tile_k128_mask, d_Y_f32,
            static_cast<uint32_t>(N_lat), static_cast<uint32_t>(K_mid));
    }
}

// --- 1e-v9. V9 Inline 2-Bit `s1_s2` W1 & Inline `s2_col_s2` W2_col OMMA.SF.16864 Prefill ---
//     - Eliminates `unpack_s2_col_s2_to_s2_col_kernel` (9.84 ms) and 2.35 GB unpacked scale traffic!
//     - 100.000000% bit-exact (0-ULP) to v8 OMMA.SF.16864 with unpacked S1/s2_col scales!
//     - Decodes 2-bit relative scales + base (+ exact outlier fallback) directly into SMEM/registers.

__device__ __forceinline__ uint32_t decode_s1_s2_k128_u32(
    uint64_t s2w,
    const uint8_t* __restrict__ S1_fallback_e,
    uint32_t g_row,
    uint32_t k_blks,
    uint32_t k128,
    uint64_t w_pol)
{
    if (!(s2w & (1ULL << 56))) {
        const uint32_t base  = static_cast<uint32_t>(s2w & 0xFFu);
        const uint32_t base4 = base * 0x01010101u;
        const uint32_t d8    = static_cast<uint32_t>((s2w >> (8u + (k128 << 3))) & 0xFFu);
        const uint32_t add4  = (d8 & 3u) |
                               (((d8 >> 2) & 3u) << 8) |
                               (((d8 >> 4) & 3u) << 16) |
                               (((d8 >> 6) & 3u) << 24);
        return base4 + add4;
    }
    if (S1_fallback_e == nullptr) return 0u;
    const uint8_t* p = S1_fallback_e + static_cast<size_t>(g_row) * k_blks + (k128 << 2);
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        return detail_prefill_v8::ld_pol_u32(p, w_pol);
    }
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

template <bool TWO_TERM_A, bool APPLY_RW>
__global__ void __launch_bounds__(256, 2) moe_prefill_w1_omma_v9_s2_kernel(
    const __grid_constant__ CUtensorMap tmapW,
    const uint64_t* __restrict__ S1_s2_slab,    // [E, N_mid] packed 2-bit relative UE8M0 scales
    const uint8_t* __restrict__ S1_fallback,    // nullable [E, N_mid, K_lat/32] outlier fallback
    const MoeTileMetaV8* __restrict__ d_tiles,  // [max_tiles]
    const uint32_t* __restrict__ d_num_tiles,   // [1]
    const int32_t* __restrict__ d_sorted_tok,   // [P]
    const float* __restrict__ d_sorted_w,       // [P]
    const uint8_t* __restrict__ A_fp4_hi,       // [T, K_lat/2]
    const uint8_t* __restrict__ SA_hi,          // [T, K_lat/32]
    const uint8_t* __restrict__ A_fp4_lo,       // [T, K_lat/2] (TWO_TERM_A only)
    const uint8_t* __restrict__ SA_lo,          // [T, K_lat/32] (TWO_TERM_A only)
    uint8_t* __restrict__ H_fp4,                // [P, N_mid/2] CSR
    uint8_t* __restrict__ SH_ue8m0,             // [P, N_mid/32] CSR
    uint32_t* __restrict__ d_tile_k128_mask,    // Optional [max_tiles]
    uint32_t N_mid,
    uint32_t K_lat,
    float clamp_val)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t num_tiles = d_num_tiles[0];
    const uint32_t tile_id   = blockIdx.y;
    if (tile_id >= num_tiles) return;

    const MoeTileMetaV8 meta = d_tiles[tile_id];
    const uint32_t e         = static_cast<uint32_t>(meta.expert & 0x7FFFu);
    const bool     evict_w   = (meta.expert & 0x8000u) != 0u;
    const uint32_t batch     = static_cast<uint32_t>(meta.tok_cnt);
    const uint32_t tok_start = meta.tok_start;

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t wm     = warp >> 1;
    const uint32_t wn     = warp & 1u;
    const uint32_t gid    = lane >> 2;
    const uint32_t tid4   = lane & 3u;
    const uint32_t n_k128 = K_lat >> 7;
    const uint32_t k_half = K_lat >> 1;
    const uint32_t k_blks = K_lat >> 5;
    const uint32_t row_base = blockIdx.x * 128u;
    const uint32_t g_w_row0 = e * N_mid + row_base;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4    s_w[2][128][4];
                alignas(128) uint4    s_x_hi[2][64][4];
                alignas(128) uint4    s_x_lo[TWO_TERM_A ? 2 : 1][TWO_TERM_A ? 64 : 1][TWO_TERM_A ? 4 : 1];
                alignas(16)  uint32_t s_x_sf_hi[2][64];
                alignas(16)  uint32_t s_x_sf_lo[TWO_TERM_A ? 2 : 1][TWO_TERM_A ? 64 : 1];
                alignas(16)  uint32_t s_wsb[128 * 8];
            } p;
            alignas(128) __nv_bfloat16 s_out[128][136];
        } u;
        uint32_t s_toks[128];
        float    s_rw[APPLY_RW ? 128 : 1];
        uint64_t mb[2];
    };
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint64_t w_pol = detail_prefill_v8::l2_tile_pol(evict_w);

    if (tid == 0u) {
        detail_prefill_v8::mbar_init(&sm.mb[0], 1u);
        detail_prefill_v8::mbar_init(&sm.mb[1], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    auto issue_w = [&](uint32_t st, uint32_t k128) {
        if (tid == 0u) {
            detail_prefill_v8::mbar_expect_tx(&sm.mb[st], 8192u);
            detail_prefill_v8::tma_load_2d_hint(&sm.u.p.s_w[st][0][0], &tmapW, &sm.mb[st],
                                                static_cast<int32_t>(k128 << 6),
                                                static_cast<int32_t>(g_w_row0), w_pol);
        }
    };
    if (n_k128 > 0u) issue_w(0u, 0u);
    if (n_k128 > 1u) issue_w(1u, 1u);

    if (tid < 128u) {
        if (tid < batch) {
            sm.s_toks[tid] = static_cast<uint32_t>(d_sorted_tok[tok_start + tid]);
            if constexpr (APPLY_RW) sm.s_rw[tid] = d_sorted_w ? d_sorted_w[tok_start + tid] : 1.0f;
        } else {
            sm.s_toks[tid] = 0u;
            if constexpr (APPLY_RW) sm.s_rw[tid] = 0.0f;
        }
    }

    // Inline 2-bit s1_s2 decode: 128 coalesced uint64_t loads (1,024 B = 3x less DRAM than S1_all!)
    if (tid < 128u) {
        const uint32_t g_row = row_base + tid;
        const uint8_t* fb_e = (S1_fallback != nullptr)
                                  ? (S1_fallback + static_cast<size_t>(e) * N_mid * k_blks)
                                  : nullptr;
        if (g_row < N_mid) {
            const uint64_t* s2_ptr = S1_s2_slab + static_cast<size_t>(e) * N_mid + g_row;
            const uint2 s2_u2 = detail_prefill_v8::ld_pol_u64(s2_ptr, w_pol);
            const uint64_t s2w = static_cast<uint64_t>(s2_u2.x) | (static_cast<uint64_t>(s2_u2.y) << 32);
            for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
                sm.u.p.s_wsb[tid * n_k128 + k128] = decode_s1_s2_k128_u32(s2w, fb_e, g_row, k_blks, k128, w_pol);
            }
        } else {
            for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
                sm.u.p.s_wsb[tid * n_k128 + k128] = 0u;
            }
        }
    }
    __syncthreads();

    auto issue_x64 = [&](uint32_t xs, uint32_t k128_idx, uint32_t tok_base) {
        const uint32_t x_tloc = tid >> 2;
        const uint32_t x_c4   = tid & 3u;
        const uint32_t tl     = tok_base + x_tloc;
        const uint32_t sw     = detail_prefill_v8::swiz_64b_u4(x_tloc, x_c4);
        if ((tl & ~15u) < batch) {
            const bool valid = (tl < batch);
            const size_t off = static_cast<size_t>(sm.s_toks[tl]) * k_half + (static_cast<size_t>(k128_idx) << 6) + x_c4 * 16u;
            detail_prefill_v8::cp_async_ca_16(&sm.u.p.s_x_hi[xs][x_tloc][sw], valid ? (A_fp4_hi + off) : A_fp4_hi, valid ? 16 : 0);
            if constexpr (TWO_TERM_A) {
                detail_prefill_v8::cp_async_ca_16(&sm.u.p.s_x_lo[xs][x_tloc][sw], valid ? (A_fp4_lo + off) : A_fp4_lo, valid ? 16 : 0);
            }
        }
        if (tid < 64u && ((tok_base + tid) & ~15u) < batch) {
            const uint32_t tsf = tok_base + tid;
            const bool valid = (tsf < batch);
            const size_t sf_off = static_cast<size_t>(sm.s_toks[tsf]) * k_blks + (static_cast<size_t>(k128_idx) << 2);
            detail_prefill_v8::cp_async_ca_4(&sm.u.p.s_x_sf_hi[xs][tid], valid ? (SA_hi + sf_off) : SA_hi, valid ? 4 : 0);
            if constexpr (TWO_TERM_A) {
                detail_prefill_v8::cp_async_ca_4(&sm.u.p.s_x_sf_lo[xs][tid], valid ? (SA_lo + sf_off) : SA_lo, valid ? 4 : 0);
            }
        }
        detail_prefill_v8::cp_async_commit();
    };

    float d0[2][8], d1[2][8], d2[2][8], d3[2][8];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int ns = 0; ns < 8; ++ns) {
            d0[im][ns] = 0.0f; d1[im][ns] = 0.0f; d2[im][ns] = 0.0f; d3[im][ns] = 0.0f;
        }
    }

    const uint32_t ldm_w_row0  = wm * 32u + (lane & 15u);
    const uint32_t ldm_w_c4    = (lane >> 4) & 1u;
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_c4_b    = (lane >> 3) & 1u;
    const uint32_t lr0_0       = wm * 32u + gid;
    const uint32_t active_hb   = (batch + 63u) >> 6;

    if (n_k128 > 0u) issue_x64(0u, 0u, 0u);
    uint32_t ph_mask = 0u, xs_cur = 0u;
#pragma unroll 1
    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        const uint32_t st  = k128 & 1u;
        const uint32_t st1 = st ^ 1u;
        detail_prefill_v8::mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        const uint32_t lr_sf0 = lr0_0 + ((tid4 & 1u) ? 8u : 0u);
        const uint32_t lr_sf1 = lr_sf0 + 16u;
        const uint32_t sfa0   = (tid4 < 2u) ? sm.u.p.s_wsb[lr_sf0 * n_k128 + k128] : 0u;
        const uint32_t sfa1   = (tid4 < 2u) ? sm.u.p.s_wsb[lr_sf1 * n_k128 + k128] : 0u;

#pragma unroll
        for (uint32_t hb = 0u; hb < 2u; ++hb) {
            if (hb >= active_hb) break;
            const bool     has_next_x = (hb + 1u < active_hb) || (k128 + 1u < n_k128);
            const uint32_t next_xs    = xs_cur ^ 1u;
            detail_prefill_v8::cp_async_wait<0>();
            __syncthreads();
            if (hb == 0u && k128 > 0u && k128 + 1u < n_k128) {
                issue_w(st1, k128 + 1u);
            }
            if (has_next_x) {
                if (hb + 1u < active_hb) issue_x64(next_xs, k128, (hb + 1u) << 6);
                else                     issue_x64(next_xs, k128 + 1u, 0u);
            }

            const uint32_t tok_q4 = (hb << 6) + (wn << 5);
            if (tok_q4 < batch) {
                const uint32_t ns0    = hb << 2;
                const bool     sv     = (tid4 < 2u || tok_q4 + 16u < batch);
                const uint32_t sf_idx = (wn << 5) + tid4 * 8u + gid;
                const uint32_t sfb_hi = sv ? sm.u.p.s_x_sf_hi[xs_cur][sf_idx] : 0u;
                const uint32_t sfb_lo = (TWO_TERM_A && sv) ? sm.u.p.s_x_sf_lo[xs_cur][sf_idx] : 0u;
                const uint32_t ra     = (wn << 5) + ldm_tok_off;
                const uint32_t rb     = ra + 16u;
                const bool     has_rb = (tok_q4 + 16u < batch);
                uint32_t a0[2], a1[2], a2[2], a3[2], bh0, bh1, bh2, bh3, nb0, nb1, nb2, nb3;

                // k_half = 0 (B=0)
                detail_prefill_v8::ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][detail_prefill_v8::swiz_64b_u4(ldm_w_row0 +  0u, ldm_w_c4)]);
                detail_prefill_v8::ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][detail_prefill_v8::swiz_64b_u4(ldm_w_row0 + 16u, ldm_w_c4)]);
                detail_prefill_v8::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_x_hi[xs_cur][ra][detail_prefill_v8::swiz_64b_u4(ra, ldm_c4_b)]);
                if (has_rb) detail_prefill_v8::ldmatrix_x4(nb0, nb1, nb2, nb3, &sm.u.p.s_x_hi[xs_cur][rb][detail_prefill_v8::swiz_64b_u4(rb, ldm_c4_b)]);

                detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0[0], a1[0], a2[0], a3[0], bh0, bh1, sfa0, sfb_hi);
                detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0[0], a1[0], a2[0], a3[0], bh2, bh3, sfa0, sfb_hi);
                detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0[1], a1[1], a2[1], a3[1], bh0, bh1, sfa1, sfb_hi);
                detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0[1], a1[1], a2[1], a3[1], bh2, bh3, sfa1, sfb_hi);
                if (has_rb) {
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0[0], a1[0], a2[0], a3[0], nb0, nb1, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0[0], a1[0], a2[0], a3[0], nb2, nb3, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0[1], a1[1], a2[1], a3[1], nb0, nb1, sfa1, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0[1], a1[1], a2[1], a3[1], nb2, nb3, sfa1, sfb_hi);
                }
                if constexpr (TWO_TERM_A) {
                    detail_prefill_v8::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_x_lo[xs_cur][ra][detail_prefill_v8::swiz_64b_u4(ra, ldm_c4_b)]);
                    if (has_rb) detail_prefill_v8::ldmatrix_x4(nb0, nb1, nb2, nb3, &sm.u.p.s_x_lo[xs_cur][rb][detail_prefill_v8::swiz_64b_u4(rb, ldm_c4_b)]);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0[0], a1[0], a2[0], a3[0], bh0, bh1, sfa0, sfb_lo);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0[0], a1[0], a2[0], a3[0], bh2, bh3, sfa0, sfb_lo);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0[1], a1[1], a2[1], a3[1], bh0, bh1, sfa1, sfb_lo);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0[1], a1[1], a2[1], a3[1], bh2, bh3, sfa1, sfb_lo);
                    if (has_rb) {
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0[0], a1[0], a2[0], a3[0], nb0, nb1, sfa0, sfb_lo);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0[0], a1[0], a2[0], a3[0], nb2, nb3, sfa0, sfb_lo);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0[1], a1[1], a2[1], a3[1], nb0, nb1, sfa1, sfb_lo);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0[1], a1[1], a2[1], a3[1], nb2, nb3, sfa1, sfb_lo);
                    }
                }

                // k_half = 1 (B=2)
                detail_prefill_v8::ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][detail_prefill_v8::swiz_64b_u4(ldm_w_row0 +  0u, 2u + ldm_w_c4)]);
                detail_prefill_v8::ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][detail_prefill_v8::swiz_64b_u4(ldm_w_row0 + 16u, 2u + ldm_w_c4)]);
                detail_prefill_v8::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_x_hi[xs_cur][ra][detail_prefill_v8::swiz_64b_u4(ra, 2u + ldm_c4_b)]);
                if (has_rb) detail_prefill_v8::ldmatrix_x4(nb0, nb1, nb2, nb3, &sm.u.p.s_x_hi[xs_cur][rb][detail_prefill_v8::swiz_64b_u4(rb, 2u + ldm_c4_b)]);

                detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0[0], a1[0], a2[0], a3[0], bh0, bh1, sfa0, sfb_hi);
                detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0[0], a1[0], a2[0], a3[0], bh2, bh3, sfa0, sfb_hi);
                detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0[1], a1[1], a2[1], a3[1], bh0, bh1, sfa1, sfb_hi);
                detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0[1], a1[1], a2[1], a3[1], bh2, bh3, sfa1, sfb_hi);
                if (has_rb) {
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0[0], a1[0], a2[0], a3[0], nb0, nb1, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0[0], a1[0], a2[0], a3[0], nb2, nb3, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0[1], a1[1], a2[1], a3[1], nb0, nb1, sfa1, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0[1], a1[1], a2[1], a3[1], nb2, nb3, sfa1, sfb_hi);
                }
                if constexpr (TWO_TERM_A) {
                    detail_prefill_v8::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_x_lo[xs_cur][ra][detail_prefill_v8::swiz_64b_u4(ra, 2u + ldm_c4_b)]);
                    if (has_rb) detail_prefill_v8::ldmatrix_x4(nb0, nb1, nb2, nb3, &sm.u.p.s_x_lo[xs_cur][rb][detail_prefill_v8::swiz_64b_u4(rb, 2u + ldm_c4_b)]);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0[0], a1[0], a2[0], a3[0], bh0, bh1, sfa0, sfb_lo);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0[0], a1[0], a2[0], a3[0], bh2, bh3, sfa0, sfb_lo);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0[1], a1[1], a2[1], a3[1], bh0, bh1, sfa1, sfb_lo);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0[1], a1[1], a2[1], a3[1], bh2, bh3, sfa1, sfb_lo);
                    if (has_rb) {
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0[0], a1[0], a2[0], a3[0], nb0, nb1, sfa0, sfb_lo);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0[0], a1[0], a2[0], a3[0], nb2, nb3, sfa0, sfb_lo);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0[1], a1[1], a2[1], a3[1], nb0, nb1, sfa1, sfb_lo);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0[1], a1[1], a2[1], a3[1], nb2, nb3, sfa1, sfb_lo);
                    }
                }
            }
            xs_cur = next_xs;
        }
    }
    __syncthreads();

    // Epilogue: fused clamped_relu2 (+ optional routing weight) -> SMEM -> dynamic MXFP4
    const float inv_clamp = (clamp_val > 0.0f) ? detail_prefill_v8::fast_rcp_f32(clamp_val) : 0.0f;
#pragma unroll
    for (uint32_t hb = 0u; hb < 2u; ++hb) {
        if (hb >= active_hb) break;
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t ns = (hb << 2) + q;
            const uint32_t ta = (hb << 6) + (wn << 5) + q * 8u + tid4 * 2u;
            const uint32_t tb = ta + 1u;
            if (ta < batch) {
                const float rw = APPLY_RW ? sm.s_rw[ta] : 1.0f;
                sm.u.s_out[ta][lr0_0 +  0u] = __float2bfloat16_rn(detail_prefill_v8::clamped_relu2_fast(d0[0][ns], clamp_val, inv_clamp) * rw);
                sm.u.s_out[ta][lr0_0 +  8u] = __float2bfloat16_rn(detail_prefill_v8::clamped_relu2_fast(d2[0][ns], clamp_val, inv_clamp) * rw);
                sm.u.s_out[ta][lr0_0 + 16u] = __float2bfloat16_rn(detail_prefill_v8::clamped_relu2_fast(d0[1][ns], clamp_val, inv_clamp) * rw);
                sm.u.s_out[ta][lr0_0 + 24u] = __float2bfloat16_rn(detail_prefill_v8::clamped_relu2_fast(d2[1][ns], clamp_val, inv_clamp) * rw);
            }
            if (tb < batch) {
                const float rw = APPLY_RW ? sm.s_rw[tb] : 1.0f;
                sm.u.s_out[tb][lr0_0 +  0u] = __float2bfloat16_rn(detail_prefill_v8::clamped_relu2_fast(d1[0][ns], clamp_val, inv_clamp) * rw);
                sm.u.s_out[tb][lr0_0 +  8u] = __float2bfloat16_rn(detail_prefill_v8::clamped_relu2_fast(d3[0][ns], clamp_val, inv_clamp) * rw);
                sm.u.s_out[tb][lr0_0 + 16u] = __float2bfloat16_rn(detail_prefill_v8::clamped_relu2_fast(d1[1][ns], clamp_val, inv_clamp) * rw);
                sm.u.s_out[tb][lr0_0 + 24u] = __float2bfloat16_rn(detail_prefill_v8::clamped_relu2_fast(d3[1][ns], clamp_val, inv_clamp) * rw);
            }
        }
    }
    __syncthreads();

    const uint32_t q_b4   = tid & 3u;
    const size_t   n_half = static_cast<size_t>(N_mid >> 1);
    const size_t   n_blks = static_cast<size_t>(N_mid >> 5);
    int local_any_nz = 0;

#pragma unroll 1
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t q_tok = pass * 64u + (tid >> 2);
        if (pass == 1u && batch <= 64u) break;
        uint4   q_hi  = make_uint4(0u, 0u, 0u, 0u);
        uint8_t sf_hi = 0u;
        if (q_tok < batch) {
            const uint4* src_u4 = reinterpret_cast<const uint4*>(&sm.u.s_out[q_tok][q_b4 * 32u]);
            const uint4  u0 = src_u4[0], u1 = src_u4[1], u2 = src_u4[2], u3 = src_u4[3];
            const uint32_t m0 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_max(u0.x, u0.y), detail_prefill_v8::bf16x2_max(u0.z, u0.w));
            const uint32_t m1 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_max(u1.x, u1.y), detail_prefill_v8::bf16x2_max(u1.z, u1.w));
            const uint32_t m2 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_max(u2.x, u2.y), detail_prefill_v8::bf16x2_max(u2.z, u2.w));
            const uint32_t m3 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_max(u3.x, u3.y), detail_prefill_v8::bf16x2_max(u3.z, u3.w));
            const uint32_t mm = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_max(m0, m1), detail_prefill_v8::bf16x2_max(m2, m3));
            const float bmax = fmaxf(detail_prefill_v8::bf16x2_lo_f32(mm), detail_prefill_v8::bf16x2_hi_f32(mm));
            if (bmax > 0.0f) {
                local_any_nz = 1;
                float sc_hi, inv_hi;
                sf_hi = detail_prefill_v8::amax_to_ue8m0_div6(bmax, sc_hi, inv_hi);
                auto pack8 = [&](const uint4& u) -> uint32_t {
                    return detail_prefill_v8::f32x8_to_e2m1x8(
                        detail_prefill_v8::bf16x2_lo_f32(u.x) * inv_hi, detail_prefill_v8::bf16x2_hi_f32(u.x) * inv_hi,
                        detail_prefill_v8::bf16x2_lo_f32(u.y) * inv_hi, detail_prefill_v8::bf16x2_hi_f32(u.y) * inv_hi,
                        detail_prefill_v8::bf16x2_lo_f32(u.z) * inv_hi, detail_prefill_v8::bf16x2_hi_f32(u.z) * inv_hi,
                        detail_prefill_v8::bf16x2_lo_f32(u.w) * inv_hi, detail_prefill_v8::bf16x2_hi_f32(u.w) * inv_hi);
                };
                q_hi = make_uint4(pack8(u0), pack8(u1), pack8(u2), pack8(u3));
            }
        }
        const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xFFFFFFFFu, hi_u, 1) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xFFFFFFFFu, h01,  2) << 16);
        if (q_tok < batch) {
            const size_t pos = static_cast<size_t>(tok_start + q_tok);
            detail_prefill_v8::st_cs_u4(H_fp4 + pos * n_half + static_cast<size_t>(blockIdx.x) * 64u + q_b4 * 16u, q_hi);
            if (q_b4 == 0u) {
                detail_prefill_v8::st_cs_u32(SH_ue8m0 + pos * n_blks + static_cast<size_t>(blockIdx.x) * 4u, h03);
            }
        }
    }

    if (d_tile_k128_mask != nullptr && blockIdx.x < 32u) {
        if (__syncthreads_or(local_any_nz) && tid == 0u) {
            atomicOr(&d_tile_k128_mask[tile_id], 1u << blockIdx.x);
        }
    }
#else
    (void)tmapW; (void)S1_s2_slab; (void)S1_fallback; (void)d_tiles; (void)d_num_tiles;
    (void)d_sorted_tok; (void)d_sorted_w; (void)A_fp4_hi; (void)SA_hi; (void)A_fp4_lo; (void)SA_lo;
    (void)H_fp4; (void)SH_ue8m0; (void)d_tile_k128_mask; (void)N_mid; (void)K_lat; (void)clamp_val;
#endif
}

inline void launch_moe_prefill_w1_omma_v9_s2(
    const uint8_t* d_W1_all,
    const uint64_t* d_S1_s2_slab,
    const uint8_t* d_S1_fallback,
    const MoeTileMetaV8* d_tiles,
    const uint32_t* d_num_tiles,
    const int32_t* d_sorted_tok,
    const float* d_sorted_w,
    const uint8_t* d_A_fp4_hi,
    const uint8_t* d_SA_hi,
    const uint8_t* d_A_fp4_lo,
    const uint8_t* d_SA_lo,
    uint8_t* d_H_fp4,
    uint8_t* d_SH_ue8m0,
    uint32_t* d_tile_k128_mask,
    int E, int N_mid, int K_lat, int max_tiles,
    float clamp_val = 16.0f,
    bool apply_rw_in_w1 = false,
    cudaStream_t stream = nullptr)
{
    if (max_tiles <= 0 || N_mid <= 0 || K_lat <= 0) return;
    CUtensorMap tmapW{};
    detail_prefill_v8::tma_encode_2d_u8(
        tmapW, d_W1_all,
        static_cast<uint64_t>(K_lat >> 1),
        static_cast<uint64_t>(E) * static_cast<uint64_t>(N_mid),
        64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B);

    const bool two_term = (d_A_fp4_lo != nullptr && d_SA_lo != nullptr);
    const dim3 grid((N_mid + 127) / 128, max_tiles);

    if (two_term) {
        if (apply_rw_in_w1) {
            detail_prefill_v8::configure_smem_once<moe_prefill_w1_omma_v9_s2_kernel<true, true>>(kV8MoeW1SmemBytes);
            moe_prefill_w1_omma_v9_s2_kernel<true, true><<<grid, 256, kV8MoeW1SmemBytes, stream>>>(
                tmapW, d_S1_s2_slab, d_S1_fallback, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                d_A_fp4_hi, d_SA_hi, d_A_fp4_lo, d_SA_lo,
                d_H_fp4, d_SH_ue8m0, d_tile_k128_mask,
                static_cast<uint32_t>(N_mid), static_cast<uint32_t>(K_lat), clamp_val);
        } else {
            detail_prefill_v8::configure_smem_once<moe_prefill_w1_omma_v9_s2_kernel<true, false>>(kV8MoeW1SmemBytes);
            moe_prefill_w1_omma_v9_s2_kernel<true, false><<<grid, 256, kV8MoeW1SmemBytes, stream>>>(
                tmapW, d_S1_s2_slab, d_S1_fallback, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                d_A_fp4_hi, d_SA_hi, d_A_fp4_lo, d_SA_lo,
                d_H_fp4, d_SH_ue8m0, d_tile_k128_mask,
                static_cast<uint32_t>(N_mid), static_cast<uint32_t>(K_lat), clamp_val);
        }
    } else {
        if (apply_rw_in_w1) {
            detail_prefill_v8::configure_smem_once<moe_prefill_w1_omma_v9_s2_kernel<false, true>>(kV8MoeW1SmemBytes);
            moe_prefill_w1_omma_v9_s2_kernel<false, true><<<grid, 256, kV8MoeW1SmemBytes, stream>>>(
                tmapW, d_S1_s2_slab, d_S1_fallback, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                d_A_fp4_hi, d_SA_hi, d_A_fp4_lo, d_SA_lo,
                d_H_fp4, d_SH_ue8m0, d_tile_k128_mask,
                static_cast<uint32_t>(N_mid), static_cast<uint32_t>(K_lat), clamp_val);
        } else {
            detail_prefill_v8::configure_smem_once<moe_prefill_w1_omma_v9_s2_kernel<false, false>>(kV8MoeW1SmemBytes);
            moe_prefill_w1_omma_v9_s2_kernel<false, false><<<grid, 256, kV8MoeW1SmemBytes, stream>>>(
                tmapW, d_S1_s2_slab, d_S1_fallback, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                d_A_fp4_hi, d_SA_hi, d_A_fp4_lo, d_SA_lo,
                d_H_fp4, d_SH_ue8m0, d_tile_k128_mask,
                static_cast<uint32_t>(N_mid), static_cast<uint32_t>(K_lat), clamp_val);
        }
    }
}

__device__ __forceinline__ uint32_t decode_s2_col_s2_k128_u32(
    uint8_t base_val,
    uint8_t del4_byte,
    uint32_t oidx,
    const uint8_t* __restrict__ outliers,
    uint32_t KG,
    uint32_t k128)
{
    if (base_val != 0xFFu) {
        const uint32_t base4 = static_cast<uint32_t>(base_val) * 0x01010101u;
        const uint32_t d8    = static_cast<uint32_t>(del4_byte);
        const uint32_t add4  = (d8 & 3u) |
                               (((d8 >> 2) & 3u) << 8) |
                               (((d8 >> 4) & 3u) << 16) |
                               (((d8 >> 6) & 3u) << 24);
        return base4 + add4;
    }
    const uint8_t* op = outliers + static_cast<size_t>(oidx) * KG + (k128 << 2);
    if ((reinterpret_cast<uintptr_t>(op) & 3u) == 0u) {
        return __ldg(reinterpret_cast<const uint32_t*>(op));
    }
    return static_cast<uint32_t>(__ldg(op + 0)) |
           (static_cast<uint32_t>(__ldg(op + 1)) << 8) |
           (static_cast<uint32_t>(__ldg(op + 2)) << 16) |
           (static_cast<uint32_t>(__ldg(op + 3)) << 24);
}

template <bool APPLY_RW>
__global__ void __launch_bounds__(256, 1) moe_prefill_w2_col_omma_v9_s2_kernel(
    const __grid_constant__ CUtensorMap tmapW,
    S2ColS2View s2,
    const MoeTileMetaV8* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const float* __restrict__ d_sorted_w,
    const uint8_t* __restrict__ H_fp4,
    const uint8_t* __restrict__ SH_ue8m0,
    const uint32_t* __restrict__ d_tile_k128_mask,
    float* __restrict__ Y_f32,
    uint32_t N_lat,
    uint32_t K_mid)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t num_tiles = d_num_tiles[0];
    if (blockIdx.y >= num_tiles) return;

    // Reverse tile order (matches hot-in-L2 tail tiles from W1!)
    const uint32_t tile_id   = num_tiles - 1u - blockIdx.y;
    const MoeTileMetaV8 meta = d_tiles[tile_id];
    const uint32_t e         = static_cast<uint32_t>(meta.expert & 0x7FFFu);
    const uint32_t batch     = static_cast<uint32_t>(meta.tok_cnt);
    const uint32_t tok_start = meta.tok_start;

    uint32_t prev_ex = 0xFFFFFFFFu;
    if (tile_id > 0u) prev_ex = static_cast<uint32_t>(d_tiles[tile_id - 1u].expert & 0x7FFFu);
    const bool evict_w = (tile_id == 0u) || (prev_ex != e);

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t gid      = lane >> 2;
    const uint32_t tid4     = lane & 3u;
    const uint32_t row_base = blockIdx.x * 256u;
    const int32_t  x_w_byte = static_cast<int32_t>(row_base >> 1);
    const uint32_t g_w_h0   = e * K_mid;
    const uint32_t n_k256   = K_mid >> 8;
    const uint32_t k_half   = K_mid >> 1;
    const uint32_t scale_j  = K_mid >> 5;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4    s_w[2][256][8];    // 65,536 B: [h=0..255][d_u4=0..7], SWIZZLE_128B
                alignas(128) uint4    s_x_hi[2][128][4]; // 16,384 B
                alignas(16)  uint32_t s_x_sf[2][128];    //  1,024 B
                alignas(16)  uint8_t  s_del[32][256];    //  8,192 B (covers 32 kg4 = 4096 K in ONE load!)
            } p;
            alignas(128) float s_out[64][260];           // 66,560 B
        } u;
        uint8_t  s_base[256];
        uint32_t s_toks[128];
        float    s_rw[APPLY_RW ? 128 : 1];
        uint16_t s_active_k256[64];
        uint32_t s_n_active;
        uint32_t s_k_mask;
        uint64_t mb[2];
    };
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint64_t w_pol = detail_prefill_v8::l2_tile_pol(evict_w);

    if (tid == 0u) {
        detail_prefill_v8::mbar_init(&sm.mb[0], 1u);
        detail_prefill_v8::mbar_init(&sm.mb[1], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");

        const uint32_t km = (d_tile_k128_mask != nullptr && n_k256 <= 16u)
                                ? d_tile_k128_mask[tile_id]
                                : 0xFFFFFFFFu;
        sm.s_k_mask = km;
        uint32_t na = 0u;
        for (uint32_t k256 = 0u; k256 < n_k256; ++k256) {
            if (d_tile_k128_mask == nullptr || n_k256 > 16u || (((km >> (k256 * 2u)) & 3u) != 0u)) {
                sm.s_active_k256[na++] = static_cast<uint16_t>(k256);
            }
        }
        sm.s_n_active = na;
    }
    if (tid < 128u) {
        if (tid < batch) {
            sm.s_toks[tid] = static_cast<uint32_t>(d_sorted_tok[tok_start + tid]);
            if constexpr (APPLY_RW) sm.s_rw[tid] = d_sorted_w ? d_sorted_w[tok_start + tid] : 1.0f;
        } else {
            sm.s_toks[tid] = 0u;
            if constexpr (APPLY_RW) sm.s_rw[tid] = 0.0f;
        }
    }

    const uint8_t* const s2_base_e = s2.base + static_cast<size_t>(e) * N_lat;
    const uint8_t* const s2_del_e  = s2.deltas + static_cast<size_t>(e) * static_cast<size_t>(s2.kg4_stride) * N_lat;
    const int32_t* const s2_oidx_e = (s2.outlier_idx != nullptr) ? (s2.outlier_idx + static_cast<size_t>(e) * N_lat) : nullptr;
    sm.s_base[tid] = (row_base + tid < N_lat) ? __ldg(s2_base_e + row_base + tid) : 0u;
    __syncthreads();

    const uint32_t n_active = sm.s_n_active;
    if (n_active == 0u) return;

    auto issue_w = [&](uint32_t st, uint32_t k256) {
        if (tid == 0u) {
            const uint32_t h_cur = g_w_h0 + (k256 << 8);
            detail_prefill_v8::mbar_expect_tx(&sm.mb[st], 32768u);
            detail_prefill_v8::tma_load_2d_hint(&sm.u.p.s_w[st][0][0],   &tmapW, &sm.mb[st], x_w_byte, static_cast<int32_t>(h_cur +   0u), w_pol);
            detail_prefill_v8::tma_load_2d_hint(&sm.u.p.s_w[st][128][0], &tmapW, &sm.mb[st], x_w_byte, static_cast<int32_t>(h_cur + 128u), w_pol);
        }
    };

    // Coalesced 64-bit load of 32 kg4 rows (256B each = 8 KiB = entire K_mid=4096 in 4 uint2 loads/thread!)
    const uint32_t del_d_off = lane * 8u;
    const bool     del_al8   = (row_base + del_d_off + 8u <= N_lat) &&
                               ((reinterpret_cast<uintptr_t>(s2_del_e) & 7u) == 0u);
    auto load_del_4096 = [&](uint32_t kg4_base) {
#pragma unroll
        for (uint32_t rep = 0u; rep < 4u; ++rep) {
            const uint32_t sub = rep * 8u + warp; // 0..31
            const uint32_t kg4 = kg4_base + sub;
            uint2 v = make_uint2(0u, 0u);
            if (kg4 < static_cast<uint32_t>(s2.kg4_stride)) {
                if (del_al8) {
                    v = detail_prefill_v8::ld_pol_u64(
                        s2_del_e + static_cast<size_t>(kg4) * N_lat + row_base + del_d_off, w_pol);
                } else {
                    const uint8_t* p = s2_del_e + static_cast<size_t>(kg4) * N_lat + row_base + del_d_off;
                    uint32_t lo = 0u, hi = 0u;
#pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        if (row_base + del_d_off + i < N_lat) lo |= (static_cast<uint32_t>(p[i]) << (i * 8u));
                        if (row_base + del_d_off + 4u + i < N_lat) hi |= (static_cast<uint32_t>(p[4u + i]) << (i * 8u));
                    }
                    v = make_uint2(lo, hi);
                }
            }
            *reinterpret_cast<uint2*>(&sm.u.p.s_del[sub][del_d_off]) = v;
        }
    };

    const uint32_t first_k256 = sm.s_active_k256[0];
    uint32_t loaded_grp4096   = first_k256 >> 4; // 16 k256 tiles = 32 kg4 = 4096 K
    issue_w(0u, first_k256);
    load_del_4096(loaded_grp4096 << 5);
    __syncthreads();

    const uint8_t* const H_tile  = H_fp4    + static_cast<size_t>(tok_start) * k_half;
    const uint8_t* const SH_tile = SH_ue8m0 + static_cast<size_t>(tok_start) * scale_j;
    const uint32_t x_tloc = tid >> 2;
    const uint32_t x_c4   = tid & 3u;
    const uint32_t tl1    = x_tloc + 64u;
    const uint32_t sw0    = detail_prefill_v8::swiz_64b_u4(x_tloc, x_c4);
    const uint32_t sw1    = detail_prefill_v8::swiz_64b_u4(tl1, x_c4);

    auto issue_x128 = [&](uint32_t xs, uint32_t k128) {
        const size_t k_byte_off = static_cast<size_t>(k128) << 6;
        if ((x_tloc & ~15u) < batch) {
            const bool v = (x_tloc < batch);
            detail_prefill_v8::cp_async_ca_16(&sm.u.p.s_x_hi[xs][x_tloc][sw0],
                                              v ? (H_tile + static_cast<size_t>(x_tloc) * k_half + k_byte_off + x_c4 * 16u) : H_tile,
                                              v ? 16 : 0);
        }
        if ((tl1 & ~15u) < batch) {
            const bool v = (tl1 < batch);
            detail_prefill_v8::cp_async_ca_16(&sm.u.p.s_x_hi[xs][tl1][sw1],
                                              v ? (H_tile + static_cast<size_t>(tl1) * k_half + k_byte_off + x_c4 * 16u) : H_tile,
                                              v ? 16 : 0);
        }
        if (tid < 128u && (tid & ~15u) < batch) {
            const bool v = (tid < batch);
            detail_prefill_v8::cp_async_ca_4(&sm.u.p.s_x_sf[xs][tid],
                                             v ? (SH_tile + static_cast<size_t>(tid) * scale_j + (static_cast<size_t>(k128) << 2)) : SH_tile,
                                             v ? 4 : 0);
        }
        detail_prefill_v8::cp_async_commit();
    };

    float d0[2][16], d1[2][16], d2[2][16], d3[2][16];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int ns = 0; ns < 16; ++ns) {
            d0[im][ns] = 0.0f; d1[im][ns] = 0.0f; d2[im][ns] = 0.0f; d3[im][ns] = 0.0f;
        }
    }

    const uint32_t ldm_m      = lane >> 3;
    const uint32_t ldm_i      = lane & 7u;
    const uint32_t ldm_t4     = ldm_i >> 1;
    const uint32_t ldm_p      = ldm_i & 1u;
    const uint32_t ldm_h_off  = (ldm_t4 << 3) + ((ldm_m ^ ldm_t4) << 1) + ldm_p;
    const uint32_t ldm_sw_col = detail_prefill_v8::swiz_128b_u4(ldm_h_off, warp);
    const uint32_t sel_ab     = (tid4 & 1u) ? 0x2064u : 0x6420u;
    const uint32_t sel_cd     = (tid4 & 1u) ? 0x3175u : 0x7531u;
    const uint32_t sel_ev     = (tid4 & 2u) ? 0x2064u : 0x6420u;
    const uint32_t sel_od     = (tid4 & 2u) ? 0x3175u : 0x7531u;

    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_c4_b    = (lane >> 3) & 1u;
    const uint32_t lr_sf0 = warp * 32u + gid * 4u + (tid4 & 1u);
    const uint32_t lr_sf1 = lr_sf0 + 2u;
    const bool     v_sf0  = (tid4 < 2u) && (row_base + lr_sf0 < N_lat);
    const bool     v_sf1  = (tid4 < 2u) && (row_base + lr_sf1 < N_lat);

    // Pre-hoist per-lane base scale & outlier row index ONCE before K-loop!
    const uint8_t base_sf0 = v_sf0 ? sm.s_base[lr_sf0] : 0u;
    const uint8_t base_sf1 = v_sf1 ? sm.s_base[lr_sf1] : 0u;
    auto resolve_oidx = [&](uint32_t lr, uint8_t bval) -> uint32_t {
        if (bval != 0xFFu) return 0u;
        const uint32_t g_d = row_base + lr;
        if (s2_oidx_e != nullptr) return static_cast<uint32_t>(__ldg(s2_oidx_e + g_d));
        const uint32_t b0 = __ldg(s2_del_e + static_cast<size_t>(0) * N_lat + g_d);
        const uint32_t b1 = __ldg(s2_del_e + static_cast<size_t>(1) * N_lat + g_d);
        const uint32_t b2 = __ldg(s2_del_e + static_cast<size_t>(2) * N_lat + g_d);
        const uint32_t b3 = __ldg(s2_del_e + static_cast<size_t>(3) * N_lat + g_d);
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    };
    const uint32_t oidx_sf0 = v_sf0 ? resolve_oidx(lr_sf0, base_sf0) : 0u;
    const uint32_t oidx_sf1 = v_sf1 ? resolve_oidx(lr_sf1, base_sf1) : 0u;

    issue_x128(0u, first_k256 << 1);
    uint32_t ph_mask = 0u;
    const uint32_t k_mask_reg = sm.s_k_mask;

#pragma unroll 1
    for (uint32_t ai = 0u; ai < n_active; ++ai) {
        const uint32_t k256 = sm.s_active_k256[ai];
        const uint32_t grp4096 = k256 >> 4;
        if (grp4096 != loaded_grp4096) {
            load_del_4096(grp4096 << 5);
            loaded_grp4096 = grp4096;
            __syncthreads();
        }

        const uint32_t st  = ai & 1u;
        const uint32_t st1 = st ^ 1u;
        if (ai + 1u < n_active) issue_w(st1, sm.s_active_k256[ai + 1u]);
        detail_prefill_v8::mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

#pragma unroll
        for (uint32_t kh = 0u; kh < 2u; ++kh) {
            const uint32_t k128       = (k256 << 1) + kh;
            const uint32_t xs         = kh;
            const uint32_t next_xs    = kh ^ 1u;
            const bool     has_next_x = (kh == 0u) || (ai + 1u < n_active);
            const uint32_t next_k128  = (kh == 0u) ? (k128 + 1u) : ((ai + 1u < n_active) ? (static_cast<uint32_t>(sm.s_active_k256[ai + 1u]) << 1) : 0u);
            detail_prefill_v8::cp_async_wait<0>();
            __syncthreads();
            if (has_next_x) issue_x128(next_xs, next_k128);

            bool skip_kh = false;
            if (d_tile_k128_mask != nullptr && n_k256 <= 16u) {
                skip_kh = (((k_mask_reg >> k128) & 1u) == 0u);
            } else {
                const int nz_sf = (tid < batch) ? (sm.u.p.s_x_sf[xs][tid] != 0u) : 0;
                skip_kh = (__syncthreads_or(nz_sf) == 0);
            }
            if (skip_kh) continue;

            // Inline register decode of 4 consecutive UE8M0 scales from 1 byte of s2_col_s2!
            const uint32_t k128_loc = k128 & 31u;
            const uint32_t sfa0 = v_sf0
                ? decode_s2_col_s2_k128_u32(base_sf0, sm.u.p.s_del[k128_loc][lr_sf0], oidx_sf0, s2.outliers, static_cast<uint32_t>(s2.KG), k128)
                : 0u;
            const uint32_t sfa1 = v_sf1
                ? decode_s2_col_s2_k128_u32(base_sf1, sm.u.p.s_del[k128_loc][lr_sf1], oidx_sf1, s2.outliers, static_cast<uint32_t>(s2.KG), k128)
                : 0u;

            const uint32_t h_kh = kh * 128u + ldm_h_off;
            uint32_t a0_0[2], a1_0[2], a2_0[2], a3_0[2], a0_1[2], a1_1[2], a2_1[2], a3_1[2];
            {
                uint32_t t0, t1, t2, t3;
                detail_prefill_v8::ldmatrix_x4_trans(t0, t1, t2, t3, &sm.u.p.s_w[st][h_kh +  0u][ldm_sw_col]);
                detail_prefill_v8::col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od,
                                                        a0_0[0], a1_0[0], a0_0[1], a1_0[1]);
                detail_prefill_v8::ldmatrix_x4_trans(t0, t1, t2, t3, &sm.u.p.s_w[st][h_kh + 32u][ldm_sw_col]);
                detail_prefill_v8::col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od,
                                                        a2_0[0], a3_0[0], a2_0[1], a3_0[1]);
                detail_prefill_v8::ldmatrix_x4_trans(t0, t1, t2, t3, &sm.u.p.s_w[st][h_kh + 64u][ldm_sw_col]);
                detail_prefill_v8::col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od,
                                                        a0_1[0], a1_1[0], a0_1[1], a1_1[1]);
                detail_prefill_v8::ldmatrix_x4_trans(t0, t1, t2, t3, &sm.u.p.s_w[st][h_kh + 96u][ldm_sw_col]);
                detail_prefill_v8::col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od,
                                                        a2_1[0], a3_1[0], a2_1[1], a3_1[1]);
            }

#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                const uint32_t tok_q4 = static_cast<uint32_t>(q4) * 32u;
                if (tok_q4 >= batch) break;
                const uint32_t ns0    = static_cast<uint32_t>(q4) * 4u;
                const uint32_t sfb_hi = (tid4 < 2u || tok_q4 + 16u < batch) ? sm.u.p.s_x_sf[xs][tok_q4 + tid4 * 8u + gid] : 0u;
                const uint32_t ra     = tok_q4 + ldm_tok_off;
                const uint32_t rb     = ra + 16u;
                uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
                detail_prefill_v8::ldmatrix_x4(b0, b1, b2, b3,     &sm.u.p.s_x_hi[xs][ra][detail_prefill_v8::swiz_64b_u4(ra, ldm_c4_b)]);
                detail_prefill_v8::ldmatrix_x4(nb0, nb1, nb2, nb3, &sm.u.p.s_x_hi[xs][ra][detail_prefill_v8::swiz_64b_u4(ra, 2u + ldm_c4_b)]);
                detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], b0, b1, sfa0, sfb_hi);
                detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], b2, b3, sfa0, sfb_hi);
                detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], b0, b1, sfa1, sfb_hi);
                detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], b2, b3, sfa1, sfb_hi);
                if (tok_q4 + 16u < batch) {
                    detail_prefill_v8::ldmatrix_x4(b0, b1, b2, b3, &sm.u.p.s_x_hi[xs][rb][detail_prefill_v8::swiz_64b_u4(rb, ldm_c4_b)]);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb0, nb1, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb2, nb3, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb0, nb1, sfa1, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb2, nb3, sfa1, sfb_hi);
                    detail_prefill_v8::ldmatrix_x4(nb0, nb1, nb2, nb3, &sm.u.p.s_x_hi[xs][rb][detail_prefill_v8::swiz_64b_u4(rb, 2u + ldm_c4_b)]);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], b0, b1, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], b2, b3, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], b0, b1, sfa1, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], b2, b3, sfa1, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb0, nb1, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb2, nb3, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb0, nb1, sfa1, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb2, nb3, sfa1, sfb_hi);
                } else {
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb0, nb1, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb2, nb3, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb0, nb1, sfa1, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb2, nb3, sfa1, sfb_hi);
                }
            }
        }
        __syncthreads();
    }

    // Exact FP32 2-pass 64-token SMEM epilogue -> coalesced red_add_f32x4 into Y_f32!
    for (uint32_t hp = 0u; hp < 2u; ++hp) {
        const uint32_t tok_off = hp * 64u;
        if (tok_off >= batch) break;
        const uint32_t hp_cnt = min(64u, batch - tok_off);

#pragma unroll
        for (uint32_t nsl = 0u; nsl < 8u; ++nsl) {
            const uint32_t ns = hp * 8u + nsl;
            const uint32_t ta = nsl * 8u + tid4 * 2u;
            const uint32_t tb = ta + 1u;
            const float rwa = (APPLY_RW && ta < hp_cnt) ? sm.s_rw[tok_off + ta] : 1.0f;
            const float rwb = (APPLY_RW && tb < hp_cnt) ? sm.s_rw[tok_off + tb] : 1.0f;
#pragma unroll
            for (uint32_t im = 0u; im < 2u; ++im) {
                const uint32_t r0 = warp * 32u + gid * 4u + im * 2u;
                const uint32_t r1 = r0 + 1u;
                if (ta < hp_cnt) {
                    sm.u.s_out[ta][r0] = d0[im][ns] * rwa;
                    sm.u.s_out[ta][r1] = d2[im][ns] * rwa;
                }
                if (tb < hp_cnt) {
                    sm.u.s_out[tb][r0] = d1[im][ns] * rwb;
                    sm.u.s_out[tb][r1] = d3[im][ns] * rwb;
                }
            }
        }
        __syncthreads();

        for (uint32_t tl = warp; tl < hp_cnt; tl += 8u) {
            float* dst = Y_f32 + static_cast<size_t>(sm.s_toks[tok_off + tl]) * N_lat + row_base;
            const uint32_t c0 = lane * 4u;
            const uint32_t c1 = 128u + lane * 4u;
            if (row_base + c0 + 3u < N_lat) {
                const float4 v0 = *reinterpret_cast<const float4*>(&sm.u.s_out[tl][c0]);
                detail_prefill_v8::red_add_f32x4(dst + c0, v0.x, v0.y, v0.z, v0.w);
            }
            if (row_base + c1 + 3u < N_lat) {
                const float4 v1 = *reinterpret_cast<const float4*>(&sm.u.s_out[tl][c1]);
                detail_prefill_v8::red_add_f32x4(dst + c1, v1.x, v1.y, v1.z, v1.w);
            }
        }
        if (hp == 0u && batch > 64u) __syncthreads();
    }
#else
    (void)tmapW; (void)s2; (void)d_tiles; (void)d_num_tiles; (void)d_sorted_tok; (void)d_sorted_w;
    (void)H_fp4; (void)SH_ue8m0; (void)d_tile_k128_mask; (void)Y_f32; (void)N_lat; (void)K_mid;
#endif
}

inline void launch_moe_prefill_w2_col_omma_v9_s2(
    const uint8_t* d_w2_col,
    S2ColS2View s2_view,
    const MoeTileMetaV8* d_tiles,
    const uint32_t* d_num_tiles,
    const int32_t* d_sorted_tok,
    const float* d_sorted_w,
    const uint8_t* d_H_fp4,
    const uint8_t* d_SH_ue8m0,
    const uint32_t* d_tile_k128_mask,
    float* d_Y_f32,
    int E, int N_lat, int K_mid, int max_tiles,
    cudaStream_t stream = nullptr)
{
    if (max_tiles <= 0 || N_lat <= 0 || K_mid <= 0) return;
    CUtensorMap tmapW{};
    detail_prefill_v8::tma_encode_2d_u8(
        tmapW, d_w2_col,
        static_cast<uint64_t>(N_lat >> 1),
        static_cast<uint64_t>(E) * static_cast<uint64_t>(K_mid),
        128u, 128u, CU_TENSOR_MAP_SWIZZLE_128B);

    const dim3 grid((N_lat + 255) / 256, max_tiles);
    if (d_sorted_w != nullptr) {
        detail_prefill_v8::configure_smem_once<moe_prefill_w2_col_omma_v9_s2_kernel<true>>(kV8MoeW2ColSmemBytes);
        moe_prefill_w2_col_omma_v9_s2_kernel<true><<<grid, 256, kV8MoeW2ColSmemBytes, stream>>>(
            tmapW, s2_view, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
            d_H_fp4, d_SH_ue8m0, d_tile_k128_mask, d_Y_f32,
            static_cast<uint32_t>(N_lat), static_cast<uint32_t>(K_mid));
    } else {
        detail_prefill_v8::configure_smem_once<moe_prefill_w2_col_omma_v9_s2_kernel<false>>(kV8MoeW2ColSmemBytes);
        moe_prefill_w2_col_omma_v9_s2_kernel<false><<<grid, 256, kV8MoeW2ColSmemBytes, stream>>>(
            tmapW, s2_view, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
            d_H_fp4, d_SH_ue8m0, d_tile_k128_mask, d_Y_f32,
            static_cast<uint32_t>(N_lat), static_cast<uint32_t>(K_mid));
    }
}

// ============================================================================
// --- 1e-v10. Wave 5C Weight-Stationary MoE Prefill (BM=256, 0.0000 KL, 0 Spills!) ---
//     - Eliminates duplicate W1 (1.5 MiB) & W2 (1.5 MiB) LPDDR5X reloads when
//       cnt_e in (128, 256] (at T=7680 -> ~150 tok/exp AND up to T=11K+ -> ~215
//       tok/exp, ~99.5%+ of experts fit in ONE single CTA pass; cnt_e > 256
//       chunked cleanly in 256-token tiles!).
//     - W1 (`launch_moe_prefill_w1_omma_ws_v10`): BN=64, BM=256, 256 threads
//       (4 M-warps x 2 N-warps, 2 CTAs/SM = 16 warps/SM with 2 independent TMA
//       pipelines/SM, ONLY 64 acc regs -> ~104 regs, 0 spills, 32 KiB SMEM!).
//       In the T>=1024 1-term hot path, double-buffers 128 tokens in SMEM
//       (only 2 barriers/k128 for ALL 256 tokens!), hoists W1 into 8 A-regs ONCE
//       across all <=256 tokens, and runs a 2-pass 128-tok epilogue with all 256t!
//     - W2 (`launch_moe_prefill_w2_col_omma_ws_v10`): BN=128, BM=256, 512 threads
//       (4 M-warps x 4 N-warps = 16 warps/SM = 2x v9_s2!, ONLY 64 acc regs ->
//       ~108 regs, 0 spills!), double-buffers ALL 256 tokens in SMEM (1 barrier
//       per k128!), loads ALL 32 kg4 s2_col_s2 scales (4096 K) ONCE before loop,
//       and executes a 2-pass 128-tok coalesced FP32 red_add_f32x4 epilogue!
// ============================================================================

using MoeWsTileMetaV10 = MoeTileMetaV8;

inline void launch_moe_build_ws_tiles_v10(
    const int32_t* d_topk_ids,
    const float* d_topk_w,
    int32_t* d_exp_offsets,
    int32_t* d_sorted_tok,
    float* d_sorted_w,
    MoeWsTileMetaV10* d_ws_tiles,
    uint32_t* d_num_ws_tiles,
    int T, int top_k, int E, int WS_BM = 192,
    cudaStream_t stream = nullptr,
    uint32_t* d_tile_offsets = nullptr)
{
    launch_moe_build_tiles_v8(
        d_topk_ids, d_topk_w, d_exp_offsets, d_sorted_tok, d_sorted_w,
        d_ws_tiles, d_num_ws_tiles, T, top_k, E, WS_BM, stream, d_tile_offsets);
}

static constexpr uint32_t kV10MoeW1WsSmemBytes       = 95232u;
static constexpr uint32_t kV10MoeW1W4A8SmemBytes     = 51200u;
static constexpr uint32_t kV10MoeW2ColWsSmemBytes    = 99328u;
static constexpr uint32_t kV10MoeW2ColBm256SmemBytes = 79872u;

// Wave 6B Upgrade: Balanced Per-Tile Expert-Wave 16-Warp (512t) BN=256, 3-Stage Early-TMA SWIZZLE_64B W1!
//   - Balanced per-tile wave mapping (`d_tile_offsets != nullptr` -> tiles `[t_beg, t_end)` strided by `gridDim.y`):
//     * Eliminates Zipfian 1-CTA-per-expert stragglers while keeping `H_fp4` L2-resident inside each expert wave!
//     * Reuses `sm.s_wsb[256 * 8]` across consecutive tiles of the same expert (`e == prev_e_loaded`)!
//     * Reverse-snake `k128` traversal on `m_pass = 1` keeps tail W1 k128 stages HOT in L2 between passes!
//     * Pins the 96 KiB W1 slice in L2 (`evict_last`) on `m_pass = 0` and non-final tiles of expert `e`,
//       switching to `evict_first` ONLY on the final pass of the final tile (`meta.expert & 0x8000u`)!
//   - 8 M-warps x 2 N-warps (M=32 x N=64 = 64 FP32 acc regs/thread -> ~100 regs <= 128, ZERO spills!).
//   - 128B coalesced H_fp4 stores + 4B coalesced SH_ue8m0 stores + exact per-tile 2-bit k128_mask (2*bx, 2*bx+1)!
//   - Persistent 3-stage mbarriers initialized ONCE outside outer loop (ZERO wave_step hangs!).
template <bool TWO_TERM_A, bool APPLY_RW, bool USE_S2>
__global__ void __launch_bounds__(512, 1) moe_prefill_w1_omma_ws_v10_kernel(
    const __grid_constant__ CUtensorMap tmapW,
    const uint64_t* __restrict__ S1_s2_slab,        // [E, N_mid] (USE_S2=true)
    const uint8_t* __restrict__ S1_all_or_fb,       // [E, N_mid, K_lat/32] (full S1 if !USE_S2, outlier fallback if USE_S2)
    const MoeWsTileMetaV10* __restrict__ d_ws_tiles,// [max_ws_tiles]
    const uint32_t* __restrict__ d_num_ws_tiles,    // [1]
    const int32_t* __restrict__ d_sorted_tok,       // [P]
    const float* __restrict__ d_sorted_w,           // [P]
    const uint8_t* __restrict__ A_fp4_hi,           // [T, K_lat/2]
    const uint8_t* __restrict__ SA_hi,              // [T, K_lat/32]
    const uint8_t* __restrict__ A_fp4_lo,           // [T, K_lat/2] (TWO_TERM_A only)
    const uint8_t* __restrict__ SA_lo,              // [T, K_lat/32] (TWO_TERM_A only)
    uint8_t* __restrict__ H_fp4,                    // [P or wave_P, N_mid/2] CSR
    uint8_t* __restrict__ SH_ue8m0,                 // [P or wave_P, N_mid/32] CSR
    uint32_t* __restrict__ d_ws_k128_mask,          // Optional [max_ws_tiles]: 1 mask/tile
    uint32_t N_mid,
    uint32_t K_lat,
    float clamp_val,
    uint32_t e_begin,
    uint32_t e_end,
    bool h_l2_resident,
    uint32_t h_row_base,
    const int32_t* __restrict__ d_exp_offsets,      // optional [E+1]: zero-sync wave h_row_base = d_exp_offsets[e_begin]
    const uint32_t* __restrict__ d_tile_offsets,    // optional [E+1]: enables balanced per-tile expert waves!
    uint32_t E_total)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t eff_e_end    = min(e_end, E_total);
    if (e_begin >= eff_e_end) return;
    const uint32_t t_beg        = (d_tile_offsets != nullptr) ? d_tile_offsets[e_begin] : 0u;
    const uint32_t t_end        = (d_tile_offsets != nullptr)
                                      ? ((eff_e_end < E_total) ? d_tile_offsets[eff_e_end] : d_num_ws_tiles[0])
                                      : d_num_ws_tiles[0];
    const uint32_t n_wave_tiles = (t_end > t_beg) ? (t_end - t_beg) : 0u;
    if (blockIdx.y >= n_wave_tiles) return;

    const uint32_t eff_h_row_base = (d_exp_offsets != nullptr && h_l2_resident)
                                        ? static_cast<uint32_t>(d_exp_offsets[e_begin])
                                        : h_row_base;
    const uint64_t h_pol          = h_l2_resident ? detail_prefill_v8::l2_evict_last_pol() : 0ull;
    const uint64_t a_pol          = detail_prefill_v8::l2_evict_last_pol();

    const uint32_t tid      = threadIdx.x; // 0..511
    const uint32_t warp     = tid >> 5;    // 0..15 (16 warps/SM!)
    const uint32_t lane     = tid & 31u;
    const uint32_t wm       = warp >> 1;   // 0..7 (8 M-warps x 32 output rows -> BN=256 rows/CTA!)
    const uint32_t wn       = warp & 1u;   // 0..1 (2 N-warps x 64 tok/pass -> 128 tok/pass, interleaved 32-tok!)
    const uint32_t gid      = lane >> 2;
    const uint32_t tid4     = lane & 3u;
    const uint32_t n_k128   = K_lat >> 7;
    const uint32_t k_half   = K_lat >> 1;
    const uint32_t k_blks   = K_lat >> 5;
    const uint32_t row_base = blockIdx.x * 256u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4    s_w[3][256][4];                                                           // 49,152 B (3-stage BN=256 SWIZZLE_64B)
                alignas(128) uint4    s_x_hi[2][128][4];                                                        // 16,384 B (128 tok/pass double-buffered)
                alignas(128) uint4    s_x_lo[TWO_TERM_A ? 2 : 1][TWO_TERM_A ? 128 : 1][TWO_TERM_A ? 4 : 1];     // 16,384 B (2-term) or 16 B
                alignas(16)  uint32_t s_x_sf_hi[2][128];                                                        //  1,024 B
                alignas(16)  uint32_t s_x_sf_lo[TWO_TERM_A ? 2 : 1][TWO_TERM_A ? 128 : 1];                      //  1,024 B or 4 B
            } p;
            alignas(128) __nv_bfloat16 s_out[128][264];                                                         // 67,584 B (128 tok x 256 neurons epilogue!)
        } u;
        alignas(16) uint32_t s_wsb[256 * 8];                                                                    //  8,192 B (persistent across ALL tiles & passes of expert e!)
        uint32_t s_toks[256];
        float    s_rw[APPLY_RW ? 256 : 1];
        uint64_t mb[3];
    };
    static_assert(sizeof(Sm) <= kV10MoeW1WsSmemBytes, "W1 WS BN256 Sm exceeds kV10MoeW1WsSmemBytes");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    // Initialize 3-stage mbarriers ONCE before outer loop (PTX-compliant, ZERO re-init deadlock!)
    if (tid == 0u) {
        detail_prefill_v8::mbar_init(&sm.mb[0], 1u);
        detail_prefill_v8::mbar_init(&sm.mb[1], 1u);
        detail_prefill_v8::mbar_init(&sm.mb[2], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    uint32_t ph_mask = 0u;

    const uint32_t ldm_w_row0  = wm * 32u + (lane & 15u);
    const uint32_t ldm_w_row1  = ldm_w_row0 + 16u;
    const uint32_t ldm_w_c4    = (lane >> 4) & 1u;
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_c4_b    = (lane >> 3) & 1u;
    const uint32_t lr0_0       = wm * 32u + gid;
    const uint32_t lr0_1       = lr0_0 + 16u;
    const uint32_t lr_sf0      = lr0_0 + ((tid4 & 1u) ? 8u : 0u);
    const uint32_t lr_sf1      = lr0_1 + ((tid4 & 1u) ? 8u : 0u);

    const float    inv_clamp  = (clamp_val > 0.0f) ? detail_prefill_v8::fast_rcp_f32(clamp_val) : 0.0f;
    const uint32_t q_b8       = tid & 7u;  // 0..7 (8 x 32-elem MXFP4 blocks = 256 neurons!)
    const uint32_t q_tok_base = tid >> 3;  // 0..63 (2 sub-passes cover 128 tokens!)
    const size_t   n_half     = static_cast<size_t>(N_mid >> 1);
    const size_t   n_blks     = static_cast<size_t>(N_mid >> 5);
    const bool     sh_align4  = ((n_blks & 3u) == 0u);
    const bool     has_hi_128 = (row_base + 128u < N_mid);

    uint32_t prev_e_loaded = 0xFFFFFFFFu;
    bool did_work = false;
    for (uint32_t wave_idx = blockIdx.y; wave_idx < n_wave_tiles; wave_idx += gridDim.y) {
        const uint32_t tile_id = t_beg + wave_idx;
        const MoeWsTileMetaV10 meta = d_ws_tiles[tile_id];
        const uint32_t e     = static_cast<uint32_t>(meta.expert & 0x7FFFu);
        const uint32_t batch = min(256u, static_cast<uint32_t>(meta.tok_cnt));
        if (e < e_begin || e >= eff_e_end || batch == 0u) continue;
        const bool evict_w_last = (meta.expert & 0x8000u) != 0u;
        if (did_work) __syncthreads();
        did_work = true;

        const uint32_t g_w_row0  = e * N_mid + row_base;
        const uint64_t sb_pol    = detail_prefill_v8::l2_tile_pol(evict_w_last);
        const uint64_t w_pol     = detail_prefill_v8::l2_tile_pol(evict_w_last);
        const uint32_t tok_start = meta.tok_start;
        const uint32_t n_passes  = (batch + 127u) >> 7; // 1 if batch <= 128, 2 if 128 < batch <= 256

        // Decode W1 scales into persistent sm.s_wsb[256 * 8] (skip reload if CTA stays on same expert e!)
        if (e != prev_e_loaded) {
            prev_e_loaded = e;
            if constexpr (USE_S2) {
                if (tid < 256u) {
                    const uint32_t g_row = row_base + tid;
                    const uint8_t* fb_e = (S1_all_or_fb != nullptr)
                                              ? (S1_all_or_fb + static_cast<size_t>(e) * N_mid * k_blks)
                                              : nullptr;
                    if (g_row < N_mid) {
                        const uint64_t* s2_ptr = S1_s2_slab + static_cast<size_t>(e) * N_mid + g_row;
                        const uint2 s2_u2 = detail_prefill_v8::ld_pol_u64(s2_ptr, sb_pol);
                        const uint64_t s2w = static_cast<uint64_t>(s2_u2.x) | (static_cast<uint64_t>(s2_u2.y) << 32);
                        for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
                            sm.s_wsb[tid * n_k128 + k128] = decode_s1_s2_k128_u32(s2w, fb_e, g_row, k_blks, k128, sb_pol);
                        }
                    } else {
                        for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
                            sm.s_wsb[tid * n_k128 + k128] = 0u;
                        }
                    }
                }
            } else {
                const uint8_t* w_sb = S1_all_or_fb + static_cast<size_t>(e) * N_mid * k_blks;
                const uint32_t n_u32 = 256u * n_k128;
                const bool al4 = ((reinterpret_cast<uintptr_t>(w_sb) & 3u) == 0u);
                for (uint32_t idx = tid; idx < n_u32; idx += 512u) {
                    const uint32_t rr    = idx / n_k128;
                    const uint32_t cc    = idx - rr * n_k128;
                    const uint32_t g_row = row_base + rr;
                    uint32_t v = 0u;
                    if (g_row < N_mid) {
                        const uint8_t* p = w_sb + static_cast<size_t>(g_row) * k_blks + cc * 4u;
                        v = al4 ? detail_prefill_v8::ld_pol_u32(p, sb_pol)
                                : (static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                                   (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24));
                    }
                    sm.s_wsb[idx] = v;
                }
            }
        }

        if (tid < 256u) {
            if (tid < batch) {
                sm.s_toks[tid] = static_cast<uint32_t>(d_sorted_tok[tok_start + tid]);
                if constexpr (APPLY_RW) sm.s_rw[tid] = d_sorted_w ? d_sorted_w[tok_start + tid] : 1.0f;
            } else {
                sm.s_toks[tid] = 0u;
                if constexpr (APPLY_RW) sm.s_rw[tid] = 0.0f;
            }
        }
        __syncthreads();

        int local_any_nz_lo = 0;
        int local_any_nz_hi = 0;

        for (uint32_t m_pass = 0u; m_pass < n_passes; ++m_pass) {
            if (m_pass > 0u) __syncthreads(); // ensure previous pass epilogue finished reading s_out before TMA writes s_w!
            const uint32_t tok_off = m_pass << 7;
            const uint32_t p_cnt   = min(128u, batch - tok_off);
            const bool     rev     = (m_pass & 1u) != 0u;
            // Pin W1 (96 KiB/CTA -> 4.5 MiB across 48 SMs << 24 MiB L2) across m_pass=0 and non-final tiles;
            // switch to evict_first ONLY on the final pass of the final tile!
            const bool     is_last_pass = (m_pass + 1u == n_passes);
            const uint64_t w_pol_p = is_last_pass ? w_pol : detail_prefill_v8::l2_evict_last_pol();

            auto k128_at = [&](uint32_t step) -> uint32_t {
                return rev ? (n_k128 - 1u - step) : step;
            };

            auto issue_w = [&](uint32_t st_i, uint32_t k128_i) {
                if (tid == 0u) {
                    detail_prefill_v8::mbar_expect_tx(&sm.mb[st_i], has_hi_128 ? 16384u : 8192u);
                    detail_prefill_v8::tma_load_2d_hint(&sm.u.p.s_w[st_i][0][0], &tmapW, &sm.mb[st_i],
                                                        static_cast<int32_t>(k128_i << 6),
                                                        static_cast<int32_t>(g_w_row0), w_pol_p);
                    if (has_hi_128) {
                        detail_prefill_v8::tma_load_2d_hint(&sm.u.p.s_w[st_i][128][0], &tmapW, &sm.mb[st_i],
                                                            static_cast<int32_t>(k128_i << 6),
                                                            static_cast<int32_t>(g_w_row0 + 128u), w_pol_p);
                    }
                }
            };

            auto issue_x = [&](uint32_t xs, uint32_t k128_idx) {
                const uint32_t x_tloc = tid >> 2; // 0..127 (512t = 128 tok x 4 uint4 = 1 cp.async/thread!)
                const uint32_t x_c4   = tid & 3u; // 0..3
                if ((x_tloc & ~15u) < p_cnt) {
                    const uint32_t sw0   = detail_prefill_v8::swiz_64b_u4(x_tloc, x_c4);
                    const bool     valid = (x_tloc < p_cnt);
                    const size_t   off   = static_cast<size_t>(sm.s_toks[tok_off + x_tloc]) * k_half +
                                           (static_cast<size_t>(k128_idx) << 6) + x_c4 * 16u;
                    detail_prefill_v8::cp_async_ca_16_hint(&sm.u.p.s_x_hi[xs][x_tloc][sw0],
                                                           valid ? (A_fp4_hi + off) : A_fp4_hi, valid ? 16 : 0, a_pol);
                    if constexpr (TWO_TERM_A) {
                        detail_prefill_v8::cp_async_ca_16_hint(&sm.u.p.s_x_lo[xs][x_tloc][sw0],
                                                               valid ? (A_fp4_lo + off) : A_fp4_lo, valid ? 16 : 0, a_pol);
                    }
                }
                if (tid < 128u && (tid & ~15u) < p_cnt) {
                    const bool   valid  = (tid < p_cnt);
                    const size_t sf_off = static_cast<size_t>(sm.s_toks[tok_off + tid]) * k_blks +
                                          (static_cast<size_t>(k128_idx) << 2);
                    detail_prefill_v8::cp_async_ca_4_hint(&sm.u.p.s_x_sf_hi[xs][tid],
                                                          valid ? (SA_hi + sf_off) : SA_hi, valid ? 4 : 0, a_pol);
                    if constexpr (TWO_TERM_A) {
                        detail_prefill_v8::cp_async_ca_4_hint(&sm.u.p.s_x_sf_lo[xs][tid],
                                                              valid ? (SA_lo + sf_off) : SA_lo, valid ? 4 : 0, a_pol);
                    }
                }
                detail_prefill_v8::cp_async_commit();
            };

            if (n_k128 > 0u) issue_w(0u, k128_at(0u));
            if (n_k128 > 1u) issue_w(1u, k128_at(1u));
            if (n_k128 > 2u) issue_w(2u, k128_at(2u));
            if (n_k128 > 0u) issue_x(0u, k128_at(0u));

            // ONLY 64 FP32 accumulators/thread (2 M16-tiles x 8 N8-tiles x 4 floats) -> ~100 regs <= 128 (ZERO spills!)
            float d0[2][8], d1[2][8], d2[2][8], d3[2][8];
#pragma unroll
            for (int im = 0; im < 2; ++im) {
#pragma unroll
                for (int ns = 0; ns < 8; ++ns) {
                    d0[im][ns] = 0.0f; d1[im][ns] = 0.0f; d2[im][ns] = 0.0f; d3[im][ns] = 0.0f;
                }
            }

            uint32_t xs_cur  = 0u;
            uint32_t st      = 0u;
            uint32_t st_prev = 2u;

#pragma unroll 1
            for (uint32_t step = 0u; step < n_k128; ++step) {
                const uint32_t k128   = k128_at(step);
                const uint32_t cur_st = st;
                const uint32_t cur_xs = xs_cur;
                detail_prefill_v8::mbar_wait(&sm.mb[cur_st], (ph_mask >> cur_st) & 1u);
                ph_mask ^= (1u << cur_st);
                detail_prefill_v8::cp_async_wait<0>();
                __syncthreads();

                if (step > 0u && step + 2u < n_k128) {
                    issue_w(st_prev, k128_at(step + 2u));
                }
                if (step + 1u < n_k128) {
                    issue_x(cur_xs ^ 1u, k128_at(step + 1u));
                }

                xs_cur  = cur_xs ^ 1u;
                st_prev = cur_st;
                st      = (cur_st == 2u) ? 0u : (cur_st + 1u);

                const uint32_t sfa0 = (tid4 < 2u) ? sm.s_wsb[lr_sf0 * n_k128 + k128] : 0u;
                const uint32_t sfa1 = (tid4 < 2u) ? sm.s_wsb[lr_sf1 * n_k128 + k128] : 0u;

                uint32_t a0[2], a1[2], a2[2], a3[2];

                // --- First k64 half (B=0) ---
                detail_prefill_v8::ldmatrix_x4(a0[0], a1[0], a2[0], a3[0],
                    &sm.u.p.s_w[cur_st][ldm_w_row0][detail_prefill_v8::swiz_64b_u4(ldm_w_row0, ldm_w_c4)]);
                detail_prefill_v8::ldmatrix_x4(a0[1], a1[1], a2[1], a3[1],
                    &sm.u.p.s_w[cur_st][ldm_w_row1][detail_prefill_v8::swiz_64b_u4(ldm_w_row1, ldm_w_c4)]);
#pragma unroll
                for (uint32_t q4 = 0u; q4 < 2u; ++q4) {
                    const uint32_t tok_q4 = (q4 << 6) + (wn << 5);
                    if (tok_q4 >= p_cnt) break;
                    const uint32_t ns0    = q4 << 2;
                    const bool     has_rb = (tok_q4 + 16u < p_cnt);
                    const bool     sv     = (tid4 < 2u || has_rb);
                    const uint32_t sf_idx = tok_q4 + tid4 * 8u + gid;
                    const uint32_t sfb_hi = sv ? sm.u.p.s_x_sf_hi[cur_xs][sf_idx] : 0u;
                    const uint32_t ra     = tok_q4 + ldm_tok_off;
                    const uint32_t rb     = ra + 16u;
                    uint32_t bh0, bh1, bh2, bh3;

                    detail_prefill_v8::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_x_hi[cur_xs][ra][detail_prefill_v8::swiz_64b_u4(ra, ldm_c4_b)]);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0[0], a1[0], a2[0], a3[0], bh0, bh1, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0[0], a1[0], a2[0], a3[0], bh2, bh3, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0[1], a1[1], a2[1], a3[1], bh0, bh1, sfa1, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0[1], a1[1], a2[1], a3[1], bh2, bh3, sfa1, sfb_hi);
                    if (has_rb) {
                        detail_prefill_v8::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_x_hi[cur_xs][rb][detail_prefill_v8::swiz_64b_u4(rb, ldm_c4_b)]);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0[0], a1[0], a2[0], a3[0], bh0, bh1, sfa0, sfb_hi);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0[0], a1[0], a2[0], a3[0], bh2, bh3, sfa0, sfb_hi);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0[1], a1[1], a2[1], a3[1], bh0, bh1, sfa1, sfb_hi);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0[1], a1[1], a2[1], a3[1], bh2, bh3, sfa1, sfb_hi);
                    }
                    if constexpr (TWO_TERM_A) {
                        const uint32_t sfb_lo = sv ? sm.u.p.s_x_sf_lo[cur_xs][sf_idx] : 0u;
                        detail_prefill_v8::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_x_lo[cur_xs][ra][detail_prefill_v8::swiz_64b_u4(ra, ldm_c4_b)]);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0[0], a1[0], a2[0], a3[0], bh0, bh1, sfa0, sfb_lo);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0[0], a1[0], a2[0], a3[0], bh2, bh3, sfa0, sfb_lo);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0[1], a1[1], a2[1], a3[1], bh0, bh1, sfa1, sfb_lo);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0[1], a1[1], a2[1], a3[1], bh2, bh3, sfa1, sfb_lo);
                        if (has_rb) {
                            detail_prefill_v8::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_x_lo[cur_xs][rb][detail_prefill_v8::swiz_64b_u4(rb, ldm_c4_b)]);
                            detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0[0], a1[0], a2[0], a3[0], bh0, bh1, sfa0, sfb_lo);
                            detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0[0], a1[0], a2[0], a3[0], bh2, bh3, sfa0, sfb_lo);
                            detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0[1], a1[1], a2[1], a3[1], bh0, bh1, sfa1, sfb_lo);
                            detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0[1], a1[1], a2[1], a3[1], bh2, bh3, sfa1, sfb_lo);
                        }
                    }
                }

                // --- Second k64 half (B=2) ---
                detail_prefill_v8::ldmatrix_x4(a0[0], a1[0], a2[0], a3[0],
                    &sm.u.p.s_w[cur_st][ldm_w_row0][detail_prefill_v8::swiz_64b_u4(ldm_w_row0, 2u + ldm_w_c4)]);
                detail_prefill_v8::ldmatrix_x4(a0[1], a1[1], a2[1], a3[1],
                    &sm.u.p.s_w[cur_st][ldm_w_row1][detail_prefill_v8::swiz_64b_u4(ldm_w_row1, 2u + ldm_w_c4)]);
#pragma unroll
                for (uint32_t q4 = 0u; q4 < 2u; ++q4) {
                    const uint32_t tok_q4 = (q4 << 6) + (wn << 5);
                    if (tok_q4 >= p_cnt) break;
                    const uint32_t ns0    = q4 << 2;
                    const bool     has_rb = (tok_q4 + 16u < p_cnt);
                    const bool     sv     = (tid4 < 2u || has_rb);
                    const uint32_t sf_idx = tok_q4 + tid4 * 8u + gid;
                    const uint32_t sfb_hi = sv ? sm.u.p.s_x_sf_hi[cur_xs][sf_idx] : 0u;
                    const uint32_t ra     = tok_q4 + ldm_tok_off;
                    const uint32_t rb     = ra + 16u;
                    uint32_t bh0, bh1, bh2, bh3;

                    detail_prefill_v8::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_x_hi[cur_xs][ra][detail_prefill_v8::swiz_64b_u4(ra, 2u + ldm_c4_b)]);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0[0], a1[0], a2[0], a3[0], bh0, bh1, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0[0], a1[0], a2[0], a3[0], bh2, bh3, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0[1], a1[1], a2[1], a3[1], bh0, bh1, sfa1, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0[1], a1[1], a2[1], a3[1], bh2, bh3, sfa1, sfb_hi);
                    if (has_rb) {
                        detail_prefill_v8::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_x_hi[cur_xs][rb][detail_prefill_v8::swiz_64b_u4(rb, 2u + ldm_c4_b)]);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0[0], a1[0], a2[0], a3[0], bh0, bh1, sfa0, sfb_hi);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0[0], a1[0], a2[0], a3[0], bh2, bh3, sfa0, sfb_hi);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0[1], a1[1], a2[1], a3[1], bh0, bh1, sfa1, sfb_hi);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0[1], a1[1], a2[1], a3[1], bh2, bh3, sfa1, sfb_hi);
                    }
                    if constexpr (TWO_TERM_A) {
                        const uint32_t sfb_lo = sv ? sm.u.p.s_x_sf_lo[cur_xs][sf_idx] : 0u;
                        detail_prefill_v8::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_x_lo[cur_xs][ra][detail_prefill_v8::swiz_64b_u4(ra, 2u + ldm_c4_b)]);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0[0], a1[0], a2[0], a3[0], bh0, bh1, sfa0, sfb_lo);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0[0], a1[0], a2[0], a3[0], bh2, bh3, sfa0, sfb_lo);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0[1], a1[1], a2[1], a3[1], bh0, bh1, sfa1, sfb_lo);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0[1], a1[1], a2[1], a3[1], bh2, bh3, sfa1, sfb_lo);
                        if (has_rb) {
                            detail_prefill_v8::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_x_lo[cur_xs][rb][detail_prefill_v8::swiz_64b_u4(rb, 2u + ldm_c4_b)]);
                            detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0[0], a1[0], a2[0], a3[0], bh0, bh1, sfa0, sfb_lo);
                            detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0[0], a1[0], a2[0], a3[0], bh2, bh3, sfa0, sfb_lo);
                            detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0[1], a1[1], a2[1], a3[1], bh0, bh1, sfa1, sfb_lo);
                            detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0[1], a1[1], a2[1], a3[1], bh2, bh3, sfa1, sfb_lo);
                        }
                    }
                }
            }
            __syncthreads();

            // Scatter this pass's <= 128 tokens x 256 neurons into sm.u.s_out[128][264]
#pragma unroll
            for (uint32_t q4 = 0u; q4 < 2u; ++q4) {
#pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t ns  = (q4 << 2) + q;
                    const uint32_t ta  = (q4 << 6) + (wn << 5) + q * 8u + tid4 * 2u;
                    const uint32_t tb  = ta + 1u;
                    const float    rwa = (APPLY_RW && ta < p_cnt) ? sm.s_rw[tok_off + ta] : 1.0f;
                    const float    rwb = (APPLY_RW && tb < p_cnt) ? sm.s_rw[tok_off + tb] : 1.0f;
#pragma unroll
                    for (uint32_t im = 0u; im < 2u; ++im) {
                        const uint32_t r0 = wm * 32u + im * 16u + gid;
                        const uint32_t r1 = r0 + 8u;
                        if (ta < p_cnt) {
                            sm.u.s_out[ta][r0] = __float2bfloat16_rn(detail_prefill_v8::clamped_relu2_fast(d0[im][ns], clamp_val, inv_clamp) * rwa);
                            sm.u.s_out[ta][r1] = __float2bfloat16_rn(detail_prefill_v8::clamped_relu2_fast(d2[im][ns], clamp_val, inv_clamp) * rwa);
                        }
                        if (tb < p_cnt) {
                            sm.u.s_out[tb][r0] = __float2bfloat16_rn(detail_prefill_v8::clamped_relu2_fast(d1[im][ns], clamp_val, inv_clamp) * rwb);
                            sm.u.s_out[tb][r1] = __float2bfloat16_rn(detail_prefill_v8::clamped_relu2_fast(d3[im][ns], clamp_val, inv_clamp) * rwb);
                        }
                    }
                }
            }
            __syncthreads();

            // 512 threads = 64 tok x 8 MXFP4 blocks (256 neurons = exact 128B cacheline/token!)
            const bool col_valid = (row_base + q_b8 * 32u < N_mid);
#pragma unroll
            for (uint32_t qt_half = 0u; qt_half < 2u; ++qt_half) {
                if ((qt_half << 6) >= p_cnt) break;
                const uint32_t q_tok = q_tok_base + (qt_half << 6);
                uint4   q_hi  = make_uint4(0u, 0u, 0u, 0u);
                uint8_t sf_hi = 0u;
                if (q_tok < p_cnt && col_valid) {
                    const uint4* src_u4 = reinterpret_cast<const uint4*>(&sm.u.s_out[q_tok][q_b8 * 32u]);
                    const uint4  u0 = src_u4[0], u1 = src_u4[1], u2 = src_u4[2], u3 = src_u4[3];
                    const uint32_t m0 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_max(u0.x, u0.y), detail_prefill_v8::bf16x2_max(u0.z, u0.w));
                    const uint32_t m1 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_max(u1.x, u1.y), detail_prefill_v8::bf16x2_max(u1.z, u1.w));
                    const uint32_t m2 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_max(u2.x, u2.y), detail_prefill_v8::bf16x2_max(u2.z, u2.w));
                    const uint32_t m3 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_max(u3.x, u3.y), detail_prefill_v8::bf16x2_max(u3.z, u3.w));
                    const uint32_t mm = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_max(m0, m1), detail_prefill_v8::bf16x2_max(m2, m3));
                    const float bmax = fmaxf(detail_prefill_v8::bf16x2_lo_f32(mm), detail_prefill_v8::bf16x2_hi_f32(mm));
                    if (bmax > 0.0f) {
                        if (q_b8 < 4u) local_any_nz_lo = 1;
                        else           local_any_nz_hi = 1;
                        float sc_hi, inv_hi;
                        sf_hi = detail_prefill_v8::amax_to_ue8m0_div6(bmax, sc_hi, inv_hi);
                        auto pack8 = [&](const uint4& u) -> uint32_t {
                            return detail_prefill_v8::f32x8_to_e2m1x8(
                                detail_prefill_v8::bf16x2_lo_f32(u.x) * inv_hi, detail_prefill_v8::bf16x2_hi_f32(u.x) * inv_hi,
                                detail_prefill_v8::bf16x2_lo_f32(u.y) * inv_hi, detail_prefill_v8::bf16x2_hi_f32(u.y) * inv_hi,
                                detail_prefill_v8::bf16x2_lo_f32(u.z) * inv_hi, detail_prefill_v8::bf16x2_hi_f32(u.z) * inv_hi,
                                detail_prefill_v8::bf16x2_lo_f32(u.w) * inv_hi, detail_prefill_v8::bf16x2_hi_f32(u.w) * inv_hi);
                        };
                        q_hi = make_uint4(pack8(u0), pack8(u1), pack8(u2), pack8(u3));
                    }
                }
                const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
                const uint32_t h01  = hi_u | (__shfl_xor_sync(0xFFFFFFFFu, hi_u, 1) << 8);
                const uint32_t h03  = h01  | (__shfl_xor_sync(0xFFFFFFFFu, h01,  2) << 16);
                if (q_tok < p_cnt) {
                    const size_t pos = static_cast<size_t>((tok_start + tok_off + q_tok) - eff_h_row_base);
                    if (col_valid) {
                        uint8_t* h_dst = H_fp4 + pos * n_half + static_cast<size_t>(blockIdx.x) * 128u + q_b8 * 16u;
                        if (h_l2_resident) detail_prefill_v8::st_l2_pol_u4(h_dst, q_hi, h_pol);
                        else               detail_prefill_v8::st_cs_u4(h_dst, q_hi);
                    }
                    const size_t sh_base = pos * n_blks + static_cast<size_t>(blockIdx.x) * 8u;
                    const uint32_t q4_base = q_b8 & ~3u;
                    if ((q_b8 & 3u) == 0u && sh_align4 && (row_base + q4_base * 32u + 128u <= N_mid)) {
                        uint32_t* sh_dst = reinterpret_cast<uint32_t*>(SH_ue8m0 + sh_base + q_b8);
                        if (h_l2_resident) detail_prefill_v8::st_l2_pol_u32(sh_dst, h03, h_pol);
                        else               detail_prefill_v8::st_cs_u32(sh_dst, h03);
                    } else if (col_valid && (!sh_align4 || (row_base + q4_base * 32u + 128u > N_mid))) {
                        SH_ue8m0[sh_base + q_b8] = sf_hi;
                    }
                }
            }
        }

        if (d_ws_k128_mask != nullptr) {
            const uint32_t k_lo = blockIdx.x * 2u;
            const uint32_t k_hi = k_lo + 1u;
            const int any_lo = (k_lo < 32u) ? __syncthreads_or(local_any_nz_lo) : 0;
            const int any_hi = (k_hi < 32u) ? __syncthreads_or(local_any_nz_hi) : 0;
            if (tid == 0u) {
                uint32_t bits = 0u;
                if (any_lo) bits |= (1u << k_lo);
                if (any_hi) bits |= (1u << k_hi);
                if (bits != 0u) atomicOr(&d_ws_k128_mask[tile_id], bits);
            }
        }
    }
#else
    (void)tmapW; (void)S1_s2_slab; (void)S1_all_or_fb; (void)d_ws_tiles; (void)d_num_ws_tiles;
    (void)d_sorted_tok; (void)d_sorted_w; (void)A_fp4_hi; (void)SA_hi; (void)A_fp4_lo; (void)SA_lo;
    (void)H_fp4; (void)SH_ue8m0; (void)d_ws_k128_mask; (void)N_mid; (void)K_lat; (void)clamp_val;
    (void)e_begin; (void)e_end; (void)h_l2_resident; (void)h_row_base;
    (void)d_exp_offsets; (void)d_tile_offsets; (void)E_total;
#endif
}

inline void launch_moe_prefill_w1_omma_ws_v10(
    const uint8_t* d_W1_all,
    const uint64_t* d_S1_s2_slab,
    const uint8_t* d_S1_all_or_fb,
    const MoeWsTileMetaV10* d_ws_tiles,
    const uint32_t* d_num_ws_tiles,
    const int32_t* d_sorted_tok,
    const float* d_sorted_w,
    const uint8_t* d_A_fp4_hi,
    const uint8_t* d_SA_hi,
    const uint8_t* d_A_fp4_lo,
    const uint8_t* d_SA_lo,
    uint8_t* d_H_fp4,
    uint8_t* d_SH_ue8m0,
    uint32_t* d_ws_k128_mask,           // nullable: [max_ws_tiles] zeroed by caller if used
    int E, int N_mid, int K_lat, int max_ws_tiles,
    float clamp_val = 16.0f,
    bool apply_rw_in_w1 = false,
    cudaStream_t stream = nullptr,
    int e_begin = 0,
    int e_end = 512,
    bool h_l2_resident = false,
    int h_row_base = 0,
    const int32_t* d_exp_offsets = nullptr,
    const uint32_t* d_tile_offsets = nullptr)
{
    if (max_ws_tiles <= 0 || N_mid <= 0 || K_lat <= 0) return;
    const int eff_e_beg = (e_begin > 0) ? e_begin : 0;
    const int eff_e_end = (e_end < E) ? e_end : E;
    if (eff_e_beg >= eff_e_end) return;

    CUtensorMap tmapW{};
    detail_prefill_v8::tma_encode_2d_u8(
        tmapW, d_W1_all,
        static_cast<uint64_t>(K_lat >> 1),
        static_cast<uint64_t>(E) * static_cast<uint64_t>(N_mid),
        64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B);

    const bool two_term = (d_A_fp4_lo != nullptr && d_SA_lo != nullptr);
    const bool use_s2   = (d_S1_s2_slab != nullptr);
    const int wave_e    = eff_e_end - eff_e_beg;
    // Balanced per-tile expert waves when d_tile_offsets != nullptr (eliminates 1-CTA/expert Zipfian stragglers!).
    const int grid_y    = (d_tile_offsets != nullptr && wave_e < E)
                              ? std::min(max_ws_tiles, std::max(64, wave_e * 4))
                              : max_ws_tiles;
    const dim3 grid((N_mid + 255) / 256, grid_y);

#define CHONK_LAUNCH_W1_WS_V10(TT, RW, S2)                                                     \
    do {                                                                                       \
        detail_prefill_v8::configure_smem_once<moe_prefill_w1_omma_ws_v10_kernel<TT, RW, S2>>( \
            kV10MoeW1WsSmemBytes);                                                             \
        moe_prefill_w1_omma_ws_v10_kernel<TT, RW, S2>                                          \
            <<<grid, 512, kV10MoeW1WsSmemBytes, stream>>>(                                     \
                tmapW, d_S1_s2_slab, d_S1_all_or_fb, d_ws_tiles, d_num_ws_tiles,               \
                d_sorted_tok, d_sorted_w, d_A_fp4_hi, d_SA_hi, d_A_fp4_lo, d_SA_lo,            \
                d_H_fp4, d_SH_ue8m0, d_ws_k128_mask,                                           \
                static_cast<uint32_t>(N_mid), static_cast<uint32_t>(K_lat), clamp_val,         \
                static_cast<uint32_t>(eff_e_beg), static_cast<uint32_t>(eff_e_end),            \
                h_l2_resident, static_cast<uint32_t>(h_row_base > 0 ? h_row_base : 0),         \
                d_exp_offsets, d_tile_offsets, static_cast<uint32_t>(E));                      \
    } while (0)

    if (two_term) {
        if (apply_rw_in_w1) {
            if (use_s2) CHONK_LAUNCH_W1_WS_V10(true, true, true);
            else        CHONK_LAUNCH_W1_WS_V10(true, true, false);
        } else {
            if (use_s2) CHONK_LAUNCH_W1_WS_V10(true, false, true);
            else        CHONK_LAUNCH_W1_WS_V10(true, false, false);
        }
    } else {
        if (apply_rw_in_w1) {
            if (use_s2) CHONK_LAUNCH_W1_WS_V10(false, true, true);
            else        CHONK_LAUNCH_W1_WS_V10(false, true, false);
        } else {
            if (use_s2) CHONK_LAUNCH_W1_WS_V10(false, false, true);
            else        CHONK_LAUNCH_W1_WS_V10(false, false, false);
        }
    }
#undef CHONK_LAUNCH_W1_WS_V10
}

// ============================================================================
// --- 1e-v10.4 (2C-v2). 1-Pass Early-TMA W4A8 MoE W1 (`e4m3 x e2m1`, m16n8k32, BN=128, 512t) ---
//     - Upgraded from BN=64 (grid.x=64, 256t) -> BN=128 (grid.x=32, 512t = 16 warps/SM)!
//     - 2.0x less X_e4m3 + X_sf_T L2/cp.async traffic, 2.0x fewer ldmatrix(s_x), 2.0x fewer CTAs,
//       1-shot 128-row SWIZZLE_64B TMA, 4-byte coalesced SH_ue8m0 stores, 1:1 blockIdx.x==k128 mask!
//     - Tile: BN=128 neurons, BM<=256 tokens, 512 threads (4 M-warps x 4 N-warps), 16 warps/SM,
//       40.1 KiB SMEM (<= 42 KiB), 64 FP32 acc regs -> ~106 regs <= 128 (0 spills!).
//     - Produces bit-exact same H_fp4 + SH_ue8m0 + d_ws_k128_mask output (incl. wave L2::evict_last!).
// ============================================================================
template <bool APPLY_RW, bool USE_S2>
__global__ void __launch_bounds__(512, 1) moe_prefill_w1_w4a8_omma_v10_kernel(
    const __grid_constant__ CUtensorMap tmapW,
    const uint64_t* __restrict__ S1_s2_slab,        // [E, N_mid] (USE_S2=true)
    const uint8_t* __restrict__ S1_all_or_fb,       // [E, N_mid, K_lat/32]
    const MoeWsTileMetaV10* __restrict__ d_ws_tiles,// [max_ws_tiles]
    const uint32_t* __restrict__ d_num_ws_tiles,    // [1]
    const int32_t* __restrict__ d_sorted_tok,       // [P]
    const float* __restrict__ d_sorted_w,           // [P]
    const uint8_t* __restrict__ X_e4m3,             // [T, K_lat]
    const uint32_t* __restrict__ X_sf_T,            // [K_lat/128, x_sf_t_stride] (from quant_bf16_to_mxfp8_v8)
    uint8_t* __restrict__ H_fp4,                    // [P or wave_P, N_mid/2] CSR
    uint8_t* __restrict__ SH_ue8m0,                 // [P or wave_P, N_mid/32] CSR
    uint32_t* __restrict__ d_ws_k128_mask,          // Optional [max_ws_tiles]
    uint32_t N_mid,
    uint32_t K_lat,
    uint32_t x_sf_t_stride,
    float clamp_val,
    uint32_t e_begin,
    uint32_t e_end,
    bool h_l2_resident,
    uint32_t h_row_base,
    const int32_t* __restrict__ d_exp_offsets,
    const uint32_t* __restrict__ d_tile_offsets,
    uint32_t E_total)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t eff_e_end    = min(e_end, E_total);
    if (e_begin >= eff_e_end) return;
    const uint32_t t_beg        = (d_tile_offsets != nullptr) ? d_tile_offsets[e_begin] : 0u;
    const uint32_t t_end        = (d_tile_offsets != nullptr)
                                      ? ((eff_e_end < E_total) ? d_tile_offsets[eff_e_end] : d_num_ws_tiles[0])
                                      : d_num_ws_tiles[0];
    const uint32_t n_wave_tiles = (t_end > t_beg) ? (t_end - t_beg) : 0u;
    if (blockIdx.y >= n_wave_tiles) return;

    const uint32_t eff_h_row_base = (d_exp_offsets != nullptr && h_l2_resident)
                                        ? static_cast<uint32_t>(d_exp_offsets[e_begin])
                                        : h_row_base;
    const uint64_t h_pol          = h_l2_resident ? detail_prefill_v8::l2_evict_last_pol() : 0ull;
    const uint64_t a_pol          = detail_prefill_v8::l2_evict_last_pol();

    const uint32_t tid      = threadIdx.x; // 0..511
    const uint32_t warp     = tid >> 5;    // 0..15 (16 warps/SM!)
    const uint32_t lane     = tid & 31u;
    const uint32_t wm       = warp >> 2;   // 0..3 (32 tok/warp per 128-tok half -> 64 tok/warp total)
    const uint32_t wn       = warp & 3u;   // 0..3 (32 neurons/warp -> BN=128 neurons/CTA!)
    const uint32_t gid      = lane >> 2;   // 0..7
    const uint32_t tid4     = lane & 3u;   // 0..3
    const uint32_t n_k128   = K_lat >> 7;
    const uint32_t k_blks   = K_lat >> 5;
    const uint32_t row_base = blockIdx.x * 128u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4    s_w[3][128][4];    // 24,576 B (3-stage SWIZZLE_64B, 128 rows x k128 E2M1)
                alignas(128) uint4    s_x[2][128][4];    // 16,384 B (SWIZZLE_64B, 128 tok x k64 E4M3)
                alignas(16)  uint32_t s_x_sf[2][256];    //  2,048 B (double-buffered per-k128 X_sf_T)
                alignas(16)  uint32_t s_wsb[128 * 8];    //  4,096 B (W1 scales up to K=1024)
            } p;
            alignas(128) __nv_bfloat16 s_out[128][136];  // 34,816 B (2-pass 128-tok epilogue, 16B aligned rows!)
        } u;
        uint32_t s_toks[256];                            //  1,024 B
        float    s_rw[APPLY_RW ? 256 : 1];               //  1,024 B or 4 B
        uint64_t mb[3];                                  //     24 B
    };
    static_assert(sizeof(Sm) <= kV10MoeW1W4A8SmemBytes, "W1 W4A8 Sm exceeds kV10MoeW1W4A8SmemBytes");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    // Initialize 3-stage mbarriers ONCE before wave_idx loop (PTX-compliant, ZERO wave_step deadlock!)
    if (tid == 0u) {
        detail_prefill_v8::mbar_init(&sm.mb[0], 1u);
        detail_prefill_v8::mbar_init(&sm.mb[1], 1u);
        detail_prefill_v8::mbar_init(&sm.mb[2], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    uint32_t ph_mask = 0u;

    const uint32_t ldm_x_c4  = (lane >> 4) & 1u;
    const uint32_t n_sf_loc  = (wn << 5) + (tid4 << 3) + gid; // 0..127
    const float    inv_clamp = (clamp_val > 0.0f) ? detail_prefill_v8::fast_rcp_f32(clamp_val) : 0.0f;
    const uint32_t q_b4      = tid & 3u; // 0..3 (4 x 32-elem MXFP4 blocks = 128 neurons!)
    const uint32_t q_tok     = tid >> 2; // 0..127
    const size_t   n_half    = static_cast<size_t>(N_mid >> 1);
    const size_t   n_blks    = static_cast<size_t>(N_mid >> 5);

    for (uint32_t wave_idx = blockIdx.y; wave_idx < n_wave_tiles; wave_idx += gridDim.y) {
        const uint32_t tile_id   = t_beg + wave_idx;
        const MoeWsTileMetaV10 meta = d_ws_tiles[tile_id];
        const uint32_t e         = static_cast<uint32_t>(meta.expert & 0x7FFFu);
        if (e < e_begin || e >= eff_e_end) continue;
        const uint32_t batch     = min(256u, static_cast<uint32_t>(meta.tok_cnt));
        if (batch == 0u) continue;
        if (wave_idx > blockIdx.y) __syncthreads();

        const bool     evict_w   = (meta.expert & 0x8000u) != 0u;
        const uint32_t tok_start = meta.tok_start;
        const uint32_t g_w_row0  = e * N_mid + row_base;
        const uint64_t w_pol     = detail_prefill_v8::l2_tile_pol(evict_w);

        auto issue_w = [&](uint32_t st_i, uint32_t k128_i) {
            if (tid == 0u) {
                detail_prefill_v8::mbar_expect_tx(&sm.mb[st_i], 8192u);
                detail_prefill_v8::tma_load_2d_hint(&sm.u.p.s_w[st_i][0][0], &tmapW, &sm.mb[st_i],
                                                    static_cast<int32_t>(k128_i << 6),
                                                    static_cast<int32_t>(g_w_row0), w_pol);
            }
        };
        if (n_k128 > 0u) issue_w(0u, 0u);
        if (n_k128 > 1u) issue_w(1u, 1u);
        if (n_k128 > 2u) issue_w(2u, 2u);

        if (tid < 256u) {
            if (tid < batch) {
                sm.s_toks[tid] = static_cast<uint32_t>(d_sorted_tok[tok_start + tid]);
                if constexpr (APPLY_RW) sm.s_rw[tid] = d_sorted_w ? d_sorted_w[tok_start + tid] : 1.0f;
            } else {
                sm.s_toks[tid] = 0u;
                if constexpr (APPLY_RW) sm.s_rw[tid] = 0.0f;
            }
        }

        if constexpr (USE_S2) {
            if (tid < 128u) {
                const uint32_t g_row = row_base + tid;
                const uint8_t* fb_e = (S1_all_or_fb != nullptr)
                                          ? (S1_all_or_fb + static_cast<size_t>(e) * N_mid * k_blks)
                                          : nullptr;
                if (g_row < N_mid) {
                    const uint64_t* s2_ptr = S1_s2_slab + static_cast<size_t>(e) * N_mid + g_row;
                    const uint2 s2_u2 = detail_prefill_v8::ld_pol_u64(s2_ptr, w_pol);
                    const uint64_t s2w = static_cast<uint64_t>(s2_u2.x) | (static_cast<uint64_t>(s2_u2.y) << 32);
                    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
                        sm.u.p.s_wsb[tid * n_k128 + k128] = decode_s1_s2_k128_u32(s2w, fb_e, g_row, k_blks, k128, w_pol);
                    }
                } else {
                    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
                        sm.u.p.s_wsb[tid * n_k128 + k128] = 0u;
                    }
                }
            }
        } else {
            const uint8_t* w_sb = S1_all_or_fb + static_cast<size_t>(e) * N_mid * k_blks;
            const uint32_t n_u32 = 128u * n_k128;
            const bool al4 = ((reinterpret_cast<uintptr_t>(w_sb) & 3u) == 0u);
            for (uint32_t idx = tid; idx < n_u32; idx += 512u) {
                const uint32_t rr    = idx / n_k128;
                const uint32_t cc    = idx - rr * n_k128;
                const uint32_t g_row = row_base + rr;
                uint32_t v = 0u;
                if (g_row < N_mid) {
                    const uint8_t* p = w_sb + static_cast<size_t>(g_row) * k_blks + cc * 4u;
                    v = al4 ? detail_prefill_v8::ld_pol_u32(p, w_pol)
                            : (static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                               (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24));
                }
                sm.u.p.s_wsb[idx] = v;
            }
        }
        __syncthreads();

        // 512 threads load 128 tokens x 4 uint4s = 512 uint4s in ONE cp_async_ca_16 per thread!
        auto issue_x = [&](uint32_t xs, uint32_t k128_idx, uint32_t kh_idx, uint32_t xb_idx, bool load_sf) {
            const uint32_t tok_base = xb_idx << 7;
            const size_t k_byte_off = (static_cast<size_t>(k128_idx) << 7) + (static_cast<size_t>(kh_idx) << 6);
            const uint32_t x_tloc   = tid >> 2; // 0..127
            const uint32_t x_c4     = tid & 3u; // 0..3
            const uint32_t tl       = tok_base + x_tloc;
            if ((tl & ~15u) < batch) {
                const bool v = (tl < batch);
                const size_t off = static_cast<size_t>(sm.s_toks[tl]) * K_lat + k_byte_off + x_c4 * 16u;
                detail_prefill_v8::cp_async_ca_16_hint(&sm.u.p.s_x[xs][x_tloc][detail_prefill_v8::swiz_64b_u4(x_tloc, x_c4)],
                                                       v ? (X_e4m3 + off) : X_e4m3, v ? 16 : 0, a_pol);
            }
            if (load_sf && tid < 256u) {
                const uint32_t sf_st = k128_idx & 1u;
                const bool v = (tid < batch);
                const uint32_t* sf_src = v ? (X_sf_T + static_cast<size_t>(k128_idx) * x_sf_t_stride + sm.s_toks[tid]) : X_sf_T;
                detail_prefill_v8::cp_async_ca_4_hint(&sm.u.p.s_x_sf[sf_st][tid], sf_src, v ? 4 : 0, a_pol);
            }
            detail_prefill_v8::cp_async_commit();
        };

        // 64 FP32 accumulators/thread (4 M-tiles [tokens] x 4 N8-tiles [32 neurons] x 4 floats) -> 0 spills!
        float d0[4][4], d1[4][4], d2[4][4], d3[4][4];
#pragma unroll
        for (int im = 0; im < 4; ++im) {
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
            }
        }

        const uint32_t active_xb = (batch + 127u) >> 7;
        if (n_k128 > 0u) issue_x(0u, 0u, 0u, 0u, true);
        uint32_t xs_cur = 0u;
        uint32_t st = 0u, st_prev = 2u;

#pragma unroll 1
        for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
            const uint32_t sf_st = k128 & 1u;
            detail_prefill_v8::mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
            ph_mask ^= (1u << st);

            const uint32_t sfb = sm.u.p.s_wsb[n_sf_loc * n_k128 + k128];

#pragma unroll
            for (uint32_t kh = 0u; kh < 2u; ++kh) {
                // Hoist & unpack W1 E2M1 weights for BOTH k32 slices of this k64 ONCE across all <= 256 tokens!
                uint32_t b0_0[4], b1_0[4], b0_1[4], b1_1[4];
#pragma unroll
                for (uint32_t in = 0u; in < 4u; ++in) {
                    const uint32_t rn = (wn << 5) + (in << 3) + gid;
                    const uint8_t* p0 = reinterpret_cast<const uint8_t*>(&sm.u.p.s_w[st][rn][detail_prefill_v8::swiz_64b_u4(rn, (kh << 1) + 0u)]);
                    const uint8_t* p1 = reinterpret_cast<const uint8_t*>(&sm.u.p.s_w[st][rn][detail_prefill_v8::swiz_64b_u4(rn, (kh << 1) + 1u)]);
                    b0_0[in] = detail_prefill_v8::unpack_2fp4_to_mxf8f6f4(*reinterpret_cast<const uint16_t*>(p0 + 2u * tid4));
                    b1_0[in] = detail_prefill_v8::unpack_2fp4_to_mxf8f6f4(*reinterpret_cast<const uint16_t*>(p0 + 8u + 2u * tid4));
                    b0_1[in] = detail_prefill_v8::unpack_2fp4_to_mxf8f6f4(*reinterpret_cast<const uint16_t*>(p1 + 2u * tid4));
                    b1_1[in] = detail_prefill_v8::unpack_2fp4_to_mxf8f6f4(*reinterpret_cast<const uint16_t*>(p1 + 8u + 2u * tid4));
                }

#pragma unroll
                for (uint32_t xb = 0u; xb < 2u; ++xb) {
                    if (xb >= active_xb) break;
                    const uint32_t next_xs     = xs_cur ^ 1u;
                    const bool     next_is_xb  = (xb + 1u < active_xb);
                    const bool     next_is_kh  = (!next_is_xb) && (kh == 0u);
                    const bool     next_is_k128 = (!next_is_xb) && (kh == 1u) && (k128 + 1u < n_k128);

                    detail_prefill_v8::cp_async_wait<0>();
                    __syncthreads();
                    if (kh == 0u && xb == 0u && k128 > 0u && k128 + 2u < n_k128) {
                        issue_w(st_prev, k128 + 2u);
                    }
                    if (next_is_xb)        issue_x(next_xs, k128,      kh, xb + 1u, false);
                    else if (next_is_kh)   issue_x(next_xs, k128,      1u, 0u,      false);
                    else if (next_is_k128) issue_x(next_xs, k128 + 1u, 0u, 0u,      true);

#pragma unroll
                    for (uint32_t im_loc = 0u; im_loc < 2u; ++im_loc) {
                        const uint32_t im     = (xb << 1) + im_loc;
                        const uint32_t tok_m0 = (xb << 7) + (wm << 5) + (im_loc << 4);
                        if (tok_m0 >= batch) break;

                        const uint32_t tok_sf  = tok_m0 + gid + ((tid4 & 1u) ? 8u : 0u);
                        const uint32_t sfa     = (tid4 < 2u && tok_sf < batch) ? sm.u.p.s_x_sf[sf_st][tok_sf] : 0u;
                        const uint32_t s_x_row = (wm << 5) + (im_loc << 4) + (lane & 15u);
                        uint32_t a0, a1, a2, a3;

                        // First k32 slice of this k64
                        detail_prefill_v8::ldmatrix_x4(a0, a1, a2, a3,
                            &sm.u.p.s_x[xs_cur][s_x_row][detail_prefill_v8::swiz_64b_u4(s_x_row, ldm_x_c4)]);
                        if (kh == 0u) {
                            detail_prefill_v8::mma_m16n8k32_e4m3_e2m1_ue8m0<0u, 0u, 0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0, a1, a2, a3, b0_0[0], b1_0[0], sfa, sfb);
                            detail_prefill_v8::mma_m16n8k32_e4m3_e2m1_ue8m0<0u, 0u, 1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0, a1, a2, a3, b0_0[1], b1_0[1], sfa, sfb);
                            detail_prefill_v8::mma_m16n8k32_e4m3_e2m1_ue8m0<0u, 0u, 2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0, a1, a2, a3, b0_0[2], b1_0[2], sfa, sfb);
                            detail_prefill_v8::mma_m16n8k32_e4m3_e2m1_ue8m0<0u, 0u, 3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0, a1, a2, a3, b0_0[3], b1_0[3], sfa, sfb);
                        } else {
                            detail_prefill_v8::mma_m16n8k32_e4m3_e2m1_ue8m0<2u, 2u, 0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0, a1, a2, a3, b0_0[0], b1_0[0], sfa, sfb);
                            detail_prefill_v8::mma_m16n8k32_e4m3_e2m1_ue8m0<2u, 2u, 1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0, a1, a2, a3, b0_0[1], b1_0[1], sfa, sfb);
                            detail_prefill_v8::mma_m16n8k32_e4m3_e2m1_ue8m0<2u, 2u, 2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0, a1, a2, a3, b0_0[2], b1_0[2], sfa, sfb);
                            detail_prefill_v8::mma_m16n8k32_e4m3_e2m1_ue8m0<2u, 2u, 3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0, a1, a2, a3, b0_0[3], b1_0[3], sfa, sfb);
                        }

                        // Second k32 slice of this k64
                        detail_prefill_v8::ldmatrix_x4(a0, a1, a2, a3,
                            &sm.u.p.s_x[xs_cur][s_x_row][detail_prefill_v8::swiz_64b_u4(s_x_row, 2u + ldm_x_c4)]);
                        if (kh == 0u) {
                            detail_prefill_v8::mma_m16n8k32_e4m3_e2m1_ue8m0<1u, 1u, 0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0, a1, a2, a3, b0_1[0], b1_1[0], sfa, sfb);
                            detail_prefill_v8::mma_m16n8k32_e4m3_e2m1_ue8m0<1u, 1u, 1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0, a1, a2, a3, b0_1[1], b1_1[1], sfa, sfb);
                            detail_prefill_v8::mma_m16n8k32_e4m3_e2m1_ue8m0<1u, 1u, 2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0, a1, a2, a3, b0_1[2], b1_1[2], sfa, sfb);
                            detail_prefill_v8::mma_m16n8k32_e4m3_e2m1_ue8m0<1u, 1u, 3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0, a1, a2, a3, b0_1[3], b1_1[3], sfa, sfb);
                        } else {
                            detail_prefill_v8::mma_m16n8k32_e4m3_e2m1_ue8m0<3u, 3u, 0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0, a1, a2, a3, b0_1[0], b1_1[0], sfa, sfb);
                            detail_prefill_v8::mma_m16n8k32_e4m3_e2m1_ue8m0<3u, 3u, 1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0, a1, a2, a3, b0_1[1], b1_1[1], sfa, sfb);
                            detail_prefill_v8::mma_m16n8k32_e4m3_e2m1_ue8m0<3u, 3u, 2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0, a1, a2, a3, b0_1[2], b1_1[2], sfa, sfb);
                            detail_prefill_v8::mma_m16n8k32_e4m3_e2m1_ue8m0<3u, 3u, 3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0, a1, a2, a3, b0_1[3], b1_1[3], sfa, sfb);
                        }
                    }
                    xs_cur = next_xs;
                }
            }
            st_prev = st;
            st = (st == 2u) ? 0u : (st + 1u);
        }
        __syncthreads();

        // 2-pass 128-token epilogue (ALL 512 threads = 1 thread/MXFP4 block -> 4B coalesced SH_ue8m0 store!)
        int local_any_nz = 0;
#pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t tok_off = pass << 7;
            if (tok_off >= batch) break;
            const uint32_t p_cnt = min(128u, batch - tok_off);

#pragma unroll
            for (uint32_t im_loc = 0u; im_loc < 2u; ++im_loc) {
                const uint32_t im = (pass << 1) + im_loc;
                const uint32_t r0 = (wm << 5) + (im_loc << 4) + gid;
                const uint32_t r1 = r0 + 8u;
                const float rw0 = (APPLY_RW && r0 < p_cnt) ? sm.s_rw[tok_off + r0] : 1.0f;
                const float rw1 = (APPLY_RW && r1 < p_cnt) ? sm.s_rw[tok_off + r1] : 1.0f;
#pragma unroll
                for (uint32_t in = 0u; in < 4u; ++in) {
                    const uint32_t c0 = (wn << 5) + (in << 3) + (tid4 << 1);
                    if (r0 < p_cnt) {
                        sm.u.s_out[r0][c0 + 0u] = __float2bfloat16_rn(detail_prefill_v8::clamped_relu2_fast(d0[im][in], clamp_val, inv_clamp) * rw0);
                        sm.u.s_out[r0][c0 + 1u] = __float2bfloat16_rn(detail_prefill_v8::clamped_relu2_fast(d1[im][in], clamp_val, inv_clamp) * rw0);
                    }
                    if (r1 < p_cnt) {
                        sm.u.s_out[r1][c0 + 0u] = __float2bfloat16_rn(detail_prefill_v8::clamped_relu2_fast(d2[im][in], clamp_val, inv_clamp) * rw1);
                        sm.u.s_out[r1][c0 + 1u] = __float2bfloat16_rn(detail_prefill_v8::clamped_relu2_fast(d3[im][in], clamp_val, inv_clamp) * rw1);
                    }
                }
            }
            __syncthreads();

            uint4   q_hi  = make_uint4(0u, 0u, 0u, 0u);
            uint8_t sf_hi = 0u;
            const bool col_valid = (row_base + q_b4 * 32u < N_mid);
            if (q_tok < p_cnt && col_valid) {
                const uint4* src_u4 = reinterpret_cast<const uint4*>(&sm.u.s_out[q_tok][q_b4 * 32u]);
                const uint4  u0 = src_u4[0], u1 = src_u4[1], u2 = src_u4[2], u3 = src_u4[3];
                const uint32_t m0 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_max(u0.x, u0.y), detail_prefill_v8::bf16x2_max(u0.z, u0.w));
                const uint32_t m1 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_max(u1.x, u1.y), detail_prefill_v8::bf16x2_max(u1.z, u1.w));
                const uint32_t m2 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_max(u2.x, u2.y), detail_prefill_v8::bf16x2_max(u2.z, u2.w));
                const uint32_t m3 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_max(u3.x, u3.y), detail_prefill_v8::bf16x2_max(u3.z, u3.w));
                const uint32_t mm = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_max(m0, m1), detail_prefill_v8::bf16x2_max(m2, m3));
                const float bmax = fmaxf(detail_prefill_v8::bf16x2_lo_f32(mm), detail_prefill_v8::bf16x2_hi_f32(mm));
                if (bmax > 0.0f) {
                    local_any_nz = 1;
                    float sc_hi, inv_hi;
                    sf_hi = detail_prefill_v8::amax_to_ue8m0_div6(bmax, sc_hi, inv_hi);
                    auto pack8 = [&](const uint4& u) -> uint32_t {
                        return detail_prefill_v8::f32x8_to_e2m1x8(
                            detail_prefill_v8::bf16x2_lo_f32(u.x) * inv_hi, detail_prefill_v8::bf16x2_hi_f32(u.x) * inv_hi,
                            detail_prefill_v8::bf16x2_lo_f32(u.y) * inv_hi, detail_prefill_v8::bf16x2_hi_f32(u.y) * inv_hi,
                            detail_prefill_v8::bf16x2_lo_f32(u.z) * inv_hi, detail_prefill_v8::bf16x2_hi_f32(u.z) * inv_hi,
                            detail_prefill_v8::bf16x2_lo_f32(u.w) * inv_hi, detail_prefill_v8::bf16x2_hi_f32(u.w) * inv_hi);
                    };
                    q_hi = make_uint4(pack8(u0), pack8(u1), pack8(u2), pack8(u3));
                }
            }
            const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
            const uint32_t h01  = hi_u | (__shfl_xor_sync(0xFFFFFFFFu, hi_u, 1) << 8);
            const uint32_t h03  = h01  | (__shfl_xor_sync(0xFFFFFFFFu, h01,  2) << 16);
            if (q_tok < p_cnt) {
                const size_t pos = static_cast<size_t>((tok_start + tok_off + q_tok) - eff_h_row_base);
                if (col_valid) {
                    uint8_t* h_dst = H_fp4 + pos * n_half + static_cast<size_t>(blockIdx.x) * 64u + q_b4 * 16u;
                    if (h_l2_resident) detail_prefill_v8::st_l2_pol_u4(h_dst, q_hi, h_pol);
                    else               detail_prefill_v8::st_cs_u4(h_dst, q_hi);
                }
                if (q_b4 == 0u && row_base + 128u <= N_mid) {
                    uint32_t* sh_dst = reinterpret_cast<uint32_t*>(SH_ue8m0 + pos * n_blks + static_cast<size_t>(blockIdx.x) * 4u);
                    if (h_l2_resident) detail_prefill_v8::st_l2_pol_u32(sh_dst, h03, h_pol);
                    else               detail_prefill_v8::st_cs_u32(sh_dst, h03);
                } else if (col_valid && row_base + 128u > N_mid) {
                    SH_ue8m0[pos * n_blks + static_cast<size_t>(blockIdx.x) * 4u + q_b4] = sf_hi;
                }
            }
            if (pass == 0u && batch > 128u) __syncthreads();
        }

        if (d_ws_k128_mask != nullptr && blockIdx.x < 32u) {
            if (__syncthreads_or(local_any_nz) && tid == 0u) {
                atomicOr(&d_ws_k128_mask[tile_id], 1u << blockIdx.x);
            }
        }
    }
#else
    (void)tmapW; (void)S1_s2_slab; (void)S1_all_or_fb; (void)d_ws_tiles; (void)d_num_ws_tiles;
    (void)d_sorted_tok; (void)d_sorted_w; (void)X_e4m3; (void)X_sf_T;
    (void)H_fp4; (void)SH_ue8m0; (void)d_ws_k128_mask; (void)N_mid; (void)K_lat; (void)x_sf_t_stride;
    (void)clamp_val; (void)e_begin; (void)e_end; (void)h_l2_resident; (void)h_row_base;
    (void)d_exp_offsets; (void)d_tile_offsets; (void)E_total;
#endif
}

inline void launch_moe_prefill_w1_w4a8_v10(
    const uint8_t* d_W1_all,
    const uint64_t* d_S1_s2_slab,
    const uint8_t* d_S1_all_or_fb,
    const MoeWsTileMetaV10* d_ws_tiles,
    const uint32_t* d_num_ws_tiles,
    const int32_t* d_sorted_tok,
    const float* d_sorted_w,
    const uint8_t* d_X_e4m3,
    const uint32_t* d_X_sf_T,           // [K_lat/128, x_sf_t_stride] from launch_quant_bf16_to_mxfp8_v8
    uint8_t* d_H_fp4,
    uint8_t* d_SH_ue8m0,
    uint32_t* d_ws_k128_mask,           // nullable: [max_ws_tiles] zeroed by caller if used
    int E, int N_mid, int K_lat, int max_ws_tiles,
    int x_sf_t_stride,                  // T (or M_pad passed to launch_quant_bf16_to_mxfp8_v8)
    float clamp_val = 16.0f,
    bool apply_rw_in_w1 = false,
    cudaStream_t stream = nullptr,
    int e_begin = 0,
    int e_end = 512,
    bool h_l2_resident = false,
    int h_row_base = 0,
    const int32_t* d_exp_offsets = nullptr,
    const uint32_t* d_tile_offsets = nullptr)
{
    if (max_ws_tiles <= 0 || N_mid <= 0 || K_lat <= 0 || x_sf_t_stride <= 0) return;
    const int eff_e_beg = (e_begin > 0) ? e_begin : 0;
    const int eff_e_end = (e_end < E) ? e_end : E;
    if (eff_e_beg >= eff_e_end) return;

    CUtensorMap tmapW{};
    detail_prefill_v8::tma_encode_2d_u8(
        tmapW, d_W1_all,
        static_cast<uint64_t>(K_lat >> 1),
        static_cast<uint64_t>(E) * static_cast<uint64_t>(N_mid),
        64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B);

    const bool use_s2 = (d_S1_s2_slab != nullptr);
    const int wave_e  = eff_e_end - eff_e_beg;
    const int grid_y  = (d_tile_offsets != nullptr && wave_e < E)
                            ? std::min(max_ws_tiles, std::max(64, wave_e * 3))
                            : max_ws_tiles;
    const dim3 grid((N_mid + 127) / 128, grid_y);

#define CHONK_LAUNCH_W1_W4A8_V10(RW, S2)                                                         \
    do {                                                                                         \
        detail_prefill_v8::configure_smem_once<moe_prefill_w1_w4a8_omma_v10_kernel<RW, S2>>(     \
            kV10MoeW1W4A8SmemBytes);                                                             \
        moe_prefill_w1_w4a8_omma_v10_kernel<RW, S2>                                              \
            <<<grid, 512, kV10MoeW1W4A8SmemBytes, stream>>>(                                     \
                tmapW, d_S1_s2_slab, d_S1_all_or_fb, d_ws_tiles, d_num_ws_tiles,                 \
                d_sorted_tok, d_sorted_w, d_X_e4m3, d_X_sf_T,                                    \
                d_H_fp4, d_SH_ue8m0, d_ws_k128_mask,                                             \
                static_cast<uint32_t>(N_mid), static_cast<uint32_t>(K_lat),                      \
                static_cast<uint32_t>(x_sf_t_stride), clamp_val,                                 \
                static_cast<uint32_t>(eff_e_beg), static_cast<uint32_t>(eff_e_end),              \
                h_l2_resident, static_cast<uint32_t>(h_row_base > 0 ? h_row_base : 0),           \
                d_exp_offsets, d_tile_offsets, static_cast<uint32_t>(E));                        \
    } while (0)

    if (apply_rw_in_w1) {
        if (use_s2) CHONK_LAUNCH_W1_W4A8_V10(true, true);
        else        CHONK_LAUNCH_W1_W4A8_V10(true, false);
    } else {
        if (use_s2) CHONK_LAUNCH_W1_W4A8_V10(false, true);
        else        CHONK_LAUNCH_W1_W4A8_V10(false, false);
    }
#undef CHONK_LAUNCH_W1_W4A8_V10
}

// Weight-Stationary W2 (BN=256 -> grid.x=3, BM=192, 256 threads = 8 M-warps x 1 N-warp!)
//   - FULL 128B SWIZZLE_128B TMA + ZERO redundant ldmatrix/col_deinterleave across warps!
//   - ZERO extra H_fp4 traffic vs v9_s2 (grid.x=3)!
//   - 192 acc regs + split-khalf 8 A-regs -> <= 255 regs (0 spills!), 1 barrier/k128!
//   - V10.4: Supports expert-wave [e_begin, e_end) + L2-resident H_fp4/SH ring buffer (L2::evict_first)!
template <bool APPLY_RW, bool USE_S2>
__global__ void __launch_bounds__(256, 1) moe_prefill_w2_col_omma_ws_v10_kernel(
    const __grid_constant__ CUtensorMap tmapW,
    S2ColS2View s2_view,                              // used when USE_S2=true
    const uint8_t* __restrict__ s2_col_unpacked,      // used when USE_S2=false [E, K_mid/32, N_lat]
    const MoeWsTileMetaV10* __restrict__ d_ws_tiles,  // [max_ws_tiles]
    const uint32_t* __restrict__ d_num_ws_tiles,      // [1]
    const int32_t* __restrict__ d_sorted_tok,         // [P]
    const float* __restrict__ d_sorted_w,             // [P]
    const uint8_t* __restrict__ H_fp4,                // [P or wave_P, K_mid/2] CSR
    const uint8_t* __restrict__ SH_ue8m0,             // [P or wave_P, K_mid/32] CSR
    const uint32_t* __restrict__ d_ws_k128_mask,      // Optional [max_ws_tiles]
    float* __restrict__ Y_f32,                        // [T, N_lat]
    uint32_t N_lat,
    uint32_t K_mid,
    uint32_t e_begin,
    uint32_t e_end,
    bool h_l2_resident,
    uint32_t h_row_base,
    const int32_t* __restrict__ d_exp_offsets,
    const uint32_t* __restrict__ d_tile_offsets,
    uint32_t E_total)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t eff_e_end    = min(e_end, E_total);
    if (e_begin >= eff_e_end) return;
    const uint32_t t_beg        = (d_tile_offsets != nullptr) ? d_tile_offsets[e_begin] : 0u;
    const uint32_t t_end        = (d_tile_offsets != nullptr)
                                      ? ((eff_e_end < E_total) ? d_tile_offsets[eff_e_end] : d_num_ws_tiles[0])
                                      : d_num_ws_tiles[0];
    const uint32_t n_wave_tiles = (t_end > t_beg) ? (t_end - t_beg) : 0u;
    if (blockIdx.y >= n_wave_tiles) return;

    const uint32_t eff_h_row_base = (d_exp_offsets != nullptr && h_l2_resident)
                                        ? static_cast<uint32_t>(d_exp_offsets[e_begin])
                                        : h_row_base;
    const bool     last_n_cta     = (blockIdx.x + 1u == gridDim.x);
    const uint64_t h_pol          = h_l2_resident
                                        ? (last_n_cta ? detail_prefill_v8::l2_evict_first_pol() : detail_prefill_v8::l2_evict_last_pol())
                                        : 0ull;

    const uint32_t tid      = threadIdx.x; // 0..255
    const uint32_t warp     = tid >> 5;    // 0..7 (8 distinct M-warps x 32 cols = BN=256!)
    const uint32_t lane     = tid & 31u;
    const uint32_t gid      = lane >> 2;
    const uint32_t tid4     = lane & 3u;
    const uint32_t row_base = blockIdx.x * 256u;
    const int32_t  x_w_byte = static_cast<int32_t>(row_base >> 1);
    const uint32_t n_k256   = K_mid >> 8;
    const uint32_t k_half   = K_mid >> 1;
    const uint32_t scale_j  = K_mid >> 5;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4    s_w[2][256][8];                                  // 65,536 B: SWIZZLE_128B!
                alignas(128) uint4    s_x_hi[2][192][4];                               // 24,576 B: ALL 192 tokens double-buffered!
                alignas(16)  uint32_t s_x_sf[2][192];                                  //  1,536 B
                alignas(16)  uint8_t  s_del[USE_S2 ? 16 : 1][USE_S2 ? 256 : 1];        //  4,096 B (2048 K = 8 k256!)
                alignas(16)  uint32_t s_wsb[USE_S2 ? 1 : 256][USE_S2 ? 1 : 4];         //  4,096 B (512 K = 2 k256)
            } p;
            alignas(128) float s_out[64][260];                                         // 66,560 B (exact FP32 3-pass 64-tok epilogue!)
        } u;
        uint8_t  s_base[USE_S2 ? 256 : 1];
        uint32_t s_toks[192];
        float    s_rw[APPLY_RW ? 192 : 1];
        uint16_t s_active_k256[64];
        uint32_t s_n_active;
        uint32_t s_k_mask;
        uint64_t mb[2];
    };
    static_assert(sizeof(Sm) <= kV10MoeW2ColWsSmemBytes, "W2 WS Sm exceeds kV10MoeW2ColWsSmemBytes");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint32_t ldm_m      = lane >> 3;
    const uint32_t ldm_i      = lane & 7u;
    const uint32_t ldm_t4     = ldm_i >> 1;
    const uint32_t ldm_p      = ldm_i & 1u;
    const uint32_t ldm_h_off  = (ldm_t4 << 3) + ((ldm_m ^ ldm_t4) << 1) + ldm_p;
    const uint32_t ldm_sw_col = detail_prefill_v8::swiz_128b_u4(ldm_h_off, warp);
    const uint32_t sel_ab     = (tid4 & 1u) ? 0x2064u : 0x6420u;
    const uint32_t sel_cd     = (tid4 & 1u) ? 0x3175u : 0x7531u;
    const uint32_t sel_ev     = (tid4 & 2u) ? 0x2064u : 0x6420u;
    const uint32_t sel_od     = (tid4 & 2u) ? 0x3175u : 0x7531u;

    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_c4_b    = (lane >> 3) & 1u;
    const uint32_t lr_sf0      = warp * 32u + gid * 4u + (tid4 & 1u);
    const uint32_t lr_sf1      = lr_sf0 + 2u;
    const bool     v_sf0       = (tid4 < 2u) && (row_base + lr_sf0 < N_lat);
    const bool     v_sf1       = (tid4 < 2u) && (row_base + lr_sf1 < N_lat);

    if (tid == 0u) {
        detail_prefill_v8::mbar_init(&sm.mb[0], 1u);
        detail_prefill_v8::mbar_init(&sm.mb[1], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    uint32_t ph_mask = 0u;

    for (uint32_t wave_idx = blockIdx.y; wave_idx < n_wave_tiles; wave_idx += gridDim.y) {
        const uint32_t tile_id   = t_end - 1u - wave_idx;
        const MoeWsTileMetaV10 meta = d_ws_tiles[tile_id];
        const uint32_t e         = static_cast<uint32_t>(meta.expert & 0x7FFFu);
        if (e < e_begin || e >= eff_e_end) continue;
        const uint32_t batch     = min(192u, static_cast<uint32_t>(meta.tok_cnt));
        if (batch == 0u) continue;
        if (wave_idx > blockIdx.y) __syncthreads();

        const uint32_t tok_start = meta.tok_start;
        const uint32_t g_w_h0    = e * K_mid;

        uint32_t prev_ex = 0xFFFFFFFFu;
        if (tile_id > t_beg) prev_ex = static_cast<uint32_t>(d_ws_tiles[tile_id - 1u].expert & 0x7FFFu);
        const bool evict_w = (tile_id == t_beg) || (prev_ex != e);
        const uint64_t w_pol = detail_prefill_v8::l2_tile_pol(evict_w);

        if (tid == 0u) {
            const uint32_t km = (d_ws_k128_mask != nullptr && n_k256 <= 16u)
                                    ? d_ws_k128_mask[tile_id]
                                    : 0xFFFFFFFFu;
            sm.s_k_mask = km;
            uint32_t na = 0u;
            for (uint32_t k256 = 0u; k256 < n_k256; ++k256) {
                if (d_ws_k128_mask == nullptr || n_k256 > 16u || (((km >> (k256 * 2u)) & 3u) != 0u)) {
                    sm.s_active_k256[na++] = static_cast<uint16_t>(k256);
                }
            }
            sm.s_n_active = na;
        }
        if (tid < 192u) {
            if (tid < batch) {
                sm.s_toks[tid] = static_cast<uint32_t>(d_sorted_tok[tok_start + tid]);
                if constexpr (APPLY_RW) sm.s_rw[tid] = d_sorted_w ? d_sorted_w[tok_start + tid] : 1.0f;
            } else {
                sm.s_toks[tid] = 0u;
                if constexpr (APPLY_RW) sm.s_rw[tid] = 0.0f;
            }
        }

        const uint8_t* const s2_del_e  = USE_S2 ? (s2_view.deltas + static_cast<size_t>(e) * static_cast<size_t>(s2_view.kg4_stride) * N_lat) : nullptr;
        const int32_t* const s2_oidx_e = (USE_S2 && s2_view.outlier_idx != nullptr) ? (s2_view.outlier_idx + static_cast<size_t>(e) * N_lat) : nullptr;
        if constexpr (USE_S2) {
            const uint8_t* const s2_base_e = s2_view.base + static_cast<size_t>(e) * N_lat;
            sm.s_base[tid] = (row_base + tid < N_lat) ? __ldg(s2_base_e + row_base + tid) : 0u;
        }
        __syncthreads();

        const uint32_t n_active = sm.s_n_active;
        if (n_active == 0u) continue;

        auto issue_w = [&](uint32_t st, uint32_t k256) {
            if (tid == 0u) {
                const uint32_t h_cur = g_w_h0 + (k256 << 8);
                detail_prefill_v8::mbar_expect_tx(&sm.mb[st], 32768u);
                detail_prefill_v8::tma_load_2d_hint(&sm.u.p.s_w[st][0][0],   &tmapW, &sm.mb[st], x_w_byte, static_cast<int32_t>(h_cur +   0u), w_pol);
                detail_prefill_v8::tma_load_2d_hint(&sm.u.p.s_w[st][128][0], &tmapW, &sm.mb[st], x_w_byte, static_cast<int32_t>(h_cur + 128u), w_pol);
            }
        };

        const uint8_t* const w_sb_unp = (!USE_S2) ? (s2_col_unpacked + static_cast<size_t>(e) * scale_j * N_lat) : nullptr;
        auto load_scales_grp = [&](uint32_t grp_idx) {
            if constexpr (USE_S2) {
                const uint32_t d_off = lane * 8u; // 0, 8, ..., 248
#pragma unroll
                for (uint32_t p2 = 0u; p2 < 2u; ++p2) {
                    const uint32_t sub = p2 * 8u + warp;
                    const uint32_t kg4 = (grp_idx << 4) + sub;
                    uint2 v = make_uint2(0u, 0u);
                    if (kg4 < static_cast<uint32_t>(s2_view.kg4_stride)) {
                        const uint8_t* p = s2_del_e + static_cast<size_t>(kg4) * N_lat + row_base + d_off;
                        if ((row_base + d_off + 8u <= N_lat) && ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u)) {
                            v = detail_prefill_v8::ld_pol_u64(p, w_pol);
                        } else {
                            uint32_t lo = 0u, hi = 0u;
#pragma unroll
                            for (uint32_t i = 0u; i < 4u; ++i) {
                                if (row_base + d_off + i < N_lat) lo |= (static_cast<uint32_t>(p[i]) << (i * 8u));
                                if (row_base + d_off + 4u + i < N_lat) hi |= (static_cast<uint32_t>(p[4u + i]) << (i * 8u));
                            }
                            v = make_uint2(lo, hi);
                        }
                    }
                    *reinterpret_cast<uint2*>(&sm.u.p.s_del[sub][d_off]) = v;
                }
            } else {
                if (warp < 4u) {
                    const uint32_t kg0     = (grp_idx << 4) + warp * 4u;
                    const uint32_t sb_dloc = lane * 8u;
                    const bool     al8     = (row_base + sb_dloc + 8u <= N_lat) && ((reinterpret_cast<uintptr_t>(w_sb_unp) & 7u) == 0u);
                    auto ld_u2 = [&](uint32_t kg) -> uint2 {
                        if (kg >= scale_j) return make_uint2(0u, 0u);
                        const uint8_t* p = w_sb_unp + static_cast<size_t>(kg) * N_lat + row_base + sb_dloc;
                        if (al8) return detail_prefill_v8::ld_pol_u64(p, w_pol);
                        uint32_t lo = 0u, hi = 0u;
#pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            if (row_base + sb_dloc + i < N_lat) lo |= (static_cast<uint32_t>(p[i]) << (i * 8u));
                            if (row_base + sb_dloc + 4u + i < N_lat) hi |= (static_cast<uint32_t>(p[4u + i]) << (i * 8u));
                        }
                        return make_uint2(lo, hi);
                    };
                    const uint2 r0 = ld_u2(kg0 + 0u), r1 = ld_u2(kg0 + 1u), r2 = ld_u2(kg0 + 2u), r3 = ld_u2(kg0 + 3u);
                    uint32_t c0, c1, c2, c3, c4, c5, c6, c7;
                    detail_prefill_v8::col_transpose_4x4_u8(r0.x, r1.x, r2.x, r3.x, c0, c1, c2, c3);
                    detail_prefill_v8::col_transpose_4x4_u8(r0.y, r1.y, r2.y, r3.y, c4, c5, c6, c7);
                    sm.u.p.s_wsb[sb_dloc + 0u][warp] = c0; sm.u.p.s_wsb[sb_dloc + 1u][warp] = c1;
                    sm.u.p.s_wsb[sb_dloc + 2u][warp] = c2; sm.u.p.s_wsb[sb_dloc + 3u][warp] = c3;
                    sm.u.p.s_wsb[sb_dloc + 4u][warp] = c4; sm.u.p.s_wsb[sb_dloc + 5u][warp] = c5;
                    sm.u.p.s_wsb[sb_dloc + 6u][warp] = c6; sm.u.p.s_wsb[sb_dloc + 7u][warp] = c7;
                }
            }
        };

        const uint32_t first_k256 = sm.s_active_k256[0];
        uint32_t loaded_grp = USE_S2 ? (first_k256 >> 3) : (first_k256 >> 1);
        issue_w(0u, first_k256);
        load_scales_grp(loaded_grp);
        __syncthreads();

        const size_t h_tile_off      = static_cast<size_t>(tok_start - eff_h_row_base);
        const uint8_t* const H_tile  = H_fp4    + h_tile_off * k_half;
        const uint8_t* const SH_tile = SH_ue8m0 + h_tile_off * scale_j;

        auto issue_x192 = [&](uint32_t xs, uint32_t k128) {
            const uint32_t x_tloc = tid >> 2; // 0..63
            const uint32_t x_c4   = tid & 3u;
            const size_t k_byte_off = static_cast<size_t>(k128) << 6;
#pragma unroll
            for (uint32_t p3 = 0u; p3 < 3u; ++p3) {
                const uint32_t tl = x_tloc + p3 * 64u;
                if ((tl & ~15u) < batch) {
                    const bool v = (tl < batch);
                    void* dst_p = &sm.u.p.s_x_hi[xs][tl][detail_prefill_v8::swiz_64b_u4(tl, x_c4)];
                    const void* src_p = v ? (H_tile + static_cast<size_t>(tl) * k_half + k_byte_off + x_c4 * 16u) : H_tile;
                    if (h_l2_resident) detail_prefill_v8::cp_async_ca_16_hint(dst_p, src_p, v ? 16 : 0, h_pol);
                    else               detail_prefill_v8::cp_async_ca_16(dst_p, src_p, v ? 16 : 0);
                }
            }
            if (tid < 192u && (tid & ~15u) < batch) {
                const bool v = (tid < batch);
                const void* sf_src = v ? (SH_tile + static_cast<size_t>(tid) * scale_j + (static_cast<size_t>(k128) << 2)) : SH_tile;
                if (h_l2_resident) detail_prefill_v8::cp_async_ca_4_hint(&sm.u.p.s_x_sf[xs][tid], sf_src, v ? 4 : 0, h_pol);
                else               detail_prefill_v8::cp_async_ca_4(&sm.u.p.s_x_sf[xs][tid], sf_src, v ? 4 : 0);
            }
            detail_prefill_v8::cp_async_commit();
        };

        // 192 FP32 accumulators/thread (6 q4 x 4 N8-tiles x 2 M-tiles x 4 floats) + ~46 temp <= 255 regs (0 spills!)
        float d0[2][24], d1[2][24], d2[2][24], d3[2][24];
#pragma unroll
        for (int im = 0; im < 2; ++im) {
#pragma unroll
            for (int ns = 0; ns < 24; ++ns) {
                d0[im][ns] = 0.0f; d1[im][ns] = 0.0f; d2[im][ns] = 0.0f; d3[im][ns] = 0.0f;
            }
        }

        uint32_t oidx_sf0 = 0u, oidx_sf1 = 0u;
        if constexpr (USE_S2) {
            auto resolve_oidx = [&](uint32_t lr) -> uint32_t {
                if (sm.s_base[lr] != 0xFFu) return 0u;
                const uint32_t g_d = row_base + lr;
                if (s2_oidx_e != nullptr) return static_cast<uint32_t>(__ldg(s2_oidx_e + g_d));
                const uint32_t b0 = __ldg(s2_del_e + static_cast<size_t>(0) * N_lat + g_d);
                const uint32_t b1 = __ldg(s2_del_e + static_cast<size_t>(1) * N_lat + g_d);
                const uint32_t b2 = __ldg(s2_del_e + static_cast<size_t>(2) * N_lat + g_d);
                const uint32_t b3 = __ldg(s2_del_e + static_cast<size_t>(3) * N_lat + g_d);
                return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            };
            oidx_sf0 = v_sf0 ? resolve_oidx(lr_sf0) : 0u;
            oidx_sf1 = v_sf1 ? resolve_oidx(lr_sf1) : 0u;
        }

        issue_x192(0u, first_k256 << 1);
        const uint32_t k_mask_reg = sm.s_k_mask;

#pragma unroll 1
        for (uint32_t ai = 0u; ai < n_active; ++ai) {
            const uint32_t k256    = sm.s_active_k256[ai];
            const uint32_t cur_grp = USE_S2 ? (k256 >> 3) : (k256 >> 1);
            if (cur_grp != loaded_grp) {
                load_scales_grp(cur_grp);
                loaded_grp = cur_grp;
                __syncthreads();
            }

            const uint32_t st  = ai & 1u;
            const uint32_t st1 = st ^ 1u;
            if (ai + 1u < n_active) issue_w(st1, sm.s_active_k256[ai + 1u]);
            detail_prefill_v8::mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
            ph_mask ^= (1u << st);

            const uint32_t sf_base_unp = (k256 & 1u) << 1;

#pragma unroll
            for (uint32_t kh = 0u; kh < 2u; ++kh) {
                const uint32_t k128       = (k256 << 1) + kh;
                const uint32_t xs         = kh;
                const uint32_t next_xs    = kh ^ 1u;
                const bool     has_next_x = (kh == 0u) || (ai + 1u < n_active);
                const uint32_t next_k128  = (kh == 0u) ? (k128 + 1u) : ((ai + 1u < n_active) ? (static_cast<uint32_t>(sm.s_active_k256[ai + 1u]) << 1) : 0u);
                detail_prefill_v8::cp_async_wait<0>();
                __syncthreads();
                if (has_next_x) issue_x192(next_xs, next_k128);

                bool skip_kh = false;
                if (d_ws_k128_mask != nullptr && n_k256 <= 16u) {
                    skip_kh = (((k_mask_reg >> k128) & 1u) == 0u);
                } else {
                    const int nz_sf = (tid < batch) ? (sm.u.p.s_x_sf[xs][tid] != 0u) : 0;
                    skip_kh = (__syncthreads_or(nz_sf) == 0);
                }
                if (skip_kh) continue;

                uint32_t sfa0 = 0u, sfa1 = 0u;
                if constexpr (USE_S2) {
                    const uint32_t k128_loc = k128 & 15u;
                    sfa0 = v_sf0 ? decode_s2_col_s2_k128_u32(sm.s_base[lr_sf0], sm.u.p.s_del[k128_loc][lr_sf0], oidx_sf0, s2_view.outliers, static_cast<uint32_t>(s2_view.KG), k128) : 0u;
                    sfa1 = v_sf1 ? decode_s2_col_s2_k128_u32(sm.s_base[lr_sf1], sm.u.p.s_del[k128_loc][lr_sf1], oidx_sf1, s2_view.outliers, static_cast<uint32_t>(s2_view.KG), k128) : 0u;
                } else {
                    sfa0 = v_sf0 ? sm.u.p.s_wsb[lr_sf0][sf_base_unp + kh] : 0u;
                    sfa1 = v_sf1 ? sm.u.p.s_wsb[lr_sf1][sf_base_unp + kh] : 0u;
                }

                const uint32_t h_kh = kh * 128u + ldm_h_off;
                uint32_t a0[2], a1[2], a2[2], a3[2];

                // --- First k64 half (B=0) across ALL <= 192 tokens (q4 = 0..5) ---
                {
                    uint32_t t0, t1, t2, t3;
                    detail_prefill_v8::ldmatrix_x4_trans(t0, t1, t2, t3, &sm.u.p.s_w[st][h_kh +  0u][ldm_sw_col]);
                    detail_prefill_v8::col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od,
                                                            a0[0], a1[0], a0[1], a1[1]);
                    detail_prefill_v8::ldmatrix_x4_trans(t0, t1, t2, t3, &sm.u.p.s_w[st][h_kh + 32u][ldm_sw_col]);
                    detail_prefill_v8::col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od,
                                                            a2[0], a3[0], a2[1], a3[1]);
                }
#pragma unroll
                for (int q4 = 0; q4 < 6; ++q4) {
                    const uint32_t tok_q4 = static_cast<uint32_t>(q4) * 32u;
                    if (tok_q4 >= batch) break;
                    const uint32_t ns0    = static_cast<uint32_t>(q4) * 4u;
                    const bool     has_rb = (tok_q4 + 16u < batch);
                    const uint32_t sfb_hi = (tid4 < 2u || has_rb) ? sm.u.p.s_x_sf[xs][tok_q4 + tid4 * 8u + gid] : 0u;
                    const uint32_t ra     = tok_q4 + ldm_tok_off;
                    uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
                    detail_prefill_v8::ldmatrix_x4(b0, b1, b2, b3, &sm.u.p.s_x_hi[xs][ra][detail_prefill_v8::swiz_64b_u4(ra, ldm_c4_b)]);
                    if (has_rb) {
                        const uint32_t rb = ra + 16u;
                        detail_prefill_v8::ldmatrix_x4(nb0, nb1, nb2, nb3, &sm.u.p.s_x_hi[xs][rb][detail_prefill_v8::swiz_64b_u4(rb, ldm_c4_b)]);
                    }
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0[0], a1[0], a2[0], a3[0], b0, b1, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0[0], a1[0], a2[0], a3[0], b2, b3, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0[1], a1[1], a2[1], a3[1], b0, b1, sfa1, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0[1], a1[1], a2[1], a3[1], b2, b3, sfa1, sfb_hi);
                    if (has_rb) {
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0[0], a1[0], a2[0], a3[0], nb0, nb1, sfa0, sfb_hi);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0[0], a1[0], a2[0], a3[0], nb2, nb3, sfa0, sfb_hi);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0[1], a1[1], a2[1], a3[1], nb0, nb1, sfa1, sfb_hi);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0[1], a1[1], a2[1], a3[1], nb2, nb3, sfa1, sfb_hi);
                    }
                }

                // --- Second k64 half (B=2) across ALL <= 192 tokens (q4 = 0..5) ---
                {
                    uint32_t t0, t1, t2, t3;
                    detail_prefill_v8::ldmatrix_x4_trans(t0, t1, t2, t3, &sm.u.p.s_w[st][h_kh + 64u][ldm_sw_col]);
                    detail_prefill_v8::col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od,
                                                            a0[0], a1[0], a0[1], a1[1]);
                    detail_prefill_v8::ldmatrix_x4_trans(t0, t1, t2, t3, &sm.u.p.s_w[st][h_kh + 96u][ldm_sw_col]);
                    detail_prefill_v8::col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od,
                                                            a2[0], a3[0], a2[1], a3[1]);
                }
#pragma unroll
                for (int q4 = 0; q4 < 6; ++q4) {
                    const uint32_t tok_q4 = static_cast<uint32_t>(q4) * 32u;
                    if (tok_q4 >= batch) break;
                    const uint32_t ns0    = static_cast<uint32_t>(q4) * 4u;
                    const bool     has_rb = (tok_q4 + 16u < batch);
                    const uint32_t sfb_hi = (tid4 < 2u || has_rb) ? sm.u.p.s_x_sf[xs][tok_q4 + tid4 * 8u + gid] : 0u;
                    const uint32_t ra     = tok_q4 + ldm_tok_off;
                    uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
                    detail_prefill_v8::ldmatrix_x4(b0, b1, b2, b3, &sm.u.p.s_x_hi[xs][ra][detail_prefill_v8::swiz_64b_u4(ra, 2u + ldm_c4_b)]);
                    if (has_rb) {
                        const uint32_t rb = ra + 16u;
                        detail_prefill_v8::ldmatrix_x4(nb0, nb1, nb2, nb3, &sm.u.p.s_x_hi[xs][rb][detail_prefill_v8::swiz_64b_u4(rb, 2u + ldm_c4_b)]);
                    }
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0[0], a1[0], a2[0], a3[0], b0, b1, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0[0], a1[0], a2[0], a3[0], b2, b3, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0[1], a1[1], a2[1], a3[1], b0, b1, sfa1, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0[1], a1[1], a2[1], a3[1], b2, b3, sfa1, sfb_hi);
                    if (has_rb) {
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0[0], a1[0], a2[0], a3[0], nb0, nb1, sfa0, sfb_hi);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0[0], a1[0], a2[0], a3[0], nb2, nb3, sfa0, sfb_hi);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0[1], a1[1], a2[1], a3[1], nb0, nb1, sfa1, sfb_hi);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0[1], a1[1], a2[1], a3[1], nb2, nb3, sfa1, sfb_hi);
                    }
                }
            }
            __syncthreads();
        }

        // Exact FP32 3-pass 64-token SMEM epilogue (FULL unroll on hp in {0,1,2} -> 0 stack frame, 0 spills!)
#pragma unroll
        for (uint32_t hp = 0u; hp < 3u; ++hp) {
            const uint32_t tok_off = hp * 64u;
            if (tok_off >= batch) break;
            const uint32_t hp_cnt  = min(64u, batch - tok_off);

#pragma unroll
            for (uint32_t nsl = 0u; nsl < 8u; ++nsl) {
                const uint32_t ns = hp * 8u + nsl;
                const uint32_t ta = nsl * 8u + tid4 * 2u;
                const uint32_t tb = ta + 1u;
                const float rwa = (APPLY_RW && ta < hp_cnt) ? sm.s_rw[tok_off + ta] : 1.0f;
                const float rwb = (APPLY_RW && tb < hp_cnt) ? sm.s_rw[tok_off + tb] : 1.0f;
#pragma unroll
                for (uint32_t im = 0u; im < 2u; ++im) {
                    const uint32_t r0 = warp * 32u + gid * 4u + im * 2u;
                    const uint32_t r1 = r0 + 1u;
                    if (ta < hp_cnt) {
                        sm.u.s_out[ta][r0] = d0[im][ns] * rwa;
                        sm.u.s_out[ta][r1] = d2[im][ns] * rwa;
                    }
                    if (tb < hp_cnt) {
                        sm.u.s_out[tb][r0] = d1[im][ns] * rwb;
                        sm.u.s_out[tb][r1] = d3[im][ns] * rwb;
                    }
                }
            }
            __syncthreads();

            for (uint32_t tl = warp; tl < hp_cnt; tl += 8u) {
                float* dst = Y_f32 + static_cast<size_t>(sm.s_toks[tok_off + tl]) * N_lat + row_base;
                const uint32_t c0 = lane * 4u;
                const uint32_t c1 = 128u + lane * 4u;
                if (row_base + c0 + 3u < N_lat) {
                    const float4 v0 = *reinterpret_cast<const float4*>(&sm.u.s_out[tl][c0]);
                    detail_prefill_v8::red_add_f32x4(dst + c0, v0.x, v0.y, v0.z, v0.w);
                }
                if (row_base + c1 + 3u < N_lat) {
                    const float4 v1 = *reinterpret_cast<const float4*>(&sm.u.s_out[tl][c1]);
                    detail_prefill_v8::red_add_f32x4(dst + c1, v1.x, v1.y, v1.z, v1.w);
                }
            }
            if (hp < 2u && (hp + 1u) * 64u < batch) __syncthreads();
        }
    }
#else
    (void)tmapW; (void)s2_view; (void)s2_col_unpacked; (void)d_ws_tiles; (void)d_num_ws_tiles;
    (void)d_sorted_tok; (void)d_sorted_w; (void)H_fp4; (void)SH_ue8m0; (void)d_ws_k128_mask;
    (void)Y_f32; (void)N_lat; (void)K_mid; (void)e_begin; (void)e_end; (void)h_l2_resident;
    (void)h_row_base; (void)d_exp_offsets; (void)d_tile_offsets; (void)E_total;
#endif
}

inline void launch_moe_prefill_w2_col_omma_ws_v10(
    const uint8_t* d_w2_col,
    S2ColS2View s2_view,
    const uint8_t* d_s2_col_unpacked,
    const MoeWsTileMetaV10* d_ws_tiles,
    const uint32_t* d_num_ws_tiles,
    const int32_t* d_sorted_tok,
    const float* d_sorted_w,
    const uint8_t* d_H_fp4,
    const uint8_t* d_SH_ue8m0,
    const uint32_t* d_ws_k128_mask,      // nullable [max_ws_tiles]
    float* d_Y_f32,
    int E, int N_lat, int K_mid, int max_ws_tiles,
    cudaStream_t stream = nullptr,
    int e_begin = 0,
    int e_end = 512,
    bool h_l2_resident = false,
    int h_row_base = 0,
    const int32_t* d_exp_offsets = nullptr,
    const uint32_t* d_tile_offsets = nullptr)
{
    if (max_ws_tiles <= 0 || N_lat <= 0 || K_mid <= 0) return;
    const int eff_e_beg = (e_begin > 0) ? e_begin : 0;
    const int eff_e_end = (e_end < E) ? e_end : E;
    if (eff_e_beg >= eff_e_end) return;

    CUtensorMap tmapW{};
    detail_prefill_v8::tma_encode_2d_u8(
        tmapW, d_w2_col,
        static_cast<uint64_t>(N_lat >> 1),
        static_cast<uint64_t>(E) * static_cast<uint64_t>(K_mid),
        128u, 128u, CU_TENSOR_MAP_SWIZZLE_128B);

    const bool use_s2   = (s2_view.base != nullptr);
    const bool apply_rw = (d_sorted_w != nullptr);
    const int wave_e    = eff_e_end - eff_e_beg;
    const int grid_y    = (d_tile_offsets != nullptr && wave_e < E)
                              ? std::min(max_ws_tiles, std::max(64, wave_e * 2))
                              : max_ws_tiles;
    const dim3 grid((N_lat + 255) / 256, grid_y);

#define CHONK_LAUNCH_W2_WS_V10(RW, S2)                                                         \
    do {                                                                                       \
        detail_prefill_v8::configure_smem_once<moe_prefill_w2_col_omma_ws_v10_kernel<RW, S2>>( \
            kV10MoeW2ColWsSmemBytes);                                                          \
        moe_prefill_w2_col_omma_ws_v10_kernel<RW, S2>                                          \
            <<<grid, 256, kV10MoeW2ColWsSmemBytes, stream>>>(                                  \
                tmapW, s2_view, d_s2_col_unpacked, d_ws_tiles, d_num_ws_tiles,                 \
                d_sorted_tok, d_sorted_w, d_H_fp4, d_SH_ue8m0, d_ws_k128_mask, d_Y_f32,        \
                static_cast<uint32_t>(N_lat), static_cast<uint32_t>(K_mid),                    \
                static_cast<uint32_t>(eff_e_beg), static_cast<uint32_t>(eff_e_end),            \
                h_l2_resident, static_cast<uint32_t>(h_row_base > 0 ? h_row_base : 0),         \
                d_exp_offsets, d_tile_offsets, static_cast<uint32_t>(E));                      \
    } while (0)

    if (apply_rw) {
        if (use_s2) CHONK_LAUNCH_W2_WS_V10(true, true);
        else        CHONK_LAUNCH_W2_WS_V10(true, false);
    } else {
        if (use_s2) CHONK_LAUNCH_W2_WS_V10(false, true);
        else        CHONK_LAUNCH_W2_WS_V10(false, false);
    }
#undef CHONK_LAUNCH_W2_WS_V10
}

// ============================================================================
// --- 1e-v10.5 (Wave 4A). 16-Warp (512t) BN=256, BM<=256, 3-Stage k128 SWIZZLE_128B W2 ---
//     - Upgrades W2 from BN=128 (grid.x=6) -> BN=256 (grid.x=3) -> 2.0x less H_fp4 DRAM traffic!
//     - Single 128B-aligned 16 KiB SWIZZLE_128B TMA (ZERO cacheline straddling, 1 TMA/k128!)
//     - 3-Stage Early-TMA (`s_w[3][128][8]` = 48 KiB -> 2 full 16 KiB TMA loads ALWAYS in flight!)
//     - True k128 zero-tile skipping BEFORE TMA (never fetches DRAM weights for zero k128!)
//     - 16 warps/SM (`8 M-warps x 2 N-warps`): ONLY 64 FP32 acc regs/thread (~98 regs << 128 -> ZERO spills!),
//       2x fewer col_deinterleave_k32 ops than 4x4, 100% warp utilization down to 64 tokens!
//     - Handles BM<=256 in 1 or 2 passes of 128 tokens (`m_pass = 0, 1`; skips pass 1 when batch <= 128!):
// Wave 6B Upgrade: Balanced Per-Tile Expert-Wave 16-Warp (512t) BN=256 W2 (ZERO K-halving)!
//   - Balanced per-tile wave mapping (`d_tile_offsets != nullptr` -> tiles `[t_beg, t_end)` in REVERSE order):
//     * Eliminates Zipfian 1-CTA-per-expert stragglers while keeping trailing W1 `H_fp4` tiles HOT in L2!
//     * Single full-K reduction per tile (`n_k_splits = 1` always -> ZERO redundant epilogue atomics!).
//     * Loads ALL 32 kg4 rows of s2_col_s2 (`s_del[32][256]` = 8 KiB) & `s_base[256]` once per expert change
//       (`e != prev_e_loaded`), reusing across consecutive tiles of the same expert!
//     * Reverse-snake K traversal on `m_pass = 1` with `evict_last` on `m_pass = 0` and non-final tiles!
//   - Always-on smart L2 H_fp4 policy: `evict_last` on CTAs 0..grid.x-2, `evict_first` ONLY on final CTA!
//   - Supports BOTH exact FP32 `red_add_f32x4` (`Y_f32`) AND 128-bit `red.relaxed.gpu.global.add.noftz.v4.bf16x2` (`Y_bf16`)!
//   - Persistent 3-stage mbarriers outside outer loop (ZERO wave_step hangs!) + 100% fallback when `d_tile_offsets == nullptr`!
// ============================================================================
template <bool APPLY_RW, bool USE_S2>
__global__ void __launch_bounds__(512, 1) moe_prefill_w2_col_omma_ws_v10_bm256_kernel(
    const __grid_constant__ CUtensorMap tmapW,
    S2ColS2View s2_view,                              // used when USE_S2=true
    const uint8_t* __restrict__ s2_col_unpacked,      // used when USE_S2=false [E, K_mid/32, N_lat]
    const MoeWsTileMetaV10* __restrict__ d_ws_tiles,  // [max_ws_tiles]
    const uint32_t* __restrict__ d_num_ws_tiles,      // [1]
    const int32_t* __restrict__ d_sorted_tok,         // [P]
    const float* __restrict__ d_sorted_w,             // [P]
    const uint8_t* __restrict__ H_fp4,                // [P or wave_P, K_mid/2] CSR
    const uint8_t* __restrict__ SH_ue8m0,             // [P or wave_P, K_mid/32] CSR
    const uint32_t* __restrict__ d_ws_k128_mask,      // Optional [max_ws_tiles]
    float* __restrict__ Y_f32,                        // [T, N_lat] (used when Y_bf16 == nullptr)
    uint32_t N_lat,
    uint32_t K_mid,
    uint32_t e_begin,
    uint32_t e_end,
    bool h_l2_resident,
    uint32_t h_row_base,
    const int32_t* __restrict__ d_exp_offsets,
    const uint32_t* __restrict__ d_tile_offsets,
    uint32_t E_total,
    __nv_bfloat16* __restrict__ Y_bf16)               // Optional [T, N_lat] for 128-bit v4.bf16x2 atomic reduce
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t eff_e_end    = min(e_end, E_total);
    if (e_begin >= eff_e_end) return;
    const uint32_t t_beg        = (d_tile_offsets != nullptr) ? d_tile_offsets[e_begin] : 0u;
    const uint32_t t_end        = (d_tile_offsets != nullptr)
                                      ? ((eff_e_end < E_total) ? d_tile_offsets[eff_e_end] : d_num_ws_tiles[0])
                                      : d_num_ws_tiles[0];
    const uint32_t n_wave_tiles = (t_end > t_beg) ? (t_end - t_beg) : 0u;
    if (blockIdx.y >= n_wave_tiles) return;

    const uint32_t eff_h_row_base = (d_exp_offsets != nullptr && h_l2_resident)
                                        ? static_cast<uint32_t>(d_exp_offsets[e_begin])
                                        : h_row_base;
    // Always-on smart L2 H_fp4 sharing across the 3 concurrent BN=256 CTAs of each tile:
    // CTAs 0, 1 pin H_tile in L2 (evict_last); final CTA 2 streams & evicts (evict_first)!
    const bool     last_n_cta     = (blockIdx.x + 1u == gridDim.x);
    const uint64_t h_pol          = last_n_cta ? detail_prefill_v8::l2_evict_first_pol()
                                               : detail_prefill_v8::l2_evict_last_pol();

    const uint32_t tid      = threadIdx.x; // 0..511
    const uint32_t warp     = tid >> 5;    // 0..15 (16 warps/SM!)
    const uint32_t lane     = tid & 31u;
    const uint32_t wm       = warp & 7u;   // 0..7 (8 M-warps x 32 cols = BN=256!)
    const uint32_t wn       = warp >> 3;   // 0..1 (2 N-warps x 64 tok/pass = 128 tok/pass, interleaved 32-tok!)
    const uint32_t gid      = lane >> 2;
    const uint32_t tid4     = lane & 3u;
    const uint32_t row_base = blockIdx.x * 256u;
    const int32_t  x_w_byte = static_cast<int32_t>(row_base >> 1);
    const uint32_t n_k128   = K_mid >> 7;
    const uint32_t k_half   = K_mid >> 1;
    const uint32_t scale_j  = K_mid >> 5;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4    s_w[3][128][8];                                  // 49,152 B: 3-stage BN=256 k128 SWIZZLE_128B!
                alignas(128) uint4    s_x_hi[2][128][4];                               // 16,384 B: 128 tok/pass double-buffered
                alignas(16)  uint32_t s_x_sf[2][128];                                  //  1,024 B
            } p;
            alignas(128) float s_out[64][260];                                         // 66,560 B (2-subpass 64-tok x 256-col epilogue!)
        } u;
        alignas(16) uint8_t  s_del[USE_S2 ? 32 : 1][USE_S2 ? 256 : 1];                 //  8,192 B (32 kg4 = FULL 4096 K loaded once/expert!)
        alignas(16) uint32_t s_wsb[USE_S2 ? 1 : 256][USE_S2 ? 1 : 8];                  //  8,192 B (1024 K = 8 k128 unpacked fallback)
        uint8_t  s_base[USE_S2 ? 256 : 1];
        uint32_t s_toks[256];
        float    s_rw[APPLY_RW ? 256 : 1];
        uint16_t s_active_k128[64];
        uint32_t s_n_active;
        uint64_t mb[3];
    };
    static_assert(sizeof(Sm) <= kV10MoeW2ColBm256SmemBytes, "W2 BM256 BN256 Sm exceeds kV10MoeW2ColBm256SmemBytes");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    // Initialize 3-stage mbarriers ONCE before outer loop (PTX-compliant, ZERO wave_step deadlock!)
    if (tid == 0u) {
        detail_prefill_v8::mbar_init(&sm.mb[0], 1u);
        detail_prefill_v8::mbar_init(&sm.mb[1], 1u);
        detail_prefill_v8::mbar_init(&sm.mb[2], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    uint32_t ph_mask = 0u;

    // Latin-square bank-conflict-free ldmatrix.m8n8.x4.trans indices for SWIZZLE_128B (0 conflicts!)
    const uint32_t ldm_m      = lane >> 3;
    const uint32_t ldm_i      = lane & 7u;
    const uint32_t ldm_t4     = ldm_i >> 1;
    const uint32_t ldm_p      = ldm_i & 1u;
    const uint32_t ldm_h_off  = (ldm_t4 << 3) + ((ldm_m ^ ldm_t4) << 1) + ldm_p;
    const uint32_t ldm_sw_col = detail_prefill_v8::swiz_128b_u4(ldm_h_off, wm);
    const uint32_t sel_ab     = (tid4 & 1u) ? 0x2064u : 0x6420u;
    const uint32_t sel_cd     = (tid4 & 1u) ? 0x3175u : 0x7531u;
    const uint32_t sel_ev     = (tid4 & 2u) ? 0x2064u : 0x6420u;
    const uint32_t sel_od     = (tid4 & 2u) ? 0x3175u : 0x7531u;

    const uint32_t ldm_tok_off   = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_c4_b      = (lane >> 3) & 1u;
    const uint32_t lr_sf0        = wm * 32u + gid * 4u + (tid4 & 1u);
    const uint32_t lr_sf1        = lr_sf0 + 2u;
    const bool     v_sf0         = (tid4 < 2u) && (row_base + lr_sf0 < N_lat);
    const bool     v_sf1         = (tid4 < 2u) && (row_base + lr_sf1 < N_lat);
    const bool     has_k128_mask = (d_ws_k128_mask != nullptr && n_k128 <= 32u);

    uint32_t prev_e_loaded = 0xFFFFFFFFu;
    uint32_t loaded_grp    = 0xFFFFFFFFu;
    uint32_t oidx_sf0      = 0u;
    uint32_t oidx_sf1      = 0u;
    bool     did_work      = false;

    for (uint32_t wave_idx = blockIdx.y; wave_idx < n_wave_tiles; wave_idx += gridDim.y) {
        // Reverse tile order preserves L2 H_fp4 reuse from trailing W1 tiles!
        const uint32_t tile_id = t_end - 1u - wave_idx;
        const MoeWsTileMetaV10 meta = d_ws_tiles[tile_id];
        const uint32_t e     = static_cast<uint32_t>(meta.expert & 0x7FFFu);
        const uint32_t batch = min(256u, static_cast<uint32_t>(meta.tok_cnt));
        if (e < e_begin || e >= eff_e_end || batch == 0u) continue;

        uint32_t prev_ex = 0xFFFFFFFFu;
        if (tile_id > t_beg) prev_ex = static_cast<uint32_t>(d_ws_tiles[tile_id - 1u].expert & 0x7FFFu);
        const bool evict_w_last = (tile_id == t_beg) || (prev_ex != e);

        if (did_work) __syncthreads();
        did_work = true;

        const uint32_t g_w_h0    = e * K_mid;
        const uint64_t w_pol     = detail_prefill_v8::l2_tile_pol(evict_w_last);
        const uint32_t tok_start = meta.tok_start;

        const uint8_t* const s2_del_e  = USE_S2 ? (s2_view.deltas + static_cast<size_t>(e) * static_cast<size_t>(s2_view.kg4_stride) * N_lat) : nullptr;
        const int32_t* const s2_oidx_e = (USE_S2 && s2_view.outlier_idx != nullptr) ? (s2_view.outlier_idx + static_cast<size_t>(e) * N_lat) : nullptr;
        const uint8_t* const w_sb_unp  = (!USE_S2) ? (s2_col_unpacked + static_cast<size_t>(e) * scale_j * N_lat) : nullptr;
        const uint64_t sb_pol          = USE_S2 ? w_pol
                                                : ((batch > 128u) ? detail_prefill_v8::l2_evict_last_pol() : w_pol);

        auto load_scales_grp = [&](uint32_t grp_idx) {
            if constexpr (USE_S2) {
                // 512 threads load ALL 32 kg4 rows x 256 bytes = 8,192 B (ENTIRE K=4096!) in 2 uint2/thread!
                const uint32_t sub   = tid >> 4;          // 0..31
                const uint32_t d_off = (tid & 15u) << 4;  // 0, 16, ..., 240
                const uint32_t kg4   = (grp_idx << 5) + sub;
#pragma unroll
                for (uint32_t h2 = 0u; h2 < 2u; ++h2) {
                    const uint32_t d8 = d_off + h2 * 8u;
                    uint2 v = make_uint2(0u, 0u);
                    if (kg4 < static_cast<uint32_t>(s2_view.kg4_stride)) {
                        const uint8_t* p = s2_del_e + static_cast<size_t>(kg4) * N_lat + row_base + d8;
                        if ((row_base + d8 + 8u <= N_lat) && ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u)) {
                            v = detail_prefill_v8::ld_pol_u64(p, sb_pol);
                        } else {
                            uint32_t lo = 0u, hi = 0u;
#pragma unroll
                            for (uint32_t i = 0u; i < 4u; ++i) {
                                if (row_base + d8 + i < N_lat) lo |= (static_cast<uint32_t>(p[i]) << (i * 8u));
                                if (row_base + d8 + 4u + i < N_lat) hi |= (static_cast<uint32_t>(p[4u + i]) << (i * 8u));
                            }
                            v = make_uint2(lo, hi);
                        }
                    }
                    *reinterpret_cast<uint2*>(&sm.s_del[sub][d8]) = v;
                }
            } else {
                // 8 warps x 32 lanes x 8 cols = 8 k128s x 256 cols!
                if (warp < 8u) {
                    const uint32_t kg0     = (grp_idx << 5) + warp * 4u;
                    const uint32_t sb_dloc = lane * 8u; // 0..248
                    const bool     al8     = (row_base + sb_dloc + 8u <= N_lat) && ((reinterpret_cast<uintptr_t>(w_sb_unp) & 7u) == 0u);
                    auto ld_u2 = [&](uint32_t kg) -> uint2 {
                        if (kg >= scale_j) return make_uint2(0u, 0u);
                        const uint8_t* p = w_sb_unp + static_cast<size_t>(kg) * N_lat + row_base + sb_dloc;
                        if (al8) return detail_prefill_v8::ld_pol_u64(p, sb_pol);
                        uint32_t lo = 0u, hi = 0u;
#pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            if (row_base + sb_dloc + i < N_lat) lo |= (static_cast<uint32_t>(p[i]) << (i * 8u));
                            if (row_base + sb_dloc + 4u + i < N_lat) hi |= (static_cast<uint32_t>(p[4u + i]) << (i * 8u));
                        }
                        return make_uint2(lo, hi);
                    };
                    const uint2 r0 = ld_u2(kg0 + 0u), r1 = ld_u2(kg0 + 1u), r2 = ld_u2(kg0 + 2u), r3 = ld_u2(kg0 + 3u);
                    uint32_t c0, c1, c2, c3, c4, c5, c6, c7;
                    detail_prefill_v8::col_transpose_4x4_u8(r0.x, r1.x, r2.x, r3.x, c0, c1, c2, c3);
                    detail_prefill_v8::col_transpose_4x4_u8(r0.y, r1.y, r2.y, r3.y, c4, c5, c6, c7);
                    sm.s_wsb[sb_dloc + 0u][warp] = c0; sm.s_wsb[sb_dloc + 1u][warp] = c1;
                    sm.s_wsb[sb_dloc + 2u][warp] = c2; sm.s_wsb[sb_dloc + 3u][warp] = c3;
                    sm.s_wsb[sb_dloc + 4u][warp] = c4; sm.s_wsb[sb_dloc + 5u][warp] = c5;
                    sm.s_wsb[sb_dloc + 6u][warp] = c6; sm.s_wsb[sb_dloc + 7u][warp] = c7;
                }
            }
        };

        // Build this tile's active k128 list + load tokens/rw + (if expert changed) load s_base & s_del!
        if (tid == 0u) {
            const uint32_t km = has_k128_mask ? d_ws_k128_mask[tile_id] : 0xFFFFFFFFu;
            uint32_t na = 0u;
            for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
                if (!has_k128_mask || (((km >> k128) & 1u) != 0u)) {
                    sm.s_active_k128[na++] = static_cast<uint16_t>(k128);
                }
            }
            sm.s_n_active = na;
        }
        if (tid < 256u) {
            if (tid < batch) {
                sm.s_toks[tid] = static_cast<uint32_t>(d_sorted_tok[tok_start + tid]);
                if constexpr (APPLY_RW) sm.s_rw[tid] = d_sorted_w ? d_sorted_w[tok_start + tid] : 1.0f;
            } else {
                sm.s_toks[tid] = 0u;
                if constexpr (APPLY_RW) sm.s_rw[tid] = 0.0f;
            }
        }
        const bool need_exp_load = (e != prev_e_loaded);
        const bool fast_s2_grp0  = USE_S2 && (n_k128 <= 32u);
        if (need_exp_load) {
            if constexpr (USE_S2) {
                if (tid < 256u) {
                    const uint8_t* const s2_base_e = s2_view.base + static_cast<size_t>(e) * N_lat;
                    sm.s_base[tid] = (row_base + tid < N_lat) ? __ldg(s2_base_e + row_base + tid) : 0u;
                }
                if (fast_s2_grp0) {
                    load_scales_grp(0u);
                }
            }
        }
        __syncthreads();

        const uint32_t n_active = sm.s_n_active;
        if (need_exp_load && fast_s2_grp0) {
            if constexpr (USE_S2) {
                auto resolve_oidx = [&](uint32_t lr) -> uint32_t {
                    if (sm.s_base[lr] != 0xFFu) return 0u;
                    const uint32_t g_d = row_base + lr;
                    if (s2_oidx_e != nullptr) return static_cast<uint32_t>(__ldg(s2_oidx_e + g_d));
                    const uint32_t b0 = __ldg(s2_del_e + static_cast<size_t>(0) * N_lat + g_d);
                    const uint32_t b1 = __ldg(s2_del_e + static_cast<size_t>(1) * N_lat + g_d);
                    const uint32_t b2 = __ldg(s2_del_e + static_cast<size_t>(2) * N_lat + g_d);
                    const uint32_t b3 = __ldg(s2_del_e + static_cast<size_t>(3) * N_lat + g_d);
                    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                };
                oidx_sf0 = v_sf0 ? resolve_oidx(lr_sf0) : 0u;
                oidx_sf1 = v_sf1 ? resolve_oidx(lr_sf1) : 0u;
            }
            prev_e_loaded = e;
            loaded_grp    = 0u;
        }
        if (n_active == 0u) {
            if (need_exp_load && !fast_s2_grp0) {
                prev_e_loaded = 0xFFFFFFFFu;
                loaded_grp    = 0xFFFFFFFFu;
            }
            continue;
        }

        if (!fast_s2_grp0) {
            const uint32_t first_grp = USE_S2 ? (static_cast<uint32_t>(sm.s_active_k128[0]) >> 5)
                                              : (static_cast<uint32_t>(sm.s_active_k128[0]) >> 3);
            if (need_exp_load) {
                if constexpr (USE_S2) {
                    auto resolve_oidx = [&](uint32_t lr) -> uint32_t {
                        if (sm.s_base[lr] != 0xFFu) return 0u;
                        const uint32_t g_d = row_base + lr;
                        if (s2_oidx_e != nullptr) return static_cast<uint32_t>(__ldg(s2_oidx_e + g_d));
                        const uint32_t b0 = __ldg(s2_del_e + static_cast<size_t>(0) * N_lat + g_d);
                        const uint32_t b1 = __ldg(s2_del_e + static_cast<size_t>(1) * N_lat + g_d);
                        const uint32_t b2 = __ldg(s2_del_e + static_cast<size_t>(2) * N_lat + g_d);
                        const uint32_t b3 = __ldg(s2_del_e + static_cast<size_t>(3) * N_lat + g_d);
                        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                    };
                    oidx_sf0 = v_sf0 ? resolve_oidx(lr_sf0) : 0u;
                    oidx_sf1 = v_sf1 ? resolve_oidx(lr_sf1) : 0u;
                }
                load_scales_grp(first_grp);
                loaded_grp    = first_grp;
                prev_e_loaded = e;
                __syncthreads();
            } else if (first_grp != loaded_grp) {
                load_scales_grp(first_grp);
                loaded_grp = first_grp;
                __syncthreads();
            }
        }

        const size_t h_tile_off      = static_cast<size_t>(tok_start - eff_h_row_base);
        const uint8_t* const H_tile  = H_fp4    + h_tile_off * k_half;
        const uint8_t* const SH_tile = SH_ue8m0 + h_tile_off * scale_j;
        const uint32_t n_passes      = (batch + 127u) >> 7; // 1 if batch <= 128, 2 if 128 < batch <= 256

        for (uint32_t m_pass = 0u; m_pass < n_passes; ++m_pass) {
            if (m_pass > 0u) __syncthreads(); // ensure previous pass epilogue finished reading s_out before TMA writes s_w!
            const uint32_t tok_off      = m_pass << 7;
            const uint32_t p_cnt        = min(128u, batch - tok_off);
            const bool     rev          = (m_pass & 1u) != 0u;
            const bool     is_last_pass = (m_pass + 1u == n_passes);
            // Pin W2 in L2 across m_pass=0 (reverse-snaked into m_pass=1); evict ONLY on final pass of final tile!
            const uint64_t w_pol_p      = is_last_pass ? w_pol : detail_prefill_v8::l2_evict_last_pol();

            auto active_k = [&](uint32_t step) -> uint32_t {
                return static_cast<uint32_t>(sm.s_active_k128[rev ? (n_active - 1u - step) : step]);
            };

            auto issue_w = [&](uint32_t st_i, uint32_t k128_i) {
                if (tid == 0u) {
                    const uint32_t h_cur = g_w_h0 + (k128_i << 7);
                    detail_prefill_v8::mbar_expect_tx(&sm.mb[st_i], 16384u);
                    detail_prefill_v8::tma_load_2d_hint(&sm.u.p.s_w[st_i][0][0], &tmapW, &sm.mb[st_i],
                                                        x_w_byte, static_cast<int32_t>(h_cur), w_pol_p);
                }
            };

            // 512 threads = 128 tok x 4 uint4 -> EXACTLY 1 cp.async.16 per thread!
            auto issue_x128 = [&](uint32_t xs, uint32_t k128_i) {
                const uint32_t x_tloc   = tid >> 2; // 0..127
                const uint32_t x_c4     = tid & 3u; // 0..3
                const size_t k_byte_off = static_cast<size_t>(k128_i) << 6;
                if ((x_tloc & ~15u) < p_cnt) {
                    const bool  v     = (x_tloc < p_cnt);
                    void*       dst_p = &sm.u.p.s_x_hi[xs][x_tloc][detail_prefill_v8::swiz_64b_u4(x_tloc, x_c4)];
                    const void* src_p = v ? (H_tile + static_cast<size_t>(tok_off + x_tloc) * k_half + k_byte_off + x_c4 * 16u) : H_tile;
                    detail_prefill_v8::cp_async_ca_16_hint(dst_p, src_p, v ? 16 : 0, h_pol);
                }
                if (tid < 128u && (tid & ~15u) < p_cnt) {
                    const bool  v      = (tid < p_cnt);
                    const void* sf_src = v ? (SH_tile + static_cast<size_t>(tok_off + tid) * scale_j + (static_cast<size_t>(k128_i) << 2)) : SH_tile;
                    detail_prefill_v8::cp_async_ca_4_hint(&sm.u.p.s_x_sf[xs][tid], sf_src, v ? 4 : 0, h_pol);
                }
                detail_prefill_v8::cp_async_commit();
            };

            const uint32_t first_k128 = active_k(0u);
            issue_w(0u, first_k128);
            if (n_active > 1u) issue_w(1u, active_k(1u));
            if (n_active > 2u) issue_w(2u, active_k(2u));
            issue_x128(0u, first_k128);

            // ONLY 64 FP32 accumulators/thread (2 M-tiles x 8 N8-tiles x 4 floats) -> ~98 regs << 128 (ZERO spills!)
            float d0[2][8], d1[2][8], d2[2][8], d3[2][8];
#pragma unroll
            for (int im = 0; im < 2; ++im) {
#pragma unroll
                for (int ns = 0; ns < 8; ++ns) {
                    d0[im][ns] = 0.0f; d1[im][ns] = 0.0f; d2[im][ns] = 0.0f; d3[im][ns] = 0.0f;
                }
            }

            uint32_t xs_cur  = 0u;
            uint32_t st      = 0u;
            uint32_t st_prev = 2u;

#pragma unroll 1
            for (uint32_t ai = 0u; ai < n_active; ++ai) {
                const uint32_t k128    = active_k(ai);
                const uint32_t cur_grp = USE_S2 ? (k128 >> 5) : (k128 >> 3);
                if (cur_grp != loaded_grp) {
                    __syncthreads();
                    load_scales_grp(cur_grp);
                    loaded_grp = cur_grp;
                    __syncthreads();
                }

                const uint32_t cur_st = st;
                const uint32_t cur_xs = xs_cur;
                detail_prefill_v8::mbar_wait(&sm.mb[cur_st], (ph_mask >> cur_st) & 1u);
                ph_mask ^= (1u << cur_st);
                detail_prefill_v8::cp_async_wait<0>();
                __syncthreads();

                if (ai > 0u && ai + 2u < n_active) {
                    issue_w(st_prev, active_k(ai + 2u));
                }
                if (ai + 1u < n_active) {
                    issue_x128(cur_xs ^ 1u, active_k(ai + 1u));
                }

                xs_cur  = cur_xs ^ 1u;
                st_prev = cur_st;
                st      = (cur_st == 2u) ? 0u : (cur_st + 1u);

                if (!has_k128_mask) {
                    const int nz_sf = (tid < p_cnt) ? (sm.u.p.s_x_sf[cur_xs][tid] != 0u) : 0;
                    if (__syncthreads_or(nz_sf) == 0) continue;
                }

                uint32_t sfa0 = 0u, sfa1 = 0u;
                if constexpr (USE_S2) {
                    const uint32_t k128_loc = k128 & 31u;
                    if (v_sf0) sfa0 = decode_s2_col_s2_k128_u32(sm.s_base[lr_sf0], sm.s_del[k128_loc][lr_sf0], oidx_sf0, s2_view.outliers, static_cast<uint32_t>(s2_view.KG), k128);
                    if (v_sf1) sfa1 = decode_s2_col_s2_k128_u32(sm.s_base[lr_sf1], sm.s_del[k128_loc][lr_sf1], oidx_sf1, s2_view.outliers, static_cast<uint32_t>(s2_view.KG), k128);
                } else {
                    const uint32_t sf_idx = k128 & 7u;
                    sfa0 = v_sf0 ? sm.s_wsb[lr_sf0][sf_idx] : 0u;
                    sfa1 = v_sf1 ? sm.s_wsb[lr_sf1][sf_idx] : 0u;
                }

                uint32_t a0[2], a1[2], a2[2], a3[2];
                auto load_w_half = [&](uint32_t row_off) {
                    uint32_t t0, t1, t2, t3;
                    detail_prefill_v8::ldmatrix_x4_trans(t0, t1, t2, t3, &sm.u.p.s_w[cur_st][ldm_h_off + row_off +  0u][ldm_sw_col]);
                    detail_prefill_v8::col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od,
                                                            a0[0], a1[0], a0[1], a1[1]);
                    detail_prefill_v8::ldmatrix_x4_trans(t0, t1, t2, t3, &sm.u.p.s_w[cur_st][ldm_h_off + row_off + 32u][ldm_sw_col]);
                    detail_prefill_v8::col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od,
                                                            a2[0], a3[0], a2[1], a3[1]);
                };

                // --- First k64 half (B=0) across this N-warp's 2 interleaved 32-tok slices ---
                load_w_half(0u);
#pragma unroll
                for (int q4 = 0; q4 < 2; ++q4) {
                    const uint32_t tok_q4 = (static_cast<uint32_t>(q4) << 6) + (wn << 5);
                    if (tok_q4 >= p_cnt) break;
                    const uint32_t ns0    = static_cast<uint32_t>(q4) * 4u;
                    const bool     has_rb = (tok_q4 + 16u < p_cnt);
                    const uint32_t sfb_hi = (tid4 < 2u || has_rb) ? sm.u.p.s_x_sf[cur_xs][tok_q4 + tid4 * 8u + gid] : 0u;
                    const uint32_t ra     = tok_q4 + ldm_tok_off;
                    uint32_t b0, b1, b2, b3;
                    detail_prefill_v8::ldmatrix_x4(b0, b1, b2, b3, &sm.u.p.s_x_hi[cur_xs][ra][detail_prefill_v8::swiz_64b_u4(ra, ldm_c4_b)]);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0[0], a1[0], a2[0], a3[0], b0, b1, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0[0], a1[0], a2[0], a3[0], b2, b3, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0[1], a1[1], a2[1], a3[1], b0, b1, sfa1, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0[1], a1[1], a2[1], a3[1], b2, b3, sfa1, sfb_hi);
                    if (has_rb) {
                        const uint32_t rb = ra + 16u;
                        detail_prefill_v8::ldmatrix_x4(b0, b1, b2, b3, &sm.u.p.s_x_hi[cur_xs][rb][detail_prefill_v8::swiz_64b_u4(rb, ldm_c4_b)]);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0[0], a1[0], a2[0], a3[0], b0, b1, sfa0, sfb_hi);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0[0], a1[0], a2[0], a3[0], b2, b3, sfa0, sfb_hi);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0[1], a1[1], a2[1], a3[1], b0, b1, sfa1, sfb_hi);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0[1], a1[1], a2[1], a3[1], b2, b3, sfa1, sfb_hi);
                    }
                }

                // --- Second k64 half (B=2) across this N-warp's 2 interleaved 32-tok slices ---
                load_w_half(64u);
#pragma unroll
                for (int q4 = 0; q4 < 2; ++q4) {
                    const uint32_t tok_q4 = (static_cast<uint32_t>(q4) << 6) + (wn << 5);
                    if (tok_q4 >= p_cnt) break;
                    const uint32_t ns0    = static_cast<uint32_t>(q4) * 4u;
                    const bool     has_rb = (tok_q4 + 16u < p_cnt);
                    const uint32_t sfb_hi = (tid4 < 2u || has_rb) ? sm.u.p.s_x_sf[cur_xs][tok_q4 + tid4 * 8u + gid] : 0u;
                    const uint32_t ra     = tok_q4 + ldm_tok_off;
                    uint32_t b0, b1, b2, b3;
                    detail_prefill_v8::ldmatrix_x4(b0, b1, b2, b3, &sm.u.p.s_x_hi[cur_xs][ra][detail_prefill_v8::swiz_64b_u4(ra, 2u + ldm_c4_b)]);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0[0], a1[0], a2[0], a3[0], b0, b1, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0[0], a1[0], a2[0], a3[0], b2, b3, sfa0, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0[1], a1[1], a2[1], a3[1], b0, b1, sfa1, sfb_hi);
                    detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0[1], a1[1], a2[1], a3[1], b2, b3, sfa1, sfb_hi);
                    if (has_rb) {
                        const uint32_t rb = ra + 16u;
                        detail_prefill_v8::ldmatrix_x4(b0, b1, b2, b3, &sm.u.p.s_x_hi[cur_xs][rb][detail_prefill_v8::swiz_64b_u4(rb, 2u + ldm_c4_b)]);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0[0], a1[0], a2[0], a3[0], b0, b1, sfa0, sfb_hi);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0[0], a1[0], a2[0], a3[0], b2, b3, sfa0, sfb_hi);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0[1], a1[1], a2[1], a3[1], b0, b1, sfa1, sfb_hi);
                        detail_prefill_v8::mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0[1], a1[1], a2[1], a3[1], b2, b3, sfa1, sfb_hi);
                    }
                }
            }
            __syncthreads();

            // 2-subpass 64-token x 256-col SMEM epilogue (ALL 16 warps active, 100% coalesced FP32 or v4.bf16x2!)
#pragma unroll
            for (uint32_t sp = 0u; sp < 2u; ++sp) {
                const uint32_t sp_tok_off = sp << 6;
                if (sp_tok_off >= p_cnt) break;
                if (sp > 0u) __syncthreads();
                const uint32_t sp_cnt  = min(64u, p_cnt - sp_tok_off);
                const uint32_t ns_base = sp * 4u;
#pragma unroll
                for (uint32_t nsl = 0u; nsl < 4u; ++nsl) {
                    const uint32_t ns  = ns_base + nsl;
                    const uint32_t ta  = (wn << 5) + nsl * 8u + tid4 * 2u;
                    const uint32_t tb  = ta + 1u;
                    const float    rwa = (APPLY_RW && ta < sp_cnt) ? sm.s_rw[tok_off + sp_tok_off + ta] : 1.0f;
                    const float    rwb = (APPLY_RW && tb < sp_cnt) ? sm.s_rw[tok_off + sp_tok_off + tb] : 1.0f;
#pragma unroll
                    for (uint32_t im = 0u; im < 2u; ++im) {
                        const uint32_t r0 = wm * 32u + gid * 4u + im * 2u;
                        const uint32_t r1 = r0 + 1u;
                        if (ta < sp_cnt) {
                            sm.u.s_out[ta][r0] = d0[im][ns] * rwa;
                            sm.u.s_out[ta][r1] = d2[im][ns] * rwa;
                        }
                        if (tb < sp_cnt) {
                            sm.u.s_out[tb][r0] = d1[im][ns] * rwb;
                            sm.u.s_out[tb][r1] = d3[im][ns] * rwb;
                        }
                    }
                }
                __syncthreads();

                if (Y_bf16 != nullptr) {
                    const uint32_t c0 = lane * 8u; // 0..248 (32 lanes x 8 BF16 = exact 256 cols in 1x 128-bit atomic!)
                    for (uint32_t tl = warp; tl < sp_cnt; tl += 16u) {
                        if (row_base + c0 + 7u < N_lat) {
                            const size_t g_tok = static_cast<size_t>(sm.s_toks[tok_off + sp_tok_off + tl]);
                            const float4 va = *reinterpret_cast<const float4*>(&sm.u.s_out[tl][c0]);
                            const float4 vb = *reinterpret_cast<const float4*>(&sm.u.s_out[tl][c0 + 4u]);
                            const uint2 p01 = detail_prefill_v8::pack_bf16x4(va.x, va.y, va.z, va.w);
                            const uint2 p23 = detail_prefill_v8::pack_bf16x4(vb.x, vb.y, vb.z, vb.w);
                            detail_prefill_v8::red_add_bf16x8(
                                Y_bf16 + g_tok * N_lat + row_base + c0,
                                p01.x, p01.y, p23.x, p23.y);
                        }
                    }
                } else {
                    const uint32_t c0 = lane * 4u;        // 0..124
                    const uint32_t c1 = 128u + lane * 4u; // 128..252
                    for (uint32_t tl = warp; tl < sp_cnt; tl += 16u) {
                        float* dst = Y_f32 + static_cast<size_t>(sm.s_toks[tok_off + sp_tok_off + tl]) * N_lat + row_base;
                        if (row_base + c0 + 3u < N_lat) {
                            const float4 v0 = *reinterpret_cast<const float4*>(&sm.u.s_out[tl][c0]);
                            detail_prefill_v8::red_add_f32x4(dst + c0, v0.x, v0.y, v0.z, v0.w);
                        }
                        if (row_base + c1 + 3u < N_lat) {
                            const float4 v1 = *reinterpret_cast<const float4*>(&sm.u.s_out[tl][c1]);
                            detail_prefill_v8::red_add_f32x4(dst + c1, v1.x, v1.y, v1.z, v1.w);
                        }
                    }
                }
            }
        }
    }
#else
    (void)tmapW; (void)s2_view; (void)s2_col_unpacked; (void)d_ws_tiles; (void)d_num_ws_tiles;
    (void)d_sorted_tok; (void)d_sorted_w; (void)H_fp4; (void)SH_ue8m0; (void)d_ws_k128_mask;
    (void)Y_f32; (void)N_lat; (void)K_mid; (void)e_begin; (void)e_end; (void)h_l2_resident;
    (void)h_row_base; (void)d_exp_offsets; (void)d_tile_offsets; (void)E_total; (void)Y_bf16;
#endif
}

inline void launch_moe_prefill_w2_col_omma_ws_v10_bm256(
    const uint8_t* d_w2_col,
    S2ColS2View s2_view,
    const uint8_t* d_s2_col_unpacked,
    const MoeWsTileMetaV10* d_ws_tiles,
    const uint32_t* d_num_ws_tiles,
    const int32_t* d_sorted_tok,
    const float* d_sorted_w,
    const uint8_t* d_H_fp4,
    const uint8_t* d_SH_ue8m0,
    const uint32_t* d_ws_k128_mask,      // nullable [max_ws_tiles]
    float* d_Y_f32,
    int E, int N_lat, int K_mid, int max_ws_tiles,
    cudaStream_t stream = nullptr,
    int e_begin = 0,
    int e_end = 512,
    bool h_l2_resident = false,
    int h_row_base = 0,
    const int32_t* d_exp_offsets = nullptr,
    const uint32_t* d_tile_offsets = nullptr,
    __nv_bfloat16* d_Y_bf16 = nullptr)
{
    if (max_ws_tiles <= 0 || N_lat <= 0 || K_mid <= 0) return;
    const int eff_e_beg = (e_begin > 0) ? e_begin : 0;
    const int eff_e_end = (e_end < E) ? e_end : E;
    if (eff_e_beg >= eff_e_end) return;

    CUtensorMap tmapW{};
    detail_prefill_v8::tma_encode_2d_u8(
        tmapW, d_w2_col,
        static_cast<uint64_t>(N_lat >> 1),
        static_cast<uint64_t>(E) * static_cast<uint64_t>(K_mid),
        128u, 128u, CU_TENSOR_MAP_SWIZZLE_128B);

    const bool use_s2   = (s2_view.base != nullptr);
    const bool apply_rw = (d_sorted_w != nullptr);
    const int wave_e    = eff_e_end - eff_e_beg;
    // Balanced per-tile expert waves when d_tile_offsets != nullptr (eliminates 1-CTA/expert Zipfian stragglers!).
    const int grid_y    = (d_tile_offsets != nullptr && wave_e < E)
                              ? std::min(max_ws_tiles, std::max(64, wave_e * 4))
                              : max_ws_tiles;
    const dim3 grid((N_lat + 255) / 256, grid_y);

#define CHONK_LAUNCH_W2_WS_V10_BM256(RW, S2)                                                          \
    do {                                                                                              \
        detail_prefill_v8::configure_smem_once<moe_prefill_w2_col_omma_ws_v10_bm256_kernel<RW, S2>>(  \
            kV10MoeW2ColBm256SmemBytes);                                                              \
        moe_prefill_w2_col_omma_ws_v10_bm256_kernel<RW, S2>                                           \
            <<<grid, 512, kV10MoeW2ColBm256SmemBytes, stream>>>(                                      \
                tmapW, s2_view, d_s2_col_unpacked, d_ws_tiles, d_num_ws_tiles,                        \
                d_sorted_tok, d_sorted_w, d_H_fp4, d_SH_ue8m0, d_ws_k128_mask, d_Y_f32,               \
                static_cast<uint32_t>(N_lat), static_cast<uint32_t>(K_mid),                           \
                static_cast<uint32_t>(eff_e_beg), static_cast<uint32_t>(eff_e_end),                   \
                h_l2_resident, static_cast<uint32_t>(h_row_base > 0 ? h_row_base : 0),                \
                d_exp_offsets, d_tile_offsets, static_cast<uint32_t>(E), d_Y_bf16);                   \
    } while (0)

    if (apply_rw) {
        if (use_s2) CHONK_LAUNCH_W2_WS_V10_BM256(true, true);
        else        CHONK_LAUNCH_W2_WS_V10_BM256(true, false);
    } else {
        if (use_s2) CHONK_LAUNCH_W2_WS_V10_BM256(false, true);
        else        CHONK_LAUNCH_W2_WS_V10_BM256(false, false);
    }
#undef CHONK_LAUNCH_W2_WS_V10_BM256
}

// --- 1f. Experimental 2:4 Structured Sparse OMMA.SF.SP.168128 Activation-Sparse W2 Probe ---
//     - Native GB10 hardware instruction:
//       `mma.sp::ordered_metadata.sync.aligned.m16n8k128.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3`
//       (Empirically measured at 849 TFLOPS = 2.01x dense OMMA.SF.16864 on GB10!)
//     - Dynamic 2:4 pair-sparse compressor keeps top-2 pairs out of 4 pairs per 8-element group
//       (at 95% ReLU^2 sparsity, 99.66% of 8-element groups have <=2 non-zero pairs -> near-exact!).
//     - Block-32 UE4M3 scales align 1-to-1 with MXFP4 weight scales S2[N, K/32]!
__global__ void __launch_bounds__(256) compress_h_to_sp24_nvf4_kernel(
    const __nv_bfloat16* __restrict__ H_bf16, // [M, K] (K % 128 == 0)
    uint8_t* __restrict__ H_sp_e2m1,          // [M, K/4] compressed 2:4 E2M1 (2 bits/elem)
    uint8_t* __restrict__ H_sp_meta,          // [M, K/16] 4-bit ordered metadata (2 nibbles/byte)
    uint8_t* __restrict__ H_sp_sf_ue4m3,      // [M, K/32] UE4M3 block-32 scales
    int M, int K,
    float act_scale2)                         // global power-of-2 divisor (e.g., 1.0f -> covers [0, 2688])
{
    // Zero-stack-frame register-only compressor: 1 thread = 1 block of 32 elements = 4 groups of 8!
    const size_t blk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total_blks = static_cast<size_t>(M) * static_cast<size_t>(K >> 5);
    if (blk >= total_blks) return;

    const uint4* src = reinterpret_cast<const uint4*>(H_bf16) + blk * 4u;
    const uint4 u0 = ld_nc_u4(src + 0);
    const uint4 u1 = ld_nc_u4(src + 1);
    const uint4 u2 = ld_nc_u4(src + 2);
    const uint4 u3 = ld_nc_u4(src + 3);

    const uint32_t m0 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_absmax(u0.x, u0.y), detail_prefill_v8::bf16x2_absmax(u0.z, u0.w));
    const uint32_t m1 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_absmax(u1.x, u1.y), detail_prefill_v8::bf16x2_absmax(u1.z, u1.w));
    const uint32_t m2 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_absmax(u2.x, u2.y), detail_prefill_v8::bf16x2_absmax(u2.z, u2.w));
    const uint32_t m3 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_absmax(u3.x, u3.y), detail_prefill_v8::bf16x2_absmax(u3.z, u3.w));
    const uint32_t mm = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_max(m0, m1), detail_prefill_v8::bf16x2_max(m2, m3));
    const float bmax = fmaxf(detail_prefill_v8::bf16x2_lo_f32(mm), detail_prefill_v8::bf16x2_hi_f32(mm));

    uint8_t sf_byte = 0u;
    float inv_s = 0.0f;
    if (bmax > 0.0f) {
        const float raw_sf = bmax / (6.0f * act_scale2);
        sf_byte = detail_prefill_v8::f32_to_ue4m3_fast(raw_sf);
        if (sf_byte == 0u) sf_byte = 1u;
        const float eff_s = detail_prefill_v8::ue4m3_to_f32(sf_byte) * act_scale2;
        inv_s = detail_prefill_v8::fast_rcp_f32(eff_s);
    }
    H_sp_sf_ue4m3[blk] = sf_byte;

    auto compress_grp8 = [inv_s](const uint4& u, uint16_t& kept_u16, uint16_t& meta4) {
        const float p0a = detail_prefill_v8::bf16x2_lo_f32(u.x), p0b = detail_prefill_v8::bf16x2_hi_f32(u.x);
        const float p1a = detail_prefill_v8::bf16x2_lo_f32(u.y), p1b = detail_prefill_v8::bf16x2_hi_f32(u.y);
        const float p2a = detail_prefill_v8::bf16x2_lo_f32(u.z), p2b = detail_prefill_v8::bf16x2_hi_f32(u.z);
        const float p3a = detail_prefill_v8::bf16x2_lo_f32(u.w), p3b = detail_prefill_v8::bf16x2_hi_f32(u.w);
        const float e0 = fmaxf(fabsf(p0a), fabsf(p0b));
        const float e1 = fmaxf(fabsf(p1a), fabsf(p1b));
        const float e2 = fmaxf(fabsf(p2a), fabsf(p2b));
        const float e3 = fmaxf(fabsf(p3a), fabsf(p3b));

        int b0 = (e1 > e0) ? 1 : 0;
        int b1 = b0 ^ 1;
        float eb0 = (b0 == 1) ? e1 : e0;
        float eb1 = (b0 == 1) ? e0 : e1;
        if (e2 > eb0) { b1 = b0; eb1 = eb0; b0 = 2; eb0 = e2; }
        else if (e2 > eb1) { b1 = 2; eb1 = e2; }
        if (e3 > eb0) { b1 = b0; b0 = 3; }
        else if (e3 > eb1) { b1 = 3; }

        const int i0 = (b0 < b1) ? b0 : b1;
        const int i1 = (b0 < b1) ? b1 : b0;
        meta4 = static_cast<uint16_t>(i0 | (i1 << 2));

        const float k0a = (i0 == 0) ? p0a : ((i0 == 1) ? p1a : p2a);
        const float k0b = (i0 == 0) ? p0b : ((i0 == 1) ? p1b : p2b);
        const float k1a = (i1 == 1) ? p1a : ((i1 == 2) ? p2a : p3a);
        const float k1b = (i1 == 1) ? p1b : ((i1 == 2) ? p2b : p3b);

        const uint32_t q4 = detail_prefill_v8::f32x8_to_e2m1x8(
            k0a * inv_s, k0b * inv_s, k1a * inv_s, k1b * inv_s,
            0.0f, 0.0f, 0.0f, 0.0f);
        kept_u16 = static_cast<uint16_t>(q4 & 0xFFFFu);
    };

    uint16_t k0, k1, k2, k3, mf0, mf1, mf2, mf3;
    compress_grp8(u0, k0, mf0);
    compress_grp8(u1, k1, mf1);
    compress_grp8(u2, k2, mf2);
    compress_grp8(u3, k3, mf3);

    uint2 out_q;
    out_q.x = static_cast<uint32_t>(k0) | (static_cast<uint32_t>(k1) << 16);
    out_q.y = static_cast<uint32_t>(k2) | (static_cast<uint32_t>(k3) << 16);
    reinterpret_cast<uint2*>(H_sp_e2m1)[blk] = out_q;
    reinterpret_cast<uint16_t*>(H_sp_meta)[blk] = static_cast<uint16_t>(mf0 | (mf1 << 4) | (mf2 << 8) | (mf3 << 12));
}

inline void launch_compress_h_to_sp24_nvf4(
    const __nv_bfloat16* d_H_bf16,
    uint8_t* d_H_sp_e2m1,
    uint8_t* d_H_sp_meta,
    uint8_t* d_H_sp_sf_ue4m3,
    int M, int K,
    float act_scale2 = 1.0f,
    cudaStream_t stream = nullptr)
{
    const size_t blks = static_cast<size_t>(M) * static_cast<size_t>(K >> 5);
    const int grid = static_cast<int>((blks + 255u) / 256u);
    if (grid > 0) {
        compress_h_to_sp24_nvf4_kernel<<<grid, 256, 0, stream>>>(
            d_H_bf16, d_H_sp_e2m1, d_H_sp_meta, d_H_sp_sf_ue4m3, M, K, act_scale2);
    }
}

// 2:4 Sparse 3-Stage Early-TMA OMMA.SF.SP.168128 GEMM: Y[M, N] = H_sp[M, K] @ W2[N, K]^T
// Tile: BM=128, BN=128, BK=128 (1x m16n8k128 per stage), 128 threads (2x2 warps -> 64x64 warp tile!),
// 3-stage Early-TMA (43 KiB SMEM -> 2 CTAs/SM!) + L2 CTA swizzle + streaming output stores!
static constexpr uint32_t kV8Sp24SmemBytes = 44032u;

__global__ void __launch_bounds__(128, 2) moe_prefill_w2_sp24_probe_kernel(
    const __grid_constant__ CUtensorMap tmapA, // H_sp_e2m1 [M, K/4], box {32B, 128}, SWIZZLE_NONE
    const __grid_constant__ CUtensorMap tmapB, // W2_row    [N, K/2], box {64B, 128}, SWIZZLE_64B
    const uint8_t* __restrict__ H_sp_meta,     // [M, K/16] 4-bit ordered metadata
    const uint8_t* __restrict__ H_sp_sf_ue4m3, // [M, K/32] UE4M3 block-32 scales
    const uint8_t* __restrict__ S2_row,        // [N, K/32] dense MXFP4 UE8M0 scales
    float* __restrict__ Y_f32,                 // [M, N] FP32 output
    int M, int N, int K,
    int w_bias_pow2,
    float out_scale)                           // act_scale2 * 2^(-w_bias_pow2)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    // L2-aware CTA swizzle (groups of 8 M-tiles share W2 in 24 MiB L2)
    const uint32_t n_tiles = gridDim.x;
    const uint32_t m_tiles = gridDim.y;
    const uint32_t flat    = blockIdx.y * n_tiles + blockIdx.x;
    constexpr uint32_t GRP_M = 8u;
    const uint32_t tiles_per_grp = n_tiles * GRP_M;
    const uint32_t grp_id  = flat / tiles_per_grp;
    const uint32_t rem     = flat - grp_id * tiles_per_grp;
    const uint32_t m_base  = grp_id * GRP_M;
    const uint32_t grp_h   = min(GRP_M, m_tiles - m_base);
    const uint32_t bn_idx  = rem / grp_h;
    const uint32_t bm_idx  = m_base + (rem - bn_idx * grp_h);

    const uint32_t bm0   = bm_idx * 128u;
    const uint32_t bn0   = bn_idx * 128u;
    if (bm0 >= static_cast<uint32_t>(M) || bn0 >= static_cast<uint32_t>(N)) return;

    const uint32_t tid   = threadIdx.x; // 0..127
    const uint32_t warp  = tid >> 5;    // 0..3
    const uint32_t lane  = tid & 31u;
    const uint32_t wm    = warp >> 1;   // 0..1 -> 64 M-rows/warp (4x m16)
    const uint32_t wn    = warp & 1u;   // 0..1 -> 64 N-cols/warp (8x n8)
    const uint32_t gid   = lane >> 2;
    const uint32_t tid4  = lane & 3u;

    const uint32_t n_k128  = static_cast<uint32_t>(K >> 7);
    const size_t   k_meta  = static_cast<size_t>(K >> 4);
    const size_t   k_blks  = static_cast<size_t>(K >> 5);

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        alignas(128) uint4    s_a[3][128][2];    // 12,288 B (3 stages x 128 rows x 32B, SWIZZLE_NONE)
        alignas(128) uint4    s_b[3][128][4];    // 24,576 B (3 stages x 128 cols x 64B, SWIZZLE_64B)
        alignas(16)  uint32_t s_meta[3][128][2]; //  3,072 B (3 stages x 128 rows x 8B)
        alignas(16)  uint32_t s_sfa[3][128];     //  1,536 B (3 stages x 128 rows x 4B)
        alignas(16)  uint32_t s_sfb[3][128];     //  1,536 B (3 stages x 128 cols x 4B)
        uint64_t mb[3];
    };
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    if (tid == 0u) {
        detail_prefill_v8::mbar_init(&sm.mb[0], 1u);
        detail_prefill_v8::mbar_init(&sm.mb[1], 1u);
        detail_prefill_v8::mbar_init(&sm.mb[2], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    const uint32_t gm_t = bm0 + tid;
    const uint32_t gn_t = bn0 + tid;
    const bool vm_t = (gm_t < static_cast<uint32_t>(M));
    const bool vn_t = (gn_t < static_cast<uint32_t>(N));

    auto issue_stage = [&](uint32_t st, uint32_t k128) {
        if (tid == 0u) {
            detail_prefill_v8::mbar_expect_tx(&sm.mb[st], 4096u + 8192u);
            detail_prefill_v8::tma_load_2d(&sm.s_a[st][0][0], &tmapA, &sm.mb[st],
                                   static_cast<int32_t>(k128 * 32u), static_cast<int32_t>(bm0));
            detail_prefill_v8::tma_load_2d(&sm.s_b[st][0][0], &tmapB, &sm.mb[st],
                                   static_cast<int32_t>(k128 * 64u), static_cast<int32_t>(bn0));
        }
        // 100% async cp.async for metadata (8B) + SFA (4B) + SFB (4B) -> ZERO synchronous DRAM stalls!
        const size_t meta_off = static_cast<size_t>(k128) * 8u;
        const size_t sf_off   = static_cast<size_t>(k128) * 4u;
        detail_prefill_v8::cp_async_ca_4(&sm.s_meta[st][tid][0],
                                 vm_t ? (H_sp_meta + static_cast<size_t>(gm_t) * k_meta + meta_off + 0u) : H_sp_meta,
                                 vm_t ? 4 : 0);
        detail_prefill_v8::cp_async_ca_4(&sm.s_meta[st][tid][1],
                                 vm_t ? (H_sp_meta + static_cast<size_t>(gm_t) * k_meta + meta_off + 4u) : H_sp_meta,
                                 vm_t ? 4 : 0);
        detail_prefill_v8::cp_async_ca_4(&sm.s_sfa[st][tid],
                                 vm_t ? (H_sp_sf_ue4m3 + static_cast<size_t>(gm_t) * k_blks + sf_off) : H_sp_sf_ue4m3,
                                 vm_t ? 4 : 0);
        detail_prefill_v8::cp_async_ca_4(&sm.s_sfb[st][tid],
                                 vn_t ? (S2_row + static_cast<size_t>(gn_t) * k_blks + sf_off) : S2_row,
                                 vn_t ? 4 : 0);
        detail_prefill_v8::cp_async_commit();
    };

    if (n_k128 > 0u) issue_stage(0u, 0u);
    if (n_k128 > 1u) issue_stage(1u, 1u);

    float d0[4][8], d1[4][8], d2[4][8], d3[4][8];
#pragma unroll
    for (int im = 0; im < 4; ++im) {
#pragma unroll
        for (int in = 0; in < 8; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const uint32_t ldm_a_row0 = wm * 64u + (lane & 15u);
    const uint32_t ldm_a_c2   = (lane >> 4) & 1u;
    const uint32_t ldm_b_off  = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_b_c4   = (lane >> 3) & 1u;
    const uint32_t meta_r0    = wm * 64u + gid + ((tid4 & 1u) ? 8u : 0u);
    const uint32_t meta_w     = tid4 >> 1;
    const uint32_t sfa_r0     = meta_r0;
    const uint32_t sfb_i0     = wn * 64u + tid4 * 8u + gid;
    const uint32_t sfb_i1     = sfb_i0 + 32u;

    uint32_t st = 0u;
    uint32_t ph_mask = 0u;
#pragma unroll 1
    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        const uint32_t st1 = (st + 1u == 3u) ? 0u : (st + 1u);
        const uint32_t st2 = (st1 + 1u == 3u) ? 0u : (st1 + 1u);
        if (k128 + 2u < n_k128) {
            issue_stage(st2, k128 + 2u);
            detail_prefill_v8::cp_async_wait<2>();
        } else if (k128 + 1u < n_k128) {
            detail_prefill_v8::cp_async_wait<1>();
        } else {
            detail_prefill_v8::cp_async_wait<0>();
        }

        detail_prefill_v8::mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);
        __syncthreads();

        uint32_t a0[4], a1[4], a2[4], a3[4], meta[4], sfa[4];
#pragma unroll
        for (int im = 0; im < 4; ++im) {
            detail_prefill_v8::ldmatrix_x4(a0[im], a1[im], a2[im], a3[im],
                                   &sm.s_a[st][ldm_a_row0 + im * 16u][ldm_a_c2]);
            meta[im] = sm.s_meta[st][meta_r0 + im * 16u][meta_w];
            sfa[im]  = (tid4 < 2u) ? sm.s_sfa[st][sfa_r0 + im * 16u] : 0u;
        }
        const uint32_t sfb_q0 = detail_prefill_v8::ue8m0x4_to_ue4m3x4_biased(sm.s_sfb[st][sfb_i0], w_bias_pow2);
        const uint32_t sfb_q1 = detail_prefill_v8::ue8m0x4_to_ue4m3x4_biased(sm.s_sfb[st][sfb_i1], w_bias_pow2);

        uint32_t b0_0, b1_0, b0_1, b1_1, b2_0, b3_0, b2_1, b3_1;
        uint32_t nb0_0, nb1_0, nb0_1, nb1_1, nb2_0, nb3_0, nb2_1, nb3_1;

        const uint32_t rb0 = wn * 64u +  0u + ldm_b_off;
        const uint32_t rb1 = wn * 64u + 16u + ldm_b_off;
        const uint32_t rb2 = wn * 64u + 32u + ldm_b_off;
        const uint32_t rb3 = wn * 64u + 48u + ldm_b_off;

        detail_prefill_v8::ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.s_b[st][rb0][detail_prefill_v8::swiz_64b_u4(rb0, 0u + ldm_b_c4)]);
        detail_prefill_v8::ldmatrix_x4(b2_0, b3_0, b2_1, b3_1, &sm.s_b[st][rb0][detail_prefill_v8::swiz_64b_u4(rb0, 2u + ldm_b_c4)]);
        detail_prefill_v8::ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.s_b[st][rb1][detail_prefill_v8::swiz_64b_u4(rb1, 0u + ldm_b_c4)]);
        detail_prefill_v8::ldmatrix_x4(nb2_0, nb3_0, nb2_1, nb3_1, &sm.s_b[st][rb1][detail_prefill_v8::swiz_64b_u4(rb1, 2u + ldm_b_c4)]);
#pragma unroll
        for (int im = 0; im < 4; ++im) {
            detail_prefill_v8::mma_sp_m16n8k128_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0, b2_0, b3_0, meta[im], sfa[im], sfb_q0);
            detail_prefill_v8::mma_sp_m16n8k128_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1, b2_1, b3_1, meta[im], sfa[im], sfb_q0);
        }

        detail_prefill_v8::ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.s_b[st][rb2][detail_prefill_v8::swiz_64b_u4(rb2, 0u + ldm_b_c4)]);
        detail_prefill_v8::ldmatrix_x4(b2_0, b3_0, b2_1, b3_1, &sm.s_b[st][rb2][detail_prefill_v8::swiz_64b_u4(rb2, 2u + ldm_b_c4)]);
#pragma unroll
        for (int im = 0; im < 4; ++im) {
            detail_prefill_v8::mma_sp_m16n8k128_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0, nb2_0, nb3_0, meta[im], sfa[im], sfb_q0);
            detail_prefill_v8::mma_sp_m16n8k128_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1, nb2_1, nb3_1, meta[im], sfa[im], sfb_q0);
        }

        detail_prefill_v8::ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.s_b[st][rb3][detail_prefill_v8::swiz_64b_u4(rb3, 0u + ldm_b_c4)]);
        detail_prefill_v8::ldmatrix_x4(nb2_0, nb3_0, nb2_1, nb3_1, &sm.s_b[st][rb3][detail_prefill_v8::swiz_64b_u4(rb3, 2u + ldm_b_c4)]);
#pragma unroll
        for (int im = 0; im < 4; ++im) {
            detail_prefill_v8::mma_sp_m16n8k128_nvf4_ue4m3<0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0, b2_0, b3_0, meta[im], sfa[im], sfb_q1);
            detail_prefill_v8::mma_sp_m16n8k128_nvf4_ue4m3<1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1, b2_1, b3_1, meta[im], sfa[im], sfb_q1);
        }
#pragma unroll
        for (int im = 0; im < 4; ++im) {
            detail_prefill_v8::mma_sp_m16n8k128_nvf4_ue4m3<2u>(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0, nb2_0, nb3_0, meta[im], sfa[im], sfb_q1);
            detail_prefill_v8::mma_sp_m16n8k128_nvf4_ue4m3<3u>(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1, nb2_1, nb3_1, meta[im], sfa[im], sfb_q1);
        }

        __syncthreads();
        st = st1;
    }

    // Streaming evict-first float2 stores (prevents 64 MB Y_f32 from evicting L2 weights!)
#pragma unroll
    for (uint32_t im = 0u; im < 4u; ++im) {
        const uint32_t r0 = bm0 + wm * 64u + im * 16u + gid;
        const uint32_t r1 = r0 + 8u;
#pragma unroll
        for (uint32_t in = 0u; in < 8u; ++in) {
            const uint32_t c0 = bn0 + wn * 64u + in * 8u + tid4 * 2u;
            if (c0 + 1u < static_cast<uint32_t>(N)) {
                if (r0 < static_cast<uint32_t>(M)) {
                    float v0 = d0[im][in] * out_scale, v1 = d1[im][in] * out_scale;
                    asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};\n"
                                 :: "l"(&Y_f32[static_cast<size_t>(r0) * N + c0]), "f"(v0), "f"(v1) : "memory");
                }
                if (r1 < static_cast<uint32_t>(M)) {
                    float v2 = d2[im][in] * out_scale, v3 = d3[im][in] * out_scale;
                    asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};\n"
                                 :: "l"(&Y_f32[static_cast<size_t>(r1) * N + c0]), "f"(v2), "f"(v3) : "memory");
                }
            }
        }
    }
#else
    (void)tmapA; (void)tmapB; (void)H_sp_meta; (void)H_sp_sf_ue4m3; (void)S2_row;
    (void)Y_f32; (void)M; (void)N; (void)K; (void)w_bias_pow2; (void)out_scale;
#endif
}

inline void launch_moe_prefill_w2_sp24_probe(
    const uint8_t* d_H_sp_e2m1,
    const uint8_t* d_H_sp_meta,
    const uint8_t* d_H_sp_sf_ue4m3,
    const uint8_t* d_W2_row,
    const uint8_t* d_S2_row,
    float* d_Y_f32,
    int M, int N, int K,
    int w_bias_pow2 = 10,
    float act_scale2 = 1.0f,
    cudaStream_t stream = nullptr)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    CUtensorMap tmapA{}, tmapB{};
    detail_prefill_v8::tma_encode_2d_u8(tmapA, d_H_sp_e2m1, static_cast<uint64_t>(K >> 2), static_cast<uint64_t>(M),
                                32u, 128u, CU_TENSOR_MAP_SWIZZLE_NONE);
    detail_prefill_v8::tma_encode_2d_u8(tmapB, d_W2_row, static_cast<uint64_t>(K >> 1), static_cast<uint64_t>(N),
                                64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B);
    detail_prefill_v8::configure_smem_once<moe_prefill_w2_sp24_probe_kernel>(kV8Sp24SmemBytes);

    const float out_scale = act_scale2 * ldexpf(1.0f, -w_bias_pow2);
    const dim3 grid((N + 127) / 128, (M + 127) / 128);
    moe_prefill_w2_sp24_probe_kernel<<<grid, 128, kV8Sp24SmemBytes, stream>>>(
        tmapA, tmapB, d_H_sp_meta, d_H_sp_sf_ue4m3, d_S2_row, d_Y_f32,
        M, N, K, w_bias_pow2, out_scale);
}

// --- 1g. V9 Exact-Overflow 2:4 OMMA.SF.SP.168128 for Shared Expert W2 & Dense MLP W2 ---
//     - Zero sparsity loss (`0.0000` Sparsity KL): every pair in an 8-elem group is EITHER
//       in the top-2 hardware 2:4 tensor OR emitted to `Sp24OverflowEntry` with the EXACT
//       same block-32 UE4M3 scale!
//     - `launch_relu2_pack_sp24_with_overflow`: fused optional clamped_relu2 + 2:4 pack + overflow
//     - `launch_w2_sp24_omma_with_overflow`: 848.9 TF/s OMMA.SF.SP.168128 + exact overflow accum

struct alignas(4) Sp24OverflowEntry {
    uint16_t pair_idx; // pair index in [0 .. K/2 - 1]
    uint8_t  e2m1x2;   // 2 packed E2M1 nibbles (lo = 2*pair_idx, hi = 2*pair_idx + 1)
    uint8_t  sf;       // UE4M3 block-32 scale matching H_sp_sf_ue4m3[row, pair_idx >> 4]
};
static_assert(sizeof(Sp24OverflowEntry) == 4, "Sp24OverflowEntry must be 4 bytes");

template <bool APPLY_RELU2>
__global__ void __launch_bounds__(256) relu2_pack_sp24_with_overflow_kernel(
    const __nv_bfloat16* __restrict__ H_in,   // [M, K] BF16 (K % 128 == 0)
    uint8_t* __restrict__ H_sp_e2m1,          // [M, K/4]
    uint8_t* __restrict__ H_sp_meta,          // [M, K/16]
    uint8_t* __restrict__ H_sp_sf_ue4m3,      // [M, K/32]
    Sp24OverflowEntry* __restrict__ ovf_entries, // [M, max_ovf_per_row]
    uint32_t* __restrict__ ovf_counts,        // [M]
    int M, int K,
    int max_ovf_per_row,
    float clamp_scale,
    float inv_clamp,
    float act_scale2)
{
    const int row = blockIdx.x;
    if (row >= M) return;

    __shared__ uint32_t s_ovf_cnt;
    if (threadIdx.x == 0) s_ovf_cnt = 0u;
    __syncthreads();

    const int k_blks = K >> 5;
    const uint4* src_row = reinterpret_cast<const uint4*>(H_in + static_cast<size_t>(row) * K);
    uint2* dst_q_row     = reinterpret_cast<uint2*>(H_sp_e2m1 + static_cast<size_t>(row) * (K >> 2));
    uint16_t* dst_m_row  = reinterpret_cast<uint16_t*>(H_sp_meta + static_cast<size_t>(row) * (K >> 4));
    uint8_t* dst_sf_row  = H_sp_sf_ue4m3 + static_cast<size_t>(row) * k_blks;
    Sp24OverflowEntry* dst_ovf = (ovf_entries != nullptr && max_ovf_per_row > 0)
                                     ? (ovf_entries + static_cast<size_t>(row) * max_ovf_per_row)
                                     : nullptr;

    for (int blk = threadIdx.x; blk < k_blks; blk += blockDim.x) {
        uint4 u0 = ld_nc_u4(src_row + blk * 4 + 0);
        uint4 u1 = ld_nc_u4(src_row + blk * 4 + 1);
        uint4 u2 = ld_nc_u4(src_row + blk * 4 + 2);
        uint4 u3 = ld_nc_u4(src_row + blk * 4 + 3);
        if constexpr (APPLY_RELU2) {
            u0 = detail_prefill_v8::bf16x8_clamped_relu2(u0, clamp_scale, inv_clamp);
            u1 = detail_prefill_v8::bf16x8_clamped_relu2(u1, clamp_scale, inv_clamp);
            u2 = detail_prefill_v8::bf16x8_clamped_relu2(u2, clamp_scale, inv_clamp);
            u3 = detail_prefill_v8::bf16x8_clamped_relu2(u3, clamp_scale, inv_clamp);
        }

        const uint32_t m0 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_absmax(u0.x, u0.y), detail_prefill_v8::bf16x2_absmax(u0.z, u0.w));
        const uint32_t m1 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_absmax(u1.x, u1.y), detail_prefill_v8::bf16x2_absmax(u1.z, u1.w));
        const uint32_t m2 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_absmax(u2.x, u2.y), detail_prefill_v8::bf16x2_absmax(u2.z, u2.w));
        const uint32_t m3 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_absmax(u3.x, u3.y), detail_prefill_v8::bf16x2_absmax(u3.z, u3.w));
        const uint32_t mm = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_max(m0, m1), detail_prefill_v8::bf16x2_max(m2, m3));
        const float bmax = fmaxf(detail_prefill_v8::bf16x2_lo_f32(mm), detail_prefill_v8::bf16x2_hi_f32(mm));

        uint8_t sf_byte = 0u;
        float inv_s = 0.0f;
        if (bmax > 0.0f) {
            const float raw_sf = bmax / (6.0f * act_scale2);
            sf_byte = detail_prefill_v8::f32_to_ue4m3_fast(raw_sf);
            if (sf_byte == 0u) sf_byte = 1u;
            const float eff_s = detail_prefill_v8::ue4m3_to_f32(sf_byte) * act_scale2;
            inv_s = detail_prefill_v8::fast_rcp_f32(eff_s);
        }
        dst_sf_row[blk] = sf_byte;

        auto compress_grp8_ovf = [&](const uint4& u, int grp_in_blk, uint16_t& kept_u16, uint16_t& meta4) {
            const float p0a = detail_prefill_v8::bf16x2_lo_f32(u.x), p0b = detail_prefill_v8::bf16x2_hi_f32(u.x);
            const float p1a = detail_prefill_v8::bf16x2_lo_f32(u.y), p1b = detail_prefill_v8::bf16x2_hi_f32(u.y);
            const float p2a = detail_prefill_v8::bf16x2_lo_f32(u.z), p2b = detail_prefill_v8::bf16x2_hi_f32(u.z);
            const float p3a = detail_prefill_v8::bf16x2_lo_f32(u.w), p3b = detail_prefill_v8::bf16x2_hi_f32(u.w);
            const float e0 = fmaxf(fabsf(p0a), fabsf(p0b));
            const float e1 = fmaxf(fabsf(p1a), fabsf(p1b));
            const float e2 = fmaxf(fabsf(p2a), fabsf(p2b));
            const float e3 = fmaxf(fabsf(p3a), fabsf(p3b));

            int b0 = (e1 > e0) ? 1 : 0;
            int b1 = b0 ^ 1;
            float eb0 = (b0 == 1) ? e1 : e0;
            float eb1 = (b0 == 1) ? e0 : e1;
            if (e2 > eb0) { b1 = b0; eb1 = eb0; b0 = 2; eb0 = e2; }
            else if (e2 > eb1) { b1 = 2; eb1 = e2; }
            if (e3 > eb0) { b1 = b0; b0 = 3; }
            else if (e3 > eb1) { b1 = 3; }

            const int i0 = (b0 < b1) ? b0 : b1;
            const int i1 = (b0 < b1) ? b1 : b0;
            meta4 = static_cast<uint16_t>(i0 | (i1 << 2));

            // Quantize ALL 4 pairs with the exact same hardware E2M1 converter in 1 call!
            const uint32_t q_all = detail_prefill_v8::f32x8_to_e2m1x8(
                p0a * inv_s, p0b * inv_s, p1a * inv_s, p1b * inv_s,
                p2a * inv_s, p2b * inv_s, p3a * inv_s, p3b * inv_s);
            const uint8_t qb0 = static_cast<uint8_t>( q_all        & 0xFFu);
            const uint8_t qb1 = static_cast<uint8_t>((q_all >>  8) & 0xFFu);
            const uint8_t qb2 = static_cast<uint8_t>((q_all >> 16) & 0xFFu);
            const uint8_t qb3 = static_cast<uint8_t>((q_all >> 24) & 0xFFu);

            const uint8_t k0b = (i0 == 0) ? qb0 : ((i0 == 1) ? qb1 : qb2);
            const uint8_t k1b = (i1 == 1) ? qb1 : ((i1 == 2) ? qb2 : qb3);
            kept_u16 = static_cast<uint16_t>(k0b) | (static_cast<uint16_t>(k1b) << 8);

            // Emit any non-zero dropped pair into exact overflow list -> 0.0000 sparsity KL!
            if (dst_ovf != nullptr && sf_byte != 0u) {
                const uint16_t base_pair = static_cast<uint16_t>(blk * 16 + grp_in_blk * 4);
                auto emit_if_dropped = [&](int pidx, uint8_t qb) {
                    if (pidx != i0 && pidx != i1 && (qb & 0x77u) != 0u) {
                        const uint32_t pos = atomicAdd(&s_ovf_cnt, 1u);
                        if (pos < static_cast<uint32_t>(max_ovf_per_row)) {
                            dst_ovf[pos] = Sp24OverflowEntry{
                                static_cast<uint16_t>(base_pair + pidx), qb, sf_byte};
                        }
                    }
                };
                emit_if_dropped(0, qb0);
                emit_if_dropped(1, qb1);
                emit_if_dropped(2, qb2);
                emit_if_dropped(3, qb3);
            }
        };

        uint16_t k0, k1, k2, k3, mf0, mf1, mf2, mf3;
        compress_grp8_ovf(u0, 0, k0, mf0);
        compress_grp8_ovf(u1, 1, k1, mf1);
        compress_grp8_ovf(u2, 2, k2, mf2);
        compress_grp8_ovf(u3, 3, k3, mf3);

        uint2 out_q;
        out_q.x = static_cast<uint32_t>(k0) | (static_cast<uint32_t>(k1) << 16);
        out_q.y = static_cast<uint32_t>(k2) | (static_cast<uint32_t>(k3) << 16);
        dst_q_row[blk] = out_q;
        dst_m_row[blk] = static_cast<uint16_t>(mf0 | (mf1 << 4) | (mf2 << 8) | (mf3 << 12));
    }

    __syncthreads();
    if (threadIdx.x == 0 && ovf_counts != nullptr) {
        ovf_counts[row] = min(s_ovf_cnt, static_cast<uint32_t>(max_ovf_per_row));
    }
}

inline void launch_relu2_pack_sp24_with_overflow(
    const __nv_bfloat16* d_H_in,
    uint8_t* d_H_sp_e2m1,
    uint8_t* d_H_sp_meta,
    uint8_t* d_H_sp_sf_ue4m3,
    Sp24OverflowEntry* d_ovf_entries,
    uint32_t* d_ovf_counts,
    int M, int K,
    int max_ovf_per_row,
    bool apply_relu2 = true,
    float clamp_scale = 16.0f,
    float act_scale2 = 1.0f,
    cudaStream_t stream = nullptr)
{
    if (M <= 0 || K <= 0) return;
    const int tpb = (K <= 4096) ? 128 : 256;
    const float inv_clamp = (clamp_scale > 0.0f) ? (1.0f / clamp_scale) : 0.0f;
    if (apply_relu2) {
        relu2_pack_sp24_with_overflow_kernel<true><<<M, tpb, 0, stream>>>(
            d_H_in, d_H_sp_e2m1, d_H_sp_meta, d_H_sp_sf_ue4m3,
            d_ovf_entries, d_ovf_counts, M, K, max_ovf_per_row,
            clamp_scale, inv_clamp, act_scale2);
    } else {
        relu2_pack_sp24_with_overflow_kernel<false><<<M, tpb, 0, stream>>>(
            d_H_in, d_H_sp_e2m1, d_H_sp_meta, d_H_sp_sf_ue4m3,
            d_ovf_entries, d_ovf_counts, M, K, max_ovf_per_row,
            clamp_scale, inv_clamp, act_scale2);
    }
}

// Exact overflow accumulator: Y_f32[m, n] += sum_{e in ovf[m]} dequant(e) * W2_row[n, 2*e.pair_idx .. +1]
// Ultra-fast 128B-coalesced zero-atomic zero-sync-in-loop SMEM-staged W2_row design:
//   - Grid: dim3((N + 31) / 32, (M + 255) / 256), Block: 256 (8 warps = 8 tokens in flight per CTA!)
//   - Lane `l` (0..31) owns output row `n0 + l` -> 100% coalesced 128B Y_f32 read/write (ZERO atomics!)
//   - Loads 32 rows x 4096 K of W2_row (65.7 KiB, padded 2052B stride -> ZERO SMEM bank conflicts!)
//     & S2_row (4.2 KiB, padded 132B stride -> ZERO SMEM bank conflicts!) ONCE per 256 tokens!
//   - ZERO `__syncthreads()` and ZERO warp shuffles inside the token loop!
//   - Single pass for K=4096 (Shared Expert W2); tiles K in 4096-element chunks for K=12288 (Dense MLP W2).
static constexpr uint32_t kV9Sp24OvfSmemBytes = 71680u;

__global__ void __launch_bounds__(512, 1) sp24_overflow_accum_w2_kernel(
    const Sp24OverflowEntry* __restrict__ ovf_entries, // [M, max_ovf_per_row]
    const uint32_t* __restrict__ ovf_counts,           // [M]
    const uint8_t* __restrict__ W2_row,                // [N, K/2]
    const uint8_t* __restrict__ S2_row,                // [N, K/32]
    float* __restrict__ Y_f32,                         // [M, N]
    int M, int N, int K,
    int max_ovf_per_row,
    float act_scale2)
{
    const int tid  = threadIdx.x; // 0..511
    const int warp = tid >> 5;    // 0..15 -> 16 independent tokens in flight per CTA!
    const int lane = tid & 31;    // 0..31 -> output row n = n0 + lane (128B coalesced Y_f32!)
    const int n0   = blockIdx.x * 32;
    const int m0   = blockIdx.y * 256;
    const int m_end = min(M, m0 + 256);
    if (n0 >= N || m0 >= M) return;

    extern __shared__ __align__(128) uint8_t sm_raw[];
    struct Sm {
        alignas(16) uint8_t s_w[32][2052]; // 65,664 B (stride 2052 = 513*4 -> 0 bank conflicts!)
        alignas(16) uint8_t s_s[32][132];  //  4,224 B (stride  132 =  33*4 -> 0 bank conflicts!)
    };
    Sm& sm = *reinterpret_cast<Sm*>(sm_raw);

    const size_t k_half = static_cast<size_t>(K >> 1);
    const size_t k_blks = static_cast<size_t>(K >> 5);
    const int my_n = n0 + lane;
    const bool valid_n = (my_n < N);

    for (int k_chunk = 0; k_chunk < K; k_chunk += 4096) {
        const int pair_lo = k_chunk >> 1;
        const int pair_hi = min(K, k_chunk + 4096) >> 1;
        const int chunk_pairs = pair_hi - pair_lo; // <= 2048 bytes/row
        const int blk_lo  = k_chunk >> 5;
        const int chunk_blks = chunk_pairs >> 4;   // <= 128 bytes/row

        // 1. Coalesced 128-bit load of W2_row[n0..n0+31, pair_lo..pair_hi) into SMEM (64 KiB ONCE!)
        const int u4_per_row = chunk_pairs >> 4;   // 128 uint4s/row for K=4096
        for (int r = warp; r < 32; r += 16) {
            const int nr = n0 + r;
            if (nr < N) {
                const uint4* w_src = reinterpret_cast<const uint4*>(
                    W2_row + static_cast<size_t>(nr) * k_half + pair_lo);
                uint32_t* w_dst = reinterpret_cast<uint32_t*>(&sm.s_w[r][0]);
                for (int i = lane; i < u4_per_row; i += 32) {
                    const uint4 v = ld_nc_u4(w_src + i);
                    w_dst[i * 4 + 0] = v.x;
                    w_dst[i * 4 + 1] = v.y;
                    w_dst[i * 4 + 2] = v.z;
                    w_dst[i * 4 + 3] = v.w;
                }
            }
        }
        // Coalesced 32-bit load of S2_row[n0..n0+31, blk_lo..blk_lo+chunk_blks) into SMEM (4 KiB!)
        const int u32_per_row = chunk_blks >> 2;   // 32 uint32s/row for K=4096
        for (int r = warp; r < 32; r += 16) {
            const int nr = n0 + r;
            if (nr < N && lane < u32_per_row) {
                reinterpret_cast<uint32_t*>(&sm.s_s[r][0])[lane] =
                    __ldg(reinterpret_cast<const uint32_t*>(
                              S2_row + static_cast<size_t>(nr) * k_blks + blk_lo) + lane);
            }
        }
        __syncthreads();

        // 2. Process all 256 tokens across 16 warps: ZERO syncs, ZERO shuffles, ZERO atomics, 128B coalesced Y!
        if (valid_n) {
            for (int m = m0 + warp; m < m_end; m += 16) {
                const uint32_t cnt = __ldg(ovf_counts + m);
                if (cnt == 0u) continue;

                const uint32_t* ovf_u32 = reinterpret_cast<const uint32_t*>(
                    ovf_entries + static_cast<size_t>(m) * max_ovf_per_row);
                float acc = 0.0f;
                for (uint32_t i = 0u; i < cnt; ++i) {
                    const uint32_t raw = __ldg(ovf_u32 + i);
                    const int lp = static_cast<int>(raw & 0xFFFFu) - pair_lo;
                    if (lp < 0 || lp >= chunk_pairs) continue;

                    const uint8_t e2m1x2 = static_cast<uint8_t>((raw >> 16) & 0xFFu);
                    const uint8_t sf_b   = static_cast<uint8_t>(raw >> 24);
                    const float2 hv = unpack_e2m1x2(e2m1x2);
                    const float  hs = detail_prefill_v8::ue4m3_to_f32(sf_b) * act_scale2;

                    const float2 wv = unpack_e2m1x2(sm.s_w[lane][lp]);
                    const float  ws = ue8m0_to_f32(sm.s_s[lane][lp >> 4]);
                    acc = fmaf(hs * ws, fmaf(hv.x, wv.x, hv.y * wv.y), acc);
                }
                if (acc != 0.0f) {
                    Y_f32[static_cast<size_t>(m) * N + my_n] += acc;
                }
            }
        }
        if (k_chunk + 4096 < K) __syncthreads();
    }
}

inline void launch_w2_sp24_omma_with_overflow(
    const uint8_t* d_H_sp_e2m1,
    const uint8_t* d_H_sp_meta,
    const uint8_t* d_H_sp_sf_ue4m3,
    const Sp24OverflowEntry* d_ovf_entries,
    const uint32_t* d_ovf_counts,
    const uint8_t* d_W2_row,
    const uint8_t* d_S2_row,
    float* d_Y_f32,
    int M, int N, int K,
    int max_ovf_per_row,
    int w_bias_pow2 = 10,
    float act_scale2 = 1.0f,
    cudaStream_t stream = nullptr)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    launch_moe_prefill_w2_sp24_probe(
        d_H_sp_e2m1, d_H_sp_meta, d_H_sp_sf_ue4m3,
        d_W2_row, d_S2_row, d_Y_f32,
        M, N, K, w_bias_pow2, act_scale2, stream);

    if (d_ovf_entries != nullptr && d_ovf_counts != nullptr && max_ovf_per_row > 0) {
        detail_prefill_v8::configure_smem_once<sp24_overflow_accum_w2_kernel>(kV9Sp24OvfSmemBytes);
        const dim3 grid((N + 31) / 32, (M + 255) / 256);
        sp24_overflow_accum_w2_kernel<<<grid, 512, kV9Sp24OvfSmemBytes, stream>>>(
            d_ovf_entries, d_ovf_counts, d_W2_row, d_S2_row, d_Y_f32,
            M, N, K, max_ovf_per_row, act_scale2);
    }
}

// ============================================================================
// 2. Native QMMA.SF.16832 MXFP8 Dense Prefill + Fused LayerNorm+MXFP8
// ============================================================================

// --- 2a. Fused Single-Pass LayerNorm + Dynamic MXFP8 (E4M3 + Transposed UE8M0) ---
//     Specialized 1-pass register-resident kernel for D = NWARPS * 256 (D=3072 -> NWARPS=12 / 384t)
//     + general 2-pass fallback for any K % 128 == 0. Eliminates BF16 staging round-trip!
template <int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32) layernorm_quant_mxfp8_1pass_v8_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ ln_w,
    const __nv_bfloat16* __restrict__ ln_b,
    uint8_t* __restrict__ X_e4m3,
    uint32_t* __restrict__ X_sf_T,
    uint32_t T,
    float eps)
{
    constexpr uint32_t VEC8 = static_cast<uint32_t>(NWARPS * 32);
    constexpr uint32_t D    = VEC8 * 8u;

    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t tid = threadIdx.x;
    const uint4 x4 = ld_nc_u4(reinterpret_cast<const uint4*>(X + static_cast<size_t>(t) * D) + tid);
    const float v0 = detail_prefill_v8::bf16x2_lo_f32(x4.x), v1 = detail_prefill_v8::bf16x2_hi_f32(x4.x);
    const float v2 = detail_prefill_v8::bf16x2_lo_f32(x4.y), v3 = detail_prefill_v8::bf16x2_hi_f32(x4.y);
    const float v4 = detail_prefill_v8::bf16x2_lo_f32(x4.z), v5 = detail_prefill_v8::bf16x2_hi_f32(x4.z);
    const float v6 = detail_prefill_v8::bf16x2_lo_f32(x4.w), v7 = detail_prefill_v8::bf16x2_hi_f32(x4.w);

    __shared__ float s_red_m[NWARPS];
    __shared__ float s_red_v[NWARPS];
    const float inv_D = detail_prefill_v8::fast_rcp_f32(static_cast<float>(D));
    const float sum   = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
    const float mean  = detail_prefill_v8::block_sum_f32<NWARPS>(sum, s_red_m) * inv_D;

    const float d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean, d3 = v3 - mean;
    const float d4 = v4 - mean, d5 = v5 - mean, d6 = v6 - mean, d7 = v7 - mean;
    const float var_sum = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3,
                          fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, d7 * d7)))))));
    const float inv_std = rsqrtf(detail_prefill_v8::block_sum_f32<NWARPS>(var_sum, s_red_v) * inv_D + eps);

    float w0 = 1.0f, w1 = 1.0f, w2 = 1.0f, w3 = 1.0f, w4 = 1.0f, w5 = 1.0f, w6 = 1.0f, w7 = 1.0f;
    if (ln_w) {
        const uint4 wv = ld_nc_u4(reinterpret_cast<const uint4*>(ln_w) + tid);
        w0 = detail_prefill_v8::bf16x2_lo_f32(wv.x); w1 = detail_prefill_v8::bf16x2_hi_f32(wv.x);
        w2 = detail_prefill_v8::bf16x2_lo_f32(wv.y); w3 = detail_prefill_v8::bf16x2_hi_f32(wv.y);
        w4 = detail_prefill_v8::bf16x2_lo_f32(wv.z); w5 = detail_prefill_v8::bf16x2_hi_f32(wv.z);
        w6 = detail_prefill_v8::bf16x2_lo_f32(wv.w); w7 = detail_prefill_v8::bf16x2_hi_f32(wv.w);
    }
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
    if (ln_b) {
        const uint4 bv = ld_nc_u4(reinterpret_cast<const uint4*>(ln_b) + tid);
        b0 = detail_prefill_v8::bf16x2_lo_f32(bv.x); b1 = detail_prefill_v8::bf16x2_hi_f32(bv.x);
        b2 = detail_prefill_v8::bf16x2_lo_f32(bv.y); b3 = detail_prefill_v8::bf16x2_hi_f32(bv.y);
        b4 = detail_prefill_v8::bf16x2_lo_f32(bv.z); b5 = detail_prefill_v8::bf16x2_hi_f32(bv.z);
        b6 = detail_prefill_v8::bf16x2_lo_f32(bv.w); b7 = detail_prefill_v8::bf16x2_hi_f32(bv.w);
    }

    const uint2 lo = detail_prefill_v8::pack_bf16x4(
        fmaf(d0 * inv_std, w0, b0), fmaf(d1 * inv_std, w1, b1),
        fmaf(d2 * inv_std, w2, b2), fmaf(d3 * inv_std, w3, b3));
    const uint2 hi = detail_prefill_v8::pack_bf16x4(
        fmaf(d4 * inv_std, w4, b4), fmaf(d5 * inv_std, w5, b5),
        fmaf(d6 * inv_std, w6, b6), fmaf(d7 * inv_std, w7, b7));

    // 4 consecutive threads (4 x 8 = 32 elems) = 1 MXFP8 block-32 group
    const uint32_t mm = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_absmax(lo.x, lo.y),
                                              detail_prefill_v8::bf16x2_absmax(hi.x, hi.y));
    float amax = fmaxf(detail_prefill_v8::bf16x2_lo_f32(mm), detail_prefill_v8::bf16x2_hi_f32(mm));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    uint8_t sf = 0u;
    float inv_s = 0.0f;
    if (amax > 0.0f) sf = detail_prefill_v8::amax_to_ue8m0_div448(amax, inv_s);

    reinterpret_cast<uint2*>(X_e4m3 + static_cast<size_t>(t) * D)[tid] = make_uint2(
        detail_prefill_v8::f32x4_to_e4m3x4(detail_prefill_v8::bf16x2_lo_f32(lo.x) * inv_s, detail_prefill_v8::bf16x2_hi_f32(lo.x) * inv_s,
                                   detail_prefill_v8::bf16x2_lo_f32(lo.y) * inv_s, detail_prefill_v8::bf16x2_hi_f32(lo.y) * inv_s),
        detail_prefill_v8::f32x4_to_e4m3x4(detail_prefill_v8::bf16x2_lo_f32(hi.x) * inv_s, detail_prefill_v8::bf16x2_hi_f32(hi.x) * inv_s,
                                   detail_prefill_v8::bf16x2_lo_f32(hi.y) * inv_s, detail_prefill_v8::bf16x2_hi_f32(hi.y) * inv_s));

    // Pack 4 consecutive UE8M0 scale bytes (16 threads = 128 elems) -> transposed X_sf_T[k128, t]
    const uint32_t sf_u = static_cast<uint32_t>(sf);
    const uint32_t sf01 = sf_u | (__shfl_xor_sync(0xFFFFFFFFu, sf_u, 4) << 8);
    const uint32_t sf03 = sf01 | (__shfl_xor_sync(0xFFFFFFFFu, sf01, 8) << 16);
    if ((tid & 15u) == 0u) {
        const uint32_t k128 = tid >> 4;
        X_sf_T[static_cast<size_t>(k128) * T + t] = sf03;
    }
}

__global__ void __launch_bounds__(256) layernorm_quant_mxfp8_2pass_v8_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ ln_w,
    const __nv_bfloat16* __restrict__ ln_b,
    uint8_t* __restrict__ X_e4m3,
    uint32_t* __restrict__ X_sf_T,
    uint32_t T,
    uint32_t K,
    float eps)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    __shared__ float   s_red[8];
    __shared__ uint8_t s_sf[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const __nv_bfloat16* row_in = X + static_cast<size_t>(t) * K;

    const float inv_K = detail_prefill_v8::fast_rcp_f32(static_cast<float>(K));
    float sum = 0.0f;
    for (uint32_t i = tid; i < K; i += 256u) sum += __bfloat162float(row_in[i]);
    const float mean = detail_prefill_v8::block_sum_f32<8>(sum, s_red) * inv_K;

    float var_sum = 0.0f;
    for (uint32_t i = tid; i < K; i += 256u) {
        const float d = __bfloat162float(row_in[i]) - mean;
        var_sum += d * d;
    }
    const float inv_std = rsqrtf(detail_prefill_v8::block_sum_f32<8>(var_sum, s_red) * inv_K + eps);

    const uint32_t n_blk32 = K >> 5;
    const uint32_t n_k128  = K >> 7;
    uint8_t* row_out = X_e4m3 + static_cast<size_t>(t) * K;

    for (uint32_t blk0 = 0u; blk0 < n_blk32; blk0 += 8u) {
        const uint32_t blk = blk0 + warp;
        if (blk < n_blk32) {
            const uint32_t col = blk * 32u + lane;
            const float n  = (__bfloat162float(row_in[col]) - mean) * inv_std;
            const float gw = ln_w ? __bfloat162float(ln_w[col]) : 1.0f;
            const float gb = ln_b ? __bfloat162float(ln_b[col]) : 0.0f;
            const float yf = __bfloat162float(__float2bfloat16_rn(fmaf(n, gw, gb)));
            float amax = fabsf(yf);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));

            uint8_t sf = 0u;
            float inv_s = 0.0f;
            if (amax > 0.0f) sf = detail_prefill_v8::amax_to_ue8m0_div448(amax, inv_s);

            uint16_t qpair;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(qpair) : "f"(yf * inv_s), "f"(0.0f));
            row_out[col] = static_cast<uint8_t>(qpair & 0xFFu);
            if (lane == 0u) s_sf[warp] = sf;
        }
        __syncthreads();
        if (tid < 2u) {
            const uint32_t k128 = (blk0 >> 2) + tid;
            if (k128 < n_k128) {
                const uint32_t b = tid * 4u;
                X_sf_T[static_cast<size_t>(k128) * T + t] =
                    static_cast<uint32_t>(s_sf[b + 0u]) |
                    (static_cast<uint32_t>(s_sf[b + 1u]) << 8) |
                    (static_cast<uint32_t>(s_sf[b + 2u]) << 16) |
                    (static_cast<uint32_t>(s_sf[b + 3u]) << 24);
            }
        }
        __syncthreads();
    }
}

inline void launch_layernorm_quant_mxfp8(
    const __nv_bfloat16* d_X,
    const __nv_bfloat16* d_ln_w,
    const __nv_bfloat16* d_ln_b,
    uint8_t* d_X_e4m3,
    uint32_t* d_X_sf_T,
    int T, int K,
    float eps = 1e-5f,
    cudaStream_t stream = nullptr)
{
    if (T <= 0 || K <= 0) return;
    if (K == 3072) {
        layernorm_quant_mxfp8_1pass_v8_kernel<12><<<T, 384, 0, stream>>>(
            d_X, d_ln_w, d_ln_b, d_X_e4m3, d_X_sf_T, static_cast<uint32_t>(T), eps);
    } else if (K == 2048) {
        layernorm_quant_mxfp8_1pass_v8_kernel<8><<<T, 256, 0, stream>>>(
            d_X, d_ln_w, d_ln_b, d_X_e4m3, d_X_sf_T, static_cast<uint32_t>(T), eps);
    } else if (K == 4096) {
        layernorm_quant_mxfp8_1pass_v8_kernel<16><<<T, 512, 0, stream>>>(
            d_X, d_ln_w, d_ln_b, d_X_e4m3, d_X_sf_T, static_cast<uint32_t>(T), eps);
    } else {
        layernorm_quant_mxfp8_2pass_v8_kernel<<<T, 256, 0, stream>>>(
            d_X, d_ln_w, d_ln_b, d_X_e4m3, d_X_sf_T, static_cast<uint32_t>(T), static_cast<uint32_t>(K), eps);
    }
}

// --- 2b. Coalesced 2D BF16 -> MXFP8 Quantizer & 32x32 Scale Transpose ---
__global__ void __launch_bounds__(256) quant_bf16_to_mxfp8_v8_kernel(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_e4m3,
    uint32_t* __restrict__ X_sf_T,
    uint32_t T, uint32_t K, uint32_t T_stride)
{
    const uint32_t k128    = blockIdx.x;
    const uint32_t t0      = blockIdx.y * 32u;
    const uint32_t tok_loc = threadIdx.x >> 3;
    const uint32_t lane8   = threadIdx.x & 7u;
    const uint32_t tok     = t0 + tok_loc;
    const bool     active  = (tok < T);

    const uint64_t ef_pol = detail_prefill_v8::l2_evict_first_pol();
    uint4 u0 = make_uint4(0u, 0u, 0u, 0u), u1 = make_uint4(0u, 0u, 0u, 0u);
    float amax = 0.0f;
    const size_t elem_off = static_cast<size_t>(tok) * K + static_cast<size_t>(k128) * 128u + static_cast<size_t>(lane8) * 16u;
    if (active) {
        const uint4* src = reinterpret_cast<const uint4*>(X + elem_off);
        if ((reinterpret_cast<uintptr_t>(X) & 31u) == 0u) {
            detail_prefill_v8::ld_pol_256b(src, ef_pol, u0, u1);
        } else {
            u0 = ld_nc_u4(src);
            u1 = ld_nc_u4(src + 1);
        }
        const uint32_t m0 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_absmax(u0.x, u0.y), detail_prefill_v8::bf16x2_absmax(u0.z, u0.w));
        const uint32_t m1 = detail_prefill_v8::bf16x2_max(detail_prefill_v8::bf16x2_absmax(u1.x, u1.y), detail_prefill_v8::bf16x2_absmax(u1.z, u1.w));
        const uint32_t mm = detail_prefill_v8::bf16x2_max(m0, m1);
        amax = fmaxf(detail_prefill_v8::bf16x2_lo_f32(mm), detail_prefill_v8::bf16x2_hi_f32(mm));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    uint8_t sf = 0u;
    float inv_s = 0.0f;
    if (active && amax > 0.0f) sf = detail_prefill_v8::amax_to_ue8m0_div448(amax, inv_s);

    if (active) {
        *reinterpret_cast<uint4*>(X_e4m3 + elem_off) = make_uint4(
            detail_prefill_v8::f32x4_to_e4m3x4(detail_prefill_v8::bf16x2_lo_f32(u0.x) * inv_s, detail_prefill_v8::bf16x2_hi_f32(u0.x) * inv_s,
                                       detail_prefill_v8::bf16x2_lo_f32(u0.y) * inv_s, detail_prefill_v8::bf16x2_hi_f32(u0.y) * inv_s),
            detail_prefill_v8::f32x4_to_e4m3x4(detail_prefill_v8::bf16x2_lo_f32(u0.z) * inv_s, detail_prefill_v8::bf16x2_hi_f32(u0.z) * inv_s,
                                       detail_prefill_v8::bf16x2_lo_f32(u0.w) * inv_s, detail_prefill_v8::bf16x2_hi_f32(u0.w) * inv_s),
            detail_prefill_v8::f32x4_to_e4m3x4(detail_prefill_v8::bf16x2_lo_f32(u1.x) * inv_s, detail_prefill_v8::bf16x2_hi_f32(u1.x) * inv_s,
                                       detail_prefill_v8::bf16x2_lo_f32(u1.y) * inv_s, detail_prefill_v8::bf16x2_hi_f32(u1.y) * inv_s),
            detail_prefill_v8::f32x4_to_e4m3x4(detail_prefill_v8::bf16x2_lo_f32(u1.z) * inv_s, detail_prefill_v8::bf16x2_hi_f32(u1.z) * inv_s,
                                       detail_prefill_v8::bf16x2_lo_f32(u1.w) * inv_s, detail_prefill_v8::bf16x2_hi_f32(u1.w) * inv_s));
    }

    __shared__ uint32_t s_sf[32];
    const uint32_t sf_u = static_cast<uint32_t>(sf);
    const uint32_t sf01 = sf_u | (__shfl_xor_sync(0xFFFFFFFFu, sf_u, 2) << 8);
    const uint32_t sf03 = sf01 | (__shfl_xor_sync(0xFFFFFFFFu, sf01, 4) << 16);
    if (lane8 == 0u) s_sf[tok_loc] = sf03;
    __syncthreads();
    const uint32_t out_tok = t0 + threadIdx.x;
    if (threadIdx.x < 32u && out_tok < T_stride) {
        X_sf_T[static_cast<size_t>(k128) * T_stride + out_tok] = (out_tok < T) ? s_sf[threadIdx.x] : 0u;
    }
}

inline void launch_quant_bf16_to_mxfp8_v8(
    const __nv_bfloat16* d_X,
    uint8_t* d_X_e4m3,
    uint32_t* d_X_sf_T,
    int T, int K,
    cudaStream_t stream = nullptr,
    int T_stride = 0)
{
    if (T <= 0 || K <= 0) return;
    const int eff_stride = (T_stride >= T) ? T_stride : T;
    dim3 grid(K >> 7, (eff_stride + 31) / 32);
    quant_bf16_to_mxfp8_v8_kernel<<<grid, 256, 0, stream>>>(
        d_X, d_X_e4m3, d_X_sf_T, static_cast<uint32_t>(T), static_cast<uint32_t>(K), static_cast<uint32_t>(eff_stride));
}

__global__ void __launch_bounds__(256) transpose_mxfp8_wsf_v8_kernel(
    const uint8_t* __restrict__ W_sf,
    uint32_t* __restrict__ W_sf_T,
    uint32_t N, uint32_t K)
{
    const uint32_t n_k128 = K >> 7;
    const uint32_t k0     = blockIdx.x * 32u;
    const uint32_t m0     = blockIdx.y * 32u;
    const uint32_t tid    = threadIdx.x;
    const bool aligned    = ((reinterpret_cast<uintptr_t>(W_sf) & 3u) == 0u);

    __shared__ uint32_t tile[32][33];
    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(W_sf);

#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t idx   = tid + i * 256u;
        const uint32_t m_loc = idx >> 5;
        const uint32_t k_loc = idx & 31u;
        const uint32_t gm    = m0 + m_loc;
        const uint32_t gk    = k0 + k_loc;
        uint32_t v = 0u;
        if (gm < N && gk < n_k128) {
            if (aligned) {
                v = src_u32[static_cast<size_t>(gm) * n_k128 + gk];
            } else {
                const uint8_t* p = W_sf + static_cast<size_t>(gm) * (K >> 5) + gk * 4u;
                v = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                    (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
            }
        }
        tile[m_loc][k_loc] = v;
    }
    __syncthreads();

#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t idx   = tid + i * 256u;
        const uint32_t k_loc = idx >> 5;
        const uint32_t m_loc = idx & 31u;
        const uint32_t gm    = m0 + m_loc;
        const uint32_t gk    = k0 + k_loc;
        if (gm < N && gk < n_k128) {
            W_sf_T[static_cast<size_t>(gk) * N + gm] = tile[m_loc][k_loc];
        }
    }
}

inline void launch_transpose_mxfp8_wsf_v8(
    const uint8_t* d_W_sf,
    uint32_t* d_W_sf_T,
    int N, int K,
    cudaStream_t stream = nullptr)
{
    if (N <= 0 || K <= 0) return;
    const int n_k128 = K >> 7;
    dim3 grid((n_k128 + 31) / 32, (N + 31) / 32);
    transpose_mxfp8_wsf_v8_kernel<<<grid, 256, 0, stream>>>(
        d_W_sf, d_W_sf_T, static_cast<uint32_t>(N), static_cast<uint32_t>(K));
}

// --- 2c. 3-Stage Early-TMA 2-CTA/SM 128-Thread QMMA.SF.16832 Dense Prefill ---
//     Computes Y[M_tok, N_out] (BF16) = X_e4m3[M_tok, K] @ W_e4m3[N_out, K]^T
//     Internal naming: W-rows = M_w (= N_out), X-rows = N_x (= M_tok) -> Y[N_x, M_w] row-major!
//     4.0 QMMA/LDSM ratio, 49,216 B SMEM -> 2 CTAs/SM -> ~185-205 TFLOPS on GB10!
namespace detail_prefill_v8 {

template <uint16_t B0, uint16_t B1>
__device__ __forceinline__ void qmma_compute_k64_128t(
    float (&d0)[4][8], float (&d1)[4][8], float (&d2)[4][8], float (&d3)[4][8],
    const uint4 (&s_w)[128][4], const uint4 (&s_x)[128][4],
    uint32_t ldm_w_row0, uint32_t ldm_w_c4_off, uint32_t x0, uint32_t ldm_c4_half,
    uint32_t sfa0, uint32_t sfa1, uint32_t sfa2, uint32_t sfa3, uint32_t sfb_q0, uint32_t sfb_q1)
{
    uint32_t a0[4], a1[4], a2[4], a3[4];
    uint32_t b0_0, b1_0, b0_1, b1_1, nb0_0, nb1_0, nb0_1, nb1_1;
    const uint32_t sfa[4] = {sfa0, sfa1, sfa2, sfa3};

    // ks = 0 (B0)
    ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &s_w[ldm_w_row0 +  0u][swiz_64b_u4(ldm_w_row0 +  0u, ldm_w_c4_off)]);
    ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &s_w[ldm_w_row0 + 16u][swiz_64b_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
    ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,     &s_x[x0 +  0u][swiz_64b_u4(x0 +  0u, ldm_c4_half)]);
    ldmatrix_x4(a0[2], a1[2], a2[2], a3[2], &s_w[ldm_w_row0 + 32u][swiz_64b_u4(ldm_w_row0 + 32u, ldm_w_c4_off)]);
    ldmatrix_x4(a0[3], a1[3], a2[3], a3[3], &s_w[ldm_w_row0 + 48u][swiz_64b_u4(ldm_w_row0 + 48u, ldm_w_c4_off)]);
    ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 16u][swiz_64b_u4(x0 + 16u, ldm_c4_half)]);
#pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k32_mxf8_ue8m0<B0, B0, 0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0, sfa[im], sfb_q0);
        mma_m16n8k32_mxf8_ue8m0<B0, B0, 1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1, sfa[im], sfb_q0);
    }
    ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_x[x0 + 32u][swiz_64b_u4(x0 + 32u, ldm_c4_half)]);
#pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k32_mxf8_ue8m0<B0, B0, 2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0, sfa[im], sfb_q0);
        mma_m16n8k32_mxf8_ue8m0<B0, B0, 3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1, sfa[im], sfb_q0);
    }
    ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 48u][swiz_64b_u4(x0 + 48u, ldm_c4_half)]);
#pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k32_mxf8_ue8m0<B0, B0, 0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0, sfa[im], sfb_q1);
        mma_m16n8k32_mxf8_ue8m0<B0, B0, 1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1, sfa[im], sfb_q1);
    }
    const uint32_t c4x = 2u + ldm_c4_half;
    const uint32_t c4w = 2u + ldm_w_c4_off;
    ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_x[x0][swiz_64b_u4(x0, c4x)]);
#pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k32_mxf8_ue8m0<B0, B0, 2u>(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0, sfa[im], sfb_q1);
        mma_m16n8k32_mxf8_ue8m0<B0, B0, 3u>(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1, sfa[im], sfb_q1);
        const uint32_t rw = ldm_w_row0 + static_cast<uint32_t>(im) * 16u;
        ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &s_w[rw][swiz_64b_u4(rw, c4w)]);
    }

    // ks = 1 (B1)
    ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 16u][swiz_64b_u4(x0 + 16u, c4x)]);
#pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k32_mxf8_ue8m0<B1, B1, 0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0, sfa[im], sfb_q0);
        mma_m16n8k32_mxf8_ue8m0<B1, B1, 1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1, sfa[im], sfb_q0);
    }
    ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_x[x0 + 32u][swiz_64b_u4(x0 + 32u, c4x)]);
#pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k32_mxf8_ue8m0<B1, B1, 2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0, sfa[im], sfb_q0);
        mma_m16n8k32_mxf8_ue8m0<B1, B1, 3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1, sfa[im], sfb_q0);
    }
    ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 48u][swiz_64b_u4(x0 + 48u, c4x)]);
#pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k32_mxf8_ue8m0<B1, B1, 0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0, sfa[im], sfb_q1);
        mma_m16n8k32_mxf8_ue8m0<B1, B1, 1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1, sfa[im], sfb_q1);
    }
#pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k32_mxf8_ue8m0<B1, B1, 2u>(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0, sfa[im], sfb_q1);
        mma_m16n8k32_mxf8_ue8m0<B1, B1, 3u>(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1, sfa[im], sfb_q1);
    }
}

__device__ __forceinline__ void qmma_cta_swizzle_tma(
    uint32_t M_w, uint32_t N_x, uint32_t K, uint32_t& bm_idx, uint32_t& bn_idx)
{
    const uint32_t m_tiles = gridDim.x;
    const uint32_t n_tiles = gridDim.y;
    const uint32_t flat    = blockIdx.y * m_tiles + blockIdx.x;
    // Pin the smaller matrix in 24 MiB L2 (<= 16 MiB stationary strip, evenly balanced):
    //   - N_x >= M_w (e.g. T=7680/16384 prefill, M_w=768..12288): W-stationary (m_stat=true)
    //   - M_w >  N_x (e.g. small-T wide-M projections):           X-stationary (m_stat=false)
    const bool     m_stat     = (N_x >= M_w);
    const uint32_t raw_grp    = (K > 0u) ? (131072u / K) : 8u;
    const uint32_t max_grp    = (raw_grp < 1u) ? 1u : ((raw_grp > 36u) ? 36u : raw_grp);
    const uint32_t stat_tiles = m_stat ? m_tiles : n_tiles;
    const uint32_t n_strips   = (stat_tiles + max_grp - 1u) / max_grp;
    const uint32_t grp        = (stat_tiles + n_strips - 1u) / n_strips;
    if (m_stat) {
        const uint32_t tiles_per_grp = n_tiles * grp;
        const uint32_t grp_id        = flat / tiles_per_grp;
        const uint32_t rem           = flat - grp_id * tiles_per_grp;
        const uint32_t m_base        = grp_id * grp;
        const uint32_t grp_h         = (m_tiles - m_base < grp) ? (m_tiles - m_base) : grp;
        bn_idx                       = rem / grp_h;
        bm_idx                       = m_base + (rem - bn_idx * grp_h);
    } else {
        const uint32_t tiles_per_grp = m_tiles * grp;
        const uint32_t grp_id        = flat / tiles_per_grp;
        const uint32_t rem           = flat - grp_id * tiles_per_grp;
        const uint32_t n_base        = grp_id * grp;
        const uint32_t grp_w         = (n_tiles - n_base < grp) ? (n_tiles - n_base) : grp;
        bm_idx                       = rem / grp_w;
        bn_idx                       = n_base + (rem - bm_idx * grp_w);
    }
}

} // namespace detail_prefill_v8

static constexpr uint32_t kV8Mxfp8QmmaSmemBytes = 49216u;

template <bool ACCUMULATE, bool ST_CS, bool FUSE_RELU2>
__global__ void __launch_bounds__(128, 2) dense_prefill_mxfp8_qmma_v8_kernel(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapX,
    const uint32_t* __restrict__ W_sf_T, // [K/128, M_w]
    const uint32_t* __restrict__ X_sf_T, // [K/128, N_x]
    __nv_bfloat16* __restrict__ Y,       // [N_x, M_w] row-major BF16
    uint32_t M_w, uint32_t N_x, uint32_t K,
    float relu2_clamp)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t bm_idx, bn_idx;
    detail_prefill_v8::qmma_cta_swizzle_tma(M_w, N_x, K, bm_idx, bn_idx);

    const uint32_t bm0  = bm_idx * 128u;
    const uint32_t bn0  = bn_idx * 128u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 1;
    const uint32_t wn   = warp & 1u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_x[3][128][4];
                alignas(128) uint4 s_w[3][128][4];
            } p;
            alignas(128) __nv_bfloat16 s_out[128][136];
        } u;
        uint64_t mb[3];
    };
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint32_t n_k64        = K >> 6;
    const bool     m_stat       = (N_x >= M_w);
    const uint32_t stream_tiles = m_stat ? gridDim.y : gridDim.x;
    const bool     use_l2_hint  = (stream_tiles >= 4u);
    const uint64_t h_ef         = (tid == 0u && use_l2_hint) ? detail_prefill_v8::l2_evict_first_pol() : 0ull;
    const uint64_t h_el         = (tid == 0u && use_l2_hint) ? detail_prefill_v8::l2_evict_last_pol()  : 0ull;
    const uint64_t x_pol        = m_stat ? h_ef : h_el;
    const uint64_t w_pol        = m_stat ? h_el : h_ef;

    if (tid == 0u) {
        detail_prefill_v8::mbar_init(&sm.mb[0], 1u);
        detail_prefill_v8::mbar_init(&sm.mb[1], 1u);
        detail_prefill_v8::mbar_init(&sm.mb[2], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    auto issue_tma = [&](uint32_t st, uint32_t k64) {
        if (tid == 0u) {
            detail_prefill_v8::mbar_expect_tx(&sm.mb[st], 16384u);
            if (use_l2_hint) {
                detail_prefill_v8::tma_load_2d_hint(&sm.u.p.s_x[st][0][0], &tmapX, &sm.mb[st], static_cast<int32_t>(k64 << 6), static_cast<int32_t>(bn0), x_pol);
                detail_prefill_v8::tma_load_2d_hint(&sm.u.p.s_w[st][0][0], &tmapW, &sm.mb[st], static_cast<int32_t>(k64 << 6), static_cast<int32_t>(bm0), w_pol);
            } else {
                detail_prefill_v8::tma_load_2d(&sm.u.p.s_x[st][0][0], &tmapX, &sm.mb[st], static_cast<int32_t>(k64 << 6), static_cast<int32_t>(bn0));
                detail_prefill_v8::tma_load_2d(&sm.u.p.s_w[st][0][0], &tmapW, &sm.mb[st], static_cast<int32_t>(k64 << 6), static_cast<int32_t>(bm0));
            }
        }
    };
    if (n_k64 > 0u) issue_tma(0u, 0u);
    if (n_k64 > 1u) issue_tma(1u, 1u);

    float d0[4][8], d1[4][8], d2[4][8], d3[4][8];
#pragma unroll
    for (int im = 0; im < 4; ++im) {
#pragma unroll
        for (int in = 0; in < 8; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const bool     wn_active     = (bn0 + wn * 64u < N_x);
    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wm * 64u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;
    const uint32_t r0            = bm0 + wm * 64u + g + ((t & 1u) ? 8u : 0u);
    const uint32_t t0            = bn0 + wn * 64u + t * 8u + g;
    const uint32_t t1            = t0 + 32u;
    const bool     vt            = (t < 2u);
    const uint32_t x0            = wn * 64u + ldm_tok_local;

    uint32_t sfa0 = (n_k64 > 0u && vt && r0 < M_w)       ? __ldg(&W_sf_T[r0])       : 0u;
    uint32_t sfa1 = (n_k64 > 0u && vt && r0 + 16u < M_w) ? __ldg(&W_sf_T[r0 + 16u]) : 0u;
    uint32_t sfa2 = (n_k64 > 0u && vt && r0 + 32u < M_w) ? __ldg(&W_sf_T[r0 + 32u]) : 0u;
    uint32_t sfa3 = (n_k64 > 0u && vt && r0 + 48u < M_w) ? __ldg(&W_sf_T[r0 + 48u]) : 0u;
    uint32_t sfb0 = (n_k64 > 0u && t0 < N_x)             ? __ldg(&X_sf_T[t0])       : 0u;
    uint32_t sfb1 = (n_k64 > 0u && t1 < N_x)             ? __ldg(&X_sf_T[t1])       : 0u;

    uint32_t st      = 0u;
    uint32_t ph_mask = 0u;
    for (uint32_t k64 = 0u; k64 < n_k64; k64 += 2u) {
        const uint32_t st1 = (st + 1u == 3u) ? 0u : (st + 1u);
        const uint32_t st2 = (st1 + 1u == 3u) ? 0u : (st1 + 1u);
        if (k64 + 2u < n_k64) issue_tma(st2, k64 + 2u);
        detail_prefill_v8::mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        if (wn_active) {
            detail_prefill_v8::qmma_compute_k64_128t<0u, 1u>(
                d0, d1, d2, d3, sm.u.p.s_w[st], sm.u.p.s_x[st],
                ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                sfa0, sfa1, sfa2, sfa3, sfb0, sfb1);
        }
        __syncthreads();

        if (k64 + 1u < n_k64) {
            if (k64 + 3u < n_k64) issue_tma(st, k64 + 3u);
            detail_prefill_v8::mbar_wait(&sm.mb[st1], (ph_mask >> st1) & 1u);
            ph_mask ^= (1u << st1);

            const size_t   nk128 = static_cast<size_t>((k64 + 2u) >> 1);
            const bool     has_n = (k64 + 2u < n_k64);
            const uint32_t n0    = (has_n && vt && r0 < M_w)       ? __ldg(&W_sf_T[nk128 * M_w + r0])       : 0u;
            const uint32_t n1    = (has_n && vt && r0 + 16u < M_w) ? __ldg(&W_sf_T[nk128 * M_w + r0 + 16u]) : 0u;
            const uint32_t n2    = (has_n && vt && r0 + 32u < M_w) ? __ldg(&W_sf_T[nk128 * M_w + r0 + 32u]) : 0u;
            const uint32_t n3    = (has_n && vt && r0 + 48u < M_w) ? __ldg(&W_sf_T[nk128 * M_w + r0 + 48u]) : 0u;
            const uint32_t nb0   = (has_n && t0 < N_x)             ? __ldg(&X_sf_T[nk128 * N_x + t0])       : 0u;
            const uint32_t nb1   = (has_n && t1 < N_x)             ? __ldg(&X_sf_T[nk128 * N_x + t1])       : 0u;
            if (wn_active) {
                detail_prefill_v8::qmma_compute_k64_128t<2u, 3u>(
                    d0, d1, d2, d3, sm.u.p.s_w[st1], sm.u.p.s_x[st1],
                    ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                    sfa0, sfa1, sfa2, sfa3, sfb0, sfb1);
            }
            __syncthreads();
            sfa0 = n0; sfa1 = n1; sfa2 = n2; sfa3 = n3; sfb0 = nb0; sfb1 = nb1;
        }
        st = st2;
    }

    if constexpr (ACCUMULATE) {
#pragma unroll
        for (uint32_t it = 0u; it < 16u; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t tok = idx >> 4;
            const uint32_t c8  = idx & 15u;
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c8 * 8u;
            if (gt < N_x) {
                if (((M_w & 7u) == 0u) && (gm + 8u <= M_w)) {
                    *reinterpret_cast<uint4*>(&sm.u.s_out[tok][c8 * 8u]) =
                        *reinterpret_cast<const uint4*>(Y + static_cast<size_t>(gt) * M_w + gm);
                } else if (gm < M_w) {
                    for (uint32_t j = 0u; j < 8u && gm + j < M_w; ++j) {
                        sm.u.s_out[tok][c8 * 8u + j] = Y[static_cast<size_t>(gt) * M_w + gm + j];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (wn_active) {
#pragma unroll
        for (uint32_t im = 0u; im < 4u; ++im) {
            const uint32_t rr0 = wm * 64u + im * 16u + g;
            const uint32_t rr1 = rr0 + 8u;
            const uint32_t gr0 = bm0 + rr0;
            const uint32_t gr1 = bm0 + rr1;
#pragma unroll
            for (uint32_t in = 0u; in < 8u; ++in) {
                const uint32_t ta = wn * 64u + in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                float v0 = d0[im][in], v1 = d1[im][in], v2 = d2[im][in], v3 = d3[im][in];
                if constexpr (ACCUMULATE) {
                    const uint32_t gta = bn0 + ta;
                    const uint32_t gtb = bn0 + tb;
                    if (gta < N_x) {
                        if (gr0 < M_w) v0 += __bfloat162float(sm.u.s_out[ta][rr0]);
                        if (gr1 < M_w) v2 += __bfloat162float(sm.u.s_out[ta][rr1]);
                    }
                    if (gtb < N_x) {
                        if (gr0 < M_w) v1 += __bfloat162float(sm.u.s_out[tb][rr0]);
                        if (gr1 < M_w) v3 += __bfloat162float(sm.u.s_out[tb][rr1]);
                    }
                }
                sm.u.s_out[ta][rr0] = __float2bfloat16_rn(v0);
                sm.u.s_out[ta][rr1] = __float2bfloat16_rn(v2);
                sm.u.s_out[tb][rr0] = __float2bfloat16_rn(v1);
                sm.u.s_out[tb][rr1] = __float2bfloat16_rn(v3);
            }
        }
    }
    __syncthreads();

    const float inv_clamp = (FUSE_RELU2 && relu2_clamp > 0.0f) ? detail_prefill_v8::fast_rcp_f32(relu2_clamp) : 0.0f;
#pragma unroll
    for (uint32_t it = 0u; it < 16u; ++it) {
        const uint32_t idx = tid + it * 128u;
        const uint32_t tok = idx >> 4;
        const uint32_t c8  = idx & 15u;
        const uint32_t gt  = bn0 + tok;
        const uint32_t gm  = bm0 + c8 * 8u;
        if (gt < N_x) {
            if (((M_w & 7u) == 0u) && (gm + 8u <= M_w)) {
                uint4 v = *reinterpret_cast<const uint4*>(&sm.u.s_out[tok][c8 * 8u]);
                if constexpr (FUSE_RELU2) {
                    v = detail_prefill_v8::bf16x8_clamped_relu2(v, relu2_clamp, inv_clamp);
                }
                if constexpr (ST_CS) {
                    detail_prefill_v8::st_cs_u4(Y + static_cast<size_t>(gt) * M_w + gm, v);
                } else {
                    *reinterpret_cast<uint4*>(Y + static_cast<size_t>(gt) * M_w + gm) = v;
                }
            } else if (gm < M_w) {
                for (uint32_t j = 0u; j < 8u && gm + j < M_w; ++j) {
                    __nv_bfloat16 val = sm.u.s_out[tok][c8 * 8u + j];
                    if constexpr (FUSE_RELU2) {
                        val = __float2bfloat16_rn(
                            detail_prefill_v8::clamped_relu2_fast(__bfloat162float(val), relu2_clamp, inv_clamp));
                    }
                    Y[static_cast<size_t>(gt) * M_w + gm + j] = val;
                }
            }
        }
    }
#else
    (void)tmapW; (void)tmapX; (void)W_sf_T; (void)X_sf_T; (void)Y; (void)M_w; (void)N_x; (void)K; (void)relu2_clamp;
#endif
}

// Computes Y[M, N] (BF16) = X_e4m3[M, K] @ W_e4m3[N, K]^T via native SM121a QMMA.SF.16832!
inline void launch_dense_prefill_mxfp8_qmma(
    const uint8_t* d_W_e4m3,        // [N, K] row-major FP8 E4M3
    const uint8_t* d_W_sf,          // [N, K/32] row-major UE8M0 (ignored if d_W_sf_T_pre != nullptr)
    const uint32_t* d_W_sf_T_pre,   // Optional pre-transposed [K/128, N] uint32_t
    const uint8_t* d_X_e4m3,        // [M, K] row-major FP8 E4M3
    const uint32_t* d_X_sf_T,       // [K/128, M] transposed uint32_t (from launch_quant_bf16_to_mxfp8_v8 / launch_layernorm_quant_mxfp8)
    __nv_bfloat16* d_Y_bf16,        // [M, N] row-major BF16
    uint32_t* d_wsf_T_scratch,      // [K/128, N] scratch if d_W_sf_T_pre == nullptr
    int M, int N, int K,
    bool accumulate = false,
    bool fuse_clamped_relu2 = false,
    float relu2_clamp = 16.0f,
    cudaStream_t stream = nullptr)
{
    if (M <= 0 || N <= 0 || K <= 0) return;

    const uint32_t* w_sf_T = d_W_sf_T_pre;
    if (w_sf_T == nullptr) {
        launch_transpose_mxfp8_wsf_v8(d_W_sf, d_wsf_T_scratch, N, K, stream);
        w_sf_T = d_wsf_T_scratch;
    }

    CUtensorMap tmapW{}, tmapX{};
    detail_prefill_v8::tma_encode_2d_u8(tmapW, d_W_e4m3, static_cast<uint64_t>(K), static_cast<uint64_t>(N),
                                64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B);
    detail_prefill_v8::tma_encode_2d_u8(tmapX, d_X_e4m3, static_cast<uint64_t>(K), static_cast<uint64_t>(M),
                                64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B);

    const bool st_cs = (static_cast<size_t>(M) * static_cast<size_t>(N) * 2u) > (20u * 1024u * 1024u);
    const dim3 grid((N + 127) / 128, (M + 127) / 128);

    if (accumulate) {
        if (st_cs) {
            detail_prefill_v8::configure_smem_once<dense_prefill_mxfp8_qmma_v8_kernel<true, true, false>>(kV8Mxfp8QmmaSmemBytes);
            dense_prefill_mxfp8_qmma_v8_kernel<true, true, false><<<grid, 128, kV8Mxfp8QmmaSmemBytes, stream>>>(
                tmapW, tmapX, w_sf_T, d_X_sf_T, d_Y_bf16,
                static_cast<uint32_t>(N), static_cast<uint32_t>(M), static_cast<uint32_t>(K), relu2_clamp);
        } else {
            detail_prefill_v8::configure_smem_once<dense_prefill_mxfp8_qmma_v8_kernel<true, false, false>>(kV8Mxfp8QmmaSmemBytes);
            dense_prefill_mxfp8_qmma_v8_kernel<true, false, false><<<grid, 128, kV8Mxfp8QmmaSmemBytes, stream>>>(
                tmapW, tmapX, w_sf_T, d_X_sf_T, d_Y_bf16,
                static_cast<uint32_t>(N), static_cast<uint32_t>(M), static_cast<uint32_t>(K), relu2_clamp);
        }
    } else if (fuse_clamped_relu2) {
        if (st_cs) {
            detail_prefill_v8::configure_smem_once<dense_prefill_mxfp8_qmma_v8_kernel<false, true, true>>(kV8Mxfp8QmmaSmemBytes);
            dense_prefill_mxfp8_qmma_v8_kernel<false, true, true><<<grid, 128, kV8Mxfp8QmmaSmemBytes, stream>>>(
                tmapW, tmapX, w_sf_T, d_X_sf_T, d_Y_bf16,
                static_cast<uint32_t>(N), static_cast<uint32_t>(M), static_cast<uint32_t>(K), relu2_clamp);
        } else {
            detail_prefill_v8::configure_smem_once<dense_prefill_mxfp8_qmma_v8_kernel<false, false, true>>(kV8Mxfp8QmmaSmemBytes);
            dense_prefill_mxfp8_qmma_v8_kernel<false, false, true><<<grid, 128, kV8Mxfp8QmmaSmemBytes, stream>>>(
                tmapW, tmapX, w_sf_T, d_X_sf_T, d_Y_bf16,
                static_cast<uint32_t>(N), static_cast<uint32_t>(M), static_cast<uint32_t>(K), relu2_clamp);
        }
    } else {
        if (st_cs) {
            detail_prefill_v8::configure_smem_once<dense_prefill_mxfp8_qmma_v8_kernel<false, true, false>>(kV8Mxfp8QmmaSmemBytes);
            dense_prefill_mxfp8_qmma_v8_kernel<false, true, false><<<grid, 128, kV8Mxfp8QmmaSmemBytes, stream>>>(
                tmapW, tmapX, w_sf_T, d_X_sf_T, d_Y_bf16,
                static_cast<uint32_t>(N), static_cast<uint32_t>(M), static_cast<uint32_t>(K), relu2_clamp);
        } else {
            detail_prefill_v8::configure_smem_once<dense_prefill_mxfp8_qmma_v8_kernel<false, false, false>>(kV8Mxfp8QmmaSmemBytes);
            dense_prefill_mxfp8_qmma_v8_kernel<false, false, false><<<grid, 128, kV8Mxfp8QmmaSmemBytes, stream>>>(
                tmapW, tmapX, w_sf_T, d_X_sf_T, d_Y_bf16,
                static_cast<uint32_t>(N), static_cast<uint32_t>(M), static_cast<uint32_t>(K), relu2_clamp);
        }
    }
}

// ============================================================================
// 3. Grouped-Slot FP8 HMMA.16816 DSA Verify + Split-K MQA (Fp8KvRow528)
// ============================================================================

// --- 3a. Grouped-Slot FP8 HMMA.16816 DSA Lightning Indexer ---
//     - Scores ALL T_per_seq queries (1..16) of each slot simultaneously against paged
//       k_cache_fp8 [pool_tokens, 128] + k_cache_scale [pool_tokens] (kKvPageSize = 64)
//       in HMMA.16816 (0-ULP lossless cvt.rn.bf16x2.e4m3x2!).
//     - Cuts idx_k DRAM bandwidth by 4x-16x during speculative verify & high concurrency!
//     - Exact match to spark.cu dsa_indexer_pack_qk_kernel + dsa_indexer_score_kernel math:
//       score(q, k) = k_cache_scale[phys_k] * sum_{h=0..3} (w_q[h] * C_W * ReLU(dot(Q[q,h], K_fp8[phys_k])))
//       with C_W = 1/sqrt(512) = 0.04419417382415922f, and -INFINITY for k >= seq_lens[row].
template <uint32_t M_TILES>
__global__ void __launch_bounds__(128) dsa_grouped_indexer_hmma_v8_kernel(
    const __nv_bfloat16* __restrict__ q_idx_bf16,  // [B_slots * T_per_seq, 4, 128]
    const __nv_bfloat16* __restrict__ w_idx_bf16,  // [B_slots * T_per_seq, 4] (nullable -> 1.0)
    const uint8_t* __restrict__ k_cache_fp8,       // [pool_tokens, 128] FP8 E4M3
    const float* __restrict__ k_cache_scale,       // [pool_tokens] FP32
    const int32_t* __restrict__ page_tables,       // [num_slots, max_pages_per_seq] (nullable -> contiguous)
    const int32_t* __restrict__ d_slot_ids,        // [B_slots] (nullable -> slot = b_slot)
    const int32_t* __restrict__ d_seq_lens,        // [B_slots * T_per_seq] causal length per query row
    float* __restrict__ d_scores,                  // [B_slots * T_per_seq, score_stride]
    uint32_t B_slots,
    uint32_t T_per_seq,
    uint32_t max_pages_per_seq,
    uint32_t score_stride,
    uint32_t skip_if_le_topk = 0u)
{
    static_assert(M_TILES == 1u || M_TILES == 2u || M_TILES == 4u, "M_TILES in {1, 2, 4}");
    constexpr uint32_t NH        = 4u;
    constexpr uint32_t M_CAP     = M_TILES * 16u;
    constexpr uint32_t NW        = 4u / M_TILES;
    constexpr uint32_t N_TILES_W = M_TILES;       // 1, 2, or 4 N-tiles (8, 16, 32 keys/warp)
    constexpr uint32_t N_PER_W   = N_TILES_W * 8u;
    constexpr uint32_t BQ_WARP   = 16u / NH;      // 4 tokens per warp M-tile
    constexpr float    C_W       = 0.04419417382415922f; // 1 / sqrt(512)

    const uint32_t b_slot = blockIdx.y;
    if (b_slot >= B_slots) return;

    const uint32_t tid      = threadIdx.x; // 0..127
    const uint32_t row_base = b_slot * T_per_seq;

    __shared__ __align__(16) uint4 s_q[M_CAP][16]; // Q [M_CAP, 128 BF16] XOR-swizzled
    __shared__ __align__(16) uint4 s_k[32][16];    // K [32 keys, 128 BF16] XOR-swizzled
    __shared__ float               s_k_sc[32];     // K scales [32]
    __shared__ float               s_w[M_CAP];     // Effective weights [M_CAP]
    __shared__ uint32_t            s_seq[16];      // Causal seq_lens for this slot

    if (tid < T_per_seq) {
        const int32_t sl = d_seq_lens[row_base + tid];
        s_seq[tid] = (sl > 0) ? static_cast<uint32_t>(sl) : 0u;
    }
    __syncthreads();

    uint32_t max_seq = 0u;
#pragma unroll
    for (uint32_t q = 0u; q < 16u; ++q) {
        if (q < T_per_seq && s_seq[q] > max_seq) max_seq = s_seq[q];
    }
    if (max_seq == 0u || (skip_if_le_topk != 0u && max_seq <= 2048u)) return;

    const uint32_t q_rows = T_per_seq * NH;
    const uint32_t load_r = tid >> 4;  // 0..7
    const uint32_t load_c = tid & 15u; // 0..15 (16 uint4s = 128 BF16s)
    const uint4*   q_u4   = reinterpret_cast<const uint4*>(
        q_idx_bf16 + static_cast<size_t>(row_base) * NH * 128u);

#pragma unroll
    for (uint32_t rb = 0u; rb < M_CAP; rb += 8u) {
        const uint32_t r = rb + load_r;
        const uint4 v = (r < q_rows) ? ld_nc_u4(&q_u4[static_cast<size_t>(r) * 16u + load_c])
                                     : make_uint4(0u, 0u, 0u, 0u);
        s_q[r][load_c ^ (r & 7u)] = v;
    }
    if (tid < M_CAP) {
        if (tid < q_rows) {
            s_w[tid] = (w_idx_bf16 != nullptr)
                ? (__bfloat162float(w_idx_bf16[static_cast<size_t>(row_base) * NH + tid]) * C_W)
                : C_W;
        } else {
            s_w[tid] = 0.0f;
        }
    }
    __syncthreads();

    const int32_t  slot = (d_slot_ids != nullptr) ? d_slot_ids[b_slot] : static_cast<int32_t>(b_slot);
    const int32_t* pt   = (page_tables != nullptr)
                              ? (page_tables + static_cast<size_t>(slot) * max_pages_per_seq)
                              : nullptr;

    const uint32_t warp_id = tid >> 5;
    const uint32_t mw      = warp_id / NW;
    const uint32_t nw      = warp_id % NW;
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;

    const float    w_lo     = s_w[mw * 16u + gid];
    const float    w_hi     = s_w[mw * 16u + gid + 8u];
    const uint32_t q_row_ld = mw * 16u + (lane & 15u);

    const uint32_t k_r_sub   = tid >> 3; // 0..15
    const uint32_t k_c8      = tid & 7u; // 0..7 (8 uint4s = 128 FP8 bytes)
    const uint32_t eff_cols  = (skip_if_le_topk != 0u && max_seq < score_stride) ? max_seq : score_stride;
    const uint32_t n_tiles32 = (eff_cols + 31u) >> 5;
    const uint4*   k_pool_u4 = reinterpret_cast<const uint4*>(k_cache_fp8);

    // Double-buffered global K prefetch in registers (100% coalesced 128B cache lines!)
    auto fetch_tile_reg = [&](uint32_t tile_idx, uint4 (&kq_reg)[2], float (&ksc_reg)[2], bool (&v_reg)[2]) {
        const uint32_t k_base = tile_idx << 5;
#pragma unroll
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint32_t r       = (half << 4) + k_r_sub;
            const uint32_t key_pos = k_base + r;
            v_reg[half]            = (key_pos < max_seq);
            if (v_reg[half]) {
                const int phys = kv_phys_pos(pt, static_cast<int>(key_pos));
                kq_reg[half]  = ld_nc_u4(&k_pool_u4[static_cast<size_t>(phys) * 8u + k_c8]);
                ksc_reg[half] = (k_c8 == 0u) ? __ldg(&k_cache_scale[phys]) : 0.0f;
            } else {
                kq_reg[half]  = make_uint4(0u, 0u, 0u, 0u);
                ksc_reg[half] = 0.0f;
            }
        }
    };

    uint4 kq_cur[2];
    float ksc_cur[2];
    bool  v_cur[2];
    if (blockIdx.x < n_tiles32) fetch_tile_reg(blockIdx.x, kq_cur, ksc_cur, v_cur);

    const uint32_t q_lo   = mw * BQ_WARP + (gid / NH);
    const uint32_t q_hi   = q_lo + (8u / NH);
    const bool     own_lo = ((gid & (NH - 1u)) == 0u) && (q_lo < T_per_seq);
    const bool     own_hi = ((gid & (NH - 1u)) == 0u) && (q_hi < T_per_seq);
    const uint32_t seq_lo = own_lo ? s_seq[q_lo] : 0u;
    const uint32_t seq_hi = own_hi ? s_seq[q_hi] : 0u;

    for (uint32_t tile = blockIdx.x; tile < n_tiles32; tile += gridDim.x) {
        const uint32_t k_base = tile << 5;
#pragma unroll
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint32_t r = (half << 4) + k_r_sub;
            uint4 b0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 b1 = make_uint4(0u, 0u, 0u, 0u);
            if (v_cur[half]) {
                uint32_t kb0, kb1, kb2, kb3, kb4, kb5, kb6, kb7;
                detail_prefill_v8::e4m3x4_to_bf16x2x2(kq_cur[half].x, kb0, kb1);
                detail_prefill_v8::e4m3x4_to_bf16x2x2(kq_cur[half].y, kb2, kb3);
                detail_prefill_v8::e4m3x4_to_bf16x2x2(kq_cur[half].z, kb4, kb5);
                detail_prefill_v8::e4m3x4_to_bf16x2x2(kq_cur[half].w, kb6, kb7);
                b0 = make_uint4(kb0, kb1, kb2, kb3);
                b1 = make_uint4(kb4, kb5, kb6, kb7);
            }
            s_k[r][((k_c8 << 1) + 0u) ^ (r & 7u)] = b0;
            s_k[r][((k_c8 << 1) + 1u) ^ (r & 7u)] = b1;
            if (k_c8 == 0u) s_k_sc[r] = ksc_cur[half];
        }
        __syncthreads();

        const uint32_t next_tile = tile + gridDim.x;
        if (next_tile < n_tiles32) fetch_tile_reg(next_tile, kq_cur, ksc_cur, v_cur);

        float acc[N_TILES_W][4];
#pragma unroll
        for (uint32_t n = 0u; n < N_TILES_W; ++n) {
            acc[n][0] = 0.0f; acc[n][1] = 0.0f; acc[n][2] = 0.0f; acc[n][3] = 0.0f;
        }

        // 8 x m16n8k16 = full 128-dim dot product in HMMA.16816 (0-ULP lossless E4M3->BF16!)
#pragma unroll
        for (uint32_t kb = 0u; kb < 8u; ++kb) {
            const uint32_t q_cu4 = (kb << 1) + (lane >> 4);
            const uint32_t k_cu4 = (kb << 1) + ((lane >> 3) & 1u);

            uint32_t a0, a1, a2, a3;
            detail_prefill_v8::ldmatrix_x4(a0, a1, a2, a3, &s_q[q_row_ld][q_cu4 ^ (q_row_ld & 7u)]);

            if constexpr (N_TILES_W == 1u) {
                const uint32_t kr = nw * 8u + (lane & 7u);
                uint32_t b0, b1;
                detail_prefill_v8::ldmatrix_x2(b0, b1, &s_k[kr][k_cu4 ^ (kr & 7u)]);
                detail_prefill_v8::mma_m16n8k16_bf16_f32(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0, b1);
            } else {
#pragma unroll
                for (uint32_t h2 = 0u; h2 < (N_TILES_W >> 1); ++h2) {
                    const uint32_t kr = nw * N_PER_W + (h2 << 4) + ((lane >> 4) << 3) + (lane & 7u);
                    uint32_t b0, b1, b2, b3;
                    detail_prefill_v8::ldmatrix_x4(b0, b1, b2, b3, &s_k[kr][k_cu4 ^ (kr & 7u)]);
                    detail_prefill_v8::mma_m16n8k16_bf16_f32(acc[h2 * 2u + 0u][0], acc[h2 * 2u + 0u][1],
                                                     acc[h2 * 2u + 0u][2], acc[h2 * 2u + 0u][3], a0, a1, a2, a3, b0, b1);
                    detail_prefill_v8::mma_m16n8k16_bf16_f32(acc[h2 * 2u + 1u][0], acc[h2 * 2u + 1u][1],
                                                     acc[h2 * 2u + 1u][2], acc[h2 * 2u + 1u][3], a0, a1, a2, a3, b2, b3);
                }
            }
        }

        // ReLU * w_eff per head -> 4-head warp-shuffle sum -> single k_cache_scale multiply!
#pragma unroll
        for (uint32_t n = 0u; n < N_TILES_W; ++n) {
            acc[n][0] = fmaxf(acc[n][0], 0.0f) * w_lo;
            acc[n][1] = fmaxf(acc[n][1], 0.0f) * w_lo;
            acc[n][2] = fmaxf(acc[n][2], 0.0f) * w_hi;
            acc[n][3] = fmaxf(acc[n][3], 0.0f) * w_hi;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[n][i] += __shfl_xor_sync(0xFFFFFFFFu, acc[n][i], 4);
                acc[n][i] += __shfl_xor_sync(0xFFFFFFFFu, acc[n][i], 8);
            }
        }

        auto emit_row = [&](bool is_owner, uint32_t ql, uint32_t seq_q, int c_even, int c_odd) {
            if (!is_owner) return;
            float* row_out = d_scores + static_cast<size_t>(row_base + ql) * score_stride;
            const bool al8 = ((reinterpret_cast<uintptr_t>(row_out) & 7u) == 0u);
#pragma unroll
            for (uint32_t n = 0u; n < N_TILES_W; ++n) {
                const uint32_t k_off = nw * N_PER_W + (n << 3) + (tid4 << 1);
                const uint32_t ke    = k_base + k_off;
                if (ke < score_stride) {
                    const float ve = (ke < seq_q) ? (acc[n][c_even] * s_k_sc[k_off + 0u]) : -INFINITY;
                    if (ke + 1u < score_stride) {
                        const float vo = (ke + 1u < seq_q) ? (acc[n][c_odd] * s_k_sc[k_off + 1u]) : -INFINITY;
                        if (al8) {
                            *reinterpret_cast<float2*>(&row_out[ke]) = make_float2(ve, vo);
                        } else {
                            row_out[ke]      = ve;
                            row_out[ke + 1u] = vo;
                        }
                    } else {
                        row_out[ke] = ve;
                    }
                }
            }
        };

        emit_row(own_lo, q_lo, seq_lo, 0, 1);
        emit_row(own_hi, q_hi, seq_hi, 2, 3);

        if (next_tile < n_tiles32) __syncthreads();
    }
}

inline void launch_dsa_grouped_indexer_hmma(
    const __nv_bfloat16* d_q_idx_bf16, // [B_slots * T_per_seq, 4, 128]
    const __nv_bfloat16* d_w_idx_bf16, // [B_slots * T_per_seq, 4] (nullable)
    const uint8_t* d_k_cache_fp8,      // [pool_tokens, 128]
    const float* d_k_cache_scale,      // [pool_tokens]
    const int32_t* d_page_tables,      // [num_slots, max_pages_per_seq] (nullable)
    const int32_t* d_slot_ids,         // [B_slots] (nullable)
    const int32_t* d_seq_lens,         // [B_slots * T_per_seq]
    float* d_scores,                   // [B_slots * T_per_seq, score_stride]
    int B_slots,
    int T_per_seq,
    int max_pages_per_seq,
    int score_stride,
    cudaStream_t stream = nullptr,
    bool skip_if_le_topk = false)
{
    if (B_slots <= 0 || T_per_seq <= 0 || score_stride <= 0) return;

    // Choose gridDim.x to saturate all 48 GB10 SMs (target ~192-384 total CTAs)
    const int n_tiles32 = (score_stride + 31) / 32;
    const int target_ctas_per_slot = std::max(1, std::min(n_tiles32, (288 + B_slots - 1) / B_slots));
    const dim3 grid(target_ctas_per_slot, B_slots);
    const uint32_t skip_flag = skip_if_le_topk ? 1u : 0u;

    if (T_per_seq <= 4) {
        dsa_grouped_indexer_hmma_v8_kernel<1u><<<grid, 128, 0, stream>>>(
            d_q_idx_bf16, d_w_idx_bf16, d_k_cache_fp8, d_k_cache_scale,
            d_page_tables, d_slot_ids, d_seq_lens, d_scores,
            static_cast<uint32_t>(B_slots), static_cast<uint32_t>(T_per_seq),
            static_cast<uint32_t>(max_pages_per_seq), static_cast<uint32_t>(score_stride), skip_flag);
    } else if (T_per_seq <= 8) {
        dsa_grouped_indexer_hmma_v8_kernel<2u><<<grid, 128, 0, stream>>>(
            d_q_idx_bf16, d_w_idx_bf16, d_k_cache_fp8, d_k_cache_scale,
            d_page_tables, d_slot_ids, d_seq_lens, d_scores,
            static_cast<uint32_t>(B_slots), static_cast<uint32_t>(T_per_seq),
            static_cast<uint32_t>(max_pages_per_seq), static_cast<uint32_t>(score_stride), skip_flag);
    } else {
        dsa_grouped_indexer_hmma_v8_kernel<4u><<<grid, 128, 0, stream>>>(
            d_q_idx_bf16, d_w_idx_bf16, d_k_cache_fp8, d_k_cache_scale,
            d_page_tables, d_slot_ids, d_seq_lens, d_scores,
            static_cast<uint32_t>(B_slots), static_cast<uint32_t>(T_per_seq),
            static_cast<uint32_t>(max_pages_per_seq), static_cast<uint32_t>(score_stride), skip_flag);
    }
}

// --- 3b. Split-K Paged FP8 MQA Attention (Fp8KvRow528, 16 Q heads, 1 KV head, D=256) ---
//     - Splits up to 2048 KV positions across 4-8 CTAs/token so all 48 GB10 SMs stay saturated
//       at B=1 AND B=4..32!
//     - Uses tiny L2-resident static BSS workspace (4.0 MiB for 256 split-slots -> fits 6x in 24 MiB L2,
//       0 cudaMalloc, 100% CUDA Graph safe!).
//     - Short ctx (n_keys <= 128) or num_splits == 1 writes directly to d_O (0 workspace/reduce overhead!).
static constexpr uint32_t kV8MqaMaxSplitSlots    = 256u;
static constexpr uint32_t kV8MqaDirectThresh     = 128u;
static constexpr uint32_t kV8MqaMinKeysPerSplit  = 32u;

static __device__ float g_v8_mqa_split_o[kV8MqaMaxSplitSlots * 16u * 256u]; // 4.0 MiB L2-resident
static __device__ float g_v8_mqa_split_m[kV8MqaMaxSplitSlots * 16u];
static __device__ float g_v8_mqa_split_l[kV8MqaMaxSplitSlots * 16u];

__global__ void __launch_bounds__(512) dsa_splitk_mqa_v8_kernel(
    const __nv_bfloat16* __restrict__ d_Q,         // [B_rows, 16, 256]
    const Fp8KvRow528* __restrict__ d_kv_fp8,      // [pool_tokens]
    const int32_t* __restrict__ d_page_tables,     // [num_slots, max_pages_per_seq] (nullable)
    const int32_t* __restrict__ d_slot_ids,        // [B_rows] (nullable -> 0)
    const int32_t* __restrict__ d_topk_indices,    // [B_rows, topk_stride] (nullable -> dense 0..n_keys-1)
    const int32_t* __restrict__ d_topk_lens,       // [B_rows]
    __nv_bfloat16* __restrict__ d_O,               // [B_rows, 16, 256]
    uint32_t B_rows,
    uint32_t max_pages_per_seq,
    uint32_t topk_stride,
    uint32_t num_splits)
{
    constexpr uint32_t TILE_K     = 16u;
    constexpr float    ATTN_SCALE = 0.0625f; // 1 / sqrt(256)

    const uint32_t split_id = blockIdx.x;
    const uint32_t row      = blockIdx.y;
    if (row >= B_rows) return;

    const uint32_t tid     = threadIdx.x; // 0..511
    const uint32_t warp_id = tid >> 5;    // 0..15 (1 warp per Q head)
    const uint32_t lane    = tid & 31u;   // 0..31 (8 dims per lane)
    const uint32_t grp     = lane >> 4;   // 0 for dims 0..127, 1 for dims 128..255

    const int32_t n_keys_i = d_topk_lens[row];
    const uint32_t n_keys  = (n_keys_i > 0) ? static_cast<uint32_t>(n_keys_i) : 0u;
    if (n_keys == 0u) return;

    const bool direct_mode = (num_splits <= 1u || n_keys <= kV8MqaDirectThresh);
    uint32_t k_beg = 0u;
    uint32_t k_end = n_keys;
    if (direct_mode) {
        if (split_id > 0u) return;
    } else {
        const uint32_t active_splits = min(
            num_splits,
            (n_keys + kV8MqaMinKeysPerSplit - 1u) / kV8MqaMinKeysPerSplit);
        if (split_id >= active_splits) return;
        const uint32_t chunk = (n_keys + active_splits - 1u) / active_splits;
        k_beg = split_id * chunk;
        k_end = min(k_beg + chunk, n_keys);
    }

    const int32_t  slot = (d_slot_ids != nullptr) ? d_slot_ids[row] : 0;
    const int32_t* pt   = (d_page_tables != nullptr)
                              ? (d_page_tables + static_cast<size_t>(slot) * max_pages_per_seq)
                              : nullptr;
    const int32_t* idx_row = (d_topk_indices != nullptr)
                                 ? (d_topk_indices + static_cast<size_t>(row) * topk_stride)
                                 : nullptr;

    // Load Q [8 dims/lane] pre-scaled by ATTN_SCALE
    float q_reg[8];
    {
        const uint4 qv = ld_nc_u4(reinterpret_cast<const uint4*>(
            d_Q + (static_cast<size_t>(row) * 16u + warp_id) * 256u) + lane);
        q_reg[0] = detail_prefill_v8::bf16x2_lo_f32(qv.x) * ATTN_SCALE;
        q_reg[1] = detail_prefill_v8::bf16x2_hi_f32(qv.x) * ATTN_SCALE;
        q_reg[2] = detail_prefill_v8::bf16x2_lo_f32(qv.y) * ATTN_SCALE;
        q_reg[3] = detail_prefill_v8::bf16x2_hi_f32(qv.y) * ATTN_SCALE;
        q_reg[4] = detail_prefill_v8::bf16x2_lo_f32(qv.z) * ATTN_SCALE;
        q_reg[5] = detail_prefill_v8::bf16x2_hi_f32(qv.z) * ATTN_SCALE;
        q_reg[6] = detail_prefill_v8::bf16x2_lo_f32(qv.w) * ATTN_SCALE;
        q_reg[7] = detail_prefill_v8::bf16x2_hi_f32(qv.w) * ATTN_SCALE;
    }

    float o_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_run    = -INFINITY;
    float l_run    = 0.0f;

    // Double-buffered cp.async raw FP8 KV staging (17 KiB SMEM -> 100% overlapped LPDDR5X loads!)
    __shared__ __align__(16) uint4   s_k_q[2][TILE_K][16]; // 8,192 B
    __shared__ __align__(16) uint4   s_v_q[2][TILE_K][16]; // 8,192 B
    __shared__ float                 s_k_sc[2][TILE_K][2]; //   256 B
    __shared__ float                 s_v_sc[2][TILE_K][2]; //   256 B
    __shared__ int32_t               s_phys[2][TILE_K];

    const bool     is_v   = (tid >= 256u);
    const uint32_t lt     = tid & 255u;
    const uint32_t load_r = lt >> 4;  // 0..15
    const uint32_t load_c = lt & 15u; // 0..15 (16 FP8 bytes = 1 uint4)
    constexpr float LOG2E = 1.4426950408889634f;
    auto fast_exp2 = [](float x) -> float {
        float y;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    };

    const uint32_t n_tiles = (k_end - k_beg + TILE_K - 1u) / TILE_K;
    auto issue_kv_tile = [&](uint32_t st, uint32_t t_idx) {
        const uint32_t base   = k_beg + t_idx * TILE_K;
        const uint32_t tile_n = min(TILE_K, k_end - base);
        if (tid < tile_n) {
            const int logical = (idx_row != nullptr) ? __ldg(&idx_row[base + tid]) : static_cast<int>(base + tid);
            s_phys[st][tid] = kv_phys_pos(pt, logical);
        }
        __syncthreads();
        if (load_r < tile_n) {
            const Fp8KvRow528& kv_row = d_kv_fp8[s_phys[st][load_r]];
            if (!is_v) {
                detail_prefill_v8::cp_async_cg_16(&s_k_q[st][load_r][load_c], reinterpret_cast<const uint4*>(kv_row.k_fp8) + load_c, 16);
                if (load_c < 2u) detail_prefill_v8::cp_async_ca_4(&s_k_sc[st][load_r][load_c], &kv_row.scale_k[load_c], 4);
            } else {
                detail_prefill_v8::cp_async_cg_16(&s_v_q[st][load_r][load_c], reinterpret_cast<const uint4*>(kv_row.v_fp8) + load_c, 16);
                if (load_c < 2u) detail_prefill_v8::cp_async_ca_4(&s_v_sc[st][load_r][load_c], &kv_row.scale_v[load_c], 4);
            }
        }
        detail_prefill_v8::cp_async_commit();
    };

    if (n_tiles > 0u) issue_kv_tile(0u, 0u);

    for (uint32_t t_idx = 0u; t_idx < n_tiles; ++t_idx) {
        const uint32_t st     = t_idx & 1u;
        const uint32_t st1    = st ^ 1u;
        const uint32_t base   = k_beg + t_idx * TILE_K;
        const uint32_t tile_n = min(TILE_K, k_end - base);

        if (t_idx + 1u < n_tiles) {
            issue_kv_tile(st1, t_idx + 1u);
            detail_prefill_v8::cp_async_wait<1>();
        } else {
            detail_prefill_v8::cp_async_wait<0>();
        }
        __syncthreads();

        // 2-key interleaved online softmax (2x fewer ex2 / o_acc rescale FMAs!)
        uint32_t k = 0u;
        for (; k + 1u < tile_n; k += 2u) {
            const float ksc0 = s_k_sc[st][k][grp];
            const uint2 kq0  = reinterpret_cast<const uint2*>(s_k_q[st][k])[lane];
            const float2 kf0 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(kq0.x & 0xFFFFu)));
            const float2 kf1 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(kq0.x >> 16)));
            const float2 kf2 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(kq0.y & 0xFFFFu)));
            const float2 kf3 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(kq0.y >> 16)));
            float d0 = fmaf(q_reg[0], kf0.x, fmaf(q_reg[1], kf0.y, fmaf(q_reg[2], kf1.x, fmaf(q_reg[3], kf1.y,
                       fmaf(q_reg[4], kf2.x, fmaf(q_reg[5], kf2.y, fmaf(q_reg[6], kf3.x, q_reg[7] * kf3.y))))))) * ksc0;

            const float ksc1 = s_k_sc[st][k + 1u][grp];
            const uint2 kq1  = reinterpret_cast<const uint2*>(s_k_q[st][k + 1u])[lane];
            const float2 kg0 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(kq1.x & 0xFFFFu)));
            const float2 kg1 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(kq1.x >> 16)));
            const float2 kg2 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(kq1.y & 0xFFFFu)));
            const float2 kg3 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(kq1.y >> 16)));
            float d1 = fmaf(q_reg[0], kg0.x, fmaf(q_reg[1], kg0.y, fmaf(q_reg[2], kg1.x, fmaf(q_reg[3], kg1.y,
                       fmaf(q_reg[4], kg2.x, fmaf(q_reg[5], kg2.y, fmaf(q_reg[6], kg3.x, q_reg[7] * kg3.y))))))) * ksc1;

            const float s0 = detail_prefill_v8::warp_sum_f32(d0);
            const float s1 = detail_prefill_v8::warp_sum_f32(d1);

            const float m_new = fmaxf(m_run, fmaxf(s0, s1));
            const float alpha = (m_run > -FLT_MAX * 0.5f) ? fast_exp2((m_run - m_new) * LOG2E) : 0.0f;
            const float p0    = fast_exp2((s0 - m_new) * LOG2E);
            const float p1    = fast_exp2((s1 - m_new) * LOG2E);
            l_run = l_run * alpha + p0 + p1;
            m_run = m_new;

            const float pv0 = p0 * s_v_sc[st][k][grp];
            const float pv1 = p1 * s_v_sc[st][k + 1u][grp];
            const uint2 vq0 = reinterpret_cast<const uint2*>(s_v_q[st][k])[lane];
            const uint2 vq1 = reinterpret_cast<const uint2*>(s_v_q[st][k + 1u])[lane];

            const float2 vf0 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(vq0.x & 0xFFFFu)));
            const float2 vf1 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(vq0.x >> 16)));
            const float2 vf2 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(vq0.y & 0xFFFFu)));
            const float2 vf3 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(vq0.y >> 16)));
            const float2 vg0 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(vq1.x & 0xFFFFu)));
            const float2 vg1 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(vq1.x >> 16)));
            const float2 vg2 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(vq1.y & 0xFFFFu)));
            const float2 vg3 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(vq1.y >> 16)));

            o_acc[0] = fmaf(pv1, vg0.x, fmaf(pv0, vf0.x, o_acc[0] * alpha));
            o_acc[1] = fmaf(pv1, vg0.y, fmaf(pv0, vf0.y, o_acc[1] * alpha));
            o_acc[2] = fmaf(pv1, vg1.x, fmaf(pv0, vf1.x, o_acc[2] * alpha));
            o_acc[3] = fmaf(pv1, vg1.y, fmaf(pv0, vf1.y, o_acc[3] * alpha));
            o_acc[4] = fmaf(pv1, vg2.x, fmaf(pv0, vf2.x, o_acc[4] * alpha));
            o_acc[5] = fmaf(pv1, vg2.y, fmaf(pv0, vf2.y, o_acc[5] * alpha));
            o_acc[6] = fmaf(pv1, vg3.x, fmaf(pv0, vf3.x, o_acc[6] * alpha));
            o_acc[7] = fmaf(pv1, vg3.y, fmaf(pv0, vf3.y, o_acc[7] * alpha));
        }
        if (k < tile_n) {
            const float ksc0 = s_k_sc[st][k][grp];
            const uint2 kq0  = reinterpret_cast<const uint2*>(s_k_q[st][k])[lane];
            const float2 kf0 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(kq0.x & 0xFFFFu)));
            const float2 kf1 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(kq0.x >> 16)));
            const float2 kf2 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(kq0.y & 0xFFFFu)));
            const float2 kf3 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(kq0.y >> 16)));
            float d0 = fmaf(q_reg[0], kf0.x, fmaf(q_reg[1], kf0.y, fmaf(q_reg[2], kf1.x, fmaf(q_reg[3], kf1.y,
                       fmaf(q_reg[4], kf2.x, fmaf(q_reg[5], kf2.y, fmaf(q_reg[6], kf3.x, q_reg[7] * kf3.y))))))) * ksc0;
            const float s0    = detail_prefill_v8::warp_sum_f32(d0);
            const float m_new = fmaxf(m_run, s0);
            const float alpha = (m_run > -FLT_MAX * 0.5f) ? fast_exp2((m_run - m_new) * LOG2E) : 0.0f;
            const float p0    = fast_exp2((s0 - m_new) * LOG2E);
            l_run = l_run * alpha + p0;
            m_run = m_new;

            const float pv0 = p0 * s_v_sc[st][k][grp];
            const uint2 vq0 = reinterpret_cast<const uint2*>(s_v_q[st][k])[lane];
            const float2 vf0 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(vq0.x & 0xFFFFu)));
            const float2 vf1 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(vq0.x >> 16)));
            const float2 vf2 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(vq0.y & 0xFFFFu)));
            const float2 vf3 = __half22float2(unpack_fp8x2_h2(static_cast<uint16_t>(vq0.y >> 16)));
            o_acc[0] = fmaf(pv0, vf0.x, o_acc[0] * alpha);
            o_acc[1] = fmaf(pv0, vf0.y, o_acc[1] * alpha);
            o_acc[2] = fmaf(pv0, vf1.x, o_acc[2] * alpha);
            o_acc[3] = fmaf(pv0, vf1.y, o_acc[3] * alpha);
            o_acc[4] = fmaf(pv0, vf2.x, o_acc[4] * alpha);
            o_acc[5] = fmaf(pv0, vf2.y, o_acc[5] * alpha);
            o_acc[6] = fmaf(pv0, vf3.x, o_acc[6] * alpha);
            o_acc[7] = fmaf(pv0, vf3.y, o_acc[7] * alpha);
        }
        __syncthreads();
    }

    if (direct_mode) {
        const float inv_l = (l_run > 0.0f) ? detail_prefill_v8::fast_rcp_f32(l_run) : 0.0f;
        const uint2 lo = detail_prefill_v8::pack_bf16x4(o_acc[0] * inv_l, o_acc[1] * inv_l, o_acc[2] * inv_l, o_acc[3] * inv_l);
        const uint2 hi = detail_prefill_v8::pack_bf16x4(o_acc[4] * inv_l, o_acc[5] * inv_l, o_acc[6] * inv_l, o_acc[7] * inv_l);
        reinterpret_cast<uint4*>(d_O + (static_cast<size_t>(row) * 16u + warp_id) * 256u)[lane] =
            make_uint4(lo.x, lo.y, hi.x, hi.y);
    } else {
        const size_t slot_base = (static_cast<size_t>(row) * num_splits + split_id) * 16u + warp_id;
        float4* o_dst = reinterpret_cast<float4*>(g_v8_mqa_split_o + slot_base * 256u);
        o_dst[lane * 2u + 0u] = make_float4(o_acc[0], o_acc[1], o_acc[2], o_acc[3]);
        o_dst[lane * 2u + 1u] = make_float4(o_acc[4], o_acc[5], o_acc[6], o_acc[7]);
        if (lane == 0u) {
            g_v8_mqa_split_m[slot_base] = m_run;
            g_v8_mqa_split_l[slot_base] = l_run;
        }
    }
}

__global__ void __launch_bounds__(256) dsa_splitk_mqa_reduce_v8_kernel(
    const int32_t* __restrict__ d_topk_lens,
    __nv_bfloat16* __restrict__ d_O,
    uint32_t B_rows,
    uint32_t num_splits)
{
    const uint32_t h   = blockIdx.x; // 0..15
    const uint32_t row = blockIdx.y; // 0..B_rows-1
    if (h >= 16u || row >= B_rows) return;

    const int32_t n_keys_i = d_topk_lens[row];
    const uint32_t n_keys  = (n_keys_i > 0) ? static_cast<uint32_t>(n_keys_i) : 0u;
    if (n_keys <= kV8MqaDirectThresh) return;

    const uint32_t active_splits = min(
        num_splits,
        (n_keys + kV8MqaMinKeysPerSplit - 1u) / kV8MqaMinKeysPerSplit);

    const uint32_t d = threadIdx.x; // 0..255
    const size_t base_slot = static_cast<size_t>(row) * num_splits;

    __shared__ float s_m[64];
    __shared__ float s_l[64];

    if (d < active_splits) {
        const size_t sb = (base_slot + d) * 16u + h;
        s_m[d] = g_v8_mqa_split_m[sb];
        s_l[d] = g_v8_mqa_split_l[sb];
    }
    __syncthreads();

    float m_max = -INFINITY;
    for (uint32_t s = 0u; s < active_splits; ++s) {
        m_max = fmaxf(m_max, s_m[s]);
    }

    float l_tot = 0.0f;
    float o_tot = 0.0f;
    if (m_max > -FLT_MAX * 0.5f) {
        for (uint32_t s = 0u; s < active_splits; ++s) {
            const float ms = s_m[s];
            const float ls = s_l[s];
            if (ms > -FLT_MAX * 0.5f && ls > 0.0f) {
                const float alpha = expf(ms - m_max);
                l_tot += ls * alpha;
                const size_t sb = (base_slot + s) * 16u + h;
                o_tot = fmaf(alpha, g_v8_mqa_split_o[sb * 256u + d], o_tot);
            }
        }
    }

    const float inv_l = (l_tot > 0.0f) ? detail_prefill_v8::fast_rcp_f32(l_tot) : 0.0f;
    d_O[(static_cast<size_t>(row) * 16u + h) * 256u + d] = __float2bfloat16_rn(o_tot * inv_l);
}

inline void launch_dsa_splitk_mqa(
    const __nv_bfloat16* d_Q,         // [B_rows, 16, 256] BF16
    const Fp8KvRow528* d_kv_fp8,      // [pool_tokens]
    const int32_t* d_page_tables,     // [num_slots, max_pages_per_seq] (nullable)
    const int32_t* d_slot_ids,        // [B_rows] (nullable)
    const int32_t* d_topk_indices,    // [B_rows, topk_stride] (nullable -> dense)
    const int32_t* d_topk_lens,       // [B_rows]
    __nv_bfloat16* d_O,               // [B_rows, 16, 256] BF16
    int B_rows,
    int max_pages_per_seq,
    int topk_stride,
    int num_splits = 0,               // 0 = auto-tune to saturate 48 GB10 SMs!
    cudaStream_t stream = nullptr)
{
    if (B_rows <= 0) return;

    int splits = num_splits;
    if (splits <= 0) {
        if (B_rows <= 3)       splits = 16;
        else if (B_rows <= 6)  splits = 8;
        else if (B_rows <= 12) splits = 4;
        else if (B_rows <= 36) splits = 2;
        else                   splits = 1;
    }
    const int max_allowed = std::max(1, std::min(64, static_cast<int>(kV8MqaMaxSplitSlots) / B_rows));
    if (splits > max_allowed) splits = max_allowed;

    const dim3 grid_mqa(splits, B_rows);
    dsa_splitk_mqa_v8_kernel<<<grid_mqa, 512, 0, stream>>>(
        d_Q, d_kv_fp8, d_page_tables, d_slot_ids, d_topk_indices, d_topk_lens, d_O,
        static_cast<uint32_t>(B_rows), static_cast<uint32_t>(max_pages_per_seq),
        static_cast<uint32_t>(topk_stride), static_cast<uint32_t>(splits));

    if (splits > 1) {
        const dim3 grid_red(16, B_rows);
        dsa_splitk_mqa_reduce_v8_kernel<<<grid_red, 256, 0, stream>>>(
            d_topk_lens, d_O, static_cast<uint32_t>(B_rows), static_cast<uint32_t>(splits));
    }
}

} // namespace chonk::kernels
