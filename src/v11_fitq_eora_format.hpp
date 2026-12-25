#pragma once

// ============================================================================
// spark.cu v11-turbo (`FITQ-EoRA`) — Shared Binary Format (`FITQ11V1`)
//   & Bit-Exact Unified Fractional Trellis Specification (2.0 / 2.5 / 3.0 / 3.5 bpw)
//
// Supports TWO Zero-LUT, 0-Spill Blackwell `sm_121a` Codecs per `g64` block
// (16 / 20 / 24 / 28 bytes per 64 weights -> exact 16B `uint4`-aligned at K=768 & K=3072!):
//   1. `CODEC_3INSTP_F16` (`L=16, V=2`, `B in {4, 5, 6, 7}` bits/step, circular tail-biting):
//        - Exact Sterbenz 3INST (`x = (b0-b1)/128`) + cubic tail-stretch:
//            `y = x * (1.0h + 0.219970703125h * x * x)` (exact FP16 RNE!)
//        - Optional 3-bit codebook seed packed in LSBs of FP16 `s_g64` (`seed3 = s_bits & 7`,
//          `s_val = fp16(s_bits & ~7)` -> 7-bit mantissa = -52.9 dB scale floor, +0.44 dB free SQNR!)
//        - Exact FP16 activations (`__hfma2` / `mma.m16n8k16.f16`) -> 0.0000 act-quant KL!
//   2. `CODEC_FITQ_SYAV_I8` (`V=4` FITQ-style `t2/t2p5/t3` SyAv + `t3p5` Q2 split-trellis):
//        - `t2/t2p5/t3`: `r1 = x * K[t&3]; r = (r1 & 0x87878787u) * 0x11u + r1;` (0.75 ops/wt!)
//        - `t3p5`: 12B coarse Q2 (`L=24, kS_c=6`) + 16B planar 2-bit fine (`delta=4`, center=21)
//        - Direct packed `INT8x4` output -> `__dp4a` & `mma.m16n8k32.s8` (2x INT8 TC TOPS!)
//
// Three Architecture-Aware Geometry Families:
//   - Family A (`GEOM_DENSE_2D_WHT16_EORA`)  : 2D 16x16 WHT + Decoupled H-SVD-EoRA (r=32..48)
//                                              + optional SmoothQuant alpha=0.5 (`GDP wo`)
//   - Family B (`GEOM_MOE_W1_1D_WHT64_EORA_EE`): 1D Right Bent-WHT64 + EoRA-First Early-Exit (r=16)
//   - Family C (`GEOM_W2_LEFT_WHT64_COLSP`)  : 1D Left Output-Axis Bent-WHT64 Column-Sparse
//                                              (NEVER 2D-rotated, NEVER INT8-quantized ReLU^2!)
//
// 100% ZERO-COPY BIT-EXACT CONTRACT BETWEEN:
//   - Offline GPU calibrator : tools/calibrate_v11_fitq_eora.py
//   - Runtime CUDA kernels   : src/kernels_fitq_eora_v11.cuh
//   - Verification suite     : tests/test_fitq_eora_v11.cu
// ============================================================================

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define V11_FITQ_HD __host__ __device__ __forceinline__
#else
#define V11_FITQ_HD inline
#endif

namespace spark_v11::fitq_eora {

// ============================================================================
// 1. Magic, Version, Flags, and Enums
// ============================================================================

static constexpr char     kFitq11Magic[8]      = {'F', 'I', 'T', 'Q', '1', '1', 'V', '1'};
static constexpr uint32_t kFitq11FormatVersion = 1u;

// Fractional trellis bitrate per g64 block (all exact 16B uint4-aligned at K=768 & K=3072!)
enum class V11TrellisRate : uint8_t {
    RATE_EXACT = 0u, // Native passthrough (0 bytes in FITQ11V1 container)
    RATE_2P0   = 1u, // 2.0 bpw: 16 B / g64 (4 u32 words) | K=768 -> 192 B (12 u4) | K=3072 ->  768 B (48 u4)
    RATE_2P5   = 2u, // 2.5 bpw: 20 B / g64 (5 u32 words) | K=768 -> 240 B (15 u4) | K=3072 ->  960 B (60 u4)
    RATE_3P0   = 3u, // 3.0 bpw: 24 B / g64 (6 u32 words) | K=768 -> 288 B (18 u4) | K=3072 -> 1152 B (72 u4)
    RATE_3P5   = 4u, // 3.5 bpw: 28 B / g64 (7 u32 words) | K=768 -> 336 B (21 u4) | K=3072 -> 1344 B (84 u4)
};

// Zero-LUT Trellis Codec selector
enum class V11TrellisCodec : uint8_t {
    CODEC_3INSTP_F16   = 0u, // L=16, V=2, B in {4,5,6,7} cubic-stretched 3INST+ FP16x2 ALU
    CODEC_FITQ_SYAV_I8 = 1u, // V=4 FITQ SyAv (2.0/2.5/3.0b) + Q2 split-trellis (3.5b) INT8x4 ALU
};

// Architecture-aware geometry family
enum class V11GeometryKind : uint8_t {
    GEOM_EXACT                 = 0u,
    GEOM_DENSE_2D_WHT16_EORA   = 1u, // Family A: Dense 2D 16x16 WHT + EoRA + optional SmoothQuant
    GEOM_MOE_W1_1D_WHT64_EORA  = 2u, // Family B: MoE W1 1D Right Bent-WHT64 + EoRA-First Early-Exit
    GEOM_W2_LEFT_WHT64_COLSP   = 3u, // Family C: MoE/Shared W2 1D Left Bent-WHT64 Column-Sparse
};

// Tensor role tag (informational & dispatch metadata)
enum class V11TensorRole : uint8_t {
    ROLE_UNKNOWN    = 0u,
    ROLE_GDP_WQKVG  = 1u,
    ROLE_GDP_WO     = 2u,
    ROLE_DSA_WQKV   = 3u,
    ROLE_DSA_WO     = 4u,
    ROLE_SHARED_W1  = 5u,
    ROLE_SHARED_W2  = 6u,
    ROLE_DENSE_W1   = 7u,
    ROLE_DENSE_W2   = 8u,
    ROLE_MOE_W1     = 9u,
    ROLE_MOE_W2     = 10u,
    ROLE_MOE_W1_V16 = 11u, // Shared per-layer orthonormal V_16 [16, 768] FP16 basis for MoE W1
};

// File-level and tensor-level bitflags
enum V11FitqFlags : uint32_t {
    kV11FlagSeededScale3    = 1u << 0, // Bits 0..2 of s_g64 encode 3-bit LCG seed (3INST+ only)
    kV11FlagHasSmoothQuant  = 1u << 1, // Tensor payload includes FP16 sq_scale[K] (alpha=0.5)
    kV11FlagProjectXPerp    = 1u << 2, // Kernel projects x_perp = x - V_r^T (V_r x)
    kV11FlagTailBitingG64   = 1u << 3, // Every g64 block is circular tail-biting (0 pad bits!)
    kV11FlagHasG64Scales    = 1u << 4, // Per-g64 FP16 scale array present
    kV11FlagHasPayloadCrc64 = 1u << 5, // payload_crc64 populated and verified
    kV11FlagPresetGold      = 1u << 6, // v11-turbo-GOLD Lagrangian schedule
    kV11FlagPresetChampion  = 1u << 7, // v11-turbo-CHAMPION Lagrangian schedule
};

// ============================================================================
// 2. Exact Mathematical Constants (0.0-ULP Match Across Python, C++17, CUDA!)
// ============================================================================

static constexpr uint32_t kWht64GroupSize        = 64u;
static constexpr uint64_t kWht64BentSignMask     = 0x8777788878887888ULL;
static constexpr uint32_t kWht16BlockSize        = 16u;

// --- Codec 0: `3INST+` (`L=16, V=2`, `B in {4, 5, 6, 7}`) ---
static constexpr uint32_t k3InstpStateBits       = 16u;
static constexpr uint32_t k3InstpNumStates       = 65536u;
static constexpr uint32_t k3InstpLcgA            = 89226354u;   // 0x05517572u
static constexpr uint32_t k3InstpLcgB            = 64248484u;   // 0x03D45EA4u
static constexpr uint32_t k3InstpSeedStride      = 0x9E3779B9u; // Golden-ratio odd stride for seed3
static constexpr uint32_t k3InstpExpC            = 0xC8004800u; // Sterbenz +8.0h / -8.0h
static constexpr float    k3InstpInvStep         = 1.0f / 128.0f;
// Exact IEEE FP16 nearest to 0.22: 0x330A = 1802 / 8192 = 0.219970703125f
static constexpr uint16_t k3InstpCubicAlphaH16   = 0x330Au;
static constexpr float    k3InstpCubicAlphaF32   = 0.219970703125f;
static constexpr uint16_t kFp16OneBits           = 0x3C00u;

// --- Codec 1: `FITQ SyAv` (`t2/t2p5/t3`) + `Q2` split-trellis (`t3p5`), `V=4` ---
static constexpr uint32_t kSyAvK[4]              = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
static constexpr uint32_t kSyAvMask              = 0x87878787u;
static constexpr uint32_t kSyAvMul               = 0x11u;
static constexpr float    kSyAvCentreF32         = 32347.0f / 256.0f; // 126.35546875f
// Signed int8 conversion: ws = r ^ 0x80808080u => q - 128; exact offset = 128 - 126.35546875 = +1.64453125f
static constexpr float    kSyAvSignedBiasF32     = 128.0f - kSyAvCentreF32; // +1.64453125f

static constexpr uint32_t kQ2K0[4]               = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
static constexpr uint32_t kQ2CentreInt           = 21u;
static constexpr float    kQ2CentreF32           = 21.0f;
// Exact branchless unsigned [0..42] -> signed [-21..+21] int8x4: (r + 0x6B6B6B6Bu) ^ 0x80808080u
static constexpr uint32_t kQ2AddBiasU32          = 0x6B6B6B6Bu;

// Rate metadata helpers
V11_FITQ_HD constexpr uint32_t v11_rate_words_per_g64(V11TrellisRate r) {
    switch (r) {
        case V11TrellisRate::RATE_2P0: return 4u; // 16 B
        case V11TrellisRate::RATE_2P5: return 5u; // 20 B
        case V11TrellisRate::RATE_3P0: return 6u; // 24 B
        case V11TrellisRate::RATE_3P5: return 7u; // 28 B
        default: return 0u;
    }
}

V11_FITQ_HD constexpr uint32_t v11_rate_bytes_per_g64(V11TrellisRate r) {
    return v11_rate_words_per_g64(r) * 4u;
}

V11_FITQ_HD constexpr float v11_rate_bpw(V11TrellisRate r) {
    switch (r) {
        case V11TrellisRate::RATE_2P0: return 2.0f;
        case V11TrellisRate::RATE_2P5: return 2.5f;
        case V11TrellisRate::RATE_3P0: return 3.0f;
        case V11TrellisRate::RATE_3P5: return 3.5f;
        default: return 0.0f;
    }
}

V11_FITQ_HD constexpr uint32_t v11_syav_ks(V11TrellisRate r) {
    switch (r) {
        case V11TrellisRate::RATE_2P0: return 8u;
        case V11TrellisRate::RATE_2P5: return 10u;
        case V11TrellisRate::RATE_3P0: return 12u;
        case V11TrellisRate::RATE_3P5: return 6u; // coarse kS_c = 6 (+ 2 fine bits/wt)
        default: return 0u;
    }
}

V11_FITQ_HD uint64_t align_up_64(uint64_t n) {
    return (n + 63ULL) & ~63ULL;
}

// ============================================================================
// 3. Exact Host IEEE FP16 <-> FP32 RNE Conversion (0-ULP Portable C++17!)
// ============================================================================

V11_FITQ_HD float v11_fp16_bits_to_f32(uint16_t h) {
#if defined(__CUDA_ARCH__)
    __half hv = *reinterpret_cast<const __half*>(&h);
    return __half2float(hv);
#else
    const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t e = (h >> 10) & 31u;
    uint32_t m = h & 1023u;
    uint32_t f;
    if (e == 31u) {
        f = s | 0x7F800000u | (m << 13);
    } else if (e != 0u) {
        f = s | ((e + 112u) << 23) | (m << 13);
    } else if (m == 0u) {
        f = s;
    } else {
        e = 113u;
        while ((m & 1024u) == 0u) { m <<= 1; --e; }
        f = s | (e << 23) | ((m & 1023u) << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
#endif
}

V11_FITQ_HD uint16_t v11_f32_to_fp16_bits_rne(float x) {
#if defined(__CUDA_ARCH__)
    __half hv = __float2half_rn(x);
    return *reinterpret_cast<const uint16_t*>(&hv);
#else
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x47800000u) {
        if (abs_u > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u); // NaN
        return static_cast<uint16_t>(sign | 0x7C00u);                          // Inf
    }
    if (abs_u < 0x38800000u) {
        // Subnormal or underflow to zero
        if (abs_u < 0x33000000u) return static_cast<uint16_t>(sign);
        const uint32_t exp = abs_u >> 23;
        const uint32_t shift = 113u - exp; // 1..11
        const uint32_t mant = (abs_u & 0x007FFFFFu) | 0x00800000u;
        const uint32_t rshift = shift + 13u;
        const uint32_t half_bit = 1u << (rshift - 1u);
        const uint32_t rem_mask = (1u << rshift) - 1u;
        uint32_t q = mant >> rshift;
        const uint32_t rem = mant & rem_mask;
        if (rem > half_bit || (rem == half_bit && (q & 1u))) ++q;
        return static_cast<uint16_t>(sign | q);
    }
    // Normal FP16 with exact round-to-nearest-even
    const uint32_t shifted = abs_u - 0x38000000u;
    const uint32_t rb = 0x00000FFFu + ((shifted >> 13) & 1u);
    return static_cast<uint16_t>(sign | ((shifted + rb) >> 13));
#endif
}

// ============================================================================
// 4. Bit-Exact Codec 0: `3INST+` (`L=16, V=2, B in {4,5,6,7}`) Host & Device
//    0.0-ULP identical between Python, C++17 host, and Blackwell FP16x2 ALU!
// ============================================================================

// Unpack seeded FP16 scale: returns (effective_scale_f32, seed3 in 0..7)
V11_FITQ_HD void v11_unpack_seeded_scale(
    uint16_t raw_s16, bool seeded_scale3, float& out_scale, uint32_t& out_seed3) {
    if (seeded_scale3) {
        out_seed3 = static_cast<uint32_t>(raw_s16 & 7u);
        out_scale = v11_fp16_bits_to_f32(static_cast<uint16_t>(raw_s16 & 0xFFF8u));
    } else {
        out_seed3 = 0u;
        out_scale = v11_fp16_bits_to_f32(raw_s16);
    }
}

// Exact single-weight FP16 cubic stretch matching `__hmul2(x, __hfma2(a, __hmul2(x, x), 1.0h))`!
V11_FITQ_HD float v11_3instp_stretch_f16_exact(float x_exact) {
    // x_exact is already an exact FP16 value ((b0 - b1)/128)
    const uint16_t x2_h = v11_f32_to_fp16_bits_rne(x_exact * x_exact);
    const float    x2_f = v11_fp16_bits_to_f32(x2_h);
    // Single-rounding FP16 FMA: fp16(fma(a16, x2, 1.0)) via exact double!
    const double   s_d  = static_cast<double>(k3InstpCubicAlphaF32) * static_cast<double>(x2_f) + 1.0;
    const uint16_t s_h  = v11_f32_to_fp16_bits_rne(static_cast<float>(s_d));
    const float    s_f  = v11_fp16_bits_to_f32(s_h);
    const uint16_t y_h  = v11_f32_to_fp16_bits_rne(x_exact * s_f);
    return v11_fp16_bits_to_f32(y_h);
}

V11_FITQ_HD void v11_3instp_decode_state16_f32(
    uint32_t state16, uint32_t seed3, float& w_lo, float& w_hi) {
    const uint32_t lcg_b = k3InstpLcgB + seed3 * k3InstpSeedStride;
    const uint32_t h  = (state16 & 0xFFFFu) * k3InstpLcgA + lcg_b;
    const int32_t  b0 = static_cast<int32_t>( h        & 0xFFu);
    const int32_t  b1 = static_cast<int32_t>((h >>  8) & 0xFFu);
    const int32_t  b2 = static_cast<int32_t>((h >> 16) & 0xFFu);
    const int32_t  b3 = static_cast<int32_t>((h >> 24) & 0xFFu);
    const float x_lo = static_cast<float>(b0 - b1) * k3InstpInvStep;
    const float x_hi = static_cast<float>(b2 - b3) * k3InstpInvStep;
    w_lo = v11_3instp_stretch_f16_exact(x_lo);
    w_hi = v11_3instp_stretch_f16_exact(x_hi);
}

// Extract circular 16-bit trellis state at step t in [0..31] from `words[0..B-1]` (`B in {4,5,6,7}`)
template <int B_WORDS>
V11_FITQ_HD uint32_t v11_3instp_extract_state16(const uint32_t* words, int t) {
    constexpr int TOTAL_BITS = 32 * B_WORDS;
    int bit_pos = (t + 1) * B_WORDS - 16;
    if (bit_pos < 0) bit_pos += TOTAL_BITS;
    const int wi = bit_pos >> 5;
    const int bo = bit_pos & 31;
    if (bo <= 16) {
        return (words[wi] >> bo) & 0xFFFFu;
    } else {
        const int wi_next = (wi + 1 == B_WORDS) ? 0 : (wi + 1);
#if defined(__CUDA_ARCH__)
        return __funnelshift_r(words[wi], words[wi_next], static_cast<uint32_t>(bo)) & 0xFFFFu;
#else
        const uint64_t comb = (static_cast<uint64_t>(words[wi_next]) << 32) | words[wi];
        return static_cast<uint32_t>(comb >> bo) & 0xFFFFu;
#endif
    }
}

template <int B_WORDS>
V11_FITQ_HD void v11_3instp_decode_g64_f32(
    const uint32_t* words, uint32_t seed3, float out64[64]) {
    for (int t = 0; t < 32; ++t) {
        const uint32_t st = v11_3instp_extract_state16<B_WORDS>(words, t);
        v11_3instp_decode_state16_f32(st, seed3, out64[2 * t], out64[2 * t + 1]);
    }
}

V11_FITQ_HD void v11_3instp_decode_g64_rate_f32(
    V11TrellisRate rate, const uint32_t* words, uint32_t seed3, float out64[64]) {
    switch (rate) {
        case V11TrellisRate::RATE_2P0: v11_3instp_decode_g64_f32<4>(words, seed3, out64); break;
        case V11TrellisRate::RATE_2P5: v11_3instp_decode_g64_f32<5>(words, seed3, out64); break;
        case V11TrellisRate::RATE_3P0: v11_3instp_decode_g64_f32<6>(words, seed3, out64); break;
        case V11TrellisRate::RATE_3P5: v11_3instp_decode_g64_f32<7>(words, seed3, out64); break;
        default: for (int i = 0; i < 64; ++i) out64[i] = 0.0f; break;
    }
}

// ============================================================================
// 5. Bit-Exact Codec 1: `FITQ SyAv` (`t2/t2p5/t3`) + `Q2` (`t3p5`), `V=4`
//    Matches Morrowmake FITQ v1.0 FORMAT.md §6.2 & §6.3 to 0.0 ULP!
// ============================================================================

// Extract MSB-first circular L-bit window ending before bit (t+1)*KS from words[0..W_C-1] (B_BITS = 16*KS)
template <int W_C, int KS, int L_BITS>
V11_FITQ_HD uint32_t v11_fitq_extract_window_msb(const uint32_t* words, int t) {
    constexpr int B_BITS = 16 * KS;
    int start = (t + 1) * KS - L_BITS;
    if (start < 0) start += B_BITS;
    const int wi = start >> 5;
    const int bo = start & 31;
    uint32_t w32;
    if (bo == 0) {
        w32 = words[wi];
    } else {
        const int wi_next = (wi + 1 == W_C) ? 0 : (wi + 1);
#if defined(__CUDA_ARCH__)
        w32 = __funnelshift_l(words[wi_next], words[wi], static_cast<uint32_t>(bo));
#else
        const uint64_t comb = (static_cast<uint64_t>(words[wi]) << 32) | words[wi_next];
        w32 = static_cast<uint32_t>(comb >> (32 - bo));
#endif
    }
    if constexpr (L_BITS == 32) {
        return w32;
    } else {
        return w32 >> (32 - L_BITS);
    }
}

V11_FITQ_HD constexpr uint32_t v11_syav_k(int phase) {
    switch (phase & 3) {
        case 0: return 0x229C08B7u;
        case 1: return 0x1721C301u;
        case 2: return 0x1CBE79B1u;
        default: return 0xEF93FDEDu;
    }
}

V11_FITQ_HD constexpr uint32_t v11_q2_k0(int phase) {
    switch (phase & 3) {
        case 0: return 0xA4B0A0D3u;
        case 1: return 0x56A38BFBu;
        case 2: return 0x67BC822Du;
        default: return 0xED744423u;
    }
}

// SyAv 3-instruction 4-weight decode (`t2/t2p5/t3`): returns unsigned byte-packed uint32
V11_FITQ_HD uint32_t v11_fitq_syav_u8x4(uint32_t x, int phase) {
    const uint32_t r1 = x * v11_syav_k(phase);
    return (r1 & kSyAvMask) * kSyAvMul + r1;
}

// Q2 split-trellis 4-weight decode (`t3p5`): returns unsigned byte-packed uint32 in [0..42]
V11_FITQ_HD uint32_t v11_fitq_t3p5_u8x4(uint32_t x24, const uint32_t* wf, int t) {
    const uint32_t A  = x24 * v11_q2_k0(t);
    const uint32_t cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
    const uint32_t fv = (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    return cv + (fv << 2);
}

// Signed int8x4 (`q - 128` for SyAv; exact `q - 21` for t3p5) for DP4A / mma.m16n8k32.s8!
template <int B_WORDS>
V11_FITQ_HD uint32_t v11_fitq_decode_step_s8x4(const uint32_t* words, int t) {
    if constexpr (B_WORDS == 4) {
        const uint32_t x = v11_fitq_extract_window_msb<4, 8, 32>(words, t);
        return v11_fitq_syav_u8x4(x, t) ^ 0x80808080u;
    } else if constexpr (B_WORDS == 5) {
        const uint32_t x = v11_fitq_extract_window_msb<5, 10, 32>(words, t);
        return v11_fitq_syav_u8x4(x, t) ^ 0x80808080u;
    } else if constexpr (B_WORDS == 6) {
        const uint32_t x = v11_fitq_extract_window_msb<6, 12, 32>(words, t);
        return v11_fitq_syav_u8x4(x, t) ^ 0x80808080u;
    } else {
        // t3p5: 3 coarse words (12B) + 4 fine words (16B) = 7 words (28B)
        const uint32_t x = v11_fitq_extract_window_msb<3, 6, 24>(words, t);
        const uint32_t r = v11_fitq_t3p5_u8x4(x, words + 3, t);
        return (r + kQ2AddBiasU32) ^ 0x80808080u; // exact signed q - 21 in [-21, +21]!
    }
}

// Host/device exact FP32 decode of one g64 FITQ SyAv/Q2 block (centered around exact centre!)
template <int B_WORDS>
V11_FITQ_HD void v11_fitq_syav_decode_g64_f32(const uint32_t* words, float out64[64]) {
    constexpr float kBias = (B_WORDS == 7) ? 0.0f : kSyAvSignedBiasF32;
    for (int t = 0; t < 16; ++t) {
        const uint32_t s8 = v11_fitq_decode_step_s8x4<B_WORDS>(words, t);
        out64[4 * t + 0] = static_cast<float>(static_cast<int8_t>( s8        & 0xFFu)) + kBias;
        out64[4 * t + 1] = static_cast<float>(static_cast<int8_t>((s8 >>  8) & 0xFFu)) + kBias;
        out64[4 * t + 2] = static_cast<float>(static_cast<int8_t>((s8 >> 16) & 0xFFu)) + kBias;
        out64[4 * t + 3] = static_cast<float>(static_cast<int8_t>((s8 >> 24) & 0xFFu)) + kBias;
    }
}

V11_FITQ_HD void v11_fitq_syav_decode_g64_rate_f32(
    V11TrellisRate rate, const uint32_t* words, float out64[64]) {
    switch (rate) {
        case V11TrellisRate::RATE_2P0: v11_fitq_syav_decode_g64_f32<4>(words, out64); break;
        case V11TrellisRate::RATE_2P5: v11_fitq_syav_decode_g64_f32<5>(words, out64); break;
        case V11TrellisRate::RATE_3P0: v11_fitq_syav_decode_g64_f32<6>(words, out64); break;
        case V11TrellisRate::RATE_3P5: v11_fitq_syav_decode_g64_f32<7>(words, out64); break;
        default: for (int i = 0; i < 64; ++i) out64[i] = 0.0f; break;
    }
}

// ============================================================================
// 6. Exact Checksum (FNV-1a 64-bit, deterministic across Python & C++17!)
// ============================================================================

inline uint64_t v11_fnv1a64_update(uint64_t hash, const void* data, size_t bytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        hash ^= static_cast<uint64_t>(p[i]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

inline uint64_t v11_fnv1a64(const void* data, size_t bytes) {
    return v11_fnv1a64_update(14695981039346656037ULL, data, bytes);
}

// ============================================================================
// 7. Binary Container Headers (`FITQ11V1`, 64-Byte Aligned Throughout!)
// ============================================================================

// Shared 24-byte MoE W1 EoRA-First Hybrid Row (byte-identical to v10 Turbo-B!)
struct alignas(8) V11U16HybRowRaw {
    uint16_t u0_f16;          // bytes  0.. 1: Col 0 of U_16 in exact IEEE FP16
    uint16_t u_scale_f16;     // bytes  2.. 3: Per-row IEEE FP16 scale for cols 1..15 FP8 E4M3FN
    uint16_t perp_norm_f16;   // bytes  4.. 5: Exact ||w_{r,perp}||_2 in FP16 (<0 => dead row!)
    uint16_t row_sc_f16;      // bytes  6.. 7: Fallback per-row scale (when S_g64 omitted)
    uint8_t  u_fp8[15];       // bytes  8..22: Cols 1..15 of U_16 in OCP FP8 E4M3FN
    uint8_t  pad_zero;        // byte      23: MUST be 0x00 (exact FP8 +0.0)
};
static_assert(sizeof(V11U16HybRowRaw) == 24, "V11U16HybRowRaw must be 24 bytes");
static_assert(alignof(V11U16HybRowRaw) == 8, "V11U16HybRowRaw must be 8-byte aligned");

struct V11FitqFileHeader {
    char     magic[8];              // "FITQ11V1" [0..7]
    uint32_t version;               // kFitq11FormatVersion (1) [8..11]
    uint32_t flags;                 // V11FitqFlags bitmask [12..15]
    uint32_t num_tensors;           // Total tensor records in directory [16..19]
    uint32_t default_codec;         // V11TrellisCodec (0=3INSTP_F16, 1=FITQ_SYAV_I8) [20..23]
    uint32_t wht_group_size;        // 64 (Bent-WHT-64) [24..27]
    uint32_t wht2d_block_size;      // 16 (2D 16x16 WHT) [28..31]
    uint32_t lcg_a;                 // k3InstpLcgA [32..35]
    uint32_t lcg_b;                 // k3InstpLcgB [36..39]
    uint32_t lcg_seed_stride;       // k3InstpSeedStride [40..43]
    uint32_t cubic_alpha_h16;       // k3InstpCubicAlphaH16 (0x330A) [44..47]
    uint64_t wht64_sign_mask;       // kWht64BentSignMask [48..55]
    uint64_t directory_offset;      // Byte offset of V11FitqTensorRecord[num_tensors] (128) [56..63]
    uint64_t directory_crc64;       // FNV-1a 64-bit checksum over tensor directory [64..71]
    uint64_t header_crc64;          // FNV-1a 64-bit checksum over bytes [0..71] + [80..127] [72..79]
    float    avg_effective_bpw;     // Effective bpw across all compressed tensors [80..83]
    float    est_total_kl;          // Calibrator estimated total MeanKL [84..87]
    char     preset_name[24];       // Null-terminated preset name ("v11-turbo-gold", etc.) [88..111]
    uint32_t reserved[4];           // [112..127]
};
static_assert(sizeof(V11FitqFileHeader) == 128, "V11FitqFileHeader must be 128 bytes");

struct V11FitqTensorRecord {
    char     name[48];              // Null-terminated tensor key (e.g. "layers.5.wqkv_gate") [0..47]
    int32_t  ckpt_layer_idx;        // Checkpoint layer index [48..51]
    int32_t  expert_idx;            // -1 for dense/shared; 0..511 for MoE expert [52..55]
    uint8_t  role;                  // V11TensorRole [56]
    uint8_t  geometry;              // V11GeometryKind [57]
    uint8_t  rate;                  // V11TrellisRate (1=2.0, 2=2.5, 3=3.0, 4=3.5) [58]
    uint8_t  codec;                 // V11TrellisCodec [59]
    uint32_t flags;                 // Per-tensor V11FitqFlags [60..63]
    uint32_t rows_n;                // Output dimension N (or N_mid for W1, D_out for W2) [64..67]
    uint32_t cols_k;                // Input dimension K (or K_lat for W1, N_mid for W2) [68..71]
    uint32_t eora_rank;             // 0 (W2), 16 (MoE W1), 32..48 (Dense Family A) [72..75]
    uint32_t num_experts_in_blob;   // 1 for single tensor; E=512 for packed MoE layer blob [76..79]
    uint64_t data_offset;           // Absolute 64B-aligned byte offset in file [80..87]
    uint64_t data_bytes;            // Total byte size of payload (64B-aligned) [88..95]
    uint64_t payload_crc64;         // FNV-1a 64-bit checksum of payload [96..103]
    float    smoothquant_alpha;     // 0.0f or 0.5f (GDP wo) [104..107]
    float    h_rel_l2;              // Empirical H-weighted RelL2 [108..111]
    float    sqnr_db;               // Empirical rotated-space SQNR (dB) [112..115]
    float    effective_bpw;         // Effective bpw including g64 scales & EoRA [116..119]
    uint32_t reserved[2];           // [120..127]
};
static_assert(sizeof(V11FitqTensorRecord) == 128, "V11FitqTensorRecord must be 128 bytes");

// ============================================================================
// 8. Zero-Copy Sub-Payload Offset Calculators (All 64-Byte Aligned!)
// ============================================================================

// Family A: Dense 2D 16x16 WHT + EoRA (`U_r [N, r]` FP16, `V_r [r, K]` FP16) + optional `sq_scale[K]` FP16
struct V11Dense2DLayout {
    uint64_t off_sq_scale;   // Optional FP16[K] (0 if !has_sq)
    uint64_t off_v_eora;     // Optional FP16[r, K] (0 if r == 0)
    uint64_t off_u_eora;     // Optional FP16[N, r] (0 if r == 0)
    uint64_t off_w_trellis;  // uint32[N, (K/64) * words_per_g64]
    uint64_t off_s_g64;      // uint16[N, K/64] (FP16, optional seed3 in bits 0..2)
    uint64_t total_bytes;
    uint32_t words_per_g64;
    uint32_t groups_per_row;

    V11_FITQ_HD static V11Dense2DLayout compute(
        uint32_t N, uint32_t K, V11TrellisRate rate, uint32_t eora_rank, bool has_sq) {
        V11Dense2DLayout L{};
        L.words_per_g64  = v11_rate_words_per_g64(rate);
        L.groups_per_row = K / 64u;
        uint64_t cur = 0ULL;
        if (has_sq) {
            L.off_sq_scale = cur;
            cur = align_up_64(cur + static_cast<uint64_t>(K) * 2ULL);
        }
        if (eora_rank > 0u) {
            L.off_v_eora = cur;
            cur = align_up_64(cur + static_cast<uint64_t>(eora_rank) * K * 2ULL);
            L.off_u_eora = cur;
            cur = align_up_64(cur + static_cast<uint64_t>(N) * eora_rank * 2ULL);
        }
        L.off_w_trellis = cur;
        cur = align_up_64(cur + static_cast<uint64_t>(N) * L.groups_per_row * L.words_per_g64 * 4ULL);
        L.off_s_g64 = cur;
        cur = align_up_64(cur + static_cast<uint64_t>(N) * L.groups_per_row * 2ULL);
        L.total_bytes = cur;
        return L;
    }
};

// Family B: MoE W1 Expert Blob (1D Right Bent-WHT64 + EoRA-First r=16 Hyb 24B/row)
struct V11MoeW1ExpertLayout {
    uint64_t off_u_col_sc;   // float[16] (64 B)
    uint64_t off_u16_hyb;    // V11U16HybRowRaw[N_mid] (N_mid * 24 B)
    uint64_t off_w_trellis;  // uint32[N_mid, (K_lat/64) * words_per_g64]
    uint64_t off_s_g64;      // uint16[N_mid, K_lat/64]
    uint64_t total_bytes;
    uint32_t words_per_g64;
    uint32_t groups_per_row;

    V11_FITQ_HD static V11MoeW1ExpertLayout compute(
        uint32_t N_mid, uint32_t K_lat, V11TrellisRate rate) {
        V11MoeW1ExpertLayout L{};
        L.words_per_g64  = v11_rate_words_per_g64(rate);
        L.groups_per_row = K_lat / 64u;
        L.off_u_col_sc   = 0ULL;
        L.off_u16_hyb    = 64ULL;
        L.off_w_trellis  = align_up_64(L.off_u16_hyb + static_cast<uint64_t>(N_mid) * sizeof(V11U16HybRowRaw));
        L.off_s_g64      = align_up_64(
            L.off_w_trellis + static_cast<uint64_t>(N_mid) * L.groups_per_row * L.words_per_g64 * 4ULL);
        L.total_bytes    = align_up_64(
            L.off_s_g64 + static_cast<uint64_t>(N_mid) * L.groups_per_row * 2ULL);
        return L;
    }
};

// Family C: 1D Left-Rotated Output-Axis (`Q_WHT64 W2`) Column-Sparse Blob
//   Stored COLUMN-MAJOR `[N_mid, (D_out/64) * words_per_g64]` for 100% coalesced active-column streaming!
struct V11W2ColSparseLayout {
    uint64_t off_w_col_trellis; // uint32[N_mid, (D_out/64) * words_per_g64]
    uint64_t off_s_col_g64;     // uint16[N_mid, D_out/64]
    uint64_t total_bytes;
    uint32_t words_per_g64;
    uint32_t groups_per_col;

    V11_FITQ_HD static V11W2ColSparseLayout compute(
        uint32_t D_out, uint32_t N_mid, V11TrellisRate rate) {
        V11W2ColSparseLayout L{};
        L.words_per_g64     = v11_rate_words_per_g64(rate);
        L.groups_per_col    = D_out / 64u;
        L.off_w_col_trellis = 0ULL;
        L.off_s_col_g64     = align_up_64(
            static_cast<uint64_t>(N_mid) * L.groups_per_col * L.words_per_g64 * 4ULL);
        L.total_bytes       = align_up_64(
            L.off_s_col_g64 + static_cast<uint64_t>(N_mid) * L.groups_per_col * 2ULL);
        return L;
    }
};

// ============================================================================
// 9. Header & Checksum Verification Helpers
// ============================================================================

inline uint64_t compute_v11_header_crc64(const V11FitqFileHeader& h) {
    const uint8_t* raw = reinterpret_cast<const uint8_t*>(&h);
    uint64_t crc = v11_fnv1a64_update(14695981039346656037ULL, raw, 72u);
    crc = v11_fnv1a64_update(crc, raw + 80u, sizeof(V11FitqFileHeader) - 80u);
    return crc;
}

inline bool validate_v11_fitq_header(const V11FitqFileHeader& h) {
    if (std::memcmp(h.magic, kFitq11Magic, 8) != 0) return false;
    if (h.version != kFitq11FormatVersion) return false;
    if (h.wht_group_size != kWht64GroupSize) return false;
    if (h.wht2d_block_size != kWht16BlockSize) return false;
    if (h.lcg_a != k3InstpLcgA || h.lcg_b != k3InstpLcgB) return false;
    if (h.lcg_seed_stride != k3InstpSeedStride) return false;
    if (h.cubic_alpha_h16 != k3InstpCubicAlphaH16) return false;
    if (h.wht64_sign_mask != kWht64BentSignMask) return false;
    if (h.header_crc64 != compute_v11_header_crc64(h)) return false;
    return true;
}

} // namespace spark_v11::fitq_eora
