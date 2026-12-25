#pragma once

// ============================================================================
// spark.cu v10-turbo — Shared Binary Format & Bit-Exact 3INST Trellis Spec
//   QTIP-2b (L=16, V=2, K=2 circular tail-biting bitshift trellis, zero-LUT
//            Sterbenz-exact 3INST half2 ALU decoder — Tseng et al., NeurIPS 2024)
//   + Decoupled H_w1 SVD-EoRA r=16 Hybrid (1xFP16 + 15xFP8 E4M3FN, 24 B/row)
//   + EoRA-First Conformal Early-Exit (`U16HybRow::perp_norm` = ||w_{r,perp}||_2)
//   + Exact Native MXFP4-S2 W2 (W1-only compression; 0.0000 W2 KL!)
//   + Top-K Sensitive Layers & Optional Top-M Hot Experts Protected in MXFP4!
//
// 100% ZERO-COPY BIT-EXACT CONTRACT BETWEEN:
//   - Offline GPU calibrator : tools/calibrate_v10_qtip_eora.py
//   - Runtime CUDA kernel    : src/kernels_qtip_eora_w1_v10.cuh (Turbo-B)
//   - Engine loader          : spark.cu (host C++17 & sm_121a Blackwell CUDA)
// ============================================================================

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define V10_QTIP_HD __host__ __device__ __forceinline__
#else
#define V10_QTIP_HD inline
#endif

namespace spark_v10::qtip_eora {

// ============================================================================
// 1. Magic, Version, Flags, and Quantization Mode Enums
// ============================================================================

static constexpr char     kQtip10Magic[8]      = {'Q', 'T', 'I', 'P', '1', '0', 'V', '1'};
static constexpr uint32_t kQtip10FormatVersion = 1u;

// Per-layer / per-expert W1 quantization mode
enum class V10W1QuantMode : uint32_t {
    MXFP4_EXACT       = 0u, // 0 bytes in QTIP10V1 file -> engine uses native MXFP4 / Bit-Plane W1
    Q3NL_W1           = 1u, // Bent-WHT-64 Q3_NL-g64 (3.250 bpw) W1-only (matches kernels_mxfp4_w25.cuh)
    QTIP2B_EORA16_HYB = 2u, // QTIP-2b 3INST (L=16,V=2,K=2) + Decoupled SVD-EoRA r=16 Hyb (24 B/row)
};

// File-level feature bitmask (`V10QtipFileHeader::flags`)
enum V10QtipFlags : uint32_t {
    kV10FlagW1Only           = 1u << 0, // W2 is untouched native MXFP4-S2 (0 bytes in this file)
    kV10FlagSharedLayerV16   = 1u << 1, // Orthonormal V_16 [16, K_lat] FP16 stored once per layer
    kV10FlagProjectXPerp     = 1u << 2, // Kernel projects x_perp = x - V_16^T (V_16 x); U_16 = W1 V_16^T
    kV10FlagTailBitingG64    = 1u << 3, // Each WHT-64 group (uint4) is circular tail-biting L=16,V=2,K=2
    kV10FlagHasG64Scales     = 1u << 4, // Expert blob includes S_g64 [N_mid, K_lat/64] FP16 scales
};

// ============================================================================
// 2. Exact Mathematical Constants (0-ULP Match With kernels_qtip_eora_w1_v10.cuh)
// ============================================================================

// Bent-function Rademacher sign mask for orthogonal 64-pt WHT (matches kernels_mxfp4_w25.cuh):
//   bit i = ((i>>0)&(i>>1)&1) ^ ((i>>2)&(i>>3)&1) ^ ((i>>4)&(i>>5)&1)
static constexpr uint64_t kWht64BentSignMask = 0x8777788878887888ULL;
static constexpr uint32_t kWht64GroupSize    = 64u;

// QTIP-2b L=16, V=2, K=2 circular tail-biting bitshift trellis parameters:
//   Each WHT-64 group = 128 bits (`uint4` = {w0, w1, w2, w3}, 32 steps x 4 bits = 64 weights).
//   Step t in [0..31] emits 2 weights (w_{2t}, w_{2t+1}) from 16-bit state:
//     s_t = (s_{t-1} >> 4) | (n_t << 12),   n_t in [0..15] packed LSB-first,  s_31 == s_{-1}.
static constexpr uint32_t kQtipStateBits  = 16u;
static constexpr uint32_t kQtipNumStates  = 65536u; // 1u << 16
static constexpr uint32_t kQtipStateMask  = 0xFFFFu;
static constexpr uint32_t kQtipVecDimV    = 2u;     // V = 2 weights per 4-bit trellis transition
static constexpr uint32_t kQtipRateBits   = 2u;     // K = 2 bits/weight (4 bits per pair)
static constexpr uint32_t kQtipEoraRank   = 16u;

// Exact QTIP 3INST LCG constants (Tseng et al., NeurIPS 2024) + Sterbenz-exact +/-8.0h pair:
//   Inst 1 (IMAD)    : h = (state16 & 0xFFFFu) * kQtip3InstLcgA + kQtip3InstLcgB
//   Inst 2 (PRMT.B32): a = prmt(h, kQtip3InstExpC, 0x5250) -> half2(+8.0 + b0/128, +8.0 + b2/128)
//   Inst 3 (PRMT.B32): b = prmt(h, kQtip3InstExpC, 0x7371) -> half2(-8.0 - b1/128, -8.0 - b3/128)
//   Inst 4 (HADD2)   : w = __hadd2(a, b)                   -> half2((b0-b1)/128,   (b2-b3)/128)
// Bit-exact between FP16 Sterbenz ALU and FP32 `(b0 - b1) / 128.0f` for ALL 65,536 states!
static constexpr uint32_t kQtip3InstLcgA    = 89226354u;   // 0x05517572u
static constexpr uint32_t kQtip3InstLcgB    = 64248484u;   // 0x03D45EA4u
static constexpr uint32_t kQtip3InstExpC    = 0xC8004800u; // bytes: [4]=0x00,[5]=0x48(+8h),[6]=0x00,[7]=0xC8(-8h)
static constexpr float    kQtip3InstInvStep = 1.0f / 128.0f;

// ============================================================================
// 3. Bit-Exact `3INST` Decode & 128-Bit Circular Tail-Biting Unpack Primitives
// ============================================================================

// Host & Device exact FP32 reference for 16-bit state -> 2 weights (w_lo, w_hi)
V10_QTIP_HD void qtip_3inst_decode_state16_f32(
    uint32_t state16, float& w_lo, float& w_hi) {
    const uint32_t h  = (state16 & kQtipStateMask) * kQtip3InstLcgA + kQtip3InstLcgB;
    const int32_t  b0 = static_cast<int32_t>( h        & 0xFFu);
    const int32_t  b1 = static_cast<int32_t>((h >>  8) & 0xFFu);
    const int32_t  b2 = static_cast<int32_t>((h >> 16) & 0xFFu);
    const int32_t  b3 = static_cast<int32_t>((h >> 24) & 0xFFu);
    w_lo = static_cast<float>(b0 - b1) * kQtip3InstInvStep;
    w_hi = static_cast<float>(b2 - b3) * kQtip3InstInvStep;
}

// Extract 4-bit-strided 16-bit trellis state at pair index p in [0..7] from (prev_word, cur_word)
V10_QTIP_HD uint32_t qtip_extract_state16(
    uint32_t cur_word, uint32_t prev_word, int p) {
    if (p == 0) {
#if defined(__CUDA_ARCH__)
        return __funnelshift_r(prev_word, cur_word, 20u) & 0xFFFFu;
#else
        return static_cast<uint32_t>(((static_cast<uint64_t>(cur_word) << 32) | prev_word) >> 20) & 0xFFFFu;
#endif
    } else if (p == 1) {
#if defined(__CUDA_ARCH__)
        return __funnelshift_r(prev_word, cur_word, 24u) & 0xFFFFu;
#else
        return static_cast<uint32_t>(((static_cast<uint64_t>(cur_word) << 32) | prev_word) >> 24) & 0xFFFFu;
#endif
    } else if (p == 2) {
#if defined(__CUDA_ARCH__)
        return __funnelshift_r(prev_word, cur_word, 28u) & 0xFFFFu;
#else
        return static_cast<uint32_t>(((static_cast<uint64_t>(cur_word) << 32) | prev_word) >> 28) & 0xFFFFu;
#endif
    } else if (p == 3) {
        return cur_word & 0xFFFFu;
    } else if (p == 4) {
        return (cur_word >> 4) & 0xFFFFu;
    } else if (p == 5) {
        return (cur_word >> 8) & 0xFFFFu;
    } else if (p == 6) {
        return (cur_word >> 12) & 0xFFFFu;
    }
    return cur_word >> 16;
}

// Decode one 128-bit circular tail-biting WHT-64 group {w0, w1, w2, w3} -> 64 FP32 weights
V10_QTIP_HD void qtip_3inst_decode_g64_words_f32(
    const uint32_t words[4], float out64[64]) {
    const uint32_t prevs[4] = {words[3], words[0], words[1], words[2]};
    for (int wi = 0; wi < 4; ++wi) {
        for (int p = 0; p < 8; ++p) {
            const uint32_t st = qtip_extract_state16(words[wi], prevs[wi], p);
            qtip_3inst_decode_state16_f32(st, out64[wi * 16 + 2 * p], out64[wi * 16 + 2 * p + 1]);
        }
    }
}

// ============================================================================
// 4. Exact 24-Byte EoRA-First Hybrid Row Struct (Bit-Identical to Turbo-B!)
//    Layout matches `spark_v10::qtip_eora_w1::U16HybRow` byte-for-byte!
//    Host-safe raw uint16_t FP16 bitfields so pure C++17 builds without CUDA!
// ============================================================================

struct alignas(8) V10U16HybRowRaw {
    uint16_t u0_f16;          // bytes  0.. 1: Col 0 of U_16 in exact IEEE FP16 (~70% H_w1 energy)
    uint16_t u_scale_f16;     // bytes  2.. 3: Per-row IEEE FP16 scale for cols 1..15 FP8 E4M3FN
    uint16_t perp_norm_f16;   // bytes  4.. 5: Exact ||w_{r,perp}||_2 in IEEE FP16 (<0 => dead row!)
    uint16_t qtip_row_sc_f16; // bytes  6.. 7: Per-row QTIP-2b fallback scale (when S_g64 omitted)
    uint8_t  u_fp8[15];       // bytes  8..22: Cols 1..15 of U_16 in OCP FP8 E4M3FN
    uint8_t  pad_zero;        // byte      23: MUST be 0x00 (exact FP8 +0.0 for 8x fp8x2 unpack!)
};
static_assert(sizeof(V10U16HybRowRaw) == 24, "V10U16HybRowRaw must be exactly 24 bytes");
static_assert(alignof(V10U16HybRowRaw) == 8, "V10U16HybRowRaw must be 8-byte aligned");

// ============================================================================
// 5. Binary File Headers (`QTIP10V1`, 64-Byte Aligned Throughout)
// ============================================================================

V10_QTIP_HD uint64_t align_up_64(uint64_t n) {
    return (n + 63ULL) & ~63ULL;
}

struct V10QtipFileHeader {
    char     magic[8];             // "QTIP10V1"  [0..7]
    uint32_t version;              // kQtip10FormatVersion (1) [8..11]
    uint32_t flags;                // V10QtipFlags bitmask [12..15]
    uint32_t num_layers;           // Number of MoE layers (28 for NemoChonk-Nano-95B-A7B) [16..19]
    uint32_t num_experts;          // Experts per layer (512) [20..23]
    uint32_t n_mid;                // Expert intermediate dim (4096) [24..27]
    uint32_t k_lat;                // Expert latent input dim (768) [28..31]
    uint32_t wht_group_size;       // Orthogonal rotation block size (64 -> Bent-WHT-64) [32..35]
    uint32_t scale_group_size;     // 64 (g64 max-IQ, 2.50 bpw) or 768 (row ultra-compact, 2.25 bpw) [36..39]
    uint32_t eora_rank;            // 16 (1xFP16 col 0 + 15xFP8 E4M3FN cols 1..15) [40..43]
    uint32_t qtip_state_bits;      // 16 (65,536 trellis states) [44..47]
    uint32_t qtip_vec_dim_v;       // 2 (V=2 weights per 4-bit transition) [48..51]
    uint32_t qtip_rate_bits;       // 2 (K=2 bits/weight) [52..55]
    uint32_t qtip_3inst_lcg_a;     // kQtip3InstLcgA (89226354u) [56..59]
    uint32_t qtip_3inst_lcg_b;     // kQtip3InstLcgB (64248484u) [60..63]
    uint32_t qtip_3inst_exp_c;     // kQtip3InstExpC (0xC8004800u) [64..67]
    float    qtip_3inst_inv_step;  // kQtip3InstInvStep (1.0f / 128.0f) [68..71]
    uint64_t wht64_sign_mask;      // kWht64BentSignMask (0x8777788878887888ULL) [72..79]
    float    avg_w1_bpw;           // Effective W1 bpw across all layers (MXFP4_EXACT = 4.083 bpw) [80..83]
    float    compressed_w1_bpw;    // Exact W1 bpw on QTIP2B_EORA16_HYB layers [84..87]
    uint32_t num_protected_layers; // Layers kept in MXFP4_EXACT / Q3NL_W1 (default 6) [88..91]
    uint32_t protect_top_experts;  // Hot experts per compressed layer kept in MXFP4_EXACT [92..95]
    uint32_t reserved[8];          // [96..127]
};
static_assert(sizeof(V10QtipFileHeader) == 128, "V10QtipFileHeader must be 128 bytes");

struct V10QtipLayerHeader {
    int32_t  ckpt_layer_idx;       // Checkpoint layer index (e.g., 5, 7, ..., 66)
    uint32_t layer_mode;           // V10W1QuantMode (0=MXFP4_EXACT, 1=Q3NL_W1, 2=QTIP2B_EORA16_HYB)
    uint32_t num_experts;          // 512
    uint32_t num_mxfp4_experts;    // Experts in this layer kept in MXFP4_EXACT (0 bytes in file)
    uint64_t data_offset;          // Absolute file byte offset (64B-aligned; 0 if MXFP4_EXACT)
    uint64_t data_bytes;           // Payload byte count for this layer (0 if MXFP4_EXACT)
    float    eora_var_r16;         // Empirical E@r16 fraction of Tr(H_w1) captured by V_16
    float    eora_var_r1;          // Empirical E@r1 fraction of Tr(H_w1) captured by v_1
    float    w1_mean_hl2;          // Mean H_w1-weighted RelL2 across compressed experts in layer
    float    w1_mean_sqnr_db;      // Mean W1_perp SQNR (dB) across compressed experts in layer
    uint32_t reserved[4];
};
static_assert(sizeof(V10QtipLayerHeader) == 64, "V10QtipLayerHeader must be 64 bytes");

// ============================================================================
// 6. Zero-Copy Per-Expert & Per-Layer Byte Layout Calculators (64B Aligned!)
// ============================================================================
//
// File layout:
//   [0 .. 127]                                      : V10QtipFileHeader (128 B)
//   [128 .. 128 + 64 * num_layers - 1]              : V10QtipLayerHeader[num_layers]
//   [layer.data_offset .. +layer.data_bytes - 1]    : Layer payload (64B-aligned)
//
// Layer payload when `layer_mode == V10W1QuantMode::MXFP4_EXACT` (0):
//   0 bytes (`data_offset == 0`, `data_bytes == 0`).
//
// Layer payload when `layer_mode == V10W1QuantMode::QTIP2B_EORA16_HYB` (2):
//   1. `uint8_t  expert_mode[align_up_64(E)]`       : per-expert V10W1QuantMode (0 or 2)
//   2. `uint64_t expert_rel_off[align_up_64(E*8)/8]`: relative offset from `data_offset`
//                                                     (0 if expert_mode[e] == MXFP4_EXACT)
//   3. `uint16_t V_16[16 * K_lat]` (FP16, 24 KiB)   : shared layer orthonormal top-16 eigenbasis
//                                                     of H_w1 (row-major [16, K_lat]), 64B-aligned
//                                                     -> maps directly to `QtipEoraW1LayerPtrs::v16_shared`!
//   4. For each expert e with `expert_mode[e] == 2` (starting at `data_offset + expert_rel_off[e]`):
//        a) `float           u_col_sc[16]`          : 64 B (FP32; [0]=1.0f, [1..15]=per-col scales)
//                                                     -> maps directly to `u_col_sc_ptrs[e]`!
//        b) `V10U16HybRowRaw u16_hyb[N_mid]`        : N_mid * 24 B (96 KiB, 24 B/row, 8B-aligned!)
//                                                     -> maps directly to `u16_hyb_ptrs[e]`!
//        c) `uint32_t        w_qtip[N_mid * K/16]`  : N_mid * 192 B (768 KiB = [N_mid, 12] uint4!)
//                                                     -> maps directly to `w_qtip_ptrs[e]`!
//        d) `uint16_t        s_g64[N_mid * K/64]`   : OPTIONAL (present iff scale_group_size == 64):
//                                                     N_mid * 24 B (96 KiB FP16), padded to 64B!
//                                                     -> maps directly to `s_g64_ptrs[e]` (else nullptr)!
//
// Layer payload when `layer_mode == V10W1QuantMode::Q3NL_W1` (1):
//   1. `uint8_t  expert_mode[align_up_64(E)]`       : per-expert V10W1QuantMode (0 or 1)
//   2. `uint64_t expert_rel_off[align_up_64(E*8)/8]`: relative offset from `data_offset`
//   3. For each expert e with `expert_mode[e] == 1` (64B-aligned):
//        a) `uint8_t  W_mag[N_mid * (K_lat / 4)]`   : exact PRMT.B32 Q3_NL magnitude plane
//        b) `uint8_t  W_sgn[N_mid * (K_lat / 8)]`   : exact LOP3 Q3_NL sign plane
//        c) `uint16_t S_h[N_mid * (K_lat / 64)]`    : FP16 group-64 scales, padded to 64B

struct V10QtipExpertLayout {
    uint64_t off_u_col_sc;     // 0   (64 B: float[16])
    uint64_t off_u16_hyb;      // 64  (N_mid * 24 B: U16HybRow[N_mid])
    uint64_t off_w_qtip;       // align_up_64(off_u16_hyb + N_mid * 24)
    uint64_t off_s_g64;        // align_up_64(off_w_qtip + N_mid * (K_lat / 4)) (0 if !has_s_g64)
    uint64_t total_bytes;      // 64B-aligned total expert blob size
    uint32_t words_per_row;    // K_lat / 16 (48 for K_lat=768 = 12 uint4)
    uint32_t groups_per_row;   // K_lat / 64 (12 for K_lat=768)
    uint32_t has_s_g64;        // 1 if scale_group_size == 64, else 0 (uses U16HybRow::qtip_row_sc)

    V10_QTIP_HD static V10QtipExpertLayout compute(
        uint32_t n_mid, uint32_t k_lat, uint32_t scale_group_size) {
        V10QtipExpertLayout L{};
        L.words_per_row  = k_lat / 16u;
        L.groups_per_row = k_lat / 64u;
        L.has_s_g64      = (scale_group_size == 64u) ? 1u : 0u;
        L.off_u_col_sc   = 0ULL;
        L.off_u16_hyb    = 64ULL;
        L.off_w_qtip     = align_up_64(L.off_u16_hyb + static_cast<uint64_t>(n_mid) * sizeof(V10U16HybRowRaw));
        const uint64_t after_qtip = align_up_64(L.off_w_qtip + static_cast<uint64_t>(n_mid) * (k_lat / 4u));
        if (L.has_s_g64) {
            L.off_s_g64   = after_qtip;
            L.total_bytes = align_up_64(L.off_s_g64 + static_cast<uint64_t>(n_mid) * L.groups_per_row * 2ULL);
        } else {
            L.off_s_g64   = 0ULL;
            L.total_bytes = after_qtip;
        }
        return L;
    }
};

struct V10Q3nlExpertLayout {
    uint64_t off_w_mag;
    uint64_t off_w_sgn;
    uint64_t off_s_h;
    uint64_t total_bytes;

    V10_QTIP_HD static V10Q3nlExpertLayout compute(uint32_t n_mid, uint32_t k_lat) {
        V10Q3nlExpertLayout L{};
        L.off_w_mag   = 0ULL;
        L.off_w_sgn   = align_up_64(static_cast<uint64_t>(n_mid) * (k_lat / 4u));
        L.off_s_h     = align_up_64(L.off_w_sgn + static_cast<uint64_t>(n_mid) * (k_lat / 8u));
        L.total_bytes = align_up_64(L.off_s_h + static_cast<uint64_t>(n_mid) * (k_lat / 64u) * 2ULL);
        return L;
    }
};

struct V10QtipLayerPrefixLayout {
    uint64_t off_expert_mode;     // 0
    uint64_t off_expert_rel_off;  // align_up_64(E)
    uint64_t off_v16;             // align_up_64(off_expert_rel_off + E * 8)  (QTIP2B only)
    uint64_t off_experts_start;   // First compressed expert blob offset (64B-aligned)

    V10_QTIP_HD static V10QtipLayerPrefixLayout compute(
        uint32_t num_experts, uint32_t k_lat, V10W1QuantMode mode) {
        V10QtipLayerPrefixLayout P{};
        P.off_expert_mode    = 0ULL;
        P.off_expert_rel_off = align_up_64(static_cast<uint64_t>(num_experts));
        const uint64_t after_offs =
            align_up_64(P.off_expert_rel_off + static_cast<uint64_t>(num_experts) * 8ULL);
        if (mode == V10W1QuantMode::QTIP2B_EORA16_HYB) {
            P.off_v16           = after_offs;
            P.off_experts_start = align_up_64(
                P.off_v16 + static_cast<uint64_t>(kQtipEoraRank) * k_lat * 2ULL);
        } else {
            P.off_v16           = 0ULL;
            P.off_experts_start = after_offs;
        }
        return P;
    }
};

// ============================================================================
// 7. Header Validation Helper (Host / Runtime Sanity Check)
// ============================================================================

inline bool validate_v10_qtip_header(const V10QtipFileHeader& h) {
    if (std::memcmp(h.magic, kQtip10Magic, 8) != 0) return false;
    if (h.version != kQtip10FormatVersion) return false;
    if (h.wht_group_size != kWht64GroupSize) return false;
    if (h.eora_rank != kQtipEoraRank) return false;
    if (h.qtip_state_bits != kQtipStateBits) return false;
    if (h.qtip_vec_dim_v != kQtipVecDimV) return false;
    if (h.qtip_rate_bits != kQtipRateBits) return false;
    if (h.qtip_3inst_lcg_a != kQtip3InstLcgA) return false;
    if (h.qtip_3inst_lcg_b != kQtip3InstLcgB) return false;
    if (h.qtip_3inst_exp_c != kQtip3InstExpC) return false;
    if (h.wht64_sign_mask != kWht64BentSignMask) return false;
    if (h.k_lat == 0u || (h.k_lat % kWht64GroupSize) != 0u) return false;
    if (h.scale_group_size != 64u && h.scale_group_size != h.k_lat) return false;
    return true;
}

} // namespace spark_v10::qtip_eora
