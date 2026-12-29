#pragma once

#include "config.hpp"
#include "env_utils.hpp"
#include "prefill_chunk.hpp"
#include "draft_context.hpp"
#include "safetensors.hpp"
#include "scratch_policy.hpp"
#include "scratch_vram_budget.hpp"
#include "vmm_slab.hpp"
#include "dflash_batch_state.hpp"
#include "graph_cache_state.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace spark_v10 {
namespace bitplane_w1 {
struct ZPackW1ExpertDesc;
}
namespace qtip_eora_w1 {
struct U16HybRow;
}
}

namespace chonk {

namespace kernels {
struct Fp8KvRow528;
struct AffQ4CertState;
struct DosaPageBallBound;

#ifndef CHONK_WHT16_NVFP4_WEIGHT_DEFINED
#define CHONK_WHT16_NVFP4_WEIGHT_DEFINED
struct Wht16Nvfp4Weight {
    uint8_t* w_e2m1         = nullptr;
    uint8_t* s_ue4m3        = nullptr;
    uint8_t* s_ue4m3_swiz   = nullptr;
    float*   d_global_scale = nullptr;
    float    global_scale   = 1.0f;
    int      N              = 0;
    int      K              = 0;
    bool     has_wht16      = true;
};
#endif

#ifndef CHONK_DENSE_W2_COL_FP8_DEFINED
#define CHONK_DENSE_W2_COL_FP8_DEFINED
struct DenseW2ColFp8 {
    uint8_t* w_col_e4m3  = nullptr;
    uint8_t* s_col_ue8m0 = nullptr;
    int32_t  H           = 0;
    int32_t  D           = 0;
};
#endif

#ifndef CHONK_DENSE_W2_COL_NVFP4_DEFINED
#define CHONK_DENSE_W2_COL_NVFP4_DEFINED
struct DenseW2ColNvfp4 {
    uint8_t* w_col_e2m1     = nullptr;
    uint8_t* s_col_ue4m3    = nullptr;
    float*   d_global_scale = nullptr;
    float    h_global_scale = 1.0f;
    int32_t  H              = 0;
    int32_t  D              = 0;
};
#endif

#ifndef CHONK_S2_COL_S2_TABLE_DEFINED
#define CHONK_S2_COL_S2_TABLE_DEFINED
struct S2ColS2Table {
    uint8_t* base         = nullptr;
    uint8_t* deltas       = nullptr;
    uint8_t* outliers     = nullptr;
    int32_t* outlier_idx  = nullptr;
    int32_t  E            = 0;
    int32_t  D_lat        = 0;
    int32_t  KG           = 0;
    int32_t  kg4_stride   = 0;
    int32_t  num_outliers = 0;

    double outlier_rate() const {
        const double total = static_cast<double>(E) * static_cast<double>(D_lat);
        return (total > 0.0) ? (static_cast<double>(num_outliers) / total) : 0.0;
    }

    size_t vram_bytes() const {
        size_t b = static_cast<size_t>(E) * static_cast<size_t>(D_lat) * (1u + static_cast<size_t>(kg4_stride));
        b += static_cast<size_t>(num_outliers) * static_cast<size_t>(KG);
        if (outlier_idx) b += static_cast<size_t>(E) * static_cast<size_t>(D_lat) * sizeof(int32_t);
        return b;
    }
};
#endif

#ifndef CHONK_GDP_STATE_FP8_SLAB_DEFINED
#define CHONK_GDP_STATE_FP8_SLAB_DEFINED
struct GdpStateFp8Slab {
    uint8_t* s_fp8      = nullptr;
    __half*  s_scale    = nullptr;
    int      num_layers = 32;

    __host__ __device__ static constexpr size_t layer_fp8_bytes()   { return 24ULL * 64ULL * 128ULL; }
    __host__ __device__ static constexpr size_t layer_scale_elems() { return 24ULL * 64ULL; }
    __host__ __device__ static constexpr size_t layer_scale_bytes() { return layer_scale_elems() * sizeof(__half); }
    __host__ __device__ static constexpr size_t total_bytes(int L = 32) {
        return static_cast<size_t>(L) * (layer_fp8_bytes() + layer_scale_bytes());
    }

    __host__ __device__ __forceinline__ uint8_t* layer_fp8(int l) const {
        return s_fp8 + static_cast<size_t>(l) * layer_fp8_bytes();
    }
    __host__ __device__ __forceinline__ __half* layer_scale(int l) const {
        return s_scale + static_cast<size_t>(l) * layer_scale_elems();
    }
};
#endif

#ifndef CHONK_GDP_STATE_FP16_SLAB_DEFINED
#define CHONK_GDP_STATE_FP16_SLAB_DEFINED
struct GdpStateFp16Slab {
    __half* s_fp16     = nullptr;
    int     num_layers = 32;

    static constexpr int    kMaxBatchSlotsV10 = 32;
    static constexpr int    kMaxSpecStepsV10  = 12;
    __host__ __device__ static constexpr size_t layer_elems()     { return 24ULL * 64ULL * 128ULL; }
    __host__ __device__ static constexpr size_t layer_bytes()     { return layer_elems() * sizeof(__half); }
    __host__ __device__ static constexpr size_t total_bytes(int L = 32) {
        return static_cast<size_t>(L) * layer_bytes();
    }

    __host__ __device__ __forceinline__ __half* layer_ptr(int l) const {
        return s_fp16 + static_cast<size_t>(l) * layer_elems();
    }
};
#endif

#ifndef CHONK_GDP_DELTA_CACHE_DEFINED
#define CHONK_GDP_DELTA_CACHE_DEFINED
struct GdpDeltaCache {
    float*         k_post = nullptr;
    __nv_bfloat16* v_post = nullptr;
    float*         decay  = nullptr;
    float*         beta   = nullptr;
    float*         q_post = nullptr;
    __nv_bfloat16* raw_q  = nullptr;
    __nv_bfloat16* raw_k  = nullptr;
    __nv_bfloat16* raw_v  = nullptr;
};
#endif
}

enum class WeightDType : uint8_t {
    BF16 = 0,  // Exact checkpoint precision (uses MXFP8 when checkpoint has qscale_weight)
    FP8 = 1,   // Block-32 MXFP8 (F8_E4M3 + UE8M0) -> 2x bandwidth vs BF16
    MXFP4 = 2, // Block-32 MXFP4 (E2M1 + UE8M0) -> 4x bandwidth vs BF16
    INT4 = 3,  // MSE-clipped Asymmetric INT4-g32 (0.625 B/elem, ~2x lower MSE than MXFP4 -> E32 preset!)
    W3 = 4,    // MSE-clipped Asymmetric W3-g32 (0.500 B/elem, 1 uint4/32 weights -> Ultra GDP preset!)
    Q3NL = 5,        // V4 Track D: Bent-WHT-64 Lloyd-Max Q3_NL-g64 (3.25 bpw, FP16 Tensor Core MMA @ 273 GB/s!)
    Q2NL = 6,        // V4 Track D: Bent-WHT-64 Lloyd-Max Q2_NL-g64 (2.25 bpw, FP16 Tensor Core MMA!)
    WHT16_NVFP4 = 7  // V8 Online 19-step MSE-NVFP4 + WHT-16 + Frobenius comp (4.50 bpw, HW F2FP/HMMA + 128x4 prefill!)
};

enum class DraftHeadMode : uint8_t {
    None = 0,  // Full w_lm_head_ during MTP draft steps
    Mxfp4 = 1, // Packed MXFP4 (428 MB full / 202 MB ASCII shortlist) + 512-cand exact rescore
    W2 = 2,    // Packed Half2 LOP3 W2-g64 (252 MB full / 119 MB ASCII shortlist = 0.50 ms!) + 512-cand rescore
    Int4 = 3   // Packed Half2 LOP3 INT4-g32 (503 MB full / 238 MB ASCII shortlist = 0.95 ms!) + 512-cand rescore
};

enum class MoeQuantMode : uint8_t {
    Mxfp4 = 0,     // Native checkpoint MXFP4 (4.25 bpw)
    Q3Nl = 1,      // On-GPU load-time Bent-WHT-64 Q3_NL-g64 (3.25 bpw)
    Q2Nl = 2,      // On-GPU load-time Bent-WHT-64 Q2_NL-g64 (2.25 bpw)
    Wht64File = 3  // Offline Hessian-LDLQ mixed Q2_NL/Q3_NL binary cache (--moe-wht64-file)
};

struct EngineOptions {
    WeightDType quant_gdp = WeightDType::BF16;      // bf16 | fp8 | mxfp4 | int4 | w3 | q3nl | q2nl
    WeightDType quant_dsa = WeightDType::BF16;      // bf16(=ckpt mxfp8) | fp8 | mxfp4 | int4 | w3 | q3nl | q2nl
    WeightDType quant_shared = WeightDType::BF16;   // bf16(=ckpt mxfp8) | int4 | mxfp4 | w3 | q3nl | q2nl
    WeightDType quant_dense = WeightDType::BF16;    // bf16(=ckpt mxfp8) | int4 | mxfp4 | w3 | q3nl | q2nl
    WeightDType quant_latent = WeightDType::BF16;   // bf16 | fp8 | mxfp4 | int4 | q3nl | q2nl
    WeightDType quant_lm_head = WeightDType::BF16;  // bf16 | fp8 | mxfp4 | int4 | q3nl | q2nl
    WeightDType quant_mtp = WeightDType::BF16;      // bf16(=ckpt mxfp8/exact) | fp8 | int4 | q3nl | q2nl
    WeightDType quant_router = WeightDType::BF16;   // bf16 (exact) | fp8 (hyper experimental)
    bool sym_int4 = false;                          // V7 Symmetric INT4-g32 (4.50 bpw, zero gsum32) for trunk GDP/DSA/Shared/Dense
    int mtp_moe_k = 10;                             // V7 Zero-KL MTP drafter active routed experts (1..10)
    MoeQuantMode mtp_moe_quant = MoeQuantMode::Mxfp4; // V7 Zero-KL MTP drafter MoE quant: mxfp4 | q3nl | q2nl
    bool mtp_fp8_kv = false;                        // V7 Zero-KL FP8 KV cache on MTP drafter
    bool dual_stream_moe = false;                   // V7 CUDA-Graph dual-stream fork-join: Shortcut-MoE || Mixer+Shared (T<=16)
    bool enable_cs_lm_head = false;  // Enable 0-ULP 16-segment Cauchy-Schwarz L2 pruner
    bool use_h2_moe = false;         // Speed mode: V3 half2 (__hfma2) zero-atomic + dedup MXFP4 MoE
    bool use_mxfp4_s2 = false;       // Wave-3 Zero-KL: 100% bit-exact 2-bit relative UE8M0 scales for MXFP4 MoE
    bool use_h2_fp8 = true;          // Speed mode: overflow-proof 1/64-prescaled half2 FP8 GEMV
    bool enable_cuda_graph = true;   // Zero-recapture CUDA Graph capture (C1 + C4 1-Graph Fused MTP-3!)
    bool enable_prefix_cache = true; // 32-slot lazy Radix/GDP + shared-KV-page multi-turn prefix cache
    int prefix_cache_slots = 32;     // Max prefix snapshots (lazy-allocated, ~27 MiB/slot GDP + shared KV pages)
    DraftHeadMode draft_head = DraftHeadMode::None; // Fast quantized draft LM head for MTP steps + exact rescore
    std::vector<int32_t> draft_shortlist_ids;       // Optional 3-Tier FR-Spec vocab permutation (Tier0: Hot ASCII+Punct, Tier1: Western Latin, Band0: full Latin+ASCII, Band1: UTF-8)
    int draft_shortlist_band0_size = 0;             // Number of Band 0 rows (ASCII+Latin+Punct) when draft_shortlist_ids covers full 262K!
    int draft_shortlist_latin_size = 0;             // Wave 7B Tier-1 cutoff (Tier0 + ALL 14.8K Western-Latin accented tokens for FR/PT/ES/DE/IT!)
    std::vector<float> static_logit_bias; // Optional per-vocab-ID soft logit bias applied when allow_shortlist=true (--zh-tw-bias)
    int draft_vocab_size = 0;        // 0 = full shortlist/262K; 24576|32768|65536 = FR-Spec hot ASCII+Punct shortlist!
    bool load_mtp = true;            // Load MTP-3 drafter weights
    int batch_mtp_depth = 2;         // MTP draft depth when concurrent batch B >= 3 (2 = optimal on 273 GB/s LPDDR5X)
    bool block_mtp_adaptive = false; // Per-slot acceptance-EMA adaptive batched MTP depth (flag default off)
    int max_seq_len = 8192;          // Max logical sequence length per request (up to 1,048,576!)
    int kv_pool_tokens = 0;          // Paged FP8 KV pool tokens (0 = auto >= max(4*max_seq, 131072); -1 = auto up to 5M!)
    bool use_fp8_prefill = false;    // FP8 cublasLtMatmul for M>16 linear projections (enabled on speed presets!)
    bool use_nvfp4_prefill = false;  // V5 Blackwell NVFP4 (W4A4 E2M1+UE4M3) cublasLtMatmul for M>=32 dense prefill!
    bool use_w4a4_moe_prefill = false; // Native sm_121a W4A4 (m16n8k64) MoE prefill (enabled on speed presets!)
    bool fast_lm_head = false;       // V3 2-stage coarse-to-fine W2-123K + exact Top-512 trunk LM head (0.0000 KL!)
    int max_mtp_depth = 0;           // V3 C1 dynamic conf-gated MTP max depth (0 = disabled, use 1-Graph Fused --mtp K!)
    float mtp_conf_thresh = 0.38f;   // V3 early-exit Top-1 softmax confidence threshold after d2 (when max_mtp_depth > --mtp)
    bool enable_prompt_lookup = false; // V3/V4 Online Suffix Automaton (sa_spec, 51 ns/step)
    bool enable_global_sam = true;     // Cross-request global Hot Pattern SAM (--no-global-sam disables cross-request reuse)
    int spec_tree_nodes = 0;           // V4/V7 Track C: 0=off, 5=5-Node Tree (M=5: 0->1->2->3, 0->4), 6=Tree-6 Deep (M=6: 0->1->2->3->4, 0->5)
    int moe_k_min = 10;              // V3 Track 2 Adaptive MoE: 10 = exact top-10 (0.0000 KL); 6..9 = batch-union adaptive!
    float moe_mass_thresh = 1.0f;    // V3 Track 2 Adaptive MoE: per-token cumulative mass threshold (1.0 = exact)
    float moe_tail_thresh = 0.090f;  // V3 Track 2 Adaptive MoE: tail weight frac threshold (1.0 = pure core+free-reuse!)
    int moe_k_schedule = 0;          // V4 LExI Layer-Wise k_min[28] schedule: 0=flat, 1=UShapeMild, 2=UShapeFast, 3=UShapeTurbo, 4=EarlyHeavy
    MoeQuantMode quant_moe = MoeQuantMode::Mxfp4; // V3 Track 3 Sub-4-Bit WHT-64 MoE: mxfp4 | q3nl | q2nl | wht64_file
    std::string moe_wht64_file;      // V3 Track 3: path to offline Hessian-LDLQ moe_wht64_q25.bin
    std::string nonmoe_wht64_file;   // V5: path to offline Hessian-LDLQ nonmoe_wht64_ldlq.bin (SNM1 format!)
    bool keep_mxfp4_prefill = true;  // Keep MXFP4 slabs for T>16 W4A4 prefill (false frees ~46 GiB VRAM!)
    std::string dflash_dir;          // V5/V10.4: optional DFlash2 parallel block-diffusion drafter directory (--dflash)
    int dflash_block_size = 8;       // V5/V10.4: DFlash2 verify block size in 4..16 (--dflash-block, default 8; 16 on v11-*)
    WeightDType quant_dflash = WeightDType::WHT16_NVFP4; // V10.4: Blackwell NVFP4 DFlash2 layer quant (--quant-dflash bf16|fp8|int4|nvfp4|q3nl)
    std::string eagle3_mtp_patch;    // V7: optional --eagle3-mtp <patch.safetensors> overlay for mtp_* + mtp_fc_3tap!
    // V8 Blackwell SM121a Architecture Flags (all default OFF for 100% v7 backward compatibility; ON in v8-lossless!)
    bool use_sparse_w2 = false;      // ReLU^2 activation-sparse w2_col + s2_col_s2 on Routed MoE + DenseW2ColFp8 on Shared/Dense!
    float relu2_tau = 0.0f;          // Optional quadratic energy threshold (0.0f = 100% exact zero-KL)
    bool use_gdp_v8 = false;         // 48-CTA Deferred-Commit Ping-Pong GDP + 96-CTA L2-Ring WY Prefill + 0.26ms Catchup Replay!
    bool enable_pdl = false;         // SM121a griddepcontrol Programmatic Dependent Launch
    bool use_prefill_v8 = false;     // Early-TMA OMMA.SF.16864 w2_col MoE + QMMA.SF.16832 MXFP8 + Fused LN+MXFP8 + clean chunking!
    bool use_dsa_v8 = false;         // Grouped-Slot FP8 HMMA.16816 DSA indexer + Split-K Paged FP8 MQA (0.041ms!)
    bool use_vmm_kv = false;         // Demand-paged VmmSlab backing global paged FP8 KV pool
    bool vision_fp8 = false;         // Quantize Pixtral 30L ViT projections to FP8-E4M3 on load (saves ~1.52 GiB VRAM)
    bool use_mtp_kv_refresh = false; // 3-Tap KV-only refresh on T_sync tokens 0..T_sync-2 (0.0000 KL, skips MoE/Shared/Attn!)
    bool use_gpu_leviathan = false;  // 12.67us in-GPU Sparse-Survivor Leviathan rejection sampler at T > 0!
    bool keep_gdp_wo_fp8 = false;    // Weight-XRay protection: keep GDP wo [3072, 1536] in MXFP8 (<0.005 KL!)
    bool keep_last_dense_fp8 = false;// Weight-XRay protection: keep final DENSE_MLP (layers.71, 32.9x spike) in MXFP8!
    // V9 Blackwell SM121a Zero-Retrain Breakthrough Flags (ON in v9-exact / v9-lossless!)
    float w1_spectral_c = 0.0f;      // Spectral Conformal W1 confidence multiplier (0=off, 1.8 in v9-lossless)
    float w1_spectral_tau = 0.0f;    // Scale-invariant Spectral W1 z-threshold (0.0f default)
    bool  w1_spectral_r1 = false;    // Optional ultra-light 234 MB R=1 Spectral W1 mode
    std::string w1_spectral_hfile;   // Optional SPW1H001 empirical H_w1 file (auto-detected if empty)
    bool  v9_kl_arbitrage = false;   // V9 KL-budget arbitrage: top-5/8 GDP wo + top-4 shared_w1 FP8, shared_w2 FP8 sparse
    int   v9_kl_arb_wo_topk = 8;     // Number of high-o_norm GDP wo layers kept in FP8 (5 or 8)
    bool  v9_shared_w2_fp8 = true;   // Keep shared_w2 in exact FP8 (+ DenseW2ColFp8 sparse W2: 0.000 KL & ~1.2 bpw!)
    float moe_adaptive_ratio = 0.0f; // Per-token p_r < ratio * p_0 adaptive MoE cutoff (0.045 in v9-lossless)
    bool  gdp_state_fp8 = false;     // 6.09 MiB contiguous FP8 E4M3 + FP16-scale GDP S_state (4x less DRAM!)
    bool  fuse_onorm_gated = false;  // Cluster-2 DSMEM fused o_norm_gated (false proven faster on GB10: -0.5 to -1.9 ms!)
    bool  w2_cluster4 = false;       // Optional Cluster-4 DSMEM W2 T=1 A/B (default OFF: SPLIT_K=8)
    bool  w2_mlp768 = false;         // MLP-768 v2 W2 for M >= 32 (ON in v9-exact/v9-lossless -> +24% C32!)
    bool  mtp_morph = false;         // 1-Graph CUDA 13 IF/ELSE Dynamic Chain<->Tree (1 trunk copy, 0 host sync!)
    float mtp_morph_tau = 0.437f;    // Chain<->Tree p2/p1 ratio cutoff (p2 > tau * p1 => Tree-5, else Chain-4)
    bool  mtp_while = false;         // Live CUDA 13 WHILE cumprod dynamic drafting
    std::string peagle3_path;        // Optional --peagle3 <path.safetensors> (P-EAGLE-3 / AR-EAGLE-3 L2-pinned drafter)
    // V10 Blackwell SM121a Architecture Flags (ON in v10-exact / v10-lossless!)
    float w1_bitplane_c = 0.0f;      // Bijective MXFP4 Bit-Plane W1 conformal mult (0=off, 1.0=exact, 0.45=conformal)
    float w1_bitplane_csign = 0.0f;  // Optional Stage-0 1-bit sign screen mult (0=off)
    bool  w1_bitplane_inplace = false; // Default false: keep raw exp_w1_slab for 11K+ prefill; true: 0.00 GiB extra VRAM!
    bool  gdp_state_fp16 = false;    // Hardware FP16 RNE Contiguous GDP S_state (12.0 MiB/slot, max_steps=12, 32 slots!)
    bool  shared_w2_sparse_v10 = false; // Zero-Atomic Col-Sparse FP8 shared_w2 (H=4096/12288, M=1..12, -1.1 ms/step FREE!)
    bool  w2_mlp768_det = false;     // Zero-Atomic Deterministic w2_mlp768 v3 for T >= 32 (100% bit-exact!)
    bool  bushy_tree5 = false;       // Exact T>0 Bushy Stochastic Tree-5 (Block+SpecTr-WOR, draft_top_p=1.0, decoupled T_d!)
    float bushy_draft_inv_temp = 0.0f; // Decoupled draft 1/T_d for Bushy Tree-5 (0=inherit target 1/T)
    bool  dosa_v10 = false;          // DoSA++ Exact 1M-Context Per-Page Min/Max Upper-Bound DSA Pruning (kv_pos+T>16384 && T<=16)
    bool  prefill_sp24 = false;      // 848.9 TF/s 2:4 OMMA.SF.SP + Exact Overflow prefill W2 dispatcher
    std::string dflash_v10_path;     // Optional --dflash-v10 <path.safetensors> (2L Pretrained-DFlash-MTP + 9.85 MiB L2 DSpark!)
    int   batch_mtp_max_b = 8;       // Max concurrent batch B for K=1 Batched MTP (up to 16/32 via --batch-mtp 16!)
    // V10-Turbo Pillar 2B: Zero-Spill 3INST QTIP-2b + Decoupled SVD-EoRA r=16 Hyb W1 Engine
    std::string qtip_eora_w1_file;   // Optional --qtip-eora-w1 <path.bin> (QTIP10V1 binary, W1-only; W2 stays native MXFP4-S2!)
    float qtip_eora_c = 0.45f;       // EoRA-First conformal early-exit mult (0.0=full, 1.0=exact Cauchy-Schwarz, 0.45=conformal)
    // V11-Turbo (`FITQ-EoRA`, FITQ11V1): Unified 3-Family Fractional Trellis + EoRA Engine
    std::string fitq_eora_file;      // Optional --fitq-eora <path.bin> (FITQ11V1 container)
    float fitq_eora_c = 0.45f;       // Family B MoE W1 EoRA-First Early-Exit conformal multiplier
    bool  fitq_nonmoe = true;        // --fitq-nonmoe 0|1 (Family A Dense + Family C Shared/Dense W2)
    bool  fitq_w1 = true;            // --fitq-w1 0|1 (Family B MoE W1)
    bool  fitq_w2 = true;            // --fitq-w2 0|1 (Family C MoE W2)
    int   fitq_max_m = 16;           // Max decode batch M for single-read FITQ dispatch when native prefill weights exist (1..16)
    // Wave 5E / V10.6 Zero-KL Silicon, Drafting & Concurrency flags
    bool  v10_dyn_morph = false;     // 0-Sync CUDA 13 4-Way Dynamic Morph: {Tree-5 (M=5), Chain-4 (M=5), Chain-6 (M=7), Chain-11 (M=12)}
    bool  v10_dyn_morph_c11 = true;  // Enable 4th branch Chain-11 (M=12) on ultra-confident structured/code runs (0.0000 KL!)
    float stoch_draft_temp_scale = 0.80f; // Decoupled draft temp T_d = scale * T for Wave 5C Block/Tree5 exact T>0 verify (0.0000 KL!)
    bool  use_int8_wideres_prefill = true;  // Group-32 INT8 wide residual for T >= 1024 (-41.5 ms at 8K, verified 0.657 NLL!)
    bool  cert_lm_head = false;             // V11 Wave 2A: Bijective 0-ULP Certified AffQ4 LM Head (default ON for v11-lossless)
    bool  v11_pf_wht16_shadows = false;     // V11 Prefill-Only 19-step MSE WHT16-NVFP4 shadows on 24/28 shared_w2 + 24/32 smooth GDP wo (T<=64 stays exact FP8!)
    // V12.1 / V13 Strictly Zero-KL Silicon & Speculative Flags
    bool  tree_safe_affq4_seeds_v12 = true; // Tree-safe AffQ4 Stage-0 seed packer (fixes tree leaf linear-chain bug)
    bool  sam_tree_v12 = false;             // Per-request SamTree multi-branch verify in C1 greedy (--no-global-sam compliant!)
    bool  gdp_pingpong_swap_v12 = false;    // Zero-copy GDP live<->shadow ping-pong swap on full linear accept
    int   c1_l2_persist_mib = 0;            // C1-only <=4 MiB L2 persisting hot slab (4 MiB = 2.98x hot-set @ -0.27% trunk BW)
    bool  v13_mxfp4_split = false;          // V13 split-regime MXFP4 MoE (W1_Light+W1_TC / W2_Light+W2_TC, SPARK_V13_MXFP4_SPLIT)
    bool verbose = true;

    // Convenience preset factory: "exact" | "fp8" | "turbo" | "e32" | "ultra" | "hyper"
    static EngineOptions from_preset(const std::string& name) {
        EngineOptions o;
        if (name == "exact") {
            return o;
        } else if (name == "fp8") {
            o.quant_gdp = WeightDType::FP8; o.quant_latent = WeightDType::FP8; o.quant_lm_head = WeightDType::FP8;
            o.use_h2_moe = true; o.use_h2_fp8 = true; o.draft_head = DraftHeadMode::W2;
            o.use_fp8_prefill = true; o.use_w4a4_moe_prefill = true;
        } else if (name == "turbo") {
            o.quant_gdp = WeightDType::MXFP4; o.quant_latent = WeightDType::MXFP4; o.quant_lm_head = WeightDType::MXFP4;
            o.use_h2_moe = true; o.use_h2_fp8 = true; o.draft_head = DraftHeadMode::W2;
            o.use_fp8_prefill = true; o.use_w4a4_moe_prefill = true;
        } else if (name == "e32") {
            o.quant_gdp = WeightDType::INT4; o.quant_shared = WeightDType::INT4; o.quant_dense = WeightDType::INT4;
            o.quant_latent = WeightDType::FP8; o.quant_lm_head = WeightDType::INT4; o.quant_mtp = WeightDType::INT4;
            o.use_h2_moe = true; o.use_h2_fp8 = true; o.draft_head = DraftHeadMode::W2; o.draft_vocab_size = 0;
            o.use_fp8_prefill = true; o.use_w4a4_moe_prefill = true;
            o.fast_lm_head = true;
        } else if (name == "ultra") {
            o.quant_gdp = WeightDType::W3; o.quant_shared = WeightDType::INT4; o.quant_dense = WeightDType::INT4;
            o.quant_latent = WeightDType::FP8; o.quant_lm_head = WeightDType::INT4; o.quant_mtp = WeightDType::INT4;
            o.use_h2_moe = true; o.use_h2_fp8 = true; o.draft_head = DraftHeadMode::W2; o.draft_vocab_size = 0;
            o.use_fp8_prefill = true; o.use_w4a4_moe_prefill = true;
            o.fast_lm_head = true;
        } else if (name == "hyper") {
            o.quant_gdp = WeightDType::W3; o.quant_shared = WeightDType::W3; o.quant_dense = WeightDType::W3;
            o.quant_latent = WeightDType::FP8; o.quant_lm_head = WeightDType::INT4; o.quant_mtp = WeightDType::INT4;
            o.quant_router = WeightDType::FP8;
            o.use_h2_moe = true; o.use_h2_fp8 = true; o.draft_head = DraftHeadMode::W2; o.draft_vocab_size = 0;
            o.use_fp8_prefill = true; o.use_w4a4_moe_prefill = true;
            o.fast_lm_head = true;
            o.max_mtp_depth = 0;
            o.mtp_conf_thresh = 0.38f;
            o.enable_prompt_lookup = true;
        } else if (name == "v4") {
            o.quant_gdp = WeightDType::Q3NL; o.quant_dsa = WeightDType::Q3NL;
            o.quant_shared = WeightDType::Q3NL; o.quant_dense = WeightDType::Q3NL;
            o.quant_latent = WeightDType::FP8; o.quant_lm_head = WeightDType::INT4;
            o.quant_mtp = WeightDType::BF16; o.quant_router = WeightDType::FP8;
            o.quant_moe = MoeQuantMode::Q3Nl;
            o.use_h2_moe = true; o.use_h2_fp8 = true; o.draft_head = DraftHeadMode::W2; o.draft_vocab_size = 0;
            o.use_fp8_prefill = true; o.use_w4a4_moe_prefill = true;
            o.fast_lm_head = true;
            o.max_mtp_depth = 0;
            o.mtp_conf_thresh = 0.38f;
            o.enable_prompt_lookup = true;
        } else if (name == "v6-lossless" || name == "v6-lossless-k8") {
            // V6 Zero-File Lossless Tier: Native MXFP4 MoE (k=8 batch-union) + INT4/FP8 Non-MoE + BF16 MTP/Router
            // Exact 262K-vocab KL=0.0357 (Med 0.011), PPL +1.81%, 80.3% GPQA-Diamond, 66.0% LiveCodeBench!
            o.quant_gdp = WeightDType::INT4; o.quant_dsa = WeightDType::BF16;
            o.quant_shared = WeightDType::INT4; o.quant_dense = WeightDType::INT4;
            o.quant_latent = WeightDType::FP8; o.quant_lm_head = WeightDType::INT4;
            o.quant_mtp = WeightDType::BF16; o.quant_router = WeightDType::BF16;
            o.quant_moe = MoeQuantMode::Mxfp4;
            o.moe_k_min = 8; o.moe_tail_thresh = 1.0f;
            o.use_h2_moe = true; o.use_h2_fp8 = true; o.draft_head = DraftHeadMode::W2; o.draft_vocab_size = 0;
            o.use_fp8_prefill = true; o.use_nvfp4_prefill = true; o.use_w4a4_moe_prefill = true;
            o.fast_lm_head = true; o.enable_prompt_lookup = true;
        } else if (name == "v6-lossless-k10") {
            // V6 Zero-File Exact-Top10 Tier: KL=0.0362, PPL +1.83%, 80.8% GPQA, 80.2% MMLU-Pro, 68.0% LCB (beats Native!)
            o = from_preset("v6-lossless");
            o.moe_k_min = 10;
        } else if (name == "v6-crown") {
            // V6 Crown Quality+Speed Tier: 3.25 bpw Q3_NL MoE (pair with --moe-wht64-file moe_wht64_ldlq_325.bin)
            // Exact 262K-vocab KL=0.0814 (Med 0.018), PPL +6.00%, 79.3% GPQA-Diamond, 80.0% MMLU-Pro, 61.0% LCB!
            o = from_preset("v6-lossless");
            o.quant_moe = MoeQuantMode::Q3Nl;
            o.moe_k_min = 8; o.moe_tail_thresh = 1.0f;
        } else if (name == "v6-turbo") {
            // V6 Max-Speed Tier: Q3_NL TC Non-MoE + 2.25 bpw LDLQ MoE (--moe-wht64-file moe_wht64_ldlq_225.bin) + LExI-3
            o = from_preset("v4");
            o.use_nvfp4_prefill = true;
            o.moe_k_min = 6; o.moe_k_schedule = 3; o.moe_tail_thresh = 1.0f;
        } else if (name == "v7-lossless") {
            // V7 True-Lossless 962-Problem-Verified Champion (0 extra files, 80.84% macro avg — beats Native k=10 80.58%!):
            //   - GPQA-Diamond 82.83% (+2.53%), MMLU-Pro 81.00% (+1.00%), HumanEval 94.51% (+1.81%), LiveCodeBench 65.00%
            //   - Cumulative probability-mass routing (k_min=6, LosslessUShape sched=5, mass=0.94, tail=0.09 + batch-union)
            //   - Full-accuracy fast MTP drafter (INT4 dense + MXFP4 MoE k=8, FP8 KV, 65K rank-sorted draft shortlist)
            //   - Zero-KL Trunk Fusions (fused write+dual-read, dual-stream Shortcut-MoE || Mixer+Shared, MXFP4-S2)!
            o = from_preset("v6-lossless");
            o.moe_k_min = 6;
            o.moe_k_schedule = 5;
            o.moe_mass_thresh = 0.94f;
            o.moe_tail_thresh = 0.09f;
            o.quant_mtp = WeightDType::INT4;
            o.quant_router = WeightDType::FP8;
            o.mtp_moe_quant = MoeQuantMode::Mxfp4;
            o.mtp_moe_k = 8;
            o.mtp_fp8_kv = true;
            o.draft_vocab_size = 65536;
            o.batch_mtp_depth = 0; // 0 = auto (B<=4 -> K=3 with M<=16 fused V10; B>=5 -> K=1)
            o.dual_stream_moe = true;
            o.use_mxfp4_s2 = true;
        } else if (name == "v7-lossless-k8") {
            // V7 True-Lossless Fixed-k8 Tier (0.00000 KL delta vs v6-lossless, 94.2 tok/s C1!)
            o = from_preset("v7-lossless");
            o.moe_k_min = 8;
            o.moe_k_schedule = 0;
            o.moe_mass_thresh = 0.0f;
            o.moe_tail_thresh = 1.0f;
        } else if (name == "v7-lossless-k10") {
            // V7 True-Lossless Exact-Top10 Tier: exact top-10 trunk MoE (80.8% GPQA / 68.0% LCB)!
            o = from_preset("v7-lossless-k8");
            o.moe_k_min = 10;
        } else if (name == "v8-lossless" || name == "v8-lossless-k10") {
            // V8 Zero-File Lossless Exact-k10 Champion (GB10 sm_121a, CUDA 13.0):
            //   - All-4-site ReLU^2 activation-sparse w2_col + s2_col_s2 (exact k=10 routed MoE + FP8 Shared/Dense W2!)
            //   - Online 19-step MSE WHT16-NVFP4 non-MoE + Weight-XRay MXFP8 protection on GDP wo & DSA & LM head!
            //   - 48-CTA Deferred-Commit Ping-Pong GDP + SM121 PDL + 96-CTA L2-Ring WY Prefill + 0.26ms Catchup Replay!
            //   - Early-TMA OMMA.SF.16864 w2_col MoE + QMMA.SF.16832 MXFP8 + Grouped HMMA DSA + Split-K MQA + VMM KV!
            o = from_preset("v7-lossless");
            o.quant_gdp = WeightDType::WHT16_NVFP4;
            o.keep_gdp_wo_fp8 = true;
            o.keep_last_dense_fp8 = true;
            o.quant_dsa = WeightDType::FP8;
            o.quant_shared = WeightDType::WHT16_NVFP4;
            o.quant_dense = WeightDType::FP8;
            o.quant_latent = WeightDType::FP8;
            o.quant_lm_head = WeightDType::FP8;
            o.quant_mtp = WeightDType::WHT16_NVFP4;
            o.quant_router = WeightDType::BF16;
            o.quant_moe = MoeQuantMode::Mxfp4;
            o.moe_k_min = 10;
            o.moe_k_schedule = 0;
            o.moe_mass_thresh = 1.0f;
            o.moe_tail_thresh = 1.0f;
            o.mtp_moe_quant = MoeQuantMode::Mxfp4;
            o.mtp_moe_k = 10;
            o.mtp_fp8_kv = true;
            o.draft_head = DraftHeadMode::W2;
            o.draft_vocab_size = 65536;
            o.fast_lm_head = true;
            o.dual_stream_moe = true;
            o.use_mxfp4_s2 = true;
            o.enable_prompt_lookup = true;
            o.use_sparse_w2 = true;
            o.use_gdp_v8 = true;
            o.enable_pdl = true;
            o.use_prefill_v8 = true;
            o.use_dsa_v8 = true;
            o.use_vmm_kv = true;
            o.vision_fp8 = true;
            o.use_mtp_kv_refresh = true;
            o.use_gpu_leviathan = true;
            o.use_fp8_prefill = true;
            o.use_nvfp4_prefill = true;
            o.use_w4a4_moe_prefill = true;
        } else if (name == "v8-lossless-turbo") {
            // V8 Adaptive-k6m94 Turbo A/B Tier (same v8 stack, WHT16-NVFP4 GDP wo + adaptive k6m94 routing!)
            o = from_preset("v8-lossless");
            o.keep_gdp_wo_fp8 = false;
            o.moe_k_min = 6;
            o.moe_k_schedule = 5;
            o.moe_mass_thresh = 0.94f;
            o.moe_tail_thresh = 0.09f;
        } else if (name == "v9-exact") {
            // V9 Exact-k10 Zero-Spectral Baseline (962-bench certified FP32 GDP S + exact k=10 + KL-budget arbitrage):
            //   - KL-Budget Arbitrage: top-4 high-crest shared_w1 FP8 + 24 WHT16-NVFP4 (-151 MB/step);
            //     all 28 shared_w2 & 32 GDP wo exact FP8; L01/L03 dense WHT16-NVFP4
            //   - Exact FP32 GDP S_state (zero long-chain drift: 82.32% GPQA, 81.80% MMLU-Pro!)
            //   - 8K Single-Chunk Prefill + Dynamic-Amax Fused WHT16->NVFP4 + Inline s1_s2/s2_col_s2 OMMA + 5ms Warm 8K
            //   - 1-Graph T>0 Leviathan (top_p/top_k) + K=31 SAM + Batched prefill_batch()
            o = from_preset("v8-lossless");
            o.quant_shared = WeightDType::WHT16_NVFP4;
            o.keep_gdp_wo_fp8 = true;
            o.v9_kl_arbitrage = true;
            o.v9_shared_w2_fp8 = true;
            o.gdp_state_fp8 = false;
            o.w2_mlp768 = false;
            o.mtp_morph = false;
            o.mtp_morph_tau = 0.437f;
            o.moe_k_min = 10;
            o.moe_k_schedule = 0;
            o.moe_mass_thresh = 1.0f;
            o.moe_tail_thresh = 1.0f;
            o.moe_adaptive_ratio = 0.0f;
            o.w1_spectral_c = 0.0f;
        } else if (name == "v9-lossless") {
            // V9 Certified Lossless Champion (ALL 4 962-bench gates PASSED: 82.32% GPQA, 81.80% MMLU-Pro, 94.51% HumanEval, 65-69% LCB!):
            //   - Everything in v9-exact (FP32 GDP S, exact k=10, KL-budget arbitrage, dynamic-amax 8K prefill, 5ms Warm 8K)
            //   - Spectral Principal-Subspace Conformal W1 Early-Exit (c=4.5, tau=0.0, H_w1 basis, 26/28 deep MoE layers ON, 0.000 KL!)
            o = from_preset("v9-exact");
            o.w1_spectral_c = 4.5f;
            o.w1_spectral_tau = 0.0f;
        } else if (name == "v9-lossless-turbo") {
            // V9 Adaptive-Routing Turbo Tier (v9-lossless + V9EdgeProtected sched=6 avg_k~7.3, MeanKL <= 0.011!):
            o = from_preset("v9-lossless");
            o.moe_k_min = 6;
            o.moe_k_schedule = 6;
            o.moe_mass_thresh = 0.955f;
            o.moe_adaptive_ratio = 0.045f;
            o.moe_tail_thresh = 0.09f;
        } else if (name == "v10-exact") {
            // V10 Pure-Silicon Bit-Exact Baseline (0.0000 extra KL over v9-exact!):
            //   - In-Place/Sidecar Bijective MXFP4 Bit-Plane W1 (c=1.0 exact 0.0 err)
            //   - Zero-Atomic Col-Sparse FP8 shared_w2 (H=4096/12288, M=1..12, -1.1 ms/step FREE)
            //   - Hardware FP16 RNE Contiguous GDP S_state (12.0 MiB/slot, max_steps=12, ALL 32 slots!)
            //   - Zero-Atomic Deterministic w2_mlp768 v3 (T>=32, 100% bit-exact!)
            //   - DoSA++ Exact 1M Page Pruning + opt-in --bushy-tree5 (Exact T>0 Bushy Stochastic Tree-5)
            //   - K=1 Batched MTP default B=8 (C16 K=0 beats K=1; override via --batch-mtp 16) + cap_e3 L43 tail-skip fix!
            o = from_preset("v9-exact");
            o.w1_spectral_c = 0.0f;
            o.w1_bitplane_c = 1.0f;
            o.w1_bitplane_csign = 0.0f;
            o.w1_bitplane_inplace = false;
            o.gdp_state_fp8 = false;
            o.gdp_state_fp16 = true;
            o.shared_w2_sparse_v10 = true;
            o.w2_mlp768 = true;
            o.w2_mlp768_det = true;
            o.bushy_tree5 = false;
            o.dosa_v10 = true;
            o.prefill_sp24 = false;
            o.batch_mtp_max_b = 8;
            o.draft_vocab_size = 32768; // Wave 7B: 3-Tier FR-Spec 32K ASCII+Punct + DynOOV-512 (+ auto 49K Western-Latin tier -> 0.0000 KL!)
            o.v10_dyn_morph = true;     // Wave 7B: Calibrated Renewal-Reward 3-Way Morph (Tree-5 / Chain-4 / Chain-6, 0-sync, 0.0000 KL!)
        } else if (name == "v10-lossless") {
            // V10 Certified True-Lossless Frontier Champion (MeanKL <= 0.010, Top5 == 100.00%!):
            //   - Everything in v10-exact + Conformal Bijective MXFP4 Bit-Plane W1 (c=0.45, 41.7% W1 DRAM save,
            //     MeanKL=0.00883 vs v9 0.00926, replaces v9 Spectral W1 0.81 GiB d_P16!)
            //   - prefill_sp24 stays opt-in via --prefill-sp24 (cuBLASLt NVFP4/FP8 is faster on dense/shared W2!)
            o = from_preset("v10-exact");
            o.w1_bitplane_c = 0.45f;
            o.prefill_sp24 = false;
        } else if (name == "v10-crown" || name == "v10-lossless-turbo") {
            // V10-Crown Recommended Native 4-Bit Preset (v10-lossless + Edge-Protected Adaptive Routing:
            //   sched=6, k_min=6, mass=0.955, ratio=0.045, MeanKL=0.0100, Top5=100%, 0 extra quant files!
            //   V10.4: B=1 (T<=8) keeps W1 bit-plane c=0.45 for peak C1 decode; M=9..16 uses Tensor Core MXFP4 W1!)
            o = from_preset("v10-lossless");
            o.moe_k_min = 6;
            o.moe_k_schedule = 6;
            o.moe_mass_thresh = 0.955f;
            o.moe_adaptive_ratio = 0.045f;
            o.moe_tail_thresh = 0.09f;
        } else if (name == "v10-turbo") {
            // V10-Turbo Frontier Champion (v10-lossless + 3INST QTIP-2b + Decoupled SVD-EoRA r=16 Hyb W1, EstKL=0.0212 w/ 6L protection!):
            //   - Inherits v10-lossless (FP16 RNE GDP, shared_w2_sparse_v10, w2_mlp768_det, DoSA++, Wave 3A GDP/W2/Shared,
            //     exact MXFP4-S2 W2, exact k=10 routing; pair with --qtip-eora-w1 <path.bin> and optional --v10-turbo-adaptive!)
            o = from_preset("v10-lossless");
            o.qtip_eora_c = 0.45f;
        } else if (name == "v10-fitq-turbo") {
            // V10-FITQ-Turbo (`FITQ11V1`) Unified 3-Family Fractional Trellis + EoRA Champion:
            //   - Inherits v10-turbo defaults + enables FITQ11V1 dispatch (pair with --fitq-eora <path.bin>,
            //     supports --v10-turbo-adaptive, --free-mxfp4-prefill, and granular --fitq-{nonmoe,w1,w2} toggles!)
            o = from_preset("v10-turbo");
            o.fitq_eora_c = 0.45f;
            o.fitq_nonmoe = true;
            o.fitq_w1 = true;
            o.fitq_w2 = true;
        } else if (name == "v11-lossless") {
            // V11 Certified True-Lossless Frontier Champion:
            //   - Exact k=10 routing + 0-ULP Certified Bijective AffQ4 LM Head (with DFlash2 top-4 seeds + early-reject)
            //   - Keeps shared_w2 and GDP wo in 100% exact MXFP8 (v11_pf_wht16_shadows=false); DFlash2 defaults to B=16 ladder!
            //   - All verified V11 GB10 winners: PR #22/#23, Issue #21 fixes, Prefill 12K+ (Split-2 GDP + M=8K wo +
            //     Direct WideResid->WHT16-NVFP4 + scMXFP8 + DSA-MQA-MXFP8 + up_proj L2), DoSA++ Super-Box (>= 8192).
            o = from_preset("v10-lossless");
            o.cert_lm_head = true;
            o.v11_pf_wht16_shadows = false;
            o.dflash_block_size = 16;
            o.relu2_tau = 0.0f;
        } else if (name == "v11-crown") {
            // V11-Crown Zero-Extra-File Frontier Champion:
            //   - Edge-protected adaptive routing (k_min=6, sched=6) + fast W2 3-tier shortlist LM head
            //   - Prefill 12K+ core; optional WHT16-NVFP4 prefill shadows are disabled by default in v11
            //     presets (opt in via SPARK_V11_PF_WHT16_SHW2=1 / GDPWO=1; decode T<=64 stays exact FP8)
            //   - DFlash2 defaults to B=16 ({8, 12, 16} adaptive router ladder); 0 extra quant files!
            o = from_preset("v10-crown");
            o.cert_lm_head = false;
            o.v11_pf_wht16_shadows = false;
            o.dflash_block_size = 16;
            o.relu2_tau = 0.05f;
        } else if (name == "v11-turbo") {
            // V11-Turbo NonMoE Hessian-FITQ + Native MXFP4 MoE Champion (1.15 GiB patch, 12/12 Quality, 20/20 Fidelity):
            //   - Pair with --fitq-eora v11_fitq_nonmoe_hessian_patch.bin (only 1.15 GiB VRAM; MoE stays native MXFP4!)
            //   - Includes edge-protected adaptive routing (k_min=6) + fitq_max_m=16 single-read + Prefill 12.2K+ core (WHT16 shadows off by default) + DoSA++ + DFlash2 B=16!
            o = from_preset("v10-fitq-turbo");
            o.cert_lm_head = false;
            o.v11_pf_wht16_shadows = false;
            o.dflash_block_size = 16;
            o.relu2_tau = 0.0f;  // Preserve 12/12 Quality (statement-redact) on top of FITQ NonMoE + adaptive k=6
            o.fitq_nonmoe = true;
            o.fitq_w1 = false;
            o.fitq_w2 = false;
            o.fitq_max_m = 16;
            o.moe_k_min = 6;
            o.moe_k_schedule = 6;
            o.moe_mass_thresh = 0.955f;
            o.moe_adaptive_ratio = 0.045f;
            o.moe_tail_thresh = 0.09f;
        } else if (name == "v12-lossless") {
            // V12 Certified True-Lossless Champion:
            //   - Exact k=10 routing + 0-ULP Certified Bijective AffQ4 LM Head + GDP PTX 8.10 deterministic ring WY
            //   - Zero-NLL v12 prefill wins: deterministic cold-W ratio autotuner, contiguous split2 FUSED_GDP_BD=2,
            //     DSA_DROP_NORM=1, prefill_reallocs=0, WHT16 shadows OFF (lossy: null with wide margin)
            //   - Fast DFlash2 NVFP4 fc + FP8 KV + M<=32 fast sparse-list W2 + tau_eff nz_mask (PA_MOE_SPEC/EVICT off for exact lossless)
            o = from_preset("v11-lossless");
            o.c1_l2_persist_mib = 0;
            o.gdp_pingpong_swap_v12 = true;
            o.v13_mxfp4_split = false;
        } else if (name == "v12-crown") {
            // V12.1-Crown Zero-Extra-File Frontier Champion:
            //   - All V12-Lossless deterministic prefill + M<=32 decode wins (11.2K+ 32K / 10.68K 131K cold prefill, 0-spill build)
            //   - Proven 196/200 (98.0%) GSM8K-200 + 148.27 tok/s Decode GM + 14.34s C4 + 352+ C8!
            //   - PA-MoE-Spec (T>=8, unbroken 28L SM121a PDL on T<=7) + calibrated EVICT + Thinking-ON fixes
            o = from_preset("v11-crown");
            o.relu2_tau = 0.05f;
            o.c1_l2_persist_mib = 0;
            o.gdp_pingpong_swap_v12 = true;
            o.sam_tree_v12 = false;
            o.v13_mxfp4_split = false;
        } else if (name == "v12-turbo") {
            // V12-Turbo NonMoE Hessian-FITQ (+ optional QTIP W1 V11-HMMA M<=16 stack) Champion:
            //   - Pair with --fitq-eora v11_fitq_nonmoe_hessian_patch.bin (1.15 GiB) and optional --qtip-eora-w1 (10.31 GiB)
            //   - Includes all V12-Crown prefill, PA-MoE-Spec (T>=8), ping-pong GDP swap, EVICT + Rate Bandit, and M<=32 decode wins!
            o = from_preset("v11-turbo");
            o.gdp_pingpong_swap_v12 = true;
        } else {
            throw std::invalid_argument("unknown preset: " + name);
        }
        return o;
    }
};

// Continuous-Batched (B = 1..4) MTP-3 Step Input/Output Structs (zero-dep C++17 ABI for Scheduler & Serving Lead!)
struct BatchStepIn {
    int32_t next_tok = 0;       // Verified token entering trunk verify slot 0
    int32_t sync_toks[9] = {};  // Previously accepted tokens to sync into MTP (when n_sync > 0; up to 9 for MTP-6/PL!)
    int n_sync = 0;             // 0 = first round (use seeded d0); 1..9 = sync accepted tokens -> d0
    int32_t d0 = 0;             // Seeded first draft token when n_sync == 0
    int kv_pos = 0;             // Current logical trunk KV position for this slot
    int mtp_pos = 0;            // Current logical MTP KV position for this slot
    float temperature = 0.0f;   // 0 = greedy; > 0 = Top-512 stochastic extraction
    float min_p = 0.0f;
    bool allow_shortlist = true;
    int32_t bias_token_id = -1; // Optional Think-Guard logit bias token ID (e.g. [/THINK])
    float bias_value = 0.0f;    // Additive logit bias applied before argmax / Top-512
    int32_t ban_token_id = -1;  // Optional banned token ID (e.g. [TOOL_CALLS] when tools absent -> -1e30f)
    int n_draft_override = 0;   // 0 = use MTP drafts; >0 = caller-provided draft tokens (e.g. per-slot suffix)
    int32_t draft_override[4] = {}; // indexed by verify slot k (k=1..3), token for that position
};

struct BatchStepOut {
    int32_t verify_toks[4] = {}; // [next_tok, d0, d1, d2]
    int32_t target_toks[4] = {}; // Greedy argmax targets (valid when temperature == 0)
    // Optional stochastic Top-512 outputs (caller-owned [4 * 512] buffers when temperature > 0)
    int32_t* out_cand_ids = nullptr;
    float*   out_cand_vals = nullptr;
};

#ifndef CHONK_NVFP4_PACKED_WEIGHT_DEFINED
#define CHONK_NVFP4_PACKED_WEIGHT_DEFINED
struct Nvfp4PackedWeight {
    uint8_t* w_e2m1         = nullptr; // [pad128(N), K/2] packed E2M1 nibbles
    uint8_t* s_ue4m3        = nullptr; // [pad128(N), pad4(K/16)] 128x4 swizzled UE4M3 scales
    float*   d_global_scale = nullptr; // [1] device FP32 global tensor scale S_W
    int      N              = 0;
    int      K              = 0;
    bool     is_rotated     = false;   // true when packed in Bent-WHT-64 rotated domain (Q3_NL/Q2_NL)
};
#endif

struct FitqDense2DGpu {
    bool loaded = false;
    uint8_t rate = 0;            // spark_v11::fitq_eora::V11TrellisRate
    uint8_t codec = 0;           // spark_v11::fitq_eora::V11TrellisCodec
    uint32_t eora_rank = 0;
    bool project_x_perp = true;
    bool seeded_scale3 = true;
    bool has_sq = false;
    void* d_slab = nullptr;
    size_t slab_bytes = 0;
    const __half*   sq_scale = nullptr;
    const __half*   v_eora = nullptr;
    const __half*   u_eora = nullptr;
    const uint32_t* w_trellis = nullptr;
    const uint16_t* s_g64 = nullptr;
};

struct FitqW2ColSpGpu {
    bool loaded = false;
    uint8_t rate = 0;            // spark_v11::fitq_eora::V11TrellisRate
    uint8_t codec = 0;           // spark_v11::fitq_eora::V11TrellisCodec
    bool seeded_scale3 = true;
    void* d_slab = nullptr;
    size_t slab_bytes = 0;
    const uint32_t* w_col_trellis = nullptr;
    const uint16_t* s_col_g64 = nullptr;
};

struct LinearWeight {
    int out_dim = 0;
    int in_dim = 0;
    WeightDType dtype = WeightDType::BF16;
    uint8_t* w_fp8 = nullptr;          // [out_dim, in_dim] F8_E4M3 (when dtype == FP8)
    uint8_t* w_mxfp4 = nullptr;        // [out_dim, in_dim / 2] packed E2M1 (when dtype == MXFP4)
    uint8_t* s_ue8m0 = nullptr;        // [out_dim, in_dim / 32] U8 (when FP8 or MXFP4)
    uint8_t* s_ue8m0_swiz = nullptr;   // [pad128(out_dim), pad4(in_dim / 32)] pre-swizzled 128x4 MXFP8 scales (V10.6)
    uint8_t* w_int4 = nullptr;         // [out_dim, in_dim / 2] packed LOP3 INT4 (when dtype == INT4)
    __half2* sm_int4 = nullptr;        // [out_dim, in_dim / 32] (.x=scale, .y=min) (when dtype == INT4 && !is_sym_int4)
    __half*  s_sym_int4 = nullptr;     // [out_dim, in_dim / 32] FP16 symmetric scale (when dtype == INT4 && is_sym_int4)
    bool     is_sym_int4 = false;      // V7 Symmetric INT4-g32 (4.50 bpw, zero min/gsum32)
    uint4* w_w3 = nullptr;             // [out_dim, in_dim / 32] packed 16B W3+SM (when dtype == W3)
    uint8_t* qnl_mag = nullptr;        // [out_dim, in_dim / 4] packed Bent-WHT-64 Q3_NL/Q2_NL mag plane
    uint8_t* qnl_sgn = nullptr;        // [out_dim, in_dim / 8] packed Q3_NL sign plane (null for Q2_NL)
    __half*  qnl_scale = nullptr;      // [out_dim, in_dim / 64] FP16 per-64-group sigma scale
    __nv_bfloat16* w_bf16 = nullptr;   // [out_dim, in_dim] BF16 (when dtype == BF16)
    Nvfp4PackedWeight nvfp4;           // V6 Pre-packed Blackwell NVFP4 weight for zero-unpack dense prefill
    kernels::Wht16Nvfp4Weight wht16;   // V8 Online WHT-16 MSE-NVFP4 weight (decode + zero-dup 128x4 prefill!)
    kernels::DenseW2ColFp8 dense_w2_col_fp8; // V8 Column-major MXFP8 sparse W2 for Shared & Dense MLP!
    kernels::DenseW2ColNvfp4 dense_w2_col_nvfp4; // Wave 5B Column-major CTA-tile-major NVFP4 sparse W2 (L01/L03 Dense!)
    bool dense_w2_col_fp8_tilemajor = false;   // Wave 5B CTA-tile-major repacked DenseW2ColFp8
    bool dense_w2_col_nvfp4_tilemajor = false; // Wave 5B CTA-tile-major packed DenseW2ColNvfp4
    bool l2_persist = false;                   // Wave 5E 18 MiB L2-pinned MTP hot slab (use L2::evict_last!)
    uint8_t nv4_pf_group = 0;                  // V10.7 per-projection NVFP4 prefill routing bitmask group
    uint8_t* w_sp24_mxfp4 = nullptr;   // V10 optional MXFP4 E2M1 row-major shadow for 2:4 OMMA.SF.SP prefill W2
    uint8_t* s_sp24_ue8m0 = nullptr;   // V10 optional UE8M0 scales for 2:4 OMMA.SF.SP prefill W2
    FitqDense2DGpu fitq_dense;         // V11 FITQ-EoRA Family A Dense 2D 16x16 WHT + EoRA (+ optional SmoothQuant)
    FitqW2ColSpGpu fitq_w2_colsp;      // V11 FITQ-EoRA Family C 1D Left-WHT64 Col-Sparse (Shared/Dense W2)
    bool is_fp8() const { return dtype == WeightDType::FP8; }
    bool is_mxfp4() const { return dtype == WeightDType::MXFP4; }
    bool is_int4() const { return dtype == WeightDType::INT4; }
    bool is_w3() const { return dtype == WeightDType::W3; }
    bool is_q3nl() const { return dtype == WeightDType::Q3NL; }
    bool is_q2nl() const { return dtype == WeightDType::Q2NL; }
    bool is_wht16() const { return dtype == WeightDType::WHT16_NVFP4; }
};

struct WideResConnWeights {
    __nv_bfloat16* read_logit = nullptr;      // [3]
    __nv_bfloat16* write_logit = nullptr;     // [3]
    __nv_bfloat16* retention_logit = nullptr; // [3]
};

struct GdpLayerWeights {
    __nv_bfloat16* attention_norm = nullptr;  // [3072]
    WideResConnWeights conn;
    LinearWeight wqkv_gate;                   // Fused [18432, 3072] = [wq(3072); wk(9216); wv(4608); wo_gate(1536)]!
    LinearWeight w_decay_beta;                // Fused [96, 3072] = [w_decay(24); w_beta(72)] (always BF16)
    Nvfp4PackedWeight wqkv_gate_bd_pf;        // V11 Fused [18560, 3072] = [wqkv_gate(18432); w_decay_beta(96); zeros(32)] prefill NVFP4 slab
    LinearWeight wo;                          // [3072, 1536]
    __nv_bfloat16* q_conv1d = nullptr;        // [3072, 4]
    __nv_bfloat16* k_conv1d = nullptr;        // [9216, 4]
    __nv_bfloat16* v_conv1d = nullptr;        // [4608, 4]
    __nv_bfloat16* A_log = nullptr;           // [24]
    __nv_bfloat16* dt_bias = nullptr;         // [24]
    __nv_bfloat16* o_norm = nullptr;          // [1536]
};

struct DsaLayerWeights {
    __nv_bfloat16* attention_norm = nullptr;  // [3072]
    WideResConnWeights conn;                  // unused for MTP
    LinearWeight wqkv;                        // Fused [4608, 3072] = [wq(4096); wk(256); wv(256)] MXFP8!
    LinearWeight wo;                          // [3072, 4096] MXFP8
    // 4-head Lightning Indexer
    __nv_bfloat16* idx_q_norm_w = nullptr;    // [3072] LayerNorm weight
    __nv_bfloat16* idx_q_norm_b = nullptr;    // [3072] LayerNorm bias
    LinearWeight idx_wq_b;                    // [512, 3072] MXFP8
    LinearWeight idx_wk;                      // [128, 3072] BF16
    __nv_bfloat16* idx_k_norm_w = nullptr;    // [128] LayerNorm weight
    __nv_bfloat16* idx_k_norm_b = nullptr;    // [128] LayerNorm bias
    LinearWeight idx_weights_proj;            // [4, 3072] BF16
    // V11 Pre-packed MXFP8 shadows for prefill reuse_x on d_qmma_x_e4m3_ (decode stays exact BF16!)
    uint8_t* idx_wk_fp8_pf = nullptr;         // [128, 3072] E4M3
    uint8_t* idx_wk_sf_swiz_pf = nullptr;     // [128, 96] 128x4 swizzled UE8M0
    uint8_t* idx_w_fp8_pf = nullptr;          // [16, 3072] E4M3 (rows 4..15 zeroed)
    uint8_t* idx_w_sf_swiz_pf = nullptr;      // [128, 96] 128x4 swizzled UE8M0
};

struct DenseFfnWeights {
    __nv_bfloat16* ffn_norm = nullptr;        // [3072]
    WideResConnWeights conn;
    LinearWeight w1;                          // [12288, 3072] MXFP8
    LinearWeight w2;                          // [3072, 12288] MXFP8
};

struct QtipEoraW1LayerGpu {
    bool loaded = false;
    uint8_t layer_mode = 0;                                             // V10W1QuantMode (0=MXFP4_EXACT, 2=QTIP2B_EORA16_HYB)
    void* d_slab = nullptr;                                             // Single contiguous GPU slab backing layer payload
    size_t slab_bytes = 0;
    const __half* v16_shared = nullptr;                                 // [16, 768] FP16 shared orthonormal basis (inside d_slab)
    const uint4** w_qtip_ptrs = nullptr;                                // [E] device ptrs -> [N_mid, 12] uint4 (inside d_slab)
    const spark_v10::qtip_eora_w1::U16HybRow** u16_hyb_ptrs = nullptr;  // [E] device ptrs -> [N_mid] U16HybRow (inside d_slab)
    const __half** s_g64_ptrs = nullptr;                                // [E] nullable device ptrs -> [N_mid, 12] __half (inside d_slab)
    const float** u_col_sc_ptrs = nullptr;                              // [E] nullable device ptrs -> [16] float (inside d_slab)
    const uint8_t* d_expert_mode = nullptr;                             // [E] per-expert V10W1QuantMode (inside d_slab)
    bool has_g64_scales = false;
    bool project_x_perp = true;
};

struct FitqMoeW1LayerGpu {
    bool loaded = false;
    uint8_t rate = 0;            // Homogeneous layer V11TrellisRate (3.0b or 3.5b)
    uint8_t codec = 0;           // V11TrellisCodec
    bool project_x_perp = true;
    bool seeded_scale3 = true;
    void* d_slab = nullptr;
    size_t slab_bytes = 0;
    const __half*    v16_shared = nullptr;
    const uint32_t** w_trellis_ptrs = nullptr;
    const void**     u16_hyb_ptrs = nullptr;    // const spark_v11::fitq_eora::V11U16HybRowRaw* const*
    const uint16_t** s_g64_ptrs = nullptr;
    const float**    u_col_sc_ptrs = nullptr;
};

struct FitqMoeW2LayerGpu {
    bool loaded = false;
    uint8_t uniform_rate = 0;    // Non-zero iff all E experts share one rate; 0 => mixed per-expert d_exp_rates!
    uint8_t codec = 0;           // V11TrellisCodec
    bool seeded_scale3 = true;
    void* d_slab = nullptr;
    size_t slab_bytes = 0;
    const uint32_t** w2_col_ptrs = nullptr;
    const uint16_t** s2_col_ptrs = nullptr;
    const uint8_t*   d_exp_rates = nullptr;     // [E] V11TrellisRate per expert
};

struct ShortcutMoeWeights {
    __nv_bfloat16* shortcut_read_logit = nullptr; // [3] (null for MTP)
    __nv_bfloat16* shortcut_pre_norm = nullptr;   // [3072]
    __nv_bfloat16* ffn_norm = nullptr;            // [3072]
    WideResConnWeights ffn_conn;                  // unused for MTP
    LinearWeight gate;                            // [512, 3072] BF16 (forced FP32 output)
    LinearWeight gate_pf;                         // V10.7 [512, 3072] MXFP8 wide-prefill router (shares X_e4m3 w/ down_proj!)
    float* router_biases = nullptr;               // [512] F32
    LinearWeight down_proj;                       // [768, 3072] BF16 (or opt FP8)
    __nv_bfloat16* latent_norm = nullptr;         // [768]
    LinearWeight up_proj;                         // [3072, 768] BF16 (or opt FP8)
    LinearWeight shared_w1;                       // [4096, 3072] MXFP8
    LinearWeight shared_w2;                       // [3072, 4096] MXFP8
    // V10 Optional Latent LoRA adapter (`--expert-mode lora` in train_dflash_dspark_v10.py)
    __nv_bfloat16* expert_lora_a = nullptr;       // [r, 768] BF16
    __nv_bfloat16* expert_lora_b = nullptr;       // [768, r] BF16
    int expert_lora_rank = 0;
    // Contiguous GPU slabs for all 512 MXFP4 routed experts + device pointer tables
    uint8_t* exp_w1_slab = nullptr;               // [512, 4096, 384]
    uint8_t* exp_s1_slab = nullptr;               // [512, 4096, 24]
    uint8_t* exp_w2_slab = nullptr;               // [512, 768, 2048]
    uint8_t* exp_s2_slab = nullptr;               // [512, 768, 128]
    const uint8_t** d_w1_ptrs = nullptr;          // [512]
    const uint8_t** d_s1_ptrs = nullptr;          // [512]
    const uint8_t** d_w2_ptrs = nullptr;          // [512]
    const uint8_t** d_s2_ptrs = nullptr;          // [512]
    // Wave-3 MXFP4-S2: 100% bit-exact 2-bit relative UE8M0 scales (with fallback to exp_s1/s2_slab)
    uint64_t*        s1_s2_slab = nullptr;        // [E * N_mid] packed 2-bit W1 UE8M0 scales (100% bit-exact w/ fallback!)
    uint8_t*         s2_s2_base_slab = nullptr;   // [E * K_lat] W2 min_exp (or 0xFF fallback)
    uint8_t*         s2_s2_delta_slab = nullptr;  // [E * K_lat * 32] W2 4x2-bit lane-packed deltas
    const uint64_t** d_s1_s2_ptrs = nullptr;      // [E] device ptr table
    const uint8_t**  d_s2_s2_base_ptrs = nullptr; // [E] device ptr table
    const uint8_t**  d_s2_s2_delta_ptrs = nullptr;// [E] device ptr table
    // V3 Track 3: Bent-WHT-64 Q2_NL/Q3_NL Sub-4-Bit Routed Expert slabs + device pointer tables
    uint8_t* wht64_w1_mag_slab = nullptr;         // [512, 4096, 192]
    uint8_t* wht64_w1_sgn_slab = nullptr;         // [n_w1_q3, 4096, 96] (null if pure Q2_NL)
    __half*  wht64_s1_slab = nullptr;             // [512, 4096, 12]
    uint8_t* wht64_w2_mag_slab = nullptr;         // [512, 768, 1024]
    uint8_t* wht64_w2_sgn_slab = nullptr;         // [n_w2_q3, 768, 512] (null if pure Q2_NL)
    __half*  wht64_s2_slab = nullptr;             // [512, 768, 64]
    const uint8_t** d_wht64_w1_mag_ptrs = nullptr;// [512]
    const uint8_t** d_wht64_w1_sgn_ptrs = nullptr;// [512] (null if pure Q2_NL; entry nullptr for Q2 experts)
    const __half**  d_wht64_s1_ptrs = nullptr;    // [512]
    const uint8_t** d_wht64_w2_mag_ptrs = nullptr;// [512]
    const uint8_t** d_wht64_w2_sgn_ptrs = nullptr;// [512]
    const __half**  d_wht64_s2_ptrs = nullptr;    // [512]
    bool wht64_has_any_q3 = false;
    // V8 All-4-Site ReLU^2 Activation-Sparse w2_col + s2_col_s2
    kernels::S2ColS2Table s2_col_s2;
    bool has_w2_col = false;
    bool has_w2_col_t128 = false;                 // V11 Zero-VRAM in-place [E, 3, N_mid, 128 B] 128B cache-line W2 layout!
    // Wave 2A Zero-KL Static Dead-Neuron Mask (1 bit/neuron = 512 B/expert = 256 KiB/layer)
    uint32_t* w1_alive_mask = nullptr;            // [E * (N_mid / 32)]
    int32_t*  d_n_mid_alive = nullptr;            // Wave 5A [E] per-expert compacted alive neuron count
    // V10 Bijective MXFP4 Bit-Plane W1 (Plane 0/1/2 packed; aliases exp_w1_slab when --w1-bitplane-inplace!)
    uint8_t* exp_w1_bp_slab = nullptr;            // [E, N_mid, 384]
    const uint8_t** d_w1_bp_ptrs = nullptr;       // [E]
    bool has_w1_bitplane = false;
    bool w1_bp_is_split_plane = false;            // Wave 5A Split-Plane [Plane0 | Plane12] layout
    bool is_mtp_layer = false;                    // Wave 5E true for mtp_layers.0 (enables L2::evict_last!)
    // V10-Turbo Pillar 2B: 3INST QTIP-2b + Decoupled SVD-EoRA r=16 Hyb W1 (W1-only; W2 stays native MXFP4-S2!)
    QtipEoraW1LayerGpu qtip_eora;
    // V11-Turbo (`FITQ-EoRA`, FITQ11V1): Family B MoE W1 + Family C MoE W2!
    FitqMoeW1LayerGpu fitq_w1;
    FitqMoeW2LayerGpu fitq_w2;
    // V12 E2M1-ZPack lossless MoE W1 compression (SPARK_V12_E2M1_ZPACK=1)
    spark_v10::bitplane_w1::ZPackW1ExpertDesc* d_w1_zpack = nullptr; // [E] device descriptor array
    int w1_zpack_count = 0;
};

struct MtpWeights {
    bool loaded = false;
    bool has_3tap = false;                    // V7: true iff mtp_fc_3tap.weight [3072, 9216] was loaded!
    LinearWeight fc_3tap;                     // V7: optional [3072, 9216] zero-init residual 3-tap projector!
    __nv_bfloat16* norm_e = nullptr;          // [3072]
    __nv_bfloat16* norm_h = nullptr;          // [3072]
    LinearWeight mtp_linear;                  // [3072, 6144] MXFP8
    __nv_bfloat16* mtp_norm = nullptr;        // [3072]
    DsaLayerWeights dsa;
    ShortcutMoeWeights moe;
};

struct DFlashLayerWeights {
    __nv_bfloat16* input_layernorm = nullptr;          // [3072]
    __nv_bfloat16* post_attention_layernorm = nullptr; // [3072]
    __nv_bfloat16* q_norm = nullptr;                   // [128]
    __nv_bfloat16* k_norm = nullptr;                   // [128]
    __nv_bfloat16* attn_conv_base = nullptr;           // [2, 4, 3072]
    __nv_bfloat16* mlp_conv_base = nullptr;            // [2, 4, 3072]
    LinearWeight attn_conv_proj;                       // [1536, 3072]
    LinearWeight mlp_conv_proj;                        // [1536, 3072]
    LinearWeight wkv_ctx;                              // [2048, 3072] BF16 fused [k_proj; v_proj] for fast ctx ingest
    LinearWeight wqkv;                                 // [5120, 3072] quantized fused [q; k; v] for draft
    LinearWeight wo;                                   // [3072, 3072]
    LinearWeight wgu;                                  // [24576, 3072] fused [gate; up]
    LinearWeight wdown;                                // [3072, 12288]
    int window = 4096;                                 // 4096 for sliding L0..L3, 0 for full L4
    bool use_rope = true;                              // false for no_rope_layers (L4)
};

#ifndef CHONK_DFLASH_CONF_OUT_DEFINED
#define CHONK_DFLASH_CONF_OUT_DEFINED
struct DFlashConfOut {
    float   e_acc          = 0.0f; // Cumulative expected acceptance sum_{p=0}^{M-1} prod_{j<=p} q_j
    float   tail_surv      = 0.0f; // Survival probability at last drafted slot prod_{j=0}^{M-1} q_j
    float   mean_q         = 0.0f; // Mean calibrated per-slot acceptance probability
    float   e_acc_proj15   = 0.0f; // Geometric-tail projected expected acceptance up to M=15
    float   top1_probs[15] = {};   // Per-slot calibrated top-1 probabilities q_0..q_{M-1}, extrapolated M..14
    int32_t valid_len      = 0;    // Number of measured draft slots M (0..15)
};
static_assert(sizeof(DFlashConfOut) == 80, "DFlashConfOut must be 80 bytes");
#endif

struct DFlashVerifySampleCfg {
    uint64_t rng_seed    = 0ULL;
    float    temperature = 0.0f;
    float    min_p       = 0.0f;
    float    top_p       = 1.0f;
    int32_t  top_k       = 0;
};

struct DFlashVerifyResultOut {
    int32_t  accepted_path[17]  = {};
    int32_t  emitted_tokens[17] = {};
    int32_t  n_accepted         = 0;
    int32_t  n_emitted          = 0;
    int32_t  final_leaf_node    = 0;
    int32_t  next_tok           = 0;
    uint64_t packed_win_path    = ~0ULL;
    int32_t  used_tree_mode     = 0;
};

struct DFlashWeights {
    bool loaded = false;
    bool has_dspark = false;
    bool has_survival = false;
    int num_layers = 5;
    int dim = 3072;
    int inter_dim = 12288;
    int n_q_heads = 24;
    int n_kv_heads = 8;
    int head_dim = 128;
    int block_size = 16;
    int mask_token_id = 999;
    int conv_kernel = 4;
    int conv_group = 16;
    int selector_rank = 256;
    int selector_top_k = 32;
    float rms_eps = 1e-6f;
    float rope_theta = 10000.0f;
    int tap_layers[5] = {0, 10, 19, 29, 39};
    bool is_causal = false;
    bool tap_by_ckpt_idx = false;
    bool all_sliding = false;
    LinearWeight fc;                                   // [3072, 15360] BF16
    __nv_bfloat16* hidden_norm = nullptr;              // [3072]
    __nv_bfloat16* norm = nullptr;                     // [3072]
    LinearWeight sel_hidden_proj;                      // [256, 3072] BF16
    __nv_bfloat16* sel_pred_cb = nullptr;              // [262144, 256] BF16
    __nv_bfloat16* sel_succ_cb = nullptr;              // [262144, 256] BF16
    std::vector<DFlashLayerWeights> layers;
};

struct GdpLayerState {
    float* S = nullptr;                       // [24, 64, 128] FP32
    __nv_bfloat16* conv_q = nullptr;          // [24, 3, 128]
    __nv_bfloat16* conv_k = nullptr;          // [24, 3, 3, 128]
    __nv_bfloat16* conv_v = nullptr;          // [24, 3, 3, 64]
    // Legacy MTP verify checkpoints (allocated ONLY when !opts_.use_gdp_v8)
    float* S_ckpt = nullptr;                  // [n_ckpts, 24, 64, 128] FP32
    __nv_bfloat16* conv_q_ckpt = nullptr;     // [n_ckpts, 24, 3, 128]
    __nv_bfloat16* conv_k_ckpt = nullptr;     // [n_ckpts, 24, 3, 3, 128]
    __nv_bfloat16* conv_v_ckpt = nullptr;     // [n_ckpts, 24, 3, 3, 64]
    // V8 Deferred-Commit Ping-Pong Shadow + Zero-S_ckpt Delta Cache (allocated when opts_.use_gdp_v8!)
    float* S_shadow = nullptr;                // [24, 64, 128] FP32
    __nv_bfloat16* conv_q_shadow = nullptr;   // [24, 3, 128]
    __nv_bfloat16* conv_k_shadow = nullptr;   // [24, 3, 3, 128]
    __nv_bfloat16* conv_v_shadow = nullptr;   // [24, 3, 3, 64]
    kernels::GdpDeltaCache delta_cache{};     // per-layer cached deltas for 1-launch 0.26ms Catchup Replay!
    void* delta_cache_base = nullptr;         // single contiguous GPU allocation backing delta_cache
};

struct DsaLayerState {
    bool fp8_kv = true;
    bool using_vmm = false;
    kernels::Fp8KvRow528* kv_fp8 = nullptr;   // [pool_tokens] (if fp8_kv)
    __nv_bfloat16* k_bf16 = nullptr;          // [pool_tokens, 256] (if !fp8_kv)
    __nv_bfloat16* v_bf16 = nullptr;          // [pool_tokens, 256] (if !fp8_kv)
    uint8_t* idx_k_fp8 = nullptr;             // [pool_tokens, 128]
    float* idx_k_scale = nullptr;             // [pool_tokens]
    VmmSlab kv_slab;                          // Demand-paged VMM backing kv_fp8 (when using_vmm)
    VmmSlab idx_k_slab;                       // Demand-paged VMM backing idx_k_fp8 (when using_vmm)
    VmmSlab idx_s_slab;                       // Demand-paged VMM backing idx_k_scale (when using_vmm)
    __half2* dosa_page_minmax = nullptr;      // V10 DoSA++ [total_kv_pages, 128] directed-rounding FP16 {k_min, k_max}
    VmmSlab dosa_mm_slab;                     // Demand-paged VMM backing dosa_page_minmax (when using_vmm)
    kernels::DosaPageBallBound* dosa_page_ball = nullptr; // V12 Box∩Ball DoSA++ [total_kv_pages] (144 B/page)
    VmmSlab dosa_ball_slab;                   // Demand-paged VMM backing dosa_page_ball (when using_vmm)
    __half2* dosa_superbox_minmax = nullptr;  // V11 DoSA++ Level-2 Super-Box [kMaxBatchSlots, dosa_superbox_stride, 128]
    int dosa_superbox_stride = 0;             // max_superboxes_per_seq (16 pages = 1024 tokens per super-box)
    __half2* dosa_slot_superbox(int slot) const {
        return (dosa_superbox_minmax != nullptr && dosa_superbox_stride > 0 && slot >= 0)
            ? (dosa_superbox_minmax + static_cast<size_t>(slot) * static_cast<size_t>(dosa_superbox_stride) * 128ULL)
            : nullptr;
    }
};

// Optional callback fired after each block (or final norm) during golden verification
// tag examples: "embed", "block_0", "block_1", "block_5", "final_hidden", "logits"
using LayerTapFn = std::function<void(const std::string& tag, const void* d_ptr, bool is_fp32, size_t count)>;

class NemoChonkEngine {
public:
    NemoChonkEngine() = default;
    ~NemoChonkEngine();

    NemoChonkEngine(const NemoChonkEngine&) = delete;
    NemoChonkEngine& operator=(const NemoChonkEngine&) = delete;

    // Load model config & stream weights from safetensors directory into GB10 unified memory
    void load(const std::string& model_dir, const EngineOptions& opts = {});
    void free_all();

    // Reset all GDP recurrent/conv states and DSA KV caches on slot 0 to seq_len = 0
    void reset_state();

    // ========================================================================
    // V2/V3/V4 Continuous Batching (B = 1..16), Paged FP8 KV Pool (1M ctx / >5M KV),
    // 32-Slot Radix/GDP Prefix Cache & Multimodal Vision [IMG] Injection API!
    // ========================================================================
    static constexpr int kMaxBatchSlots = 64;    // V8: Up to 64 concurrent active sequences (B=33..64 via step_m1_batch!)
    static constexpr int kMaxMtpBatchSlots = 32; // V8: Up to 32 concurrent sequences in 1-Graph Batched MTP (B=1..8 k<=3, B=9..32 k=1)
    static constexpr int kMaxVerifySlots = 32;   // V8: Supports up to K=31 Suffix Big-Jump / DFlash2 verify tokens!
    static constexpr int kKvPageSize = 64;
    // Bounded CUDA-Graph cache cardinalities for variant-keyed graphs (all lazily allocated).
    static constexpr int kBatchM1GraphVariants        = 128; // 16 p_common buckets x 8 flag combos
    static constexpr int kBatchMtp3GraphVariants      = 128; // allow(2) x fast_lm(2) x sync_stride(8) x lat_tier(2) x b1_tier(2)
    static constexpr int kTrunkVerifyGraphVariants    = 8;   // allow(2) x fast_lm(2) x cap_taps(2)
    static constexpr int kDflashDraftGraphVariants    = 16;  // allow x shortlist_lm x lat_tier x b1_tier
    static constexpr int kDflashFusedGraphVariants    = 128; // all 7 fused flag bits
    static constexpr int kDflashTreeGraphVariants     = 1280;// multistem x forks(5) x 8 flag bits
    static constexpr int kMtpC1FusedGraphVariants     = 16;
    static constexpr int kMtpC1FusedSampleVariants    = 16;  // allow x fast_lm x lat_tier x b1_tier
    static constexpr int kMtpC1SampleGpuVariants      = 128; // allow x fast_lm x kr(4) x lat_tier x b1_tier x cap_df_taps
    static constexpr int kMtpC1Tree5Variants          = 16;
    static constexpr int kMtpC1Tree6Variants          = 4;
    static constexpr int kMtpC1MorphVariants          = 16;
    static constexpr int kMtpC1DynMorphVariants       = 16;  // realistic per-slot combinations
    static constexpr int kMtpC1WhileGraphVariants     = 16;  // max_k(<=6) x threshold variants
    static constexpr int kDflashV10DraftBlkVals       = 9;   // M_blk 4..12
    static_assert(kBatchM1GraphVariants >= 16 * 8, "M1 cache must cover p_common buckets x flags");
    static_assert(kBatchMtp3GraphVariants >= 2 * 2 * 8 * 4, "MTP3 cache must cover allow/fast/sync/tiers");
    static_assert(kTrunkVerifyGraphVariants >= 2 * 2 * 2, "trunk verify cache must cover allow/fast/cap_taps");
    static_assert(kDflashDraftGraphVariants >= 2 * 2 * 2 * 2, "DFlash draft cache must cover all flag bits");
    static_assert(kDflashFusedGraphVariants >= 128, "DFlash fused cache must cover all 7 flag bits");
    static_assert(kDflashTreeGraphVariants >= 2 * 5 * 128, "DFlash tree cache must cover multistem x forks x flags");
    static_assert(kMtpC1FusedGraphVariants >= 16, "MTP fused cache must cover all flag variants");
    static_assert(kMtpC1FusedSampleVariants >= 16, "MTP fused sample cache must cover allow/fast/tiers");
    static_assert(kMtpC1SampleGpuVariants >= 128, "MTP sample GPU cache must cover allow/fast/kr/tiers/cap_df_taps");
    static_assert(kMtpC1DynMorphVariants >= 16, "DynMorph cache must cover realistic per-slot variants");
    static_assert(kMtpC1WhileGraphVariants >= 16, "while cache must cover max_k x threshold variants");
    static constexpr int kDflashV10BlkVariants        = 13;  // M_blk 4..12
    static constexpr int kPeagle3MVariants            = 9;   // M 2..8
    // Small bounded key->graph cache used where a graph depends on slot plus a
    // handful of runtime-selected variants (tiers/DoSA/forks/flags).
    static constexpr uint64_t kGraphKeyInvalid = ~0ULL;
    template <int Cap>
    struct GraphVariantCache {
        cudaGraphExec_t exec[Cap] = {};
        uint64_t key[Cap] = {};
        int next = 0;
        int acquire(uint64_t k) {
            for (int i = 0; i < Cap; ++i) {
                if (exec[i] != nullptr && key[i] == k) return i;
            }
            for (int i = 0; i < Cap; ++i) {
                if (exec[i] == nullptr) return i;
            }
            const int i = next;
            next = (next + 1) % Cap;
            return i;
        }
    };

    int alloc_slot();                        // Allocate an active sequence slot in 0..15 (-1 if full)
    void free_slot(int slot);                // Free slot & decrement ref-counts on its KV pages
    void reset_slot(int slot, bool sync = true); // Reset GDP/conv state & release KV pages for slot
    int slot_seq_len(int slot) const;
    // Wave 7B: Feed prompt/emitted tokens into slot's 512-entry Dynamic Context OOV cache + auto Western-Latin tier detector (0.0000 KL!)
    void update_slot_draft_context(int slot, const int32_t* tokens, int n);
    int slot_mtp_pos(int slot) const;
    int kv_pool_total_tokens() const { return total_kv_pages_ * kKvPageSize; }
    int kv_pool_used_tokens() const { return used_kv_pages_.load(std::memory_order_relaxed) * kKvPageSize; }
    int prefix_cache_count() const;
    const __nv_bfloat16* slot_last_hidden(int slot) const; // [3072] BF16 last hidden for slot
    const __nv_bfloat16* slot_last_taps(int slot) const;   // [3*3072] BF16 last 3-tap hidden for slot (or nullptr)
    const __nv_bfloat16* slot_verify_hidden_row(int slot, int row) const;
    const __nv_bfloat16* slot_verify_taps_row(int slot, int row) const;
    int find_prefix_cache_match_len(const std::vector<int32_t>& prompt_ids) const;

    // Multi-slot prefill with optional Vision [IMG] embedding injection & automatic 4096/8192-boundary prefix snapshotting!
    //   img_embeds_opt:    device BF16 pointer [n_img_tokens, 3072] (or nullptr for text-only)
    //   img_positions_opt: host int32 array [n_img_tokens] of prompt indices where [IMG] tokens sit
    void prefill_slot(
        int slot,
        const int32_t* tokens,
        int T,
        const __nv_bfloat16* img_embeds_opt = nullptr,
        const int* img_positions_opt = nullptr,
        int n_img_tokens = 0,
        bool compute_logits = true,
        int kv_pos_start = 0,
        bool skip_tail_l43_hint = false,
        bool save_final_snap = true,
        bool need_full_hidden = true);

    // Exact teacher-forced prompt logprobs over [0..T-1] using chunked trunk + w_lm_head_ (O(1) VRAM!).
    // Populates `out_prompt_lps` (size T, index 0 = NaN, index i = log P(tokens[i] | tokens[0..i-1])),
    // plus greedy `out_first_token` and `out_first_token_lp` after position T-1.
    void compute_prompt_logprobs_slot(
        int slot,
        const int32_t* tokens,
        int T,
        std::vector<float>& out_prompt_lps,
        int32_t& out_first_token,
        float& out_first_token_lp);

    // Number of valid trailing hidden rows stored in d_final_hidden_ after the last prefill_slot() call.
    int last_prefill_hidden_rows() const { return last_prefill_hidden_rows_; }

    // V9 Packed Multi-Prompt Shared-Trunk Prefill (packs B short text prompts up to T_sum <= 2048 into 1 MoE pass!)
    // Writes last hidden for each slot into slot verify pool [slot, 0], populates KV/GDP, and runs batched LM head!
    void prefill_batch_slots(
        int B,
        const int* slots,
        const int32_t* const* tokens,
        const int* lens,
        bool skip_tail_l43_hint,
        int32_t* out_argmax,
        int32_t* out_cand_ids_opt = nullptr,
        float* out_cand_vals_opt = nullptr,
        const int32_t* ban_toks_opt = nullptr);

    // Mask a single token ID in row 0 of d_logits_ to -1e30f (zero-overhead ban_tool_calls before prefill sampling)
    void mask_last_logits_token(int32_t ban_tok);

    // Per-slot O(1) GDP rollback / V8 Deferred-Commit Catchup Replay / V9 1-Launch Batched Commit!
    void rollback_gdp_slot(int slot_id, int accepted_idx);
    void commit_gdp_slot(int slot_id, int accepted_idx, int M_ver);
    void commit_gdp_batch(int B, const int* slots, const int* accepted_idx, const int* M_ver);
    void commit_gdp_tree_slot(int slot_id, int n_steps, uint64_t packed_path, int win_node, int tree_n);

    // V8/V9 12.67us In-GPU Sparse-Survivor Leviathan Rejection Sampler (exact Theorem 1 for ALL top_p <= 1.0 & top_k!)
    // Returns number of accepted draft tokens in [0..K] and writes emitted[0..n_acc] (n_acc + 1 tokens).
    int verify_leviathan_gpu(
        const int32_t* h_target_ids,    // [K+1, stride_t]
        const float*   h_target_logits, // [K+1, stride_t]
        const int32_t* h_draft_tokens,  // [K]
        const int32_t* h_draft_ids,     // [K, stride_d]
        const float*   h_draft_probs,   // [K, stride_d]
        int K,
        int K_target,
        int stride_t,
        int K_draft,
        int stride_d,
        float temperature,
        float min_p,
        uint64_t seed,
        uint64_t step_counter,
        int32_t* out_emitted,
        float top_p = 1.0f,
        int32_t top_k = 0);

    // Multi-slot 32-entry Radix/GDP + shared-KV-page prefix cache!
    int try_restore_prefix_snapshot_for_slot(int slot, const std::vector<int32_t>& prompt_ids, bool* out_mtp_valid = nullptr);
    // Longest prefix shared with any cached snapshot, even where it cannot be resumed.
    int longest_shared_prefix(const std::vector<int32_t>& tokens) const;
    // Maximum speculative verify steps (M_ver = K + 1) supported by a slot's GDP rollback cache.
    // Single source of truth shared by allocation, step_trunk_verify_c1, rollback_gdp_slot, and SAM drafting.
    int gdp_rollback_capacity(int slot_id) const {
        if (slot_id < 0 || slot_id >= kMaxBatchSlots) return 0;
        if (!opts_.use_gdp_v8) return (slot_id < kMaxMtpBatchSlots) ? kMaxVerifySlots : 1;
        if (slot_id >= kMaxMtpBatchSlots) return 1;
        return (slot_id < 4) ? kMaxVerifySlots : (opts_.gdp_state_fp16 ? 12 : 8);
    }
    void compute_logits_from_slot_last_hidden(int slot, int kv_pos_full);
    // Returns true if the snapshot was saved (false = rejected: disabled, budget caps, missing pages).
    bool save_prefix_snapshot_from_slot(int slot, const std::vector<int32_t>& tokens,
                                        const __nv_bfloat16* d_last_hidden, bool mtp_valid,
                                        const __nv_bfloat16* d_last_taps = nullptr);

    // True Continuous-Batched 1-Graph Fused MTP Step for B = 1..8 concurrent sequences (on any physical slots 0..15)!
    //   - Uses Zero-Spill M=6..16 Tensor Core GEMMs + Persistent 1D Dedup M=16 MoE + Paged FP8 DSA!
    //   - B=1..3: up to k_draft=3; B=4: K=2 at short ctx (<=4096, 229+ tok/s C4) & K=1 at long ctx (>4096, leanest 16K C4); B=5..8: K=1!
    //   - Supports per-slot Think-Guard logit bias & mixed greedy / stochastic requests!
    int batch_mtp_k_draft(int B, int max_kv_pos = 0) const {
        if (B >= 5) {
            static const int b8_k = std::max(1, std::min(3, env_int("SPARK_V107_B8_K", 1)));
            static const int b8_long_ctx = env_int("SPARK_V107_B8_LONG_CTX", 32768);
            return (B <= 8 && max_kv_pos <= b8_long_ctx) ? std::min(b8_k, batch_mtp_max_k(B)) : 1;
        }
        if (B == 4) {
            static const int b4_k = std::max(1, std::min(3, env_int("SPARK_V107_B4_K", 2)));
            static const int b4_long_ctx = env_int("SPARK_V107_B4_LONG_CTX", 4096);
            return (max_kv_pos > b4_long_ctx) ? 1 : std::min(b4_k, batch_mtp_max_k(B));
        }
        if (B >= 3 && opts_.batch_mtp_depth >= 1 && opts_.batch_mtp_depth <= 3) return opts_.batch_mtp_depth;
        return 3;
    }
    int batch_mtp_max_k(int B) const {
        if (B <= 0) return 0;
        const int fit = kMaxBatchSlots / B - 1;  // M_ver = B*(k+1) must fit kMaxBatchSlots
        return std::max(1, std::min(3, fit));
    }
    int batch_mtp_sync_stride(int B, int k_draft) const {
        (void)B;
        return std::max(2, std::min(4, k_draft + 1));
    }
    void step_mtp_batch(int B, const int* slots, const BatchStepIn* in, BatchStepOut* out, int k_draft_override = 0);

    // Continuous-Batched M=1-per-slot non-MTP step for B = 1..16 concurrent sequences!
    void step_m1_batch(
        int B, const int* slots, const int32_t* token_ids, const int* kv_pos,
        const int32_t* bias_tok, const float* bias_val,
        int32_t* out_argmax,
        int32_t* out_cand_ids_opt = nullptr,
        float* out_cand_vals_opt = nullptr,
        bool allow_shortlist = false,
        const int32_t* ban_tok_opt = nullptr);

    // V3/V5 C1 Single-Stream Captured Trunk Verify for M_ver in 2..16 (used by DFlash2, Dynamic MTP & Prompt-Lookup!)
    // Writes verify hidden states into slot's verify pool [slot, 0..M_ver-1] and saves GDP checkpoints 0..M_ver-1!
    // Optional out_cand_ids_opt [M_ver*512] & out_cand_vals_opt [M_ver*512] enable lossless T>0 rejection sampling!
    void step_trunk_verify_c1(
        int slot,
        const int32_t* verify_toks,
        int M_ver,
        int kv_pos,
        bool allow_shortlist,
        int32_t* out_target,
        int32_t* out_cand_ids_opt = nullptr,
        float* out_cand_vals_opt = nullptr,
        int32_t ban_tok = -1);

    // V12.1 C1 Single-Stream Captured Multi-Branch Tree Verify (M_ver = 2..16, e.g. per-request SamTree!)
    // Uses `run_trunk_tree16_devmask_on_stream` (read-only TreeWY-GDP + 16-bit anc_masks) + greedy argmax LM head.
    void step_trunk_verify_tree16_c1(
        int slot,
        const int32_t* verify_toks,
        int M_ver,
        int kv_pos,
        uint64_t packed_parents_u64,
        const uint16_t* anc_masks_16,
        int max_branches,
        bool allow_shortlist,
        int32_t* out_target,
        int32_t ban_tok = -1);

    // V5/V10.4 Native CUDA 13 DFlash2 Parallel Block-Diffusion Speculative Drafter API (0.0000 KL lossless!)
    bool dflash_loaded() const { return dflash_w_.loaded; }
    bool dflash_dspark_loaded() const { return dflash_dspark_refiner_ != nullptr && dflash_w_.has_dspark; }
    bool dflash_survival_loaded() const { return dflash_dspark_refiner_ != nullptr && dflash_w_.has_survival; }
    int dflash_block_size() const { return std::max(2, std::min(16, std::min(kMaxVerifySlots, opts_.dflash_block_size))); }
    bool dflash_slot_ready(int slot, int expected_ctx_len) const {
        return dflash_w_.loaded && slot >= 0 && slot < 4 &&
               dflash_cache_slot_ == slot && dflash_cache_ctx_len_ == expected_ctx_len &&
               expected_ctx_len < dflash_max_ctx_;
    }
    void dflash_reset_cache(int slot = -1) {
        dflash_cache_slot_ = slot;
        dflash_cache_ctx_start_ = 0;
        dflash_cache_ctx_len_ = 0;
    }
    void dflash_ingest_from_last_taps(int slot, int n_tokens, int pos_start);
    void dflash_ingest_from_last_taps_to_batch(int slot, int n_tokens, int pos_start);
    void dflash_ingest_tree_alt_taps(int slot, int pos_start, int alt_row);
    void dflash_stage_last_taps(int slot, int n_tokens, int staged_off, int alt_row = -1);
    void dflash_flush_staged_taps(int slot, int n_staged, int pos_start);
    void dflash_flush_staged_taps_to_batch(int slot, int n_staged, int pos_start);
    bool dflash_ingest_batch_pending_to_single(int slot, int n_tokens, int pos_start);
    void step_dflash_draft_c1(
        int slot,
        int32_t anchor_tok,
        int kv_pos,
        int block_size,
        float temperature,
        uint64_t rng_seed,
        bool allow_shortlist,
        int32_t* out_verify_toks,
        int32_t* out_cand_ids_opt = nullptr,
        float* out_cand_probs_opt = nullptr,
        DFlashConfOut* out_conf_opt = nullptr);
    // V10.4 Zero-Sync 1-Graph Fused [Ingest(T_sync) -> DFlash2 Draft(B) -> Trunk Verify(B)] for BOTH T=0 and T>0!
    void step_dflash_fused_c1(
        int slot,
        int32_t anchor_tok,
        int kv_pos,
        int T_sync_prev,
        int block_size,
        float temperature,
        uint64_t rng_seed,
        bool allow_shortlist,
        int32_t* out_verify_toks,
        int32_t* out_target_toks,
        int32_t* out_df_cand_ids_opt = nullptr,
        float* out_df_cand_probs_opt = nullptr,
        int32_t* out_t_cand_ids_opt = nullptr,
        float* out_t_cand_vals_opt = nullptr,
        DFlashConfOut* out_conf_opt = nullptr,
        int32_t bias_tok = -1,
        float bias_val = 0.0f,
        int32_t ban_tok = -1,
        const DFlashVerifySampleCfg* gpu_verify_cfg_opt = nullptr,
        DFlashVerifyResultOut* gpu_verify_out_opt = nullptr,
        int* out_pa_safe_max_acc_opt = nullptr);
    // V11 Zero-Sync 1-Graph 2-Branch / Multi-Fork Tree-DFlash2 + Optional EAGLE-3 d0 Alt-Arm (0.0000 KL!)
    void step_dflash_tree_fused_c1(
        int slot,
        int32_t anchor_tok,
        int kv_pos,
        int T_sync_prev,
        int block_size,
        float temperature,
        uint64_t rng_seed,
        bool allow_shortlist,
        float margin_thresh,
        float prob_thresh,
        int max_forks,
        bool use_eagle_alt,
        const int32_t* eagle_sync_toks_opt,
        int eagle_n_sync,
        int eagle_mtp_pos,
        int32_t* out_verify_toks,
        int32_t* out_target_toks,
        int8_t* out_node_parents,
        int* out_b_main_opt = nullptr,
        int* out_n_forks_opt = nullptr,
        int32_t* out_df_cand_ids_opt = nullptr,
        float* out_df_cand_probs_opt = nullptr,
        int32_t* out_t_cand_ids_opt = nullptr,
        float* out_t_cand_vals_opt = nullptr,
        DFlashConfOut* out_conf_opt = nullptr,
        int32_t bias_tok = -1,
        float bias_val = 0.0f,
        int32_t ban_tok = -1,
        const DFlashVerifySampleCfg* gpu_verify_cfg_opt = nullptr,
        DFlashVerifyResultOut* gpu_verify_out_opt = nullptr,
        int* out_pa_safe_max_acc_opt = nullptr);

    // V3 C1 Zero-Sync 1-Graph Fused MTP-3/4/5/6 Speculative Round for any active slot (0..7)!
    //   - Reads verify hiddens from slot pool [slot, 0..T_sync-1], runs T_sync MTP sync + (K-1) chained drafts
    //     + M_ver=K+1 trunk verify + 2-stage fast LM head + saves new verify hiddens in ONE SINGLE CUDA GRAPH!
    void step_mtp_fused_c1(
        int slot,
        const int32_t* sync_toks,
        int T_sync,
        int32_t next_tok,
        int kv_pos,
        int mtp_pos,
        int mtp_depth,
        bool allow_shortlist,
        int32_t* out_verify_toks,
        int32_t* out_target);

    // V6 C1 Zero-Sync 1-Graph Fused Stochastic MTP-3/4/5/6 (temp > 0):
    //   Samples drafts d_i ~ p_draft(temp, min_p) for true lossless Leviathan rejection sampling
    //   (min(1, p_target/p_draft) -> ~2x higher acceptance at temp=0.7 than argmax drafts!)
    //   + 2-stage tiered multilingual W2 trunk LM head!
    void step_mtp_fused_c1_sample(
        int slot,
        const int32_t* sync_toks,
        int T_sync,
        int32_t next_tok,
        int kv_pos,
        int mtp_pos,
        int mtp_depth,
        bool allow_shortlist,
        uint64_t seed,
        float temperature,
        float min_p,
        int32_t* out_verify_toks,
        int32_t* out_draft_ids,
        float* out_draft_probs,
        int32_t* out_cand_ids,
        float* out_cand_vals);

    // V9 Pillar 2D: 1-Graph Zero-Ping-Pong Stochastic MTP + In-Graph GPU Leviathan (ONLY 48 B D2H, 1 sync, ALL top_p/top_k!)
    int step_mtp_fused_c1_sample_gpu(
        int slot,
        const int32_t* sync_toks,
        int T_sync,
        int32_t next_tok,
        int kv_pos,
        int mtp_pos,
        int mtp_depth,
        bool allow_shortlist,
        uint64_t seed,
        uint32_t step_counter,
        float temperature,
        float min_p,
        float top_p,
        int32_t top_k,
        int32_t* out_verify_toks,
        int32_t* out_emitted);

    // V9 Pillar 2D: 1-Graph Lossless Stochastic Tree-5 (without-replacement b0 + in-graph launch_leviathan_tree_gpu!)
    // Returns n_acc in 0..3; writes out_emitted[0..n_acc], out_verify_toks[0..4], and sets *out_alt_won (true iff node 4 won).
    int step_mtp_tree5_c1_sample_gpu(
        int slot,
        const int32_t* sync_toks,
        int T_sync,
        int32_t next_tok,
        int kv_pos,
        int mtp_pos,
        bool allow_shortlist,
        uint64_t seed,
        uint32_t step_counter,
        float temperature,
        float min_p,
        float top_p,
        int32_t top_k,
        int32_t out_verify_toks[5],
        int32_t out_emitted[5],
        bool* out_alt_won);

    // V10 Pillar 4: 1-Graph Exact T>0 Bushy Stochastic Tree-5 (Block+SpecTr-WOR, draft_top_p=1.0, decoupled T_d!)
    // Topology: 0 -> {1:a0, 2:b0, 3:c0}, 1:a0 -> 4:a1 (M=5, ONLY 1 extra MTP draft step!).
    // Returns n_acc in 0..2; writes out_emitted[0..n_acc], out_verify_toks[0..4], out_commit_indices[0..2], and *out_accepted_path.
    int step_mtp_bushy_tree5_c1_sample_gpu(
        int slot,
        const int32_t* sync_toks,
        int T_sync,
        int32_t next_tok,
        int kv_pos,
        int mtp_pos,
        bool allow_shortlist,
        uint64_t seed,
        uint32_t step_counter,
        float temperature,
        float min_p,
        float top_p,
        int32_t top_k,
        int32_t out_verify_toks[5],
        int32_t out_emitted[4],
        int32_t out_commit_indices[3],
        uint32_t* out_accepted_path);

    // V10 Pillar 1: 2L Pretrained-DFlash-MTP (mtp_layers.0 + layers.64) + 9.85 MiB L2 DSpark API (`--dflash-v10`)
    bool dflash_v10_loaded() const;
    int  dflash_v10_block_size() const;
    void step_dflash_v10_c1(
        int slot,
        const int32_t* sync_toks,
        int T_sync,
        int32_t next_tok,
        int kv_pos,
        int mtp_pos,
        bool allow_shortlist,
        int* out_m_ver,
        int32_t* out_verify_toks,
        int32_t* out_target);

    // V9 Pillar 2A: 1-Graph CUDA 13 IF/ELSE Dynamic Chain<->Tree Morph (ONE trunk copy, ZERO host sync!)
    // Sets *out_used_tree (0=Chain-4 [0->1->2->3->4], 1=Tree-5 [0->1->2->3, 0->4=b0]) and populates out_verify_toks[5]/out_target[5].
    void step_mtp_morph_c1(
        int slot,
        const int32_t* sync_toks,
        int T_sync,
        int32_t next_tok,
        int kv_pos,
        int mtp_pos,
        bool allow_shortlist,
        int* out_used_tree,
        int32_t out_verify_toks[5],
        int32_t out_target[5]);

    // Wave 5E / V10.6: Zero-Sync CUDA 13 4-Way Renewal-Reward Dynamic Morph ({Tree-5 M=5, Chain-4 M=5, Chain-6 M=7, Chain-11 M=12})!
    // Sets *out_mode (0=Chain-4 M=5, 1=Tree-5 M=5, 2=Chain-6 M=7, 3=Chain-11 M=12) and *out_m_ver (5, 7, or 12).
    void step_mtp_dyn_morph_c1(
        int slot,
        const int32_t* sync_toks,
        int T_sync,
        int32_t next_tok,
        int kv_pos,
        int mtp_pos,
        bool allow_shortlist,
        int* out_mode,
        int* out_m_ver,
        int32_t out_verify_toks[12],
        int32_t out_target[12],
        int32_t bias_tok = -1,
        float bias_val = 0.0f,
        int32_t ban_tok = -1);

    // Wave 5E: Pre-warm captured batch decode graphs at startup (eliminates 2.4-3.5s lazy capture storms at C16/C32!)
    void prewarm_batch_graphs(int max_b);

    // Wave 5E: Toggle 18 MiB Hardware L2 Persisting Cache pin for contiguous `mtp_hot_slab` (ON for decode, OFF for prefill!)
    void set_mtp_l2_pin(bool enable);

    // V12.1 E7-Certified C1-Only <=4 MiB L2 Persistence Window (2.98x hot-set @ -0.27% trunk BW; 0 B when 0!)
    int  effective_c1_l2_persist_mib() const;
    void set_c1_l2_persist_window(bool enable);

    // Wave 5E: Sync a batched-prefill slot's MTP DSA KV cache using packed `d_final_hidden_` + `d_eagle3_taps_`!
    void sync_mtp_slot_from_packed_prefill(int slot, const int32_t* tokens, int len, int packed_tok_offset);

    // V9 Pillar 2B: Live CUDA 13 WHILE Dynamic Cumprod Drafting + Captured Verify!
    void step_mtp_while_c1(
        int slot,
        int32_t next_tok,
        const int32_t* sync_toks,
        int n_sync,
        int kv_pos,
        int mtp_pos,
        int max_k_draft,
        float conf_thresh,
        bool allow_shortlist,
        int* out_k_drafted,
        int32_t* out_verify_toks,
        int32_t* out_target);

    // V9 Wave A4: L2-Pinned P-EAGLE-3 / AR-EAGLE-3 Speculative Drafter API (`--peagle3 <path.safetensors>`)
    bool peagle3_loaded() const;
    int  peagle3_block_size() const;
    bool peagle3_is_ar() const;
    void peagle3_sync_slot(int slot, int T_sync, int pos_start, const int32_t* toks_opt, bool from_verify_pool = true);
    void step_peagle3_c1(
        int slot,
        int32_t anchor_tok,
        int kv_pos,
        int ctx_len,
        bool allow_shortlist,
        int* out_k_drafted,
        int32_t* out_verify_toks,
        int32_t* out_target);
    // V4 Track C: World-First 1-Graph 5-Node Zero-Extra-Draft Tree (M=5, ~26 ms/round, 0.0000 KL!)
    //   Tree layout: 0=root -> 1=a0(top1) -> 2=a1 -> 3=a2, and 0 -> 4=b0(top2(d0), FREE from d0 logits!).
    void step_mtp_tree5_c1(
        int slot,
        const int32_t* sync_toks,
        int T_sync,
        int32_t next_tok,
        int kv_pos,
        int mtp_pos,
        bool allow_shortlist,
        int32_t out_verify_toks[5],
        int32_t out_target[5]);

    // V7 Track C: 1-Graph Tree-6 Deep for Hybrid GDP + DSA + MoE (0.0000 KL, ZERO extra draft steps over MTP-4!)
    //   Tree layout: 0=root -> 1=a0(top1) -> 2=a1 -> 3=a2 -> 4=a3, and 0 -> 5=b0(top2(d0), FREE from step 0!).
    //   All 4 MTP steps (sync + 3 chained drafts) + 40-block tree verify (GDP tree + DSA tree + M=6 MoE) in ONE CUDA Graph!
    void step_mtp_tree6_c1(
        int slot,
        const int32_t* sync_toks,
        int T_sync,
        int32_t next_tok,
        int kv_pos,
        int mtp_pos,
        bool allow_shortlist,
        int32_t out_verify_toks[6],
        int32_t out_target[6]);

    // Post-verify compaction called ONLY when alt branch wins (alt_node_idx = 4 for Tree5, 5 for Tree-6 Deep, 2/3/4 for Bushy Tree-5):
    //   Copies n_copy KV + idx_k rows (kv_pos+alt_node_idx.. -> kv_pos+dst_node_idx..) across 8 DSA layers,
    //   verify hiddens [alt_node_idx.. -> dst_node_idx..], AND 3-tap hiddens [alt_node_idx.. -> dst_node_idx..] when has_3tap!
    void compact_tree_alt_branch_slot(int slot, int kv_pos, int n_copy, int alt_node_idx = 4, int dst_node_idx = 1);
    void compact_tree_path_slot(int slot, int kv_pos, int n_emit, uint64_t packed_path, bool compact_dflash_taps = false);

    // V3 C1 Confidence-Gated Dynamic MTP-1..8 Speculative Round (0.0000 KL lossless!)
    //   - Syncs n_sync (1..9) emitted tokens into MTP -> d0, drafts up to max_k_draft (<=8) tokens
    //   - Early-exits drafting when s >= 2 (K >= 3) and Top-1 softmax confidence p_s < conf_thresh
    //   - Verifies all M_ver = k_drafted + 1 tokens in ONE captured CUDA Graph with 2-stage fast LM head!
    void step_mtp_dynamic_c1(
        int slot,
        int32_t next_tok,
        const int32_t* sync_toks,
        int n_sync,
        int kv_pos,
        int mtp_pos,
        int max_k_draft,
        float conf_thresh,
        bool allow_shortlist,
        int* out_k_drafted,
        int32_t* out_verify_toks,
        int32_t* out_target);

    // Forward T tokens through the full 40-block (72-sublayer) trunk starting at kv_pos.
    // Writes final post-norm hidden states [T, 3072] BF16 to d_final_hidden (internal buffer)
    // and optionally computes FP32 logits [T, 262144] into d_logits_out (or only last token if logits_last_only).
    // Optional mid_snap_at_slot2/slot3 saves mid-prefill prefix cache snapshots (Warm 8K <60 ms TTFT!).
    void forward_trunk(
        const int32_t* h_token_ids,
        int T,
        int kv_pos,
        bool compute_logits,
        bool logits_last_only,
        bool save_gdp_verify_ckpts = false,
        const LayerTapFn& tap = nullptr,
        int mid_snap_at_slot2 = 0,
        int mid_snap_at_slot3 = 0);

    // Zero-recapture CUDA-Graph accelerated decode / MTP-3/4 verify / sampling entrypoints!
    int32_t step_trunk_m1_greedy(int32_t token_id, int kv_pos, bool use_cs);
    void step_trunk_m1_sample(int32_t token_id, int kv_pos, int32_t out_ids[512], float out_vals[512]);
    void extract_last_logits_top512(int32_t out_ids[512], float out_vals[512]);
    void step_trunk_m4_verify_greedy(const int32_t token_ids[4], int kv_pos, bool use_cs, int32_t out_target[4]);
    int32_t step_mtp_t_draft_greedy(const int32_t* h_token_ids, const __nv_bfloat16* d_h_prev, int T, int mtp_kv_pos, bool use_cs);
    int32_t step_mtp_m1_draft_greedy(int32_t token_id, const __nv_bfloat16* d_h_prev_row, int mtp_kv_pos, bool use_cs) {
        return step_mtp_t_draft_greedy(&token_id, d_h_prev_row, 1, mtp_kv_pos, use_cs);
    }

    // Fused 1-Graph MTP-3/4/5/6 Speculative Rounds (ZERO intermediate host syncs!)
    //   - Supports mtp_depth = 3, 4, 5, 6 (M=4..7 verify) and T_sync = 1..9
    //   - Greedy AND True Leviathan Stochastic Rejection Sampling (d_i ~ p_draft(temp, min_p) -> ~72% acc at t=1.0!)
    void step_mtp_round_from_d0(
        int32_t next_tok, int32_t d0, const __nv_bfloat16* d_h_d0_row,
        int kv_pos, int mtp_pos, int mtp_depth, bool use_cs, bool allow_shortlist,
        int32_t* out_verify_toks, int32_t* out_target);
    void step_mtp_round_fused(
        const int32_t* h_emitted, int T_sync, int32_t next_tok,
        int kv_pos, int mtp_pos, int mtp_depth, bool use_cs, bool allow_shortlist,
        int32_t* out_verify_toks, int32_t* out_target);
    void step_mtp_round_from_d0_sample(
        int32_t next_tok, int32_t d0, const __nv_bfloat16* d_h_d0_row,
        int kv_pos, int mtp_pos, int mtp_depth, bool allow_shortlist,
        uint64_t seed, float temperature, float min_p,
        int32_t* out_verify_toks,
        int32_t* out_draft_ids, float* out_draft_probs,
        int32_t* out_cand_ids, float* out_cand_vals);
    void step_mtp_round_fused_sample(
        const int32_t* h_emitted, int T_sync, int32_t next_tok,
        int kv_pos, int mtp_pos, int mtp_depth, bool allow_shortlist,
        uint64_t seed, float temperature, float min_p,
        int32_t* out_verify_toks,
        int32_t* out_draft_ids, float* out_draft_probs,
        int32_t* out_cand_ids, float* out_cand_vals,
        float top_p = 1.0f, int32_t top_k = 0);

    // V12 Front 1 Phase 3: Batched Multi-Slot DFlash2 Speculative Decoding (B=2..8, blk=4..8, M=B*blk<=32, 0.0000 KL!)
    static constexpr int kMaxDflashBatchSlots     = 8;
    static constexpr int kMaxDflashBatchBlk       = 8;
    static constexpr int kMaxDflashBatchM         = 32;
    static constexpr int kDflashBatchTapStride    = 16;

    struct DFlashBatchSlotIn {
        int32_t  anchor_tok      = 0;
        int      kv_pos          = 0;
        int      n_sync          = 0;       // accepted tokens from previous round in d_slot_dflash_taps_
        float    temperature     = 0.0f;
        uint64_t rng_seed        = 0ULL;
        bool     allow_shortlist = true;
        int32_t  bias_token_id   = -1;
        float    bias_value      = 0.0f;
        int32_t  ban_token_id    = -1;
    };

    struct DFlashBatchSlotOut {
        int32_t  verify_toks[kMaxDflashBatchBlk] = {};
        int32_t  target_toks[kMaxDflashBatchBlk] = {};
        int32_t* out_df_cand_ids   = nullptr; // optional [(blk - 1) * 32]
        float*   out_df_cand_probs = nullptr; // optional [(blk - 1) * 32]
        int32_t* out_t_cand_ids    = nullptr; // optional [blk * 512]
        float*   out_t_cand_vals   = nullptr; // optional [blk * 512]
        DFlashConfOut conf{};                 // per-slot confidence summary for hybrid/EVICT routing
    };

    bool dflash_batch_enabled() const;
    int  dflash_batch_block_size(int B) const;
    int  dflash_batch_max_ctx() const;
    int  dflash_batch_slot_ctx_len(int slot) const {
        return (slot >= 0 && slot < kMaxDflashBatchSlots) ? dflash_batch_ctx_len_[slot] : -1;
    }
    bool dflash_batch_slot_prefill_seeded(int slot) const {
        return (slot >= 0 && slot < kMaxDflashBatchSlots) ? dflash_batch_prefill_seeded_[slot] : false;
    }
    void dflash_batch_reset_slot(int slot) {
        if (slot >= 0 && slot < kMaxDflashBatchSlots) {
            dflash_batch_ctx_start_[slot]      = 0;
            dflash_batch_ctx_len_[slot]        = -1;
            dflash_batch_prefill_seeded_[slot] = false;
        }
    }
    void ingest_dflash_ctx_batch(
        int B, int blk, const int* slots,
        const int* ingest_pos, const int* sync_lens);
    void step_dflash_batch(
        int B, int blk, const int* slots,
        const DFlashBatchSlotIn* in, DFlashBatchSlotOut* out);

    // Component-level CUDA-event profiling breakdown (M=1, M=4, MTP-1, + prefill T=512 & T=2048!)
    void run_profile_breakdown(const std::vector<int32_t>& prompt_ids);
    void run_profile_prefill(int T = 512);

    // Exact full-262K-vocab Decode-Path KL-Divergence & Perplexity evaluator (steps M<=4 so exact decode weights & k_min run!)
    void eval_kl_decode_path(const std::vector<std::vector<int32_t>>& seqs,
                             const std::vector<std::string>& names,
                             const std::string& ref_logp_path,
                             bool write_ref);

    // V7 3-Tap EAGLE-3 Teacher Dataset Dumper (--dump-teacher-3tap <tokens.bin> <out_3tap.bin>, magic "CHE30002")
    // Captures exact 3-tap hidden states at canonical blocks {2, 20, 39} + exact FP32 trunk LM head Top-16 logits!
    void dump_teacher_3tap(const std::string& tokens_bin_path, const std::string& out_3tap_path);
    void dump_dflash2_5tap(const std::string& tokens_bin_path, const std::string& out_5tap_path, int topk = 0);

    // Roll back all 32 GDP layers to verify checkpoint slot `slot` (0..4)
    void rollback_gdp_to_slot(int slot);

    // Exact 3-Slot Multi-Turn Prefix Cache (~78 MiB GPU: slot 0 = end-of-prefill, slot 1 = end-of-gen, slot 2 = mid-prefill!)
    // Automatically picks the longest matching prefix across all 3 slots (hits Warm 8K even when trailing question changes!).
    void save_prefix_snapshot(int slot, const std::vector<int32_t>& tokens,
                              const __nv_bfloat16* d_last_hidden, bool mtp_valid,
                              const __nv_bfloat16* d_last_taps = nullptr);
    void mark_prefix_snapshot_mtp_valid(int slot);
    int try_restore_prefix_snapshot(const std::vector<int32_t>& prompt_ids, bool* out_mtp_valid = nullptr);
    void clear_prefix_snapshot();
    const __nv_bfloat16* prefix_last_hidden() const { return prefix_snap_[last_restored_slot_].last_hidden; }
    const __nv_bfloat16* prefix_last_taps() const { return prefix_snap_[last_restored_slot_].last_taps; }

    // Run 1 MTP forward call for T tokens (uses d_mtp_h_in [T, 3072] BF16 + token_ids [T])
    // Updates MTP DSA KV cache at mtp_kv_pos..mtp_kv_pos+T-1, writes [T, 3072] BF16 to d_mtp_h_out,
    // and computes FP32 logits for the last token into d_logits_.
    void forward_mtp(
        const int32_t* h_token_ids,
        const __nv_bfloat16* d_h_prev,
        int T,
        int mtp_kv_pos,
        bool compute_last_logits = true,
        const __nv_bfloat16* d_taps_opt = nullptr);

    void forward_mtp_slot(
        int slot,
        const int32_t* h_token_ids,
        const __nv_bfloat16* d_h_prev,
        int T,
        int mtp_kv_pos,
        bool compute_last_logits = true,
        const __nv_bfloat16* d_taps_opt = nullptr);

    // Sync pending verify tokens into slot's MTP KV cache, save last MTP hidden into [slot, 0], and return greedy d0!
    int32_t seed_slot_mtp_d0(int slot, const int32_t* sync_toks, int n_sync, int mtp_kv_pos);

    // Greedy argmax on row `row_idx` (default 0) of FP32 logits [T_logits, 262144]
    int32_t argmax_logits_row(int row_idx = 0);
    int32_t argmax_last_logits() { return argmax_logits_row(0); }

    // Fast 0-ULP Cauchy-Schwarz greedy argmax directly from d_final_hidden_ (M=1 or M=4!)
    int32_t argmax_cauchy_schwarz_hidden(const __nv_bfloat16* d_hidden_row);
    int32_t argmax_cauchy_schwarz_last_hidden() { return argmax_cauchy_schwarz_hidden(d_final_hidden_); }
    void argmax_cauchy_schwarz_m4(const __nv_bfloat16* d_hidden_4rows, int32_t out_argmax[4]);

    // Copy last computed FP32 logits [262144] to host
    void copy_last_logits_to_host(std::vector<float>& out);

    const NemoChonkConfig& config() const { return cfg_; }
    const EngineOptions& options() const { return opts_; }
    bool has_eagle3_3tap() const { return mtp_w_.has_3tap; }
    const __nv_bfloat16* d_final_hidden() const { return d_final_hidden_; }
    const __nv_bfloat16* d_eagle3_taps() const { return d_eagle3_taps_; }
    const __nv_bfloat16* d_mtp_hidden() const { return d_mtp_h_out_; }
    const float* d_logits() const { return d_logits_; }
    cudaStream_t stream() const { return stream_; }
    int current_seq_len() const { return seq_len_; }
    uint64_t graph_destroy_count() const { return scratch_ctrl_.graph_destroy_count; }
    uint64_t prefill_realloc_count() const { return scratch_ctrl_.prefill_realloc_count; }

private:
    NemoChonkConfig cfg_;
    EngineOptions opts_;
    cudaStream_t stream_ = nullptr;
    cudaStream_t gdp_stream_ = nullptr;         // V5/V7 Dual-stream overlap: Prefill Chunk-WY GDP / Decode Shortcut-MoE || Mixer+Shared!
    cudaEvent_t  ev_gdp_ready_ = nullptr;
    cudaEvent_t  ev_gdp_done_ = nullptr;
    cudaEvent_t  ev_moe_fork_ = nullptr;
    cudaEvent_t  ev_moe_join_ = nullptr;
    cudaEvent_t  ev_gdp_commit_start_ = nullptr;
    cudaEvent_t  ev_gdp_commit_done_ = nullptr;
    bool         gdp_commit_inflight_ = false;
    void         ensure_gdp_commit_synced();
    void* cublas_handle_ = nullptr; // opaque cublasHandle_t (avoids cublas_v2.h in host C++ headers)
    int seq_len_ = 0;
    size_t allocated_bytes_ = 0;

    // Top-level weights
    __nv_bfloat16* d_tok_embeddings_ = nullptr;
    __nv_bfloat16* d_readout_logit_ = nullptr;
    __nv_bfloat16* d_final_norm_ = nullptr;
    LinearWeight w_lm_head_;
    __half* d_lm_head_seg_norms_ = nullptr; // [262144, 16] FP16 (8 MiB, L2-resident!)
    // Fast quantized Draft LM Head (MXFP4, W2-g64, or INT4-g32; full 262K OR 123.7K ASCII+Special shortlist!)
    int draft_vocab_size_ = 0;
    int draft_shortlist_band0_size_ = 0;
    int32_t* d_draft_row_to_vocab_ = nullptr; // [draft_vocab_size_] (null if unpermuted full 262K)
    uint8_t* d_draft_mxfp4_w_ = nullptr;      // [draft_vocab_size_, 1536]
    uint8_t* d_draft_mxfp4_s_ = nullptr;      // [draft_vocab_size_, 96]
    uint8_t* d_draft_w2_w_ = nullptr;         // [draft_vocab_size_, 768] (aliases d_affq4_w_hi2_ when AffQ4 active!)
    __half2* d_draft_w2_sm_ = nullptr;        // [draft_vocab_size_, 48]  (aliases d_affq4_sm_g64_ when AffQ4 active!)
    float*   d_static_logit_bias_ = nullptr;  // [vocab_size] optional --zh-tw-bias soft bias table
    uint8_t* d_draft_int4_w_ = nullptr;       // [draft_vocab_size_, 1536]
    __half2* d_draft_int4_sm_ = nullptr;      // [draft_vocab_size_, 96]
    // Wave 2A (v11): Bijective Dual-Plane 0-ULP Certified AffQ4 LM Head (433.0 MiB total, replaces 240.0 MiB W2 -> +193 MiB net!)
    uint8_t* d_affq4_w_hi2_ = nullptr;        // [vocab_size, 768]  Plane Hi (192.0 MiB)
    __half2* d_affq4_sm_g64_ = nullptr;       // [vocab_size, 48]   Plane Hi (48.0 MiB)
    __half*  d_affq4_rho_hi_ = nullptr;       // [vocab_size]       Plane Hi CS norm (0.5 MiB)
    uint8_t* d_affq4_w_lo2_ = nullptr;        // [vocab_size, 768]  Plane Lo (192.0 MiB)
    __half*  d_affq4_rho_4b_ = nullptr;       // [vocab_size]       Plane Lo CS norm (0.5 MiB)
    bool     affq4_cert_ready_ = false;

    // Per-block weights (indexed by block slots)
    std::vector<GdpLayerWeights> gdp_w_;       // 32
    std::vector<DsaLayerWeights> dsa_w_;       // 8
    std::vector<DenseFfnWeights> dense_w_;     // 4 (indexed sequentially 0..3)
    std::vector<ShortcutMoeWeights> moe_w_;    // 28
    MtpWeights mtp_w_;

    // Mutable sequence state: kMaxBatchSlots (4) independent GDP state slots + Global Paged KV Pool!
    std::vector<GdpLayerState> gdp_slots_[kMaxBatchSlots]; // 4 x 32 GDP layers
    // Device pointer tables per GDP layer ([kMaxBatchSlots] pointers) for zero-recapture batched GDP CUDA Graphs!
    struct GdpBatchPtrs {
        float** d_S = nullptr;
        __nv_bfloat16** d_cq = nullptr;
        __nv_bfloat16** d_ck = nullptr;
        __nv_bfloat16** d_cv = nullptr;
        float** d_S_ckpt = nullptr;
        __nv_bfloat16** d_cq_ckpt = nullptr;
        __nv_bfloat16** d_ck_ckpt = nullptr;
        __nv_bfloat16** d_cv_ckpt = nullptr;
        float** d_S_shadow = nullptr;
        __nv_bfloat16** d_cq_shadow = nullptr;
        __nv_bfloat16** d_ck_shadow = nullptr;
        __nv_bfloat16** d_cv_shadow = nullptr;
        uint8_t** d_S_fp8 = nullptr;
        __half**  d_S_sc  = nullptr;
        uint8_t** d_S_fp8_shadow = nullptr;
        __half**  d_S_sc_shadow  = nullptr;
        __half**  d_S_fp16 = nullptr;
        __half**  d_S_fp16_shadow = nullptr;
        kernels::GdpDeltaCache* d_slot_caches = nullptr;
    };
    std::vector<GdpBatchPtrs> gdp_batch_ptrs_; // 32
    // V9 Contiguous 6.094 MiB/slot FP8 GDP S_state slabs (live & shadow) + single 768 KiB prefill FP32 temp
    kernels::GdpStateFp8Slab gdp_fp8_live_[kMaxBatchSlots];
    kernels::GdpStateFp8Slab gdp_fp8_shadow_[kMaxMtpBatchSlots];
    // V10 Hardware FP16 RNE Contiguous 12.0 MiB/slot GDP S_state slabs (live & shadow, ALL 32 slots, max_steps=12!)
    kernels::GdpStateFp16Slab gdp_fp16_live_[kMaxBatchSlots];
    kernels::GdpStateFp16Slab gdp_fp16_shadow_[kMaxMtpBatchSlots];
    float* d_gdp_S_prefill_tmp_ = nullptr; // [24 * 64 * 128] FP32 temp for WY prefill when gdp_state_fp8/fp16
    // Per-slot 32-layer GDP rollback / V8 catchup-replay / V9 snapshot device pointer tables!
    struct GdpSlotRollbackPtrs {
        float** d_dst_S = nullptr;
        const float** d_src_S = nullptr;
        __nv_bfloat16** d_dst_cq = nullptr;
        const __nv_bfloat16** d_src_cq = nullptr;
        __nv_bfloat16** d_dst_ck = nullptr;
        const __nv_bfloat16** d_src_ck = nullptr;
        __nv_bfloat16** d_dst_cv = nullptr;
        const __nv_bfloat16** d_src_cv = nullptr;
        // V8 32-layer catchup replay & shadow-commit tables (null when !use_gdp_v8)
        const float** d_S_in = nullptr;
        const __nv_bfloat16** d_cq_in = nullptr;
        const __nv_bfloat16** d_ck_in = nullptr;
        const __nv_bfloat16** d_cv_in = nullptr;
        kernels::GdpDeltaCache* d_layer_caches = nullptr;
    };
    GdpSlotRollbackPtrs gdp_rb_ptrs_[kMaxBatchSlots];
    // V9 1-Launch Batched GDP Commit device staging buffers (up to kMaxMtpBatchSlots * 32)
    float**               d_cgb_S_dst_ = nullptr;
    const float**         d_cgb_S_src_ = nullptr;
    uint8_t**             d_cgb_S8_dst_ = nullptr;
    __half**              d_cgb_Sc_dst_ = nullptr;
    const uint8_t**       d_cgb_S8_src_ = nullptr;
    const __half**        d_cgb_Sc_src_ = nullptr;
    __half**              d_cgb_S16_dst_ = nullptr;
    const __half**        d_cgb_S16_src_ = nullptr;
    uint64_t*             d_cgb_paths64_ = nullptr;
    __nv_bfloat16**       d_cgb_cq_dst_ = nullptr;
    __nv_bfloat16**       d_cgb_ck_dst_ = nullptr;
    __nv_bfloat16**       d_cgb_cv_dst_ = nullptr;
    const __nv_bfloat16** d_cgb_cq_src_ = nullptr;
    const __nv_bfloat16** d_cgb_ck_src_ = nullptr;
    const __nv_bfloat16** d_cgb_cv_src_ = nullptr;
    kernels::GdpDeltaCache* d_cgb_caches_ = nullptr;
    int32_t*              d_cgb_n_steps_ = nullptr;
    uint32_t*             d_cgb_paths_ = nullptr;
    uint8_t*              d_cgb_copy_shadow_ = nullptr;
    // Wave 5E Zero-Alloc Static GPU Tables for `commit_gdp_batch()` (eliminates 10 std::vectors + 12 async H2D copies + IMA!)
    float**               d_cgb_all_S_live_ = nullptr;      // [kMaxMtpBatchSlots * 32]
    float**               d_cgb_all_S_shadow_ = nullptr;
    uint8_t**             d_cgb_all_S8_live_ = nullptr;
    __half**              d_cgb_all_Sc_live_ = nullptr;
    uint8_t**             d_cgb_all_S8_shadow_ = nullptr;
    __half**              d_cgb_all_Sc_shadow_ = nullptr;
    __half**              d_cgb_all_S16_live_ = nullptr;
    __half**              d_cgb_all_S16_shadow_ = nullptr;
    __nv_bfloat16**       d_cgb_all_cq_live_ = nullptr;
    __nv_bfloat16**       d_cgb_all_ck_live_ = nullptr;
    __nv_bfloat16**       d_cgb_all_cv_live_ = nullptr;
    __nv_bfloat16**       d_cgb_all_cq_shadow_ = nullptr;
    __nv_bfloat16**       d_cgb_all_ck_shadow_ = nullptr;
    __nv_bfloat16**       d_cgb_all_cv_shadow_ = nullptr;
    kernels::GdpDeltaCache* d_cgb_all_caches_ = nullptr;    // [kMaxMtpBatchSlots * 32]
    int32_t*              h_cgb_meta_pinned_ = nullptr;     // [3 * kMaxMtpBatchSlots] pinned host: {slots, n_steps, copy_shadow}
    int32_t*              d_cgb_meta_dev_ = nullptr;        // [3 * kMaxMtpBatchSlots] GPU mirror (1 single 384 B H2D!)
    // Wave 5C In-Flight Mid-Chunk GDP Snapshot Context (0 Cold 8K split, Warm 8K hits in 5 ms / ~35 ms!)
    struct InflightGdpSnapCtx {
        int pslot = -1;
        int snap_at_tok = 0; // local 1-based token count within current chunk (0 = inactive)
    };
    InflightGdpSnapCtx inflight_gdp_snap_;
    // V12.1 Zero-Copy GDP Live<->Shadow Ping-Pong Swap state (0.0000 KL!)
    uint8_t gdp_pingpong_parity_[kMaxMtpBatchSlots] = {};
    bool    verify_used_pingpong_chain_[kMaxMtpBatchSlots] = {};
    bool    slot_has_gdp_shadow(int slot_id) const;
    void    swap_gdp_pingpong_ptrs_only(int slot_id);
    void    normalize_gdp_pingpong_slot(int slot_id);
    void    normalize_gdp_pingpong_slots(int B, const int* slots);
    // Wave 5E 18 MiB Contiguous Hardware L2-Pinned MTP Hot Slab (`mtp_linear` + `mtp.moe.{gate,down,up}`)
    void*  d_mtp_hot_slab_ = nullptr;
    size_t mtp_hot_slab_bytes_ = 0;
    bool   mtp_l2_pinned_ = false;
    void   pack_mtp_hot_slab_and_pin();
    // V12.1 C1-Only <=4 MiB Contiguous L2 Persisting Hot Slab (allocated ONLY when effective_c1_l2_persist_mib() > 0!)
    void*  d_c1_l2_hot_slab_ = nullptr;
    size_t c1_l2_hot_slab_bytes_ = 0;
    bool   c1_l2_persist_active_ = false;
    void   pack_c1_l2_hot_slab();
    void   free_c1_l2_hot_slab();
    std::vector<DsaLayerState> dsa_state_;     // 8 (global paged pools!)
    DsaLayerState mtp_dsa_state_;              // 1 (global paged pool!)

    // Paged FP8/BF16 KV Pool & Ref-Counted Copy-on-Write Page Allocator (supports up to 1M ctx / >5M KV!)
    int total_kv_pages_ = 0;
    std::atomic<int> used_kv_pages_{0};
    std::atomic<int> prefix_cache_count_{0};
    int protected_prefix_slot_ = -1;
    int max_pages_per_seq_ = 0;
    int max_allocated_page_id_ = -1;
    std::vector<int32_t> free_kv_pages_;
    std::vector<int32_t> kv_page_refcnt_;
    bool slot_in_use_[kMaxBatchSlots] = {true}; // slot 0 reserved by default for legacy C1 API; slots 1..63 false
    int slot_seq_len_[kMaxBatchSlots] = {};
    int slot_mtp_pos_[kMaxBatchSlots] = {};
    std::vector<int32_t> slot_pages_[kMaxBatchSlots];      // logical page -> physical page ID
    int32_t* d_page_tables_ = nullptr;                     // [kMaxBatchSlots, max_pages_per_seq_] on GPU!
    __nv_bfloat16* d_slot_verify_hidden_ = nullptr;        // [kMaxBatchSlots, kMaxVerifySlots, 3072] per-slot verify hiddens
    void ensure_kv_pool_vmm_committed(int pid);
    int32_t alloc_kv_page(bool commit_vmm = true);
    void retain_kv_page(int32_t pid);
    void release_kv_page(int32_t pid);
    void ensure_slot_pages(int slot, int write_start, int write_end);
    void ensure_slot_pages_dual(int slot, int kv_start, int kv_end, int mtp_start, int mtp_end);
    void copy_kv_page_device(int32_t dst_pid, int32_t src_pid, int n_tokens);
    void sync_slot_page_table_to_gpu(int slot);
    bool is_slot_identity_paged(int slot, int n_tokens) const;
    const int32_t* slot_page_table_gpu(int slot) const {
        return d_page_tables_ + static_cast<size_t>(slot) * max_pages_per_seq_;
    }

    // 32-Slot Lazy Radix/GDP + Ref-Counted Shared-KV-Page Multi-Turn Prefix Cache!
    static constexpr int kMaxPrefixSlots = 32;
    struct PrefixSnapshot {
        std::vector<int32_t> tokens;
        std::vector<int32_t> page_ids;         // Ref-counted physical KV page IDs!
        bool mtp_valid = false;
        bool allocated = false;
        uint64_t last_used_tick = 0;
        std::vector<float*> S;                 // 32 x [24, 64, 128] (when !gdp_state_fp8 && !gdp_state_fp16)
        kernels::GdpStateFp8Slab S_fp8;        // 6.094 MiB contiguous slab (when gdp_state_fp8)
        kernels::GdpStateFp16Slab S_fp16;      // 12.0 MiB contiguous FP16 RNE slab (when gdp_state_fp16)
        std::vector<__nv_bfloat16*> conv_q;    // 32 x [24, 3, 128]
        std::vector<__nv_bfloat16*> conv_k;    // 32 x [24, 3, 3, 128]
        std::vector<__nv_bfloat16*> conv_v;    // 32 x [24, 3, 3, 64]
        float** d_S_ptrs = nullptr;            // [32] device ptrs for 1-launch snapshot copy
        __nv_bfloat16** d_cq_ptrs = nullptr;
        __nv_bfloat16** d_ck_ptrs = nullptr;
        __nv_bfloat16** d_cv_ptrs = nullptr;
        __nv_bfloat16* last_hidden = nullptr;  // [3072]
        __nv_bfloat16* last_taps = nullptr;    // [3 * 3072] (only allocated when mtp_w_.has_3tap)
    };
    PrefixSnapshot prefix_snap_[kMaxPrefixSlots];
    mutable std::mutex prefix_snap_mutex_;
    uint64_t prefix_lru_tick_ = 0;
    int last_restored_slot_ = 0;
    void ensure_prefix_slot_allocated(int pslot);
    void release_prefix_slot_pages(int pslot);
    int pick_prefix_slot_for_insert(const std::vector<int32_t>& tokens);
    bool save_prefix_snapshot_into(int pslot, int seq_slot, const std::vector<int32_t>& tokens,
                                   const __nv_bfloat16* d_last_hidden, bool mtp_valid,
                                   const __nv_bfloat16* d_last_taps = nullptr);

    // Reusable activation scratchpads (chunked at 4096 across ALL context lengths up to 1M:
    // keeps Blackwell NVFP4/FP8 GEMMs in their peak tile sweet spot while tiling d_idx_scores_ in 256-row slabs!)
    static constexpr int kPrefillChunkSize = 32768;
    static constexpr int kIdxScoreTile = 256;
    static constexpr int kIdxStreamTile = 2048; // V10.6: 8x larger streaming indexer tile (saturates 48 SMs, 8x fewer K-cache reads!)
    static constexpr int kIdxCandCap = 8192;   // candidate arena per row (compact-select template caps at 8192)
    static constexpr int kIdxPilotStride = 3328; // round_up_64(max(256, 524288/160))
    int effective_prefill_chunk() const {
        return chonk::effective_prefill_chunk(opts_.use_prefill_v8 ? kPrefillChunkSize : 4096);
    }
    static constexpr size_t kPrefillWMaxElems = 18560ULL * 3072ULL; // 108.75 MiB reusable BF16 Tensor Core weight buf
    int max_batch_tokens_ = 64;
    int hidden_cap_tokens_ = 0;
    int last_prefill_hidden_rows_ = 0;
    struct HiddenPool {
        __nv_bfloat16* final_hidden = nullptr;
        __nv_bfloat16* mtp_h_out = nullptr;
        __nv_bfloat16* eagle3_taps = nullptr;
    };
    DualScratchController scratch_ctrl_;
    std::vector<void*> decode_scratch_ptrs_;
    std::vector<void*> prefill_scratch_ptrs_;
    HiddenPool decode_hidden_;
    HiddenPool prefill_hidden_;
    bool scratch_teardown_ = false;
    void ensure_fixed_scratch();
    void ensure_idx_stream_scratch(int rows);
    void ensure_idx_blockmax_scratch();
    void ensure_scratch(int T);
    void ensure_img_positions_capacity(int n_img_tokens);
    void ensure_hidden_capacity_impl(int total_T, bool mtp_only_write);
    void ensure_hidden_capacity(int total_T) { ensure_hidden_capacity_impl(total_T, false); }
    void ensure_mtp_hidden_capacity(int T) { ensure_hidden_capacity_impl(T, true); }
    void bind_scratch_pool(const std::vector<void*>& pool);
    void free_scratch_pool(std::vector<void*>& pool);
    const __nv_bfloat16* resolve_taps_for_hidden(const void* h_ptr) const;
    template <typename Visitor>
    void for_each_growable_scratch(Visitor&& visit);
    void ensure_prefill_w_buf();
    void ensure_gdp_chunk_ws(int T);
    void free_gdp_chunk_ws();
    void free_scratch();

    void* gdp_chunk_ws_ = nullptr;              // Opaque kernels::GdpChunkWorkspace* (lazy, ~85 MiB at T=2048)
    void* fp8_prefill_ctx_ = nullptr;           // Opaque kernels::CublasLtFp8Context* (lazy FP8 cublasLtMatmul)
    void* nvfp4_prefill_ctx_ = nullptr;         // V5 Opaque CublasLtNvfp4Context* (lazy NVFP4 W4A4 cublasLtMatmul)
    void* mxfp8_prefill_ctx_ = nullptr;         // V10.4 Opaque CublasLtMxfp8Context* (CUDA 13 VEC32_UE8M0 cublasLtMatmul)
    uint32_t* d_wr_wht16_amax_ = nullptr;       // [1] V10.4 exact 0-ULP post-WHT16 amax emitted by WideResid
    float* d_wr_nv4_gscale_ = nullptr;          // [1] V11 WideResid direct WHT16-NVFP4 global scale (fixed_amax/2688)
    void* ensure_mxfp8_prefill_ctx();
    bool use_v11_pf_wht16_shw2() const;
    bool use_v11_pf_wht16_gdpwo() const;
    __nv_bfloat16* d_prefill_w_bf16_ = nullptr; // [18432 * 3072] reusable dequant buf for cuBLAS prefill GEMM
    int32_t* d_moe_pf_offsets_ = nullptr;       // [513] GPU CSR offsets for E=512 MoE prefill
    uint32_t* d_moe_pf_tile_offsets_ = nullptr; // [513] GPU tile offsets per expert for zero-sync L2-wave slicing
    int32_t* d_moe_pf_toks_ = nullptr;          // [B * 10]
    int32_t* d_moe_pf_slots_ = nullptr;         // [B * 10]
    float*   d_moe_pf_weights_ = nullptr;       // [B * 10]
    uint8_t* d_moe_a_fp8_ = nullptr;            // [B * 768] W4A8 MoE prefill A_fp8
    uint8_t* d_moe_sa_ = nullptr;               // [B * 24]  W4A8 MoE prefill SA_ue8m0
    uint8_t* d_moe_h_fp8_ = nullptr;            // [B * 10 * 4096] W4A8 / W4A4 MoE prefill H
    uint8_t* d_moe_sh_ = nullptr;               // [B * 10 * 128]  W4A8 / W4A4 MoE prefill SH_ue8m0
    // V8 Early-TMA OMMA.SF.16864 MoE Prefill + QMMA.SF.16832 MXFP8 + WHT-16 NVFP4 + Sparse W2 + DSA v8 + Leviathan scratch
    void*    d_moe_pf_tiles_v8_ = nullptr;      // [max_tiles] MoeTileMetaV8
    uint32_t* d_moe_pf_num_tiles_v8_ = nullptr; // [1]
    uint32_t* d_moe_pf_k128_mask_ = nullptr;    // [max_tiles]
    uint8_t* d_moe_a_fp4_lo_ = nullptr;         // [B * 384] 2-term residual A_lo
    uint8_t* d_moe_sa_lo_ = nullptr;            // [B * 24]  2-term residual SA_lo
    uint8_t* d_moe_w1_prefill_raw_[2] = {nullptr, nullptr};   // [E*N_mid*(K_lat/2)] per-stream raw MXFP4 W1 for bit-plane-inplace prefill (no repack)
    size_t   d_moe_w1_prefill_raw_bytes_[2] = {0, 0};
    uint8_t* d_moe_w2_prefill_col_[2] = {nullptr, nullptr};   // [E*N_mid*(K_lat/2)] lazy per-stream unpacked [E, N_mid, 384] W2 for T>64 prefill when w2_col_t128 is active
    size_t   d_moe_w2_prefill_col_bytes_[2] = {0, 0};
    uint8_t* d_prefill_s2_col_tmp_ = nullptr;   // [512 * 128 * 768] lazy 48 MiB unpacked s2_col for prefill (lets us free 1.43 GiB exp_s2_slab!)
    uint8_t* d_qmma_x_e4m3_ = nullptr;          // [B * 12288] MXFP8 QMMA X_e4m3
    uint8_t* d_sc_e4m3_ = nullptr;              // [B * 3072] V11 WideResid direct shortcut MXFP8 E4M3 (100.7 MB @ 32K)
    uint8_t* d_sc_sf_swiz_ = nullptr;           // [pad128(B) * pad4(3072/32)] V11 WideResid shortcut 128x4 swizzled UE8M0 (3.1 MB @ 32K)
    uint32_t* d_qmma_x_sf_T_ = nullptr;         // [(12288/128) * B] MXFP8 QMMA X_sf_T
    uint32_t* d_qmma_w_sf_T_ = nullptr;         // [(12288/128) * 18432] MXFP8 QMMA W_sf_T scratch
    __nv_bfloat16* d_x_wht_bf16_ = nullptr;     // [B * wr_nv4_row_bytes(D)] V11 WideResid -> WHT16-NVFP4 emission slab (56 MiB @ 32K)
    float*   d_ffn_out_f32_ = nullptr;          // [64 * 3072] FP32 scratch for DenseW2ColFp8 sparse W2
    int32_t* d_dsa_seq_lens_ = nullptr;         // [kMaxBatchSlots] causal seq_lens for Grouped HMMA DSA indexer
    int32_t* d_dsa_row_slots_ = nullptr;        // [kMaxBatchSlots] per-row slot IDs for Split-K Paged FP8 MQA
    void*    d_leviathan_res_ = nullptr;        // [1] kernels::LeviathanResult
    void*    d_tree5_res_v10_ = nullptr;        // [1] kernels::Tree5VerifyResultV10
    int32_t* d_lev_draft_toks_ = nullptr;       // [kMaxVerifySlots]
    float*   d_moe_w2_det_partials_ = nullptr;  // [64 * 10 * 768] L2-resident deterministic w2_mlp768 v3 partials (1.875 MiB)
    void*    d_sp24_slab_v10_ = nullptr;        // Lazy slab backing Sp24PrefillWorkspaceV10 (~48 MiB when --prefill-sp24)
    void*    sp24_ws_v10_ptr_ = nullptr;        // Opaque kernels::Sp24PrefillWorkspaceV10*
    // V10 DoSA++ Exact 1M Page Pruning Scratch (only allocated when opts_.dosa_v10)
    float*    d_dosa_page_ub_ = nullptr;
    int32_t*  d_dosa_page_order_ = nullptr;
    int32_t*  d_dosa_surv_pages_ = nullptr;
    uint32_t* d_dosa_cand_keys_ = nullptr;
    int32_t*  d_dosa_cand_idx_ = nullptr;
    void*     d_dosa_state_ = nullptr;
    int       dosa_max_cands_stride_ = 0;
    bool      dosa_dpos_v11_ = false;
    bool      dosa_superbox_v11_ = false;
    bool      dosa_long_ctx_active_ = true;
    int       dosa_min_seq_v11_ = 8192;
    // V10 2L Pretrained-DFlash-MTP (mtp_layers.0 + layers.64) + 9.85 MiB L2 DSpark state
    struct DFlashV10State {
        bool loaded = false;
        int k_max = 12;
        int k_block = 8;
        __nv_bfloat16* pos_embed = nullptr;     // [k_max, 3072]
        __nv_bfloat16* mask_embed = nullptr;    // [3072]
        __nv_bfloat16* dwconv_w0 = nullptr;     // [4, 3072]
        __nv_bfloat16* dwconv_w1 = nullptr;     // [4, 3072]
        __nv_bfloat16* alpha_l1 = nullptr;      // [3072]
        DsaLayerWeights dsa_l1;
        ShortcutMoeWeights moe_l1;
        DsaLayerState dsa_l1_state;
        void* dspark_refiner = nullptr;         // opaque chonk::dflash_v10::DSparkL2RefinerV10*
        __nv_bfloat16* d_h_blk = nullptr;       // [12, 3072]
        __nv_bfloat16* d_h_tmp = nullptr;       // [12, 3072]
        __nv_bfloat16* d_h_bb  = nullptr;       // [12, 3072] backbone output after mtp_norm
        __nv_bfloat16* d_h_ref = nullptr;       // [12, 3072]
        __nv_bfloat16* d_slot_emb = nullptr;    // [12, 3072]
        __nv_bfloat16* d_cond_emb = nullptr;    // [12, 3072]
        __nv_bfloat16* d_mtp_cat  = nullptr;    // [12, 6144]
        float*   d_slot_probs = nullptr;        // [12]
        int32_t* d_sched_mver = nullptr;        // [1]
        // Zero-Host-Sync CUDA 13 Graphs: per-T_sync tiny draft graphs + 1 shared 4-way IF verify graph!
        cudaGraphExec_t g_draft[kMaxBatchSlots][kMaxVerifySlots + 1][kDflashV10DraftBlkVals][2][2] = {};
        cudaGraphExec_t g_verify_4way[kMaxBatchSlots][2] = {};
        int g_verify_4way_key[kMaxBatchSlots][2] = {};
    };
    DFlashV10State dflash_v10_;
    void ensure_prefill_s2_col_tmp();
    void ensure_sp24_ws_v10();
    void load_dflash_v10(const SafetensorsLoader& base_st, const std::string& path, std::vector<uint8_t>& stage_buf);
    void sync_dflash_v10_l64_borrowed_experts();
    void free_dflash_v10();

    int32_t* d_token_ids_ = nullptr;           // [T]
    int32_t* d_kv_pos_ = nullptr;              // [1] device-resident kv_pos for zero-recapture CUDA Graphs!
    int32_t* d_mtp_pos_ = nullptr;             // [1] device-resident mtp_pos for 1-Graph Fused MTP-3/4 rounds!
    int32_t* d_mtp_sync_toks_ = nullptr;       // [5]
    int32_t* d_verify_toks_ = nullptr;         // [5]
    int32_t* d_target_toks_ = nullptr;         // [5]
    __half* d_fp8_x_h_ = nullptr;              // [T * 12288] prescaled FP16 scratch for H2 FP8/MXFP4/INT4 GEMV
    float*  d_int4_gsum_ = nullptr;            // [T * 384] FP32 group-32 activation sums for INT4/W3 GEMV
    __half* d_fp8_x_h_moe_ = nullptr;          // [16 * 12288] dedicated FP16 scratch for dual-stream Shortcut-MoE (race-free!)
    float*  d_int4_gsum_moe_ = nullptr;        // [16 * 384] dedicated INT4 gsum scratch for dual-stream Shortcut-MoE (race-free!)
    // V11 FITQ-EoRA dual-stream prep scratch ([0]=stream_, [1]=gdp_stream_; allocated only when --fitq-eora is set!)
    float*  d_fitq_dense_z_[2] = {};           // [16 * 64] FP32
    __half* d_fitq_dense_xh_[2] = {};          // [16 * 12288] FP16
    int8_t* d_fitq_dense_xi8_[2] = {};         // [16 * 12288] INT8
    float*  d_fitq_dense_xsc_[2] = {};         // [16 * 192] FP32
    float*  d_fitq_dense_xsum_[2] = {};        // [16 * 192] FP32
    float*  d_fitq_moe_z_[2] = {};             // [16 * 16] FP32
    float*  d_fitq_moe_pnorm_[2] = {};         // [16] FP32
    __half* d_fitq_moe_xh_[2] = {};            // [16 * 768] FP16
    int8_t* d_fitq_moe_xi8_[2] = {};           // [16 * 768] INT8
    float*  d_fitq_moe_xsc_[2] = {};           // [16 * 12] FP32
    float*  d_fitq_moe_xsum_[2] = {};          // [16 * 12] FP32
    float*  d_fitq_w2_f32_[2] = {};            // [16 * 3072] pre-zeroed FP32 rotated scratch for coalesced Split-K Shared/Dense W2
    float*  d_moe_w2_tmp_ = nullptr;           // [50 * 5 * 768] L2-resident zero-atomic MoE W2 scratch (750 KiB!)
    uint32_t* d_moe_h_nz_mask_ = nullptr;      // Wave 5A [kMaxVerifySlots * 10 * 128] 1-bit W1->W2 active mask (61.4 KiB!)
    // Wave 5C Cascade-DSA + Block-DoSA++ Prefill scratch
    int32_t*  d_cascade_shared_pages_ = nullptr;  // [max_pages_per_seq_]
    uint32_t* d_cascade_shared_mask_ = nullptr;   // [cascade_mask_cap_]
    int32_t*  d_cascade_suf_indices_ = nullptr;   // [kMaxBatchSlots * 2048]
    int32_t*  d_cascade_suf_lens_ = nullptr;      // [kMaxBatchSlots]
    int       cascade_mask_cap_ = 0;
    int       cascade_p_common_ = 0;
    int32_t*  d_dosa_pf_surv_pages_ = nullptr;    // [dosa_pf_max_blocks_ * max_pages_per_seq_] (lazy)
    int32_t*  d_dosa_pf_surv_cnt_ = nullptr;      // [dosa_pf_max_blocks_]
    float*    d_dosa_pf_blk_ub_ = nullptr;        // [dosa_pf_max_blocks_ * max_pages_per_seq_]
    int32_t*  d_dosa_pf_blk_ord_ = nullptr;       // [dosa_pf_max_blocks_ * max_pages_per_seq_]
    int32_t*  d_dosa_pf_blk_seed_ = nullptr;      // [dosa_pf_max_blocks_ * 40]
    uint32_t* d_dosa_pf_blk_tau_ = nullptr;       // [dosa_pf_max_blocks_]
    int       dosa_pf_max_blocks_ = 0;
    void      ensure_dosa_pf_scratch(int n_blocks);
    void      ensure_cascade_scratch(int B, int L_common);
    __nv_bfloat16* d_mtp_h_in_ = nullptr;      // [kMaxBatchSlots * 3072] fixed input buffer for captured MTP graph
    __nv_bfloat16* d_mtp_h_alt_ = nullptr;     // [3072] saved h_d0 for V4 Speculative Tree alt branch (b0->b1)
    __nv_bfloat16* d_streams_ = nullptr;       // [T, 3, 3072]
    __nv_bfloat16* d_normed_ = nullptr;        // [T, 3072]
    __nv_bfloat16* d_sc_normed_ = nullptr;     // [T, 3072]
    __nv_bfloat16* d_mix_out_ = nullptr;       // [T, 3072]
    __nv_bfloat16* d_ffn_mid_ = nullptr;       // [T, 12288]
    __nv_bfloat16* d_ffn_out_ = nullptr;       // [T, 3072]
    __nv_bfloat16* d_routed_out_ = nullptr;    // [T, 3072]
    // GDP fused scratch ([B_gdp, 18560] + [B_gdp, 96] + [B_gdp, 1536])
    __nv_bfloat16* d_gdp_qkvz_ = nullptr;      // [B_gdp, 18560] (18432 qkvz + 96 ab + 32 pad)
    __nv_bfloat16* d_gdp_ab_ = nullptr;        // [T, 96]
    __nv_bfloat16* d_gdp_y_ = nullptr;         // [T, 1536]
    // DSA fused scratch
    __nv_bfloat16* d_dsa_qkv_ = nullptr;       // [T, 4608]
    __nv_bfloat16* d_dsa_q_ = nullptr;         // [T, 4096]
    __nv_bfloat16* d_dsa_k_ = nullptr;         // [T, 256]
    __nv_bfloat16* d_dsa_v_ = nullptr;         // [T, 256]
    __nv_bfloat16* d_dsa_o_ = nullptr;         // [T, 4096]
    __nv_bfloat16* d_idx_qin_ = nullptr;       // [T, 3072]
    __nv_bfloat16* d_idx_q_ = nullptr;         // [T, 512]
    __nv_bfloat16* d_idx_k_raw_ = nullptr;     // [T, 128]
    __nv_bfloat16* d_idx_k_ = nullptr;         // [T, 128]
    __nv_bfloat16* d_idx_w_ = nullptr;         // [T, 4]
    uint8_t* d_idx_q_fp8_ = nullptr;           // [T, 512]
    float* d_idx_w_tilde_ = nullptr;           // [T, 4]
    float* d_idx_scores_ = nullptr;            // Fixed [kMaxBatchSlots, align32(max_seq_len)] FP32 (aliases 256 u8 rows)
    size_t idx_scores_cap_bytes_ = 0;
    float* d_idx_blockmax_ = nullptr;          // Lazy [kIdxScoreTile, (max_seq_len+4095)/4096] (SPARK_SHORTLIST=1 only)
    int idx_blockmax_cap_rows_ = 0;
    // Lazy fallback streaming top-2048 buffers (only allocated when SPARK_V107_DSA_U8_IDX=0 >32K or SPARK_V107_DSA_IDX=0).
    float* d_idx_pilot_ = nullptr;             // [idx_stream_cap_rows_, kIdxPilotStride]
    uint32_t* d_idx_tau_ord_ = nullptr;        // [idx_stream_cap_rows_]
    unsigned char* d_idx_repair_ = nullptr;    // [idx_stream_cap_rows_]
    uint64_t* d_idx_cand_ = nullptr;           // [idx_stream_cap_rows_, kIdxCandCap]
    unsigned int* d_idx_cand_cnt_ = nullptr;   // [idx_stream_cap_rows_]
    int idx_stream_cap_rows_ = 0;
    int32_t* d_idx_topk_ = nullptr;            // [T, 2048]
    int32_t* d_idx_topk_len_ = nullptr;        // [T]
    // MoE scratch
    float* d_router_logits_ = nullptr;         // [min(T, kRouterTile), max(512, num_experts)]
    int32_t* d_topk_ids_ = nullptr;            // [T, 10]
    float* d_topk_w_ = nullptr;                // [T, 10]
    __nv_bfloat16* d_lat_in_bf16_ = nullptr;   // [T, 768]
    float* d_lat_in_f32_ = nullptr;            // [T, 768]
    __half* d_lat_in_h_ = nullptr;             // [T, 768] (V3 H2 MoE)
    float* d_moe_h_mid_ = nullptr;             // [T * 10, 4096]
    __half* d_moe_h_mid_h_ = nullptr;          // [T * 10, 4096] (V3 H2 MoE)
    float* d_lat_out_f32_ = nullptr;           // [T, 768]
    __nv_bfloat16* d_lat_out_bf16_ = nullptr;  // [T, 768]
    __nv_bfloat16* d_lat_normed_ = nullptr;    // [T, 768]
    // Deduplicated M=2..5 & M=6..16 MoE device tables (100% CUDA-Graph safe!)
    int32_t* d_moe_num_unique_ = nullptr;      // [1]
    int32_t* d_moe_unique_exp_ = nullptr;      // [512]
    uint8_t* d_moe_unique_mask_ = nullptr;     // [64]
    int32_t* d_moe_unique_slot_ = nullptr;     // [64 * 6]
    float*   d_moe_unique_rw_ = nullptr;       // [64 * 6]
    int32_t* d_moe_u_cnt_ = nullptr;           // [512] (M=7..64 dedup)
    int32_t* d_moe_u_toks_ = nullptr;          // [512 * 64]
    int32_t* d_moe_u_slots_ = nullptr;         // [512 * 64]
    float*   d_moe_u_rws_ = nullptr;           // [512 * 64]
    // V13 Split-Regime MXFP4 MoE pre-sorted buckets + PA-MoE-Spec max single-layer drift guard
    int32_t* d_moe_num_light_ = nullptr;       // [1]
    int32_t* d_moe_num_heavy_ = nullptr;       // [1]
    int32_t* d_moe_u_light_ = nullptr;         // [512]
    int32_t* d_moe_u_heavy_ = nullptr;         // [512]
    float*   d_pa_moe_max_layer_drift_ = nullptr; // [16]
    // Continuous-Batched (B = 1..16, MTP B = 1..8) device control buffers & graphs
    int32_t* d_batch_slots_ = nullptr;         // [kMaxBatchSlots]
    int32_t* d_batch_kv_pos_ = nullptr;        // [kMaxBatchSlots]
    int32_t* d_batch_mtp_pos_ = nullptr;       // [kMaxBatchSlots]
    int32_t* d_batch_sync_len_ = nullptr;      // [kMaxBatchSlots]
    int32_t* d_batch_sync_toks_ = nullptr;     // [16] (B<=4: 4*B, B=5..8: 2*B)
    int32_t* d_batch_verify_toks_ = nullptr;   // [kMaxMtpBatchSlots * 4]
    int32_t* d_batch_target_toks_ = nullptr;   // [16]
    int32_t* d_batch_ext_draft_toks_ = nullptr; // [kMaxMtpBatchSlots * 4] caller draft override tokens
    int32_t* d_batch_ext_draft_n_ = nullptr;    // [kMaxMtpBatchSlots] per-slot override count
    int32_t* d_batch_bias_tok_ = nullptr;      // [kMaxBatchSlots]
    float*   d_batch_bias_val_ = nullptr;      // [kMaxBatchSlots]
    void*    gdp_batched_slot_base_[kMaxBatchSlots] = {}; // single-slab GDP slot bases
    uint8_t* h_moe_pinned_stage_ = nullptr;    // pinned WC host staging for parallel MoE expert pread
    size_t h_moe_pinned_bytes_ = 0;
    static constexpr int kMoePfMaxLanes = 4;
    static constexpr int kMoePfSlots = kMoePfMaxLanes * 2;   // 2 ping-pong buffers per lane
    uint8_t* h_moe_pf_buf_[kMoePfSlots] = {};
    size_t h_moe_pf_bytes_[kMoePfSlots] = {};
    std::atomic<int> h_moe_pf_ckpt_[kMoePfSlots] = {-1, -1, -1, -1, -1, -1, -1, -1};
    std::atomic<int> h_moe_pf_state_[kMoePfSlots] = {0, 0, 0, 0, 0, 0, 0, 0};   // 0=free, 1=filling, 2=ready, 3=failed
    std::atomic<bool> h_moe_pf_failed_[kMoePfSlots] = {false, false, false, false, false, false, false, false};
    std::thread h_moe_pf_thread_[kMoePfMaxLanes];
    int h_moe_pf_lanes_ = 2;
    std::vector<int> h_moe_pf_order_;
    std::atomic<bool> h_moe_pf_stop_{false};
    std::atomic<bool> h_moe_pf_disabled_{false};
    int32_t* d_batch_ban_tok_ = nullptr;       // [kMaxBatchSlots] (-1 = none, masks logit to -1e30f)
    // V12.1 Per-Request Multi-Branch SamTree verify masks & parity-aware graph cache
    uint64_t* d_sam_tree_packed_parents_ = nullptr; // [1] (lazy 8B)
    uint16_t* d_sam_tree_anc_masks_16_ = nullptr;   // [16] (lazy 32B)
    GraphVariantCache<16> g_sam_tree_[17];          // [M_ver=2..16] keyed by slot/parity/dosa/shortlist/fast/taps
    int32_t* d_img_positions_ = nullptr;       // grow-on-demand device buffer for vision [IMG] positions
    size_t d_img_positions_cap_ = 0;           // capacity of d_img_positions_ (entries)
    __nv_bfloat16* d_batch_sync_h_in_ = nullptr; // [16 * 3072]
    cudaGraphExec_t g_batch_mtp3_[kMaxMtpBatchSlots + 1][4][kBatchMtp3GraphVariants] = {};        // [B][k][allow/fast/sync]
    cudaGraphExec_t g_batch_mtp3_sample_[kMaxMtpBatchSlots + 1][4][kBatchMtp3GraphVariants] = {}; // [B][k][variant] sample
    cudaGraphExec_t g_batch_m1_[kMaxBatchSlots + 1][kBatchM1GraphVariants] = {}; // [B=1..64][p_common variant]
    int g_batch_m1_key_[kMaxBatchSlots + 1][kBatchM1GraphVariants] = {};
    int g_batch_m1_next_[kMaxBatchSlots + 1] = {};
    // V3/V5 C1 Dynamic MTP / Prompt-Lookup / DFlash2 Captured Graphs + Pinned Confidence Readback!
    cudaGraphExec_t g_trunk_verify_c1_[kMaxBatchSlots][kMaxVerifySlots + 1][kTrunkVerifyGraphVariants * 2] = {}; // [slot][M][variant+parity]
    cudaGraphExec_t g_trunk_verify_c1_sample_[kMaxBatchSlots][kMaxVerifySlots + 1][kTrunkVerifyGraphVariants * 2] = {};
    cudaGraphExec_t g_mtp_c1_sync_[kMaxBatchSlots][2][kMaxVerifySlots + 1] = {}; // [slot][allow_shortlist][n_sync]
    int g_mtp_c1_sync_key_[kMaxBatchSlots][2][kMaxVerifySlots + 1] = {};
    cudaGraphExec_t g_mtp_c1_step1_[kMaxBatchSlots][2] = {};
    int g_mtp_c1_step1_key_[kMaxBatchSlots][2] = {};
    // Zero-sync 1-Graph Fused C1 MTP-3/4/5/6 (slot + variant aware, T_sync=1..16)
    cudaGraphExec_t g_mtp_c1_fused_[kMaxBatchSlots][4][kMaxVerifySlots + 1][kMtpC1FusedGraphVariants] = {};
    cudaGraphExec_t g_mtp_c1_fused_sample_[kMaxBatchSlots][4][kMaxVerifySlots + 1][kMtpC1FusedSampleVariants] = {};
    // V4 Track C: Zero-sync 1-Graph 5-Node & 6-Node Speculative Trees (slot + variant aware)
    cudaGraphExec_t g_mtp_c1_tree5_[kMaxBatchSlots][kMaxVerifySlots + 1][kMtpC1Tree5Variants] = {};
    cudaGraphExec_t g_mtp_c1_tree6_[kMaxBatchSlots][kMaxVerifySlots + 1][kMtpC1Tree6Variants] = {};
    // V5 Native DFlash2 Weights, KV Cache, Scratch & Captured Draft Graphs!
    DFlashWeights dflash_w_;
    int dflash_cache_slot_ = -1;
    int32_t dflash_cache_ctx_start_ = 0;
    int dflash_cache_ctx_len_ = 0;
    int dflash_max_ctx_ = 0;
    int dflash_tap_cap_ = 0;
    bool dflash_capture_taps_ = false;
    int  dflash_tap_row_start_ = 0;
    __nv_bfloat16* d_dflash_taps_ = nullptr;        // [dflash_tap_cap_, 5 * 3072] packed trunk block_readout taps
    __nv_bfloat16* d_dflash_k_cache_[5] = {};       // L0..L3: [4096, 1024], L4: [dflash_max_ctx_, 1024] (BF16 path)
    __nv_bfloat16* d_dflash_v_cache_[5] = {};
    uint8_t*       d_dflash_k_cache_fp8_[5] = {};   // Wave 1A: FP8 E4M3 DFlash2 KV cache (SPARK_V11_DFLASH_FP8_KV=1)
    uint8_t*       d_dflash_v_cache_fp8_[5] = {};
    float2*        d_dflash_kv_scale_[5] = {};      // Wave 1A: exact per-(token, kv_head) FP32 (.x=k_sc, .y=v_sc)
    bool           dflash_fast_enabled_ = false;    // Wave 1A: SPARK_V11_DFLASH_FAST=1 (fc WHT16-NVFP4 + 384t RMSNorm)
    bool           dflash_fp8_kv_ = false;          // Wave 1A: SPARK_V11_DFLASH_FP8_KV=1
    DFlashConfOut* d_dflash_conf_ = nullptr;        // Wave 1A: [1] zero-extra-sync forward-looking confidence summary
    __nv_bfloat16* d_dflash_ctx_c_ = nullptr;       // [dflash_tap_cap_, 3072] projected context
    __nv_bfloat16* d_dflash_ctx_kv_ = nullptr;      // [dflash_tap_cap_, 2048]
    __nv_bfloat16* d_dflash_h_ = nullptr;           // [16, 3072]
    __nv_bfloat16* d_dflash_xn_ = nullptr;          // [16, 3072]
    __nv_bfloat16* d_dflash_xc_ = nullptr;          // [16, 3072]
    __nv_bfloat16* d_dflash_dyn_ = nullptr;         // [16, 1536]
    __nv_bfloat16* d_dflash_qkv_ = nullptr;         // [16, 5120]
    __nv_bfloat16* d_dflash_q_ = nullptr;           // [16, 3072]
    __nv_bfloat16* d_dflash_kn_ = nullptr;          // [16, 1024]
    __nv_bfloat16* d_dflash_vn_ = nullptr;          // [16, 1024]
    __nv_bfloat16* d_dflash_ao_ = nullptr;          // [16, 3072]
    __nv_bfloat16* d_dflash_gu_ = nullptr;          // [16, 24576]
    __nv_bfloat16* d_dflash_mid_ = nullptr;         // [16, 12288]
    __nv_bfloat16* d_dflash_hsel_ = nullptr;        // [16, 256]
    float*   d_dflash_part_v_ = nullptr;            // [16 * 1024]
    int32_t* d_dflash_part_i_ = nullptr;            // [16 * 1024]
    float*   d_dflash_top_v_ = nullptr;             // [16 * 32]
    int32_t* d_dflash_top_i_ = nullptr;             // [16 * 32]
    float*   d_dflash_probs_ = nullptr;             // [16 * 32]
    float*   d_dflash_survival_ = nullptr;          // [64] V12 PA-MoE-Spec cumulative survival S_t
    float*   d_pa_moe_drift_ = nullptr;             // [16] V12 PA-MoE-Spec per-token drift accumulator
    bool     pa_moe_spec_active_ = false;
    float    pa_moe_drift_cap_ = 0.15f;
    int32_t* d_dflash_out_toks_ = nullptr;          // [16]
    int32_t* d_dflash_block_ids_ = nullptr;         // [16]
    int32_t* d_dflash_pos_ = nullptr;               // [1]
    int32_t* d_dflash_anchor_tok_ = nullptr;        // [1]
    int32_t* d_dflash_ctx_len_dev_ = nullptr;       // [1] device ctx_len for 1-graph fused [Ingest -> Draft -> Verify]
    int32_t* d_dflash_ctx_start_dev_ = nullptr;     // [1] device ctx_start for prefix-cache-safe DFlash2 attention!
    __half*  d_dflash_x_h_ = nullptr;               // [16 * 15360] dedicated FP16 scratch for fc NVFP4 ingest
    void*    d_dflash_sample_params_ = nullptr;     // opaque DFlashSampleParamsGpu* [1] for CUDA-graphed T>0
    // V13 GPU Stochastic Block/Traversal Verification (160 B zero-copy mapped result, 0 [B*512] D2H!)
    void*    h_dflash_verify_res_ = nullptr;        // host-mapped DFlashVerifyV13Result* [1]
    void*    d_dflash_verify_res_ = nullptr;        // device alias of h_dflash_verify_res_
    void*    d_dflash_verify_params_ = nullptr;     // device DFlashVerifyV13SampleParams* [1]
    cudaGraphExec_t g_dflash_draft_[kMaxVerifySlots + 1][4][kDflashDraftGraphVariants] = {}; // [B][slot][variant]
    cudaGraphExec_t g_dflash_ingest_[17] = {};       // [T_sync=1..16] captured DFlash2 tap ingest graph (device pos!)
    int g_dflash_ingest_key_[17] = {};
    GraphVariantCache<16> g_dflash_fused_[17][4];   // [B][slot] keyed by variant/parity/gpu_verify
    // V11 Tree-DFlash2 device metadata & captured 1-graph [Draft -> BuildTree16 -> TrunkTree16Verify]
    void*     d_dflash_tree_slot_meta_ = nullptr;        // [4] DFlashTreeSlotMeta
    void*     d_dflash_tree_build_meta_ = nullptr;       // [1] DFlashTreeBuildMeta
    uint64_t* d_dflash_tree_packed_parents_ = nullptr;   // [1]
    uint16_t* d_dflash_tree_anc_masks_16_ = nullptr;     // [16]
    int8_t*   d_dflash_tree_node_parents_ = nullptr;     // [16]
    int32_t*  d_dflash_tree_eagle_d0_ = nullptr;         // [1]
    // V12 Unified 3-Stem DFlash2 Beam-3 + TreeWY-GDP scratch buffers (~450 B total)
    int32_t*  d_dflash_beam_toks_ = nullptr;             // [3 * 15]
    float*    d_dflash_beam_surv_ = nullptr;             // [3 * 15]
    int32_t*  d_dflash_beam_fork_pos_ = nullptr;         // [3]
    int8_t*   d_dflash_multistem_parents_ = nullptr;     // [24]
    void*     d_dflash_multistem_meta_ = nullptr;        // [1] DFlash3MultiStemMeta
    float*    d_dflash_eagle_p0_ = nullptr;              // [1]
    // V12.1 Optional DSpark L2 Beam-3 Refiner + EVICTSurvivalHead (0 B VRAM when absent!)
    void*          dflash_dspark_refiner_ = nullptr;     // opaque chonk::dflash_v10::DSparkL2RefinerV10*
    int32_t*       d_dflash_beam_cond_ids_ = nullptr;    // [3 * 16] lazy
    __nv_bfloat16* d_dflash_beam_cond_emb_ = nullptr;    // [3 * 16 * 3072] lazy
    __nv_bfloat16* d_dflash_beam_h_out_ = nullptr;       // [3 * 16 * 3072] lazy
    float*         d_dflash_beam_root_prior_ = nullptr;  // [3] lazy
    GraphVariantCache<16> g_dflash_tree_fused_[17][4][2]; // [B][slot][eagle_alt] keyed by variant/parity/dspark/gpu_verify
    // V12 Front 1 Phase 3: Lazily-allocated Multi-Slot FP8 DFlash2 KV Cache, Scratch & Captured Graphs (B=2..8, M<=32)
    bool     dflash_batch_alloc_ = false;
    DFlashConfOut* d_dflash_batch_conf_ = nullptr; // [kMaxDflashBatchSlots] per-slot confidence summaries
    int      dflash_batch_layer_cap_[5] = {};
    int      dflash_batch_ctx_start_[kMaxDflashBatchSlots] = {};
    int      dflash_batch_ctx_len_[kMaxDflashBatchSlots] = {-1, -1, -1, -1, -1, -1, -1, -1};
    bool     dflash_batch_prefill_seeded_[kMaxDflashBatchSlots] = {};
    uint8_t* d_dflash_batch_k_fp8_[kMaxDflashBatchSlots][5] = {};
    uint8_t* d_dflash_batch_v_fp8_[kMaxDflashBatchSlots][5] = {};
    float2*  d_dflash_batch_kv_sc_[kMaxDflashBatchSlots][5] = {};
    uint8_t** d_dflash_batch_k_ptrs_[5] = {};    // [5] device arrays of [kMaxDflashBatchSlots] K FP8 cache pointers
    uint8_t** d_dflash_batch_v_ptrs_[5] = {};    // [5] device arrays of [kMaxDflashBatchSlots] V FP8 cache pointers
    float2**  d_dflash_batch_sc_ptrs_[5] = {};   // [5] device arrays of [kMaxDflashBatchSlots] float2 scale pointers
    __nv_bfloat16* d_slot_dflash_taps_ = nullptr;        // [8, kDflashBatchTapStride, 5 * 3072] per-slot verify 5-taps
    __nv_bfloat16* d_dflash_batch_h_ = nullptr;          // [32, 3072]
    __nv_bfloat16* d_dflash_batch_xn_ = nullptr;         // [32, 3072]
    __nv_bfloat16* d_dflash_batch_xc_ = nullptr;         // [32, 3072]
    __nv_bfloat16* d_dflash_batch_dyn_ = nullptr;        // [32, dyn_dim]
    __nv_bfloat16* d_dflash_batch_qkv_ = nullptr;        // [32, q_dim + 2 * kv_dim]
    __nv_bfloat16* d_dflash_batch_q_ = nullptr;          // [32, q_dim]
    __nv_bfloat16* d_dflash_batch_kn_ = nullptr;         // [32, kv_dim]
    __nv_bfloat16* d_dflash_batch_vn_ = nullptr;         // [32, kv_dim]
    __nv_bfloat16* d_dflash_batch_ao_ = nullptr;         // [32, max(D, q_dim)]
    __nv_bfloat16* d_dflash_batch_gu_ = nullptr;         // [32, 2 * inter_dim]
    __nv_bfloat16* d_dflash_batch_mid_ = nullptr;        // [32, inter_dim]
    __nv_bfloat16* d_dflash_batch_hsel_ = nullptr;       // [32, selector_rank]
    __half*        d_dflash_batch_x_h_ = nullptr;        // [32, max(fc.in_dim, 5 * D)]
    float*         d_dflash_batch_part_v_ = nullptr;     // [32 * 1024]
    int32_t*       d_dflash_batch_part_i_ = nullptr;     // [32 * 1024]
    float*         d_dflash_batch_top_v_ = nullptr;      // [32 * 32]
    int32_t*       d_dflash_batch_top_i_ = nullptr;      // [32 * 32]
    float*         d_dflash_batch_probs_ = nullptr;      // [32 * 32]
    int32_t*       d_dflash_batch_out_toks_ = nullptr;   // [32]
    int32_t*       d_dflash_batch_block_ids_ = nullptr;  // [32]
    int32_t*       d_dflash_batch_anchors_ = nullptr;    // [8]
    int32_t*       d_dflash_batch_ctx_lens_ = nullptr;   // [8]
    int32_t*       d_dflash_batch_ctx_starts_ = nullptr; // [8]
    int32_t*       d_dflash_batch_ingest_pos_ = nullptr; // [8]
    int32_t*       d_dflash_batch_sync_lens_ = nullptr;  // [8]
    void*          d_dflash_batch_sample_params_ = nullptr; // opaque DFlashSampleParamsGpu[8]
    // Key includes slot-scan-width/scratch-epoch, so cache a few variants per (B, blk).
    GraphVariantCache<8> g_dflash_batch_[kMaxDflashBatchSlots + 1][kMaxDflashBatchBlk + 1];
    GraphVariantCache<8> g_dflash_batch_sample_[kMaxDflashBatchSlots + 1][kMaxDflashBatchBlk + 1];
    void ensure_dflash_batch_allocated();
    void free_dflash_batch();
    void dflash_batch_ingest_slot_taps_on_stream(int slot, const __nv_bfloat16* d_taps, int n_tokens, int pos_start);
    bool dflash_batch_ingest_slot_taps_chunked(int slot, const __nv_bfloat16* d_taps, int n_tokens, int pos_start);
    void ingest_dflash_ctx_batch_on_stream(int B, int blk);
    void* d_draft_conf_ = nullptr;             // opaque kernels::DraftConfOut* [1] on device
    void* h_draft_conf_pinned_ = nullptr;      // opaque kernels::DraftConfOut* [1] pinned host (<5 us sync!)
    // Draft head & GPU Top-512 sampler scratch
    float*   d_draft_gsum_ = nullptr;          // [64] (48 group-64 sums for K=3072)
    float*   d_draft_tmp_v1_ = nullptr;        // [5 * 32 * 256]
    int32_t* d_draft_tmp_i1_ = nullptr;        // [5 * 32 * 256]
    float*   d_draft_tmp_v2_ = nullptr;        // [5 * 32 * 256]
    int32_t* d_draft_tmp_i2_ = nullptr;        // [5 * 32 * 256]
    int32_t* d_draft_cands_ = nullptr;         // [5 * 512]
    float*   d_sample_vals_ = nullptr;         // [5 * 512]
    void*    d_draft_sample_params_ = nullptr; // opaque kernels::DraftSampleParamsGpu* [1]
    float*   d_draft_rescore_vals_ = nullptr;  // [512]
    int32_t* d_draft_saved_ids_ = nullptr;     // [4 * 512]
    float*   d_draft_saved_probs_ = nullptr;   // [4 * 512]
    // Wave 2A (v11): Certified AffQ4 LM Head persistent scratch (~4.5 MiB total, 100% CUDA-Graph safe!)
    kernels::AffQ4CertState* d_affq4_state_ = nullptr;
    int32_t* d_affq4_hi_surv_ = nullptr;       // [65536] surviving draft row indices from Stage 1
    float*   d_affq4_hi_surv_y_ = nullptr;     // [65536 * 16] Stage 1 Plane Hi logits
    int32_t* d_affq4_ovf_ids_ = nullptr;       // [16 * 2048] Stage 2 final overflow vocab IDs
    float*   d_affq4_ovf_scores_ = nullptr;    // [16 * 2048] Stage 3 exact logits (for T>0 certified top-K)
    int32_t* d_affq4_seed_cands_ = nullptr;    // [16 * 4] optional top-4 draft seed candidates per verify pos
    int32_t* d_moe_gate_done_cnt_ = nullptr; // [2] pre-zeroed scratch for fused gate+down v2 (stream_ & gdp_stream_)
    void*    spectral_w1_state_ = nullptr;   // opaque SpectralW1EngineState* (28 layers + 2 stream scratches)
    void*    peagle3_engine_ = nullptr;      // opaque chonk::peagle3_v9::PEagle3V9Engine*
    // V9 1-Graph CUDA 13 IF/ELSE Morph + WHILE + Stochastic Tree-5/Chain GPU Leviathan buffers & graphs
    uint32_t* d_morph_mode_ = nullptr;            // [1] 0=Chain-4, 1=Tree-5
    uint32_t* d_morph_packed_parents_ = nullptr;  // [1]
    uint64_t* d_morph_packed_parents_u64_ = nullptr; // [1] widened 64-bit mirror for FP16 GDP devmask
    uint64_t* d_morph_packed_anc_masks_ = nullptr;// [1]
    int32_t*  d_morph_top4_toks_ = nullptr;       // [4]
    void*     d_morph_top4_out_ = nullptr;        // opaque kernels::DraftTop4ConfOut* [1]
    float*    d_while_p_cum_ = nullptr;           // [1]
    int32_t*  d_while_step_idx_ = nullptr;        // [1]
    int32_t*  d_while_actual_k_ = nullptr;        // [1]
    int32_t*  d_tree_n_steps_out_ = nullptr;      // [1]
    uint32_t* d_tree_path_out_ = nullptr;         // [1]
    float*    d_draft_saved_probs_b0_ = nullptr;  // [512] without-replacement b0 distribution for stochastic Tree-5
    int32_t*  d_peagle3_ctx_len_ = nullptr;       // [1]
    float*    d_peagle3_min_prob_ = nullptr;      // [1]
    int32_t*  d_peagle3_run_p2_ = nullptr;        // [1]
    __nv_bfloat16* d_peagle3_h_out_ = nullptr;    // [8 * 3072]
    cudaGraphExec_t g_mtp_c1_fused_sample_gpu_[kMaxBatchSlots][4][kMaxVerifySlots + 1][kMtpC1SampleGpuVariants] = {};
    cudaGraphExec_t g_mtp_c1_tree5_sample_gpu_[kMaxBatchSlots][kMaxVerifySlots + 1][kMtpC1SampleGpuVariants] = {};
    cudaGraphExec_t g_mtp_c1_bushy_tree5_sample_gpu_[kMaxBatchSlots][kMaxVerifySlots + 1][kMtpC1SampleGpuVariants] = {};
    cudaGraphExec_t g_mtp_c1_morph_[kMaxBatchSlots][kMaxVerifySlots + 1][kMtpC1MorphVariants] = {};
    GraphVariantCache<kMtpC1DynMorphVariants> g_mtp_c1_dyn_morph_[kMaxBatchSlots][kMaxVerifySlots + 1];
    float* d_dyn_morph_p_cum_ = nullptr;          // [4] cumulative draft stats {P3, E_c3, ...} for 3-way Renewal-Reward Dyn-Morph
    // Wave 7B: 3-Tier FR-Spec + Per-Slot Dynamic Context OOV-512 Exact FP8 Rescore
    static constexpr int kSlotOovCap = chonk::kDraftOovCap;
    static constexpr int kDraftCandRowStride = 512;          // legacy draft-candidate row stride
    static constexpr int kDraftCandCap = 64 + kSlotOovCap;  // W2 top-64 + OOV exact rescore
    // Reserve one extra candidate tail so an OOV rescore from any row (including the last)
    // remains in bounds even if a future caller passes a row offset instead of the base pointer.
    static constexpr size_t kDraftCandAlloc = static_cast<size_t>(kMaxBatchSlots) * kDraftCandRowStride +
                                              static_cast<size_t>(kDraftCandCap - kDraftCandRowStride);
    int draft_shortlist_latin_size_ = 0;
    std::vector<int32_t> vocab_to_draft_pos_;     // [vocab_size] vocab_id -> shortlist row index (O(1) OOV check!)
    int32_t* d_slot_oov_toks_ = nullptr;          // [kMaxBatchSlots * kSlotOovCap] device OOV vocab IDs (-1 = empty)
    int32_t  h_slot_oov_toks_[kMaxBatchSlots][kSlotOovCap] = {};
    int      slot_oov_cursor_[kMaxBatchSlots] = {};
    bool     slot_oov_dirty_[kMaxBatchSlots] = {};
    int      slot_oov_last_vscan_[kMaxBatchSlots] = {};
    int      slot_latin_cnt_[kMaxBatchSlots] = {};
    bool     slot_use_latin_tier_[kMaxBatchSlots] = {};
    int      slot_band1_cnt_[kMaxBatchSlots] = {};
    bool     slot_use_band1_tier_[kMaxBatchSlots] = {};
    void     sync_slot_oov_to_device(int slot, int active_v_scan);
    GraphVariantCache<kMtpC1WhileGraphVariants> g_mtp_c1_while_[kMaxBatchSlots][2][kMaxVerifySlots + 1]; // keyed by max_k+thresh
    cudaGraphExec_t g_peagle3_p_draft_[kMaxBatchSlots][kPeagle3MVariants][2] = {};
    cudaGraph_t     g_peagle3_p_graph_[kMaxBatchSlots][kPeagle3MVariants][2] = {};
    int g_peagle3_p_key_[kMaxBatchSlots][kPeagle3MVariants][2] = {};
    // Output & MTP scratch
    __nv_bfloat16* d_final_hidden_ = nullptr;  // [T, 3072]
    // V7 3-Tap Zero-Init Residual EAGLE-3 (taps at canonical blocks {2, 20, 39}; 0 bytes when absent!)
    static constexpr int kEagle3Taps[3] = {2, 20, 39};
    bool eagle3_capture_taps_ = false;
    __nv_bfloat16* d_eagle3_taps_ = nullptr;        // [hidden_cap_tokens_, 3, 3072]
    __nv_bfloat16* d_slot_verify_taps_ = nullptr;   // [kMaxBatchSlots, kMaxVerifySlots, 3, 3072]
    __nv_bfloat16* d_batch_sync_taps_in_ = nullptr; // [16, 3, 3072]
    __nv_bfloat16* d_mtp_3tap_cat_ = nullptr;       // [min(max_batch_tokens_, kMtpPrefillChunk), 3 * 3072]
    __nv_bfloat16* d_mtp_3tap_out_ = nullptr;       // [min(max_batch_tokens_, kMtpPrefillChunk), 3072]
    __nv_bfloat16* d_mtp_emb_ = nullptr;       // [min(T, kMtpPrefillChunk), 3072]
    __nv_bfloat16* d_mtp_fused_ = nullptr;     // [min(T, kMtpPrefillChunk), 6144]
    __nv_bfloat16* d_mtp_res_ = nullptr;       // [min(T, kMtpPrefillChunk), 3072]
    __nv_bfloat16* d_mtp_h_out_ = nullptr;     // [T, 3072]
    float* d_logits_ = nullptr;                // [T_logits, 262144]
    float* d_h_seg_norms_ = nullptr;           // [5 * 16]
    uint64_t* d_cs_best_ = nullptr;            // [5]

    // Captured static CUDA Graphs (0 recapture across all kv_pos!)
    cudaGraphExec_t g_trunk_m1_[2] = {};                  // [cs_active]
    cudaGraphExec_t g_trunk_m1_sample_ = nullptr;
    cudaGraphExec_t g_trunk_m4_[2] = {};                  // [cs_active]
    cudaGraphExec_t g_mtp_step_[kMaxVerifySlots + 1][2] = {}; // [T=1..9][cs_active]
    cudaGraphExec_t g_mtp_round0_[4][8] = {};             // [depth_idx][cs/allow/fast]
    cudaGraphExec_t g_mtp_round_[4][kMaxVerifySlots + 1][8] = {};
    cudaGraphExec_t g_mtp_round0_sample_[4][4] = {};      // [depth_idx][allow/fast]
    cudaGraphExec_t g_mtp_round_sample_[4][kMaxVerifySlots + 1][4] = {};
    void destroy_graphs();
    // Slot-indexed graph execs are released when a slot is freed, except for the
    // prewarmed slots below, so resident graph memory tracks active slots only.
    static constexpr int kPrewarmGraphSlots = 2;
    void release_slot_graphs(int slot);

    // Internal helpers
    void* gpu_alloc(size_t bytes);
    __nv_bfloat16* load_bf16(const SafetensorsLoader& st, const std::string& name, const SafetensorsLoader* overlay = nullptr);
    float* load_f32(const SafetensorsLoader& st, const std::string& name, const SafetensorsLoader* overlay = nullptr);
    LinearWeight load_linear(const SafetensorsLoader& st, const std::string& weight_name, WeightDType target_dtype, const SafetensorsLoader* overlay = nullptr, bool allow_sym_int4 = false, bool pack_sparse_w2_col = false, __nv_bfloat16* fold_onorm_w = nullptr);
    LinearWeight load_fused_linear(const SafetensorsLoader& st, const std::vector<std::string>& weight_names, WeightDType target_dtype, const SafetensorsLoader* overlay = nullptr, bool allow_sym_int4 = false);
    bool draft_has_full_vocab() const {
        return d_draft_row_to_vocab_ == nullptr || draft_vocab_size_ >= cfg_.vocab_size;
    }
    int trunk_w2_scan_rows(bool allow_shortlist) const {
        const int Vd = (draft_vocab_size_ > 0) ? draft_vocab_size_ : cfg_.vocab_size;
        if (allow_shortlist && draft_shortlist_band0_size_ > 0 && draft_shortlist_band0_size_ < Vd) {
            return draft_shortlist_band0_size_;
        }
        return Vd;
    }
    int mtp_w2_scan_rows(bool allow_shortlist, int slot = -1) const {
        const int Vd = (draft_vocab_size_ > 0) ? draft_vocab_size_ : cfg_.vocab_size;
        if (!allow_shortlist) return Vd;
        if (slot >= 0 && slot < kMaxBatchSlots && slot_use_band1_tier_[slot]) return Vd;
        const int base = (draft_shortlist_band0_size_ > 0 && draft_shortlist_band0_size_ < Vd)
                             ? draft_shortlist_band0_size_ : Vd;
        int cut = (opts_.draft_vocab_size > 0) ? std::min(base, opts_.draft_vocab_size) : base;
        if (slot >= 0 && slot < kMaxBatchSlots && slot_use_latin_tier_[slot] &&
            draft_shortlist_latin_size_ > cut && draft_shortlist_latin_size_ <= base) {
            cut = draft_shortlist_latin_size_;
        }
        return cut;
    }
    void emit_draft_head_argmax_on_stream(const __nv_bfloat16* d_h_row, bool use_cs, bool allow_shortlist = true, int slot = -1);
    void emit_draft_head_top2_on_stream(const __nv_bfloat16* d_h_row, bool allow_shortlist,
                                        int32_t* dst_top1, int32_t* dst_top2, int slot = -1);
    void emit_draft_head_sample_on_stream(const __nv_bfloat16* d_h_row, int step_idx, bool allow_shortlist,
                                          int32_t* dst_tok, int32_t* saved_ids, float* saved_probs,
                                          int32_t* dst_tok_b0 = nullptr, float* saved_probs_b0 = nullptr,
                                          int slot = -1);
    void emit_draft_head_bushy_tree5_on_stream(const __nv_bfloat16* d_h_row, int step_idx, bool allow_shortlist,
                                               int32_t* dst_toks, int32_t* saved_ids, float* saved_probs,
                                               int slot = -1);
    void run_gdp_tree_devmask(int layer_slot, int seq_slot, const __nv_bfloat16* x_in, __nv_bfloat16* out,
                              int T, const uint32_t* d_packed_parents, const uint64_t* d_packed_anc_masks);
    void run_dsa_tree_devmask(const DsaLayerWeights& w, DsaLayerState& st, const __nv_bfloat16* x_in, __nv_bfloat16* out,
                              int T, int seq_slot, const int32_t* d_kv_pos_ptr, const uint64_t* d_packed_anc_masks);
    void run_trunk_tree_devmask_on_stream(int seq_slot, const int32_t* d_kv_pos_ptr, int T,
                                          const uint32_t* d_packed_parents, const uint64_t* d_packed_anc_masks);
    void run_gdp_tree16_devmask(int layer_slot, int seq_slot, const __nv_bfloat16* x_in, __nv_bfloat16* out,
                                int T, const uint64_t* d_packed_parents_u64, int max_branches = 3);
    void run_dsa_tree16_devmask(const DsaLayerWeights& w, DsaLayerState& st, const __nv_bfloat16* x_in, __nv_bfloat16* out,
                                int T, int seq_slot, const int32_t* d_kv_pos_ptr, const uint16_t* d_anc_masks_16);
    void run_trunk_tree16_devmask_on_stream(int seq_slot, const int32_t* d_kv_pos_ptr, int T,
                                            const uint64_t* d_packed_parents_u64, const uint16_t* d_anc_masks_16,
                                            int max_branches = 3);
    void emit_fast_trunk_lm_head_on_stream(const __nv_bfloat16* d_h_rows, int M, bool allow_shortlist,
                                           const int32_t* d_bias_tok = nullptr, const float* d_bias_val = nullptr,
                                           int B = 0, int V_per = 1,
                                           const int32_t* d_verify_toks = nullptr,
                                           const int32_t* d_seed_cands = nullptr,
                                           bool early_reject_chain = false,
                                           const uint32_t* d_chain_mode_flag = nullptr,
                                           const int32_t* d_ban_tok = nullptr);
    void emit_fast_trunk_lm_head_top512_on_stream(
        const __nv_bfloat16* d_h_rows, int M, bool allow_shortlist,
        const int32_t* d_bias_tok, const float* d_bias_val, int B, int V_per,
        int k_rescore = 512,
        float gamma_cut = 0.0f,
        const int32_t* d_ban_tok = nullptr);
    void load_wide_conn(const SafetensorsLoader& st, const std::string& prefix, WideResConnWeights& c);
    void load_gdp_weights(const SafetensorsLoader& st, int ckpt_idx, GdpLayerWeights& w);
    void load_dsa_weights(const SafetensorsLoader& st, const std::string& prefix, bool has_wide_res, DsaLayerWeights& w, const SafetensorsLoader* overlay = nullptr);
    void load_moe_weights(const SafetensorsLoader& st, const std::string& prefix, bool has_wide_res,
                          ShortcutMoeWeights& w, std::vector<uint8_t>& stage_buf, bool skip_mxfp4_slabs = false,
                          const SafetensorsLoader* overlay = nullptr, int ckpt_idx = -1,
                          bool skip_w1_bitplane = false, bool skip_dead_neuron_permute = false,
                          bool skip_shared_w2_col = false);
    void moe_prefetch_join();
    void moe_prefetch_release();
    void moe_pf_lane_loop(const SafetensorsLoader* pst, int lane);
    void convert_moe_to_wht64_on_gpu(ShortcutMoeWeights& w, bool is_q3);
    void load_moe_wht64_file(const std::string& path);
    void load_qtip_eora_w1_file(const std::string& path);
    void load_fitq_eora_file(const std::string& path);
    void load_nonmoe_wht64_file(const std::string& path);
    bool run_moe_wht64_experts(const ShortcutMoeWeights& w, int T, bool adaptive_moe, int moe_slot = -1, cudaStream_t s = nullptr);
    void load_dflash2(const std::string& dir);
    void free_dflash2();
    void dflash_ingest_taps_on_stream(const __nv_bfloat16* d_taps, int n_tokens, int pos_start, const int32_t* d_pos_ptr = nullptr);
    void dflash_ingest_last_taps_graphed(int n_tokens, int pos_start);

    void run_linear_on_stream(const LinearWeight& lw, const __nv_bfloat16* X, __nv_bfloat16* Y, int M,
                              bool apply_act, bool reuse_x, cudaStream_t s, __half* fp8_x_h, float* int4_gsum,
                              bool reuse_qmma_x = false, const uint32_t* d_ext_wht16_amax = nullptr,
                              const uint8_t* d_ext_qmma_x_sf_swiz = nullptr,
                              const uint8_t* ext_nv4_e2m1 = nullptr,
                              const void* ext_nv4_scales = nullptr,
                              const float* ext_nv4_gscale = nullptr,
                              int y_row_cap = -1);
    void run_linear_f32_on_stream(const LinearWeight& lw, const __nv_bfloat16* X, float* Y, int M,
                                  cudaStream_t s, __half* fp8_x_h, float* int4_gsum);
    void run_linear(const LinearWeight& lw, const __nv_bfloat16* X, __nv_bfloat16* Y, int M, bool apply_act = false, bool reuse_x = false, bool reuse_qmma_x = false, const uint32_t* d_ext_wht16_amax = nullptr, const uint8_t* d_ext_qmma_x_sf_swiz = nullptr, const uint8_t* ext_nv4_e2m1 = nullptr, const void* ext_nv4_scales = nullptr, const float* ext_nv4_gscale = nullptr, int y_row_cap = -1);
    void run_ffn_pair(const LinearWeight& w1, const LinearWeight& w2,
                      const __nv_bfloat16* X, __nv_bfloat16* mid, __nv_bfloat16* Y, int M,
                      bool reuse_qmma_x = false, const uint32_t* d_ext_wht16_amax = nullptr,
                      const uint8_t* d_ext_qmma_x_sf_swiz = nullptr,
                      const uint8_t* ext_nv4_e2m1 = nullptr,
                      const void* ext_nv4_scales = nullptr,
                      const float* ext_nv4_gscale = nullptr);
    void run_linear_f32(const LinearWeight& lw, const __nv_bfloat16* X, float* Y, int M);
    void run_gdp(int layer_slot, int seq_slot, const __nv_bfloat16* x_in, __nv_bfloat16* out, int T, bool save_ckpts, bool allow_ring = true, const uint32_t* d_ext_wht16_amax = nullptr, const uint8_t* ext_nv4_e2m1 = nullptr, const void* ext_nv4_scales = nullptr, const float* ext_nv4_gscale = nullptr, int out_row_cap = -1);
    void run_gdp_tree(int layer_slot, int seq_slot, const __nv_bfloat16* x_in, __nv_bfloat16* out,
                      int T, uint32_t packed_parents);
    void run_gdp_batch(int layer_slot, int B, int T_per_seq, const __nv_bfloat16* x_in, __nv_bfloat16* out, bool save_ckpts);
    void launch_dsa_indexer_tile(const DsaLayerState& st, int q_row_off, int pos_start, int T,
                                 const int32_t* pt_gpu, int out_row_off, cudaStream_t s);
    void run_dsa(const DsaLayerWeights& w, DsaLayerState& st, const __nv_bfloat16* x_in, __nv_bfloat16* out,
                 int T, int kv_pos, int seq_slot, const int32_t* d_kv_pos_ptr = nullptr, bool is_mtp = false,
                 bool reuse_qmma_x = false);
    void run_dsa_prefill_projs(const DsaLayerWeights& w, DsaLayerState& st, const __nv_bfloat16* x_in,
                               int T, int kv_pos, int seq_slot);
    void run_dsa_prefill_attn_on_stream(DsaLayerState& st, int T, int kv_pos, int seq_slot, cudaStream_t s);
    void run_dsa_tree(const DsaLayerWeights& w, DsaLayerState& st, const __nv_bfloat16* x_in, __nv_bfloat16* out,
                      int T, int seq_slot, const int32_t* d_kv_pos_ptr, uint64_t packed_anc_masks);
    void run_dsa_batch(const DsaLayerWeights& w, DsaLayerState& st, const __nv_bfloat16* x_in, __nv_bfloat16* out,
                       int B, int T_per_seq, const int32_t* d_batch_pos_ptr, const int32_t* d_valid_lens = nullptr, bool is_mtp = false);
    void run_trunk_body_on_stream(int T, int kv_pos, int seq_slot, const int32_t* d_kv_pos_ptr,
                                  bool save_gdp_verify_ckpts, const LayerTapFn& tap,
                                  __nv_bfloat16* d_final_hidden_out = nullptr,
                                  const __nv_bfloat16* d_img_embeds = nullptr,
                                  const int32_t* d_img_positions = nullptr,
                                  int n_img_tokens = 0,
                                  int chunk_off = 0,
                                  __nv_bfloat16* d_eagle3_taps_out = nullptr,
                                  bool last_token_only_tail = false);
    void run_trunk_tree_on_stream(int seq_slot, const int32_t* d_kv_pos_ptr,
                                  int T, uint32_t packed_parents, uint64_t packed_anc_masks);
    void run_trunk_body_batch_on_stream(int B, int T_per_seq, bool save_gdp_verify_ckpts);
    void run_mtp_body_on_stream(const __nv_bfloat16* d_h_prev, int T, int mtp_kv_pos, int seq_slot,
                                const int32_t* d_pos_ptr, __nv_bfloat16* d_mtp_out = nullptr,
                                bool use_3tap = false, const __nv_bfloat16* d_3tap_in = nullptr,
                                bool kv_only_refresh = false);
    void run_mtp_body_batch_on_stream(const __nv_bfloat16* d_h_prev, int B, int T_per_seq,
                                      const int32_t* d_valid_lens = nullptr,
                                      bool use_3tap = false, const __nv_bfloat16* d_3tap_in = nullptr);
    void emit_draft_head_batch_on_stream(const __nv_bfloat16* d_h_rows, int B, bool allow_shortlist, bool use_latin_tier = false, bool use_band1_tier = false);
    bool can_use_fast_trunk_lm_head(int M, bool allow_shortlist) const;
    void emit_draft_head_conf_on_stream(const __nv_bfloat16* d_h_row, bool allow_shortlist,
                                        int32_t* dst_tok, void* dst_conf, int slot = -1,
                                        int32_t* dst_top4 = nullptr);
    void run_trunk_packed_prefill_on_stream(int B, const int* slots, const int* lens, int T_sum,
                                            bool last_token_only_tail);
    void run_moe(const ShortcutMoeWeights& w, const __nv_bfloat16* x_routed, const __nv_bfloat16* x_shared,
                 __nv_bfloat16* out_routed, __nv_bfloat16* out_shared, int T, int moe_slot = -1, cudaStream_t s = nullptr,
                 const uint32_t* d_ext_shared_wht16_amax = nullptr,
                 bool sc_mxfp8_ready = false, bool shared_qmma_ready = false,
                 const uint8_t* d_ext_shared_sf_swiz = nullptr,
                 const uint8_t* ext_shared_nv4_e2m1 = nullptr,
                 const void* ext_shared_nv4_scales = nullptr,
                 const float* ext_shared_nv4_gscale = nullptr);
    void run_moe_prefill_experts_on_stream(const ShortcutMoeWeights& w, int T, int moe_slot, cudaStream_t strm,
                                           bool* out_wrote_bf16 = nullptr);
};

} // namespace chonk
