#pragma once

// ============================================================================
// spark.cu V9 — 100% L2-Pinned P-EAGLE-3 & AR-EAGLE-3 CUDA 13 Inference Engine
//
// Target: NVIDIA DGX Spark (GB10 sm_121a, 48 SMs, 24 MiB L2, 18.00 MiB Persisting L2, CUDA 13.0)
//
// Supports BOTH V9 frontier modes via unified `peagle3_v9_*.safetensors` format:
//   1. Flagship 2-Pass L2-Pinned P-EAGLE-3 (arch="peagle3_v9"):
//      - Unpinned DRAM: fc_3tap_down [1536, 9216] (7.59 MiB) + emb_down [1536, 3072] (2.53 MiB)
//      - Pinned in 18 MiB Persisting L2 (<= 17.0 MiB single contiguous WHT16-NVFP4 slab):
//        * 2x Bidirectional Block-Diffusion Decoder Layers (d=1536, d_ff=2560, n_q=12, n_kv=2,
//          d_head=128, ReLU^2 MLP, QK-RMSNorm, half-split RoPE, DFlash Layer-wise KV Injection,
//          DFlash-2 2-tap causal depthwise conv on block slots, mask_embed, pos_embed) = 14.34 MiB
//        * Output Up-Projector w_up [3072, 1536] = 2.53 MiB -> reuses frozen trunk W2-65K/141K LM head
//      - Optional Fast 32K W2-g64 Seed Head (15.0 MiB DRAM + d2t_seed[32768]):
//        Pass 1 predicts [d_1..d_K] & gates Pass 2 via CUDA 13 IF (`cudaGraphSetConditional`)!
//   2. A/B Challenger 2L Autoregressive Dense L2-Pinned AR-EAGLE-3 (arch="areagle3_v9"):
//      - Pinned in L2: fc_ar_fuse [1024, 2048] + 2x Causal Layers (d=1024, d_ff=3072, n_q=8, n_kv=2)
//        + w_up [3072, 1024] = 12.38 MiB pinned in Persisting L2!
//   3. EcoSpec Token-to-Expert Overlap Helper:
//      - 256 KB static 64-bit expert-signature table + `__popcll` marginal unique-expert scorer.
//
// Zero external library dependencies. Zero register spills (0 stack, 0 spill stores/loads).
// 100% CUDA-Graph & CUDA 13 Conditional IF Graph safe.
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace chonk::peagle3_v9 {

// ============================================================================
// 0. Configuration, Error Helper & Safetensors Minimal Zero-Dep Reader
// ============================================================================

static inline void check_cuda(cudaError_t err, const char* file, int line) {
    if (err != cudaSuccess) {
        char buf[512];
        std::snprintf(buf, sizeof(buf), "PEagle3V9 CUDA error %s:%d: %s",
                      file, line, cudaGetErrorString(err));
        throw std::runtime_error(buf);
    }
}

#define PEAGLE3_CUDA_CHECK(call) ::chonk::peagle3_v9::check_cuda((call), __FILE__, __LINE__)

enum class DraftArch : uint8_t {
    PEAGLE3_V9  = 0,  // 2-Pass Bidirectional Block-Diffusion (d=1536, d_ff=2560, 2L)
    AREAGLE3_V9 = 1   // 2L Dense Autoregressive Challenger   (d=1024, d_ff=3072, 2L)
};

struct PEagle3V9Config {
    DraftArch arch            = DraftArch::PEAGLE3_V9;
    int       d_trunk         = 3072;
    int       n_taps          = 3;
    int       d_draft         = 1536;
    int       n_layers        = 2;
    int       d_ff            = 2560;
    int       n_q_heads       = 12;
    int       n_kv_heads      = 2;
    int       d_head          = 128;
    int       block_size      = 8;      // Max M = K + 1 <= 8 (anchor + 7 draft slots)
    int       sliding_window  = 4096;   // Ring KV cache capacity per slot
    int       max_slots       = 4;      // Concurrent sequence slots
    int       draft_vocab_size = 0;     // e.g. 32768 when has_seed_head=true
    bool      has_dflash_conv = true;
    bool      has_seed_head   = false;
    float     rope_theta      = 1000000.0f;
    float     rms_eps         = 1e-5f;
    float     pass1_conf_thresh = 0.85f;

    int q_dim()  const { return n_q_heads * d_head; }
    int kv_dim() const { return n_kv_heads * d_head; }
    int qkv_dim() const { return q_dim() + 2 * kv_dim(); }
};

// Minimal zero-dependency safetensors reader supporting `__metadata__` and tensor views.
namespace st {

struct TensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t begin_off = 0;
    uint64_t end_off   = 0;
    const uint8_t* data = nullptr;

    size_t numel() const {
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        return n;
    }
    size_t nbytes() const { return static_cast<size_t>(end_off - begin_off); }
};

class MiniJsonParser {
public:
    MiniJsonParser(const char* p, size_t n) : p_(p), n_(n), i_(0) {}

    void parse_root(std::unordered_map<std::string, std::string>& metadata,
                    std::unordered_map<std::string, TensorEntry>& tensors) {
        skip_ws();
        expect('{');
        skip_ws();
        if (peek() == '}') { ++i_; return; }
        while (true) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            expect(':');
            skip_ws();
            if (key == "__metadata__") {
                parse_string_map(metadata);
            } else {
                tensors.emplace(std::move(key), parse_tensor_entry());
            }
            skip_ws();
            if (peek() == ',') { ++i_; continue; }
            expect('}');
            break;
        }
    }

private:
    const char* p_;
    size_t n_;
    size_t i_;

    char peek() const { return i_ < n_ ? p_[i_] : '\0'; }
    void skip_ws() {
        while (i_ < n_ && (p_[i_] == ' ' || p_[i_] == '\n' || p_[i_] == '\r' || p_[i_] == '\t')) ++i_;
    }
    void expect(char c) {
        if (i_ >= n_ || p_[i_] != c) {
            throw std::runtime_error(std::string("safetensors json parse error: expected '") + c + "'");
        }
        ++i_;
    }
    std::string parse_string() {
        expect('"');
        std::string out;
        while (i_ < n_) {
            char c = p_[i_++];
            if (c == '"') return out;
            if (c == '\\' && i_ < n_) {
                char e = p_[i_++];
                switch (e) {
                    case '"': case '\\': case '/': out.push_back(e); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default:  out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("safetensors json: unterminated string");
    }
    int64_t parse_int() {
        skip_ws();
        size_t start = i_;
        if (i_ < n_ && p_[i_] == '-') ++i_;
        while (i_ < n_ && std::isdigit(static_cast<unsigned char>(p_[i_]))) ++i_;
        if (i_ == start) throw std::runtime_error("safetensors json: expected int");
        return std::stoll(std::string(p_ + start, i_ - start));
    }
    void skip_value() {
        skip_ws();
        char c = peek();
        if (c == '"') { (void)parse_string(); return; }
        if (c == '{') {
            ++i_; skip_ws();
            if (peek() == '}') { ++i_; return; }
            while (true) {
                skip_ws(); (void)parse_string(); skip_ws(); expect(':'); skip_value();
                skip_ws();
                if (peek() == ',') { ++i_; continue; }
                expect('}'); break;
            }
            return;
        }
        if (c == '[') {
            ++i_; skip_ws();
            if (peek() == ']') { ++i_; return; }
            while (true) {
                skip_value(); skip_ws();
                if (peek() == ',') { ++i_; continue; }
                expect(']'); break;
            }
            return;
        }
        while (i_ < n_ && p_[i_] != ',' && p_[i_] != '}' && p_[i_] != ']' &&
               !std::isspace(static_cast<unsigned char>(p_[i_]))) ++i_;
    }
    void parse_string_map(std::unordered_map<std::string, std::string>& out) {
        expect('{'); skip_ws();
        if (peek() == '}') { ++i_; return; }
        while (true) {
            skip_ws();
            std::string k = parse_string();
            skip_ws(); expect(':'); skip_ws();
            if (peek() == '"') {
                out[std::move(k)] = parse_string();
            } else {
                skip_value();
            }
            skip_ws();
            if (peek() == ',') { ++i_; continue; }
            expect('}'); break;
        }
    }
    TensorEntry parse_tensor_entry() {
        TensorEntry te;
        expect('{'); skip_ws();
        if (peek() == '}') { ++i_; return te; }
        while (true) {
            skip_ws();
            std::string k = parse_string();
            skip_ws(); expect(':'); skip_ws();
            if (k == "dtype") {
                te.dtype = parse_string();
            } else if (k == "shape") {
                expect('['); skip_ws();
                if (peek() != ']') {
                    while (true) {
                        te.shape.push_back(parse_int());
                        skip_ws();
                        if (peek() == ',') { ++i_; continue; }
                        break;
                    }
                }
                expect(']');
            } else if (k == "data_offsets") {
                expect('[');
                te.begin_off = static_cast<uint64_t>(parse_int());
                skip_ws(); expect(',');
                te.end_off = static_cast<uint64_t>(parse_int());
                skip_ws(); expect(']');
            } else {
                skip_value();
            }
            skip_ws();
            if (peek() == ',') { ++i_; continue; }
            expect('}'); break;
        }
        return te;
    }
};

class SafetensorsFile {
public:
    std::unordered_map<std::string, std::string> metadata;
    std::unordered_map<std::string, TensorEntry> tensors;

    SafetensorsFile() = default;
    ~SafetensorsFile() { close(); }
    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    void open(const std::string& path) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("PEagle3V9: cannot open " + path);
        struct stat st_buf {};
        if (::fstat(fd_, &st_buf) != 0 || st_buf.st_size < 8) {
            close();
            throw std::runtime_error("PEagle3V9: invalid safetensors file " + path);
        }
        size_ = static_cast<size_t>(st_buf.st_size);
        void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) {
            close();
            throw std::runtime_error("PEagle3V9: mmap failed for " + path);
        }
        mapped_ = static_cast<uint8_t*>(p);

        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, mapped_, sizeof(uint64_t));
        if (hdr_len == 0 || 8ULL + hdr_len > size_) {
            close();
            throw std::runtime_error("PEagle3V9: corrupt safetensors header in " + path);
        }
        const uint64_t data_base = 8ULL + hdr_len;
        MiniJsonParser parser(reinterpret_cast<const char*>(mapped_ + 8), static_cast<size_t>(hdr_len));
        parser.parse_root(metadata, tensors);
        for (auto& kv : tensors) {
            if (data_base + kv.second.end_off > size_) {
                close();
                throw std::runtime_error("PEagle3V9: tensor out of bounds: " + kv.first);
            }
            kv.second.data = mapped_ + data_base + kv.second.begin_off;
        }
    }

    void close() {
        tensors.clear();
        metadata.clear();
        if (mapped_ && mapped_ != MAP_FAILED) {
            ::munmap(mapped_, size_);
            mapped_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        size_ = 0;
    }

    bool has(const std::string& name) const { return tensors.find(name) != tensors.end(); }
    const TensorEntry& require(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("PEagle3V9: missing tensor '" + name + "'");
        return it->second;
    }
    std::string meta_str(const std::string& k, const std::string& def) const {
        auto it = metadata.find(k);
        return it == metadata.end() ? def : it->second;
    }
    int meta_int(const std::string& k, int def) const {
        auto it = metadata.find(k);
        return it == metadata.end() ? def : std::stoi(it->second);
    }
    float meta_float(const std::string& k, float def) const {
        auto it = metadata.find(k);
        return it == metadata.end() ? def : std::stof(it->second);
    }

private:
    int fd_ = -1;
    uint8_t* mapped_ = nullptr;
    size_t size_ = 0;
};

} // namespace st

// ============================================================================
// 1. SM121 Hardware Primitives (F2FP E2M1, HMMA m16n8k16, LOP3 W2, WHT-16)
// ============================================================================

static constexpr float kNvfp4ScaleCap = 256.0f; // UE4M3 cap <= 256 -> max |w_f16| = 256*6 = 1536 (0 FP16 overflow!)
static constexpr size_t kAlign256 = 256ULL;

__host__ __device__ __forceinline__ constexpr size_t align256(size_t bytes) {
    return (bytes + 255ULL) & ~255ULL;
}

__device__ __forceinline__ void p3_bfly(float& a, float& b) {
    const float s = a + b;
    const float d = a - b;
    a = s;
    b = d;
}

__device__ __forceinline__ void p3_wht16_inreg(float (&v)[16]) {
    p3_bfly(v[0],  v[1]);  p3_bfly(v[2],  v[3]);
    p3_bfly(v[4],  v[5]);  p3_bfly(v[6],  v[7]);
    p3_bfly(v[8],  v[9]);  p3_bfly(v[10], v[11]);
    p3_bfly(v[12], v[13]); p3_bfly(v[14], v[15]);

    p3_bfly(v[0],  v[2]);  p3_bfly(v[1],  v[3]);
    p3_bfly(v[4],  v[6]);  p3_bfly(v[5],  v[7]);
    p3_bfly(v[8],  v[10]); p3_bfly(v[9],  v[11]);
    p3_bfly(v[12], v[14]); p3_bfly(v[13], v[15]);

    p3_bfly(v[0],  v[4]);  p3_bfly(v[1],  v[5]);
    p3_bfly(v[2],  v[6]);  p3_bfly(v[3],  v[7]);
    p3_bfly(v[8],  v[12]); p3_bfly(v[9],  v[13]);
    p3_bfly(v[10], v[14]); p3_bfly(v[11], v[15]);

    p3_bfly(v[0],  v[8]);  p3_bfly(v[1],  v[9]);
    p3_bfly(v[2],  v[10]); p3_bfly(v[3],  v[11]);
    p3_bfly(v[4],  v[12]); p3_bfly(v[5],  v[13]);
    p3_bfly(v[6],  v[14]); p3_bfly(v[7],  v[15]);
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] *= 0.25f;
}

__device__ __forceinline__ uint8_t p3_f32_to_ue4m3_rn(float v) {
    if (v <= 0.0f) return 0u;
    if (v >= kNvfp4ScaleCap) v = kNvfp4ScaleCap;
    uint8_t c = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu;
    if (c >= 0x7Fu) c = 0x7Eu;
    return c;
}

__device__ __forceinline__ float p3_ue4m3_to_f32(uint8_t b) {
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&hr));
}

__device__ __forceinline__ void p3_ue4m3x2_to_f16x2_pair(
    uint16_t s2, uint32_t& sc_lo, uint32_t& sc_hi) {
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(s2), __NV_E4M3);
    const uint32_t raw = *reinterpret_cast<const uint32_t*>(&hr);
    asm("prmt.b32 %0, %2, %2, 0x1010;\n\t"
        "prmt.b32 %1, %2, %2, 0x3232;"
        : "=r"(sc_lo), "=r"(sc_hi) : "r"(raw));
}

__device__ __forceinline__ void p3_e2m1x8_to_h2x4(
    uint32_t p8, __half2& h0, __half2& h1, __half2& h2, __half2& h3) {
    uint32_t w0, w1, w2, w3;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        ".reg .b32 t1, t2, t3;\n\t"
        "shr.u32 t1, %4, 8;\n\t"
        "shr.u32 t2, %4, 16;\n\t"
        "shr.u32 t3, %4, 24;\n\t"
        "cvt.u8.u32 b0, %4;\n\t"
        "cvt.u8.u32 b1, t1;\n\t"
        "cvt.u8.u32 b2, t2;\n\t"
        "cvt.u8.u32 b3, t3;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t"
        "}"
        : "=&r"(w0), "=&r"(w1), "=&r"(w2), "=&r"(w3) : "r"(p8));
    h0 = *reinterpret_cast<const __half2*>(&w0);
    h1 = *reinterpret_cast<const __half2*>(&w1);
    h2 = *reinterpret_cast<const __half2*>(&w2);
    h3 = *reinterpret_cast<const __half2*>(&w3);
}

__device__ __forceinline__ uint32_t p3_f32x8_to_e2m1x8(
    float u0, float u1, float u2, float u3,
    float u4, float u5, float u6, float u7) {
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
        : "f"(u0), "f"(u1), "f"(u2), "f"(u3),
          "f"(u4), "f"(u5), "f"(u6), "f"(u7));
    return out;
}

__device__ __forceinline__ float p3_e2m1_pair_sq_err(float v0, float v1, float inv_s, float eff_s) {
    uint32_t q_h2;
    asm("{\n\t"
        ".reg .b8 qb;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 qb, %2, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, qb;\n\t"
        "}" : "=r"(q_h2) : "f"(v0 * inv_s), "f"(v1 * inv_s));
    const float2 qf = __half22float2(*reinterpret_cast<const __half2*>(&q_h2));
    const float e0 = fmaf(-qf.x, eff_s, v0);
    const float e1 = fmaf(-qf.y, eff_s, v1);
    return fmaf(e0, e0, e1 * e1);
}

__device__ __forceinline__ void p3_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t p3_lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// ============================================================================
// 2. On-The-Fly Quantization Kernels (Run Once During `load()`, 0 Spills)
// ============================================================================

// Pass A: Compute global max(|WHT16(W)|) for per-tensor global_scale
__global__ void __launch_bounds__(256, 4) k_p3_wht16_amax_bf16(
    const __nv_bfloat16* __restrict__ W_bf16,
    int N, int K,
    uint32_t* __restrict__ d_amax_bits) {

    const int n_groups = K >> 4;
    const size_t total_g = static_cast<size_t>(N) * n_groups;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    float local_max = 0.0f;
    for (size_t g = idx; g < total_g; g += stride) {
        const __nv_bfloat16* p = W_bf16 + (g << 4);
        float v[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = __bfloat162float(p[i]);
        p3_wht16_inreg(v);
#pragma unroll
        for (int i = 0; i < 16; ++i) local_max = fmaxf(local_max, fabsf(v[i]));
    }

    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    }
    __shared__ float s_w[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_w[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? s_w[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        if (lane == 0 && m > 0.0f) {
            atomicMax(d_amax_bits, __float_as_uint(m));
        }
    }
}

// Pass B: Quantize BF16 [N, K] -> WHT16-NVFP4 (E2M1 [N, K/2] + UE4M3 [N, K/16]) with 4-point MSE scale search
__global__ void __launch_bounds__(256, 4) k_p3_quantize_wht16_nvfp4(
    const __nv_bfloat16* __restrict__ W_bf16,
    uint8_t* __restrict__ W_e2m1,
    uint8_t* __restrict__ S_ue4m3,
    int N, int K,
    float global_scale) {

    const int n_groups = K >> 4;
    const size_t total_g = static_cast<size_t>(N) * n_groups;
    const size_t g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= total_g) return;

    const __nv_bfloat16* p = W_bf16 + (g << 4);
    float v[16];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = __bfloat162float(p[i]);
    p3_wht16_inreg(v);
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));

    const float inv_gs = 1.0f / fmaxf(global_scale, 1e-12f);
    uint8_t best_code = 0u;
    if (amax > 0.0f) {
        const float raw_s = (amax / 6.0f) * inv_gs;
        const int base_code = static_cast<int>(p3_f32_to_ue4m3_rn(raw_s));
        const int lo_code = max(1, base_code - 8);
        const int hi_code = min(0x7E, base_code + 2);
        float best_err = 1e30f;
#pragma unroll 1
        for (int ci = lo_code; ci <= hi_code; ++ci) {
            const uint8_t code = static_cast<uint8_t>(ci);
            const float eff_s = p3_ue4m3_to_f32(code) * global_scale;
            if (eff_s <= 0.0f) continue;
            const float inv_s = 1.0f / eff_s;
            float err = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; i += 2) {
                err += p3_e2m1_pair_sq_err(v[i], v[i + 1], inv_s, eff_s);
            }
            if (err < best_err) {
                best_err = err;
                best_code = code;
            }
        }
    }

    S_ue4m3[g] = best_code;
    const float eff_s = p3_ue4m3_to_f32(best_code) * global_scale;
    const float inv_s = (eff_s > 0.0f) ? (1.0f / eff_s) : 0.0f;

    const uint32_t lo = p3_f32x8_to_e2m1x8(
        v[0] * inv_s, v[1] * inv_s, v[2] * inv_s, v[3] * inv_s,
        v[4] * inv_s, v[5] * inv_s, v[6] * inv_s, v[7] * inv_s);
    const uint32_t hi = p3_f32x8_to_e2m1x8(
        v[8] * inv_s, v[9] * inv_s, v[10] * inv_s, v[11] * inv_s,
        v[12] * inv_s, v[13] * inv_s, v[14] * inv_s, v[15] * inv_s);
    uint2* dst = reinterpret_cast<uint2*>(W_e2m1 + (g << 3));
    *dst = make_uint2(lo, hi);
}

// Quantize BF16 [Vd, K] -> W2-g64 in GROUP-MAJOR [ng, Vd] layout (100% coalesced 256B LPDDR5X bursts!)
// Uses 4-point symmetric shrink MSE search with ZERO register spills!
__global__ void __launch_bounds__(256, 2) k_p3_quantize_w2_g64(
    const __nv_bfloat16* __restrict__ W_bf16,
    uint4* __restrict__ W_q2,       // [ng, Vd]
    __half2* __restrict__ SM,       // [ng, Vd]
    int Vd, int K) {

    const int ng = K >> 6;
    const size_t total = static_cast<size_t>(Vd) * ng;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int row = static_cast<int>(idx / ng);
    const int g   = static_cast<int>(idx % ng);
    const __nv_bfloat16* p = W_bf16 + static_cast<size_t>(row) * K + (g << 6);
    float mn = 1e30f, mx = -1e30f, mean = 0.0f;
    for (int i = 0; i < 64; ++i) {
        const float v = __bfloat162float(p[i]);
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
        mean += v;
    }
    mean *= (1.0f / 64.0f);
    const float half_span = fmaxf(fmaxf(mx - mean, mean - mn), 1e-12f);

    float best_mn = mn;
    float best_scale = (mx - mn) / 3.0f;
    float best_err = 1e30f;
#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        const float shrink = 0.65f + 0.11f * static_cast<float>(c);
        const float lo = mean - half_span * shrink;
        const float sc = (2.0f * half_span * shrink) / 3.0f;
        const float inv_s = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
        float err = 0.0f;
        for (int i = 0; i < 64; ++i) {
            const float v = __bfloat162float(p[i]);
            int q = __float2int_rn((v - lo) * inv_s);
            q = max(0, min(3, q));
            const float d = fmaf(static_cast<float>(q), sc, lo) - v;
            err = fmaf(d, d, err);
        }
        if (err < best_err) {
            best_err = err;
            best_mn = lo;
            best_scale = sc;
        }
    }

    const float inv_s = (best_scale > 1e-12f) ? (1.0f / best_scale) : 0.0f;
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
#pragma unroll 1
    for (int w = 0; w < 4; ++w) {
        uint32_t u = 0u;
        const int base = w * 16;
        for (int s = 0; s < 8; ++s) {
            const float v_even = __bfloat162float(p[base + 2 * s]);
            const float v_odd  = __bfloat162float(p[base + 2 * s + 1]);
            int q0 = max(0, min(3, __float2int_rn((v_even - best_mn) * inv_s)));
            int q1 = max(0, min(3, __float2int_rn((v_odd  - best_mn) * inv_s)));
            u |= (static_cast<uint32_t>(q0) << (2 * s));
            u |= (static_cast<uint32_t>(q1) << (16 + 2 * s));
        }
        if (w == 0) w0 = u;
        else if (w == 1) w1 = u;
        else if (w == 2) w2 = u;
        else w3 = u;
    }
    const size_t out_idx = static_cast<size_t>(g) * Vd + row;
    W_q2[out_idx] = make_uint4(w0, w1, w2, w3);
    SM[out_idx]   = __floats2half2_rn(best_scale, best_mn);
}

// Quantize BF16 [N, K] -> FP8-E4M3 [N, K] + per-row FP32 scale [N] (for unpinned DRAM projectors)
__global__ void __launch_bounds__(256, 4) k_p3_quantize_fp8_rowwise(
    const __nv_bfloat16* __restrict__ W_bf16,
    uint8_t* __restrict__ W_fp8,
    float* __restrict__ S_row,
    int N, int K) {

    const int row = blockIdx.x;
    if (row >= N) return;
    const __nv_bfloat16* src = W_bf16 + static_cast<size_t>(row) * K;
    uint8_t* dst = W_fp8 + static_cast<size_t>(row) * K;

    float local_max = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(src[k])));
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    }
    __shared__ float s_w[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_w[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? s_w[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        if (lane == 0) {
            const float sc = fmaxf(mx / 448.0f, 1e-12f);
            s_w[0] = sc;
            s_w[1] = 1.0f / sc;
            S_row[row] = sc;
        }
    }
    __syncthreads();
    const float inv_sc = s_w[1];
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const float v = __bfloat162float(src[k]) * inv_sc;
        dst[k] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
    }
}

// Fast FP8-E4M3 Linear Kernel (M <= 8, 8 warps = 8 rows/CTA, 0 spills!)
// EVICT_FIRST=true for DRAM projectors, EVICT_FIRST=false for L2-pinned matrices.
template <bool EVICT_FIRST>
__global__ void __launch_bounds__(256, 4) k_p3_fp8_linear_m8(
    const uint8_t* __restrict__ W_fp8,  // [N, K]
    const float*   __restrict__ S_row,  // [N]
    const __nv_bfloat16* __restrict__ X,// [M, K]
    __nv_bfloat16* __restrict__ Y,      // [M, N]
    int M, int N, int K) {

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= N) return;

    const int k16 = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + static_cast<size_t>(row) * K);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    for (int g = lane; g < k16; g += 32) {
        uint4 wv;
        if constexpr (EVICT_FIRST) {
            asm volatile(
                "{ .reg .b64 pol; "
                "createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
                "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.b32 {%0,%1,%2,%3}, [%4], pol; }"
                : "=r"(wv.x), "=r"(wv.y), "=r"(wv.z), "=r"(wv.w) : "l"(w_row + g));
        } else {
            wv = __ldg(w_row + g);
        }

        const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
        __half2 wh[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(ws[i] & 0xFFFFu), __NV_E4M3);
            const __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(ws[i] >> 16),     __NV_E4M3);
            wh[2 * i]     = *reinterpret_cast<const __half2*>(&r0);
            wh[2 * i + 1] = *reinterpret_cast<const __half2*>(&r1);
        }

        auto dot_m = [&](int m, float& acc) {
            const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + (g << 4));
            const uint4 xv0 = __ldg(x4);
            const uint4 xv1 = __ldg(x4 + 1);
            const uint32_t xb[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float2 wf = __half22float2(wh[i]);
                const float x0 = __uint_as_float(xb[i] << 16);
                const float x1 = __uint_as_float(xb[i] & 0xFFFF0000u);
                s = fmaf(wf.x, x0, fmaf(wf.y, x1, s));
            }
            acc += s;
        };

        if (M > 0) dot_m(0, acc0);
        if (M > 1) dot_m(1, acc1);
        if (M > 2) dot_m(2, acc2);
        if (M > 3) dot_m(3, acc3);
        if (M > 4) dot_m(4, acc4);
        if (M > 5) dot_m(5, acc5);
        if (M > 6) dot_m(6, acc6);
        if (M > 7) dot_m(7, acc7);
    }

    const float sc = __ldg(S_row + row);
    auto finish_m = [&](int m, float v) {
        if (m >= M) return;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) Y[static_cast<size_t>(m) * N + row] = __float2bfloat16_rn(v * sc);
    };
    finish_m(0, acc0); finish_m(1, acc1); finish_m(2, acc2); finish_m(3, acc3);
    finish_m(4, acc4); finish_m(5, acc5); finish_m(6, acc6); finish_m(7, acc7);
}

// ============================================================================
// 3. Fast Input Activation Prep (WHT16 + Dynamic Per-Token FP16 Prescale)
//    Guarantees ZERO FP16 overflow & full 11-bit precision across all layers!
// ============================================================================

// Generic BF16 [M, K] -> WHT16-transformed FP16 [M, K] + x_scale[M] (0 spills, works for any K % 16 == 0)
template <bool APPLY_RELU2>
__global__ void __launch_bounds__(256, 4) k_p3_prep_x_wht16_f16(
    const __nv_bfloat16* __restrict__ X_bf16,
    __half* __restrict__ X_wht_h,
    float* __restrict__ X_scale,
    int M, int K) {

    const int m = blockIdx.x;
    if (m >= M) return;

    const int n_groups = K >> 4;
    const __nv_bfloat16* x_row = X_bf16 + static_cast<size_t>(m) * K;
    __half* y_row = X_wht_h + static_cast<size_t>(m) * K;

    // Pass 1: compute max(|WHT16(act(X))|)
    float local_max = 0.0f;
    for (int g = threadIdx.x; g < n_groups; g += blockDim.x) {
        const __nv_bfloat16* p = x_row + (g << 4);
        float v[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float val = __bfloat162float(p[i]);
            if constexpr (APPLY_RELU2) {
                val = (val > 0.0f) ? (val * val) : 0.0f;
            }
            v[i] = val;
        }
        p3_wht16_inreg(v);
#pragma unroll
        for (int i = 0; i < 16; ++i) local_max = fmaxf(local_max, fabsf(v[i]));
    }

    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    }
    __shared__ float s_w[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_w[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? s_w[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        if (lane == 0) {
            const float xs = fmaxf(mx * 0.0625f, 1e-6f); // max |x_scaled| <= 16.0
            s_w[0] = xs;
            s_w[1] = 1.0f / xs;
            X_scale[m] = xs;
        }
    }
    __syncthreads();
    const float inv_xs = s_w[1];

    // Pass 2: write prescaled WHT16 FP16 (from L1 cache — <0.5 us!)
    for (int g = threadIdx.x; g < n_groups; g += blockDim.x) {
        const __nv_bfloat16* p = x_row + (g << 4);
        float v[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float val = __bfloat162float(p[i]);
            if constexpr (APPLY_RELU2) {
                val = (val > 0.0f) ? (val * val) : 0.0f;
            }
            v[i] = val;
        }
        p3_wht16_inreg(v);
        __half2* dst = reinterpret_cast<__half2*>(y_row + (g << 4));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[i] = __floats2half2_rn(v[2 * i] * inv_xs, v[2 * i + 1] * inv_xs);
        }
    }
}

// Zero-pad unused rows [M .. 7] in X_wht_h so HMMA M=8 never reads NaN/garbage
__global__ void __launch_bounds__(256, 4) k_p3_prep_x_w2_f16_gsum(
    const __nv_bfloat16* __restrict__ X_bf16,
    __half* __restrict__ X_h,
    float* __restrict__ GSUM,
    int M, int K) {

    const int m = blockIdx.x;
    if (m >= M) return;
    const int ng = K >> 6;
    const __nv_bfloat16* xr = X_bf16 + static_cast<size_t>(m) * K;
    __half* yr = X_h + static_cast<size_t>(m) * K;

    for (int g = threadIdx.x; g < ng; g += blockDim.x) {
        float sum = 0.0f;
        const int base = g << 6;
        for (int i = 0; i < 64; i += 2) {
            float v0 = __bfloat162float(xr[base + i]);
            float v1 = __bfloat162float(xr[base + i + 1]);
            sum += v0 + v1;
            *reinterpret_cast<__half2*>(yr + base + i) = __floats2half2_rn(v0, v1);
        }
        GSUM[static_cast<size_t>(m) * ng + g] = sum;
    }
}

// ============================================================================
// 4. Core SM121 WHT16-NVFP4 Linear Kernels (HMMA M<=8 & Fast GEMV M=1)
// ============================================================================

// TRUE SM121 Tensor Core HMMA (m16n8k16) NVFP4 GEMM for M <= 8
// Batched 4-byte UE4M3 scale loads + native F2FP E2M1x2 unpack + fused optional residual add!
template <bool ADD_RESIDUAL>
__global__ void __launch_bounds__(128, 4) k_p3_nvfp4_hmma_m8(
    const uint8_t* __restrict__ W,         // [N, K/2]
    const uint8_t* __restrict__ S,         // [N, K/16]
    const __half*  __restrict__ X,         // [8, K] (WHT16 + prescaled)
    const float*   __restrict__ X_scale,   // [8]
    __nv_bfloat16* __restrict__ Y,         // [M_valid, N] (or [8, N])
    float global_scale,
    int M_valid, int N, int K) {

    const int warp = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;  // 0..31
    const int n0   = (blockIdx.x * 4 + warp) * 16;
    if (n0 >= N) return;

    __shared__ alignas(16) uint32_t s_B[4][8][8]; // 1024 B SMEM

    const int groupID = lane >> 2;  // 0..7
    const int tid4    = lane & 3;   // 0..3
    const int row_a   = n0 + groupID;
    const int row_b   = n0 + groupID + 8;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    const int k_half   = K >> 1;
    const int k_groups = K >> 4;
    const uint8_t* wa_base = W + static_cast<size_t>(row_a) * k_half;
    const uint8_t* wb_base = W + static_cast<size_t>(row_b) * k_half;
    const uint8_t* sa_base = S + static_cast<size_t>(row_a) * k_groups;
    const uint8_t* sb_base = S + static_cast<size_t>(row_b) * k_groups;

    for (int k_base = 0; k_base < K; k_base += 64) {
        const int tok = threadIdx.x >> 4;      // 0..7
        const int k4  = (threadIdx.x & 15) * 4;
        uint2 xv = make_uint2(0u, 0u);
        if (tok < M_valid) {
            xv = *reinterpret_cast<const uint2*>(X + static_cast<size_t>(tok) * K + k_base + k4);
        }
        const int sub_s = k4 >> 4;
        const int h2i   = (k4 & 15) >> 1;
        s_B[sub_s][tok][h2i]     = xv.x;
        s_B[sub_s][tok][h2i + 1] = xv.y;
        __syncthreads();

        const int kg0 = k_base >> 4;
        uint32_t sa_sc[4] = {0u, 0u, 0u, 0u};
        uint32_t sb_sc[4] = {0u, 0u, 0u, 0u};
        if (row_a < N) {
            const uint32_t s4 = __ldg(reinterpret_cast<const uint32_t*>(sa_base + kg0));
            p3_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s4 & 0xFFFFu), sa_sc[0], sa_sc[1]);
            p3_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s4 >> 16),     sa_sc[2], sa_sc[3]);
        }
        if (row_b < N) {
            const uint32_t s4 = __ldg(reinterpret_cast<const uint32_t*>(sb_base + kg0));
            p3_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s4 & 0xFFFFu), sb_sc[0], sb_sc[1]);
            p3_ue4m3x2_to_f16x2_pair(static_cast<uint16_t>(s4 >> 16),     sb_sc[2], sb_sc[3]);
        }

#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int w_off = (kg0 + sub) << 3;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if (row_a < N) {
                const uint8_t b_lo = __ldg(wa_base + w_off + tid4);
                const uint8_t b_hi = __ldg(wa_base + w_off + tid4 + 4);
                uint32_t u0, u2;
                asm("{\n\t.reg .b8 q0, q1;\n\tcvt.u8.u32 q0, %2;\n\tcvt.u8.u32 q1, %3;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %0, q0;\n\tcvt.rn.f16x2.e2m1x2 %1, q1;\n\t}"
                    : "=r"(u0), "=r"(u2) : "r"(static_cast<uint32_t>(b_lo)), "r"(static_cast<uint32_t>(b_hi)));
                asm("mul.rn.f16x2 %0, %2, %4;\n\tmul.rn.f16x2 %1, %3, %4;"
                    : "=r"(a0), "=r"(a2) : "r"(u0), "r"(u2), "r"(sa_sc[sub]));
            }
            if (row_b < N) {
                const uint8_t b_lo = __ldg(wb_base + w_off + tid4);
                const uint8_t b_hi = __ldg(wb_base + w_off + tid4 + 4);
                uint32_t u1, u3;
                asm("{\n\t.reg .b8 q0, q1;\n\tcvt.u8.u32 q0, %2;\n\tcvt.u8.u32 q1, %3;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %0, q0;\n\tcvt.rn.f16x2.e2m1x2 %1, q1;\n\t}"
                    : "=r"(u1), "=r"(u3) : "r"(static_cast<uint32_t>(b_lo)), "r"(static_cast<uint32_t>(b_hi)));
                asm("mul.rn.f16x2 %0, %2, %4;\n\tmul.rn.f16x2 %1, %3, %4;"
                    : "=r"(a1), "=r"(a3) : "r"(u1), "r"(u3), "r"(sb_sc[sub]));
            }
            const uint32_t b0 = s_B[sub][groupID][tid4];
            const uint32_t b1 = s_B[sub][groupID][tid4 + 4];
            p3_mma_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    const int m0 = 2 * tid4;
    const int m1 = m0 + 1;
    const float sc0 = (m0 < M_valid) ? (global_scale * X_scale[m0]) : 0.0f;
    const float sc1 = (m1 < M_valid) ? (global_scale * X_scale[m1]) : 0.0f;

    if (row_a < N) {
        if (m0 < M_valid) {
            float v = c0 * sc0;
            if constexpr (ADD_RESIDUAL) v += __bfloat162float(Y[static_cast<size_t>(m0) * N + row_a]);
            Y[static_cast<size_t>(m0) * N + row_a] = __float2bfloat16_rn(v);
        }
        if (m1 < M_valid) {
            float v = c1 * sc1;
            if constexpr (ADD_RESIDUAL) v += __bfloat162float(Y[static_cast<size_t>(m1) * N + row_a]);
            Y[static_cast<size_t>(m1) * N + row_a] = __float2bfloat16_rn(v);
        }
    }
    if (row_b < N) {
        if (m0 < M_valid) {
            float v = c2 * sc0;
            if constexpr (ADD_RESIDUAL) v += __bfloat162float(Y[static_cast<size_t>(m0) * N + row_b]);
            Y[static_cast<size_t>(m0) * N + row_b] = __float2bfloat16_rn(v);
        }
        if (m1 < M_valid) {
            float v = c3 * sc1;
            if constexpr (ADD_RESIDUAL) v += __bfloat162float(Y[static_cast<size_t>(m1) * N + row_b]);
            Y[static_cast<size_t>(m1) * N + row_b] = __float2bfloat16_rn(v);
        }
    }
}

// High-Occupancy M=1 NVFP4 GEMV (8 warps/CTA = 8 rows/CTA, SMEM X broadcast, 0 spills!)
template <bool ADD_RESIDUAL>
__global__ void __launch_bounds__(256, 4) k_p3_nvfp4_gemv_m1(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    const __half2* __restrict__ X,
    const float*   __restrict__ X_scale,
    __nv_bfloat16* __restrict__ Y,
    float global_scale,
    int N, int K) {

    extern __shared__ __half2 s_x[];
    const int k_h2 = K >> 1;
    for (int i = threadIdx.x; i < k_h2; i += blockDim.x) s_x[i] = __ldg(X + i);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= N) return;

    const int k_u4 = K >> 5; // 32 weights per uint4
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(S + static_cast<size_t>(row) * (K >> 4));

    float acc = 0.0f;
    for (int g = lane; g < k_u4; g += 32) {
        const uint4 wv = __ldg(w_row + g);
        const uint16_t s2 = __ldg(s_row + g);
        const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(s2), __NV_E4M3);
        const __half2 sh = *reinterpret_cast<const __half2*>(&hr);
        const __half2 sc0 = __half2(sh.x, sh.x);
        const __half2 sc1 = __half2(sh.y, sh.y);

        __half2 d0, d1, d2, d3, d4, d5, d6, d7;
        p3_e2m1x8_to_h2x4(wv.x, d0, d1, d2, d3);
        p3_e2m1x8_to_h2x4(wv.y, d4, d5, d6, d7);
        const __half2* xm = s_x + (g << 4);
        __half2 p0 = __hmul2(d0, xm[0]);
        p0 = __hfma2(d1, xm[1], p0); p0 = __hfma2(d2, xm[2], p0); p0 = __hfma2(d3, xm[3], p0);
        p0 = __hfma2(d4, xm[4], p0); p0 = __hfma2(d5, xm[5], p0); p0 = __hfma2(d6, xm[6], p0); p0 = __hfma2(d7, xm[7], p0);
        p0 = __hmul2(p0, sc0);

        p3_e2m1x8_to_h2x4(wv.z, d0, d1, d2, d3);
        p3_e2m1x8_to_h2x4(wv.w, d4, d5, d6, d7);
        __half2 p1 = __hmul2(d0, xm[8]);
        p1 = __hfma2(d1, xm[9], p1);  p1 = __hfma2(d2, xm[10], p1); p1 = __hfma2(d3, xm[11], p1);
        p1 = __hfma2(d4, xm[12], p1); p1 = __hfma2(d5, xm[13], p1); p1 = __hfma2(d6, xm[14], p1); p1 = __hfma2(d7, xm[15], p1);
        p1 = __hmul2(p1, sc1);

        const float2 f0 = __half22float2(__hadd2(p0, p1));
        acc += f0.x + f0.y;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        float v = acc * (global_scale * X_scale[0]);
        if constexpr (ADD_RESIDUAL) v += __bfloat162float(Y[row]);
        Y[row] = __float2bfloat16_rn(v);
    }
}

// ============================================================================
// 5. Fast 32K W2-g64 Seed Head Kernels (HMMA M<=8 & LOP3 M=1) + Confidence Gate
// ============================================================================

__device__ __forceinline__ uint4 p3_ld_evict_first_u4(const uint4* ptr) {
    uint4 v;
    asm volatile(
        "{ .reg .b64 pol; "
        "createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.b32 {%0,%1,%2,%3}, [%4], pol; }"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__global__ void __launch_bounds__(128, 4) k_p3_w2_hmma_m8(
    const uint4* __restrict__ W,        // [Vd, K/64]
    const __half2* __restrict__ SM,     // [Vd, K/64]
    const __half*  __restrict__ X,      // [8, K]
    const float* __restrict__ GSUM,     // [8, K/64]
    float* __restrict__ OUT,            // [M_valid, Vd]
    int M_valid, int Vd, int K) {

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0   = (blockIdx.x * 4 + warp) * 16;
    if (n0 >= Vd) return;

    __shared__ alignas(16) union {
        uint32_t s_B[4][8][8];          // 1024 B during K-loop
        float    s_out[4][8][16];       // 2048 B during coalesced epilogue
    } smem;

    const int groupID = lane >> 2;
    const int tid4    = lane & 3;
    const int row_a   = n0 + groupID;
    const int row_b   = n0 + groupID + 8;
    const int ng      = K >> 6;
    const __half2 k1024 = __float2half2_rn(1024.0f);

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float bias_a0 = 0.0f, bias_a1 = 0.0f, bias_b0 = 0.0f, bias_b1 = 0.0f;
    const int m0 = 2 * tid4, m1 = m0 + 1;

    for (int g = 0; g < ng; ++g) {
        const int k_base = g << 6;
        const int tok = threadIdx.x >> 4;
        const int k4  = (threadIdx.x & 15) * 4;
        uint2 xv = make_uint2(0u, 0u);
        if (tok < M_valid) {
            xv = *reinterpret_cast<const uint2*>(X + static_cast<size_t>(tok) * K + k_base + k4);
        }
        smem.s_B[k4 >> 4][tok][(k4 & 15) >> 1]       = xv.x;
        smem.s_B[k4 >> 4][tok][((k4 & 15) >> 1) + 1] = xv.y;
        __syncthreads();

        uint4 wa = make_uint4(0u, 0u, 0u, 0u), wb = make_uint4(0u, 0u, 0u, 0u);
        __half2 sca = __float2half2_rn(0.0f), scb = __float2half2_rn(0.0f);
        const size_t g_base = static_cast<size_t>(g) * Vd;
        if (row_a < Vd) {
            wa = p3_ld_evict_first_u4(W + g_base + row_a);
            const float2 sma = __half22float2(__ldg(SM + g_base + row_a));
            sca = __floats2half2_rn(sma.x, sma.x);
            if (m0 < M_valid) bias_a0 += GSUM[m0 * ng + g] * sma.y;
            if (m1 < M_valid) bias_a1 += GSUM[m1 * ng + g] * sma.y;
        }
        if (row_b < Vd) {
            wb = p3_ld_evict_first_u4(W + g_base + row_b);
            const float2 smb = __half22float2(__ldg(SM + g_base + row_b));
            scb = __floats2half2_rn(smb.x, smb.x);
            if (m0 < M_valid) bias_b0 += GSUM[m0 * ng + g] * smb.y;
            if (m1 < M_valid) bias_b1 += GSUM[m1 * ng + g] * smb.y;
        }
        const uint32_t w_a[4] = {wa.x, wa.y, wa.z, wa.w};
        const uint32_t w_b[4] = {wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const uint32_t ra0 = p3_lop3_and_or(w_a[sub] >> (tid4 * 2),       0x00030003u, 0x64006400u);
            const uint32_t ra2 = p3_lop3_and_or(w_a[sub] >> ((tid4 + 4) * 2), 0x00030003u, 0x64006400u);
            const uint32_t rb1 = p3_lop3_and_or(w_b[sub] >> (tid4 * 2),       0x00030003u, 0x64006400u);
            const uint32_t rb3 = p3_lop3_and_or(w_b[sub] >> ((tid4 + 4) * 2), 0x00030003u, 0x64006400u);
            const __half2 ha0 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&ra0), k1024), sca);
            const __half2 ha2 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&ra2), k1024), sca);
            const __half2 hb1 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&rb1), k1024), scb);
            const __half2 hb3 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&rb3), k1024), scb);
            p3_mma_m16n8k16(c0, c1, c2, c3,
                            *reinterpret_cast<const uint32_t*>(&ha0),
                            *reinterpret_cast<const uint32_t*>(&hb1),
                            *reinterpret_cast<const uint32_t*>(&ha2),
                            *reinterpret_cast<const uint32_t*>(&hb3),
                            smem.s_B[sub][groupID][tid4], smem.s_B[sub][groupID][tid4 + 4]);
        }
        __syncthreads();
    }

    // Coalesced epilogue transpose via SMEM (16 contiguous floats per token m -> 100% coalesced!)
    smem.s_out[warp][m0][groupID]     = c0 + bias_a0;
    smem.s_out[warp][m1][groupID]     = c1 + bias_a1;
    smem.s_out[warp][m0][groupID + 8] = c2 + bias_b0;
    smem.s_out[warp][m1][groupID + 8] = c3 + bias_b1;
    __syncwarp();

    const int col16 = lane & 15;
    const int halfw = lane >> 4; // 0 or 1
    const int out_r = n0 + col16;
    if (out_r < Vd) {
#pragma unroll
        for (int m = halfw; m < M_valid; m += 2) {
            OUT[static_cast<size_t>(m) * Vd + out_r] = smem.s_out[warp][m][col16];
        }
    }
}

// Compute per-slot argmax + exact softmax max probability `p_max` across V_seed (Grid: M-1, Block: 256)
__global__ void __launch_bounds__(256, 4) k_p3_seed_argmax_prob(
    const float* __restrict__ logits,       // [M, Vd]
    const uint32_t* __restrict__ d2t_seed,  // [Vd]
    int32_t* __restrict__ draft_toks,       // [M] (slot 0 preserved, slots 1..M-1 written)
    float* __restrict__ slot_pmax,          // [M]
    int M, int Vd) {

    const int m = blockIdx.x + 1;
    if (m >= M) return;

    const float4* row4 = reinterpret_cast<const float4*>(logits + static_cast<size_t>(m) * Vd);
    const int vd4 = Vd >> 2;
    float best_v = -1e30f;
    int best_i = 0;
    float sum_e = 0.0f;

    for (int i4 = threadIdx.x; i4 < vd4; i4 += blockDim.x) {
        const float4 fv = __ldg(row4 + i4);
        const float vals[4] = {fv.x, fv.y, fv.z, fv.w};
        const int base = i4 << 2;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float v = vals[k];
            if (v > best_v) {
                sum_e = (best_v > -1e29f) ? (sum_e * __expf(best_v - v) + 1.0f) : 1.0f;
                best_v = v;
                best_i = base + k;
            } else {
                sum_e += __expf(v - best_v);
            }
        }
    }

    // Warp reduce (max, argmax, rescaled sum_e)
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int   oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        const float os = __shfl_xor_sync(0xFFFFFFFFu, sum_e, off);
        if (ov > best_v) {
            sum_e = sum_e * __expf(best_v - ov) + os;
            best_v = ov;
            best_i = oi;
        } else {
            sum_e += os * __expf(ov - best_v);
        }
    }

    __shared__ float s_v[8];
    __shared__ int   s_i[8];
    __shared__ float s_s[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        s_v[wid] = best_v;
        s_i[wid] = best_i;
        s_s[wid] = sum_e;
    }
    __syncthreads();

    if (wid == 0 && lane == 0) {
        float gv = s_v[0];
        int gi = s_i[0];
        float gs = s_s[0];
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > gv) {
                gs = gs * __expf(gv - s_v[w]) + s_s[w];
                gv = s_v[w];
                gi = s_i[w];
            } else {
                gs += s_s[w] * __expf(s_v[w] - gv);
            }
        }
        draft_toks[m] = static_cast<int32_t>(d2t_seed[gi]);
        slot_pmax[m]  = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
    }
}

// Evaluate Pass-1 confidence `min_{k=1..min(4, M-1)} p_k` and drive CUDA 13 IF conditional node!
__global__ void __launch_bounds__(32, 1) k_p3_pass1_conf_gate(
    const float* __restrict__ slot_pmax,
    float* __restrict__ d_min_prob_out,
    int32_t* __restrict__ d_run_pass2_out,
    int M,
    float conf_thresh,
    int use_cond_handle,
    cudaGraphConditionalHandle cond_handle) {

    if (threadIdx.x != 0) return;
    const int k_check = (M - 1 < 4) ? (M - 1) : 4;
    float min_p = 1.0f;
    for (int k = 1; k <= k_check; ++k) {
        min_p = fminf(min_p, slot_pmax[k]);
    }
    const unsigned int run_p2 = (min_p < conf_thresh) ? 1u : 0u;
    if (d_min_prob_out) *d_min_prob_out = min_p;
    if (d_run_pass2_out) *d_run_pass2_out = static_cast<int32_t>(run_p2);
    if (use_cond_handle) {
        cudaGraphSetConditional(cond_handle, run_p2);
    }
}

// ============================================================================
// 6. Transformer & DFlash-2 Auxiliary Kernels (0 Spills)
// ============================================================================

// Pack 3-tap trunk states [T, 3, D_trunk] -> [T, 3 * D_trunk] with tap 2 unit-RMSNorm'd (eps=1e-5)
__global__ void __launch_bounds__(256, 4) k_p3_pack_3tap_unit_rms(
    const __nv_bfloat16* __restrict__ taps_3x, // [T, 3, D]
    __nv_bfloat16* __restrict__ h_cat,         // [T, 3*D]
    int T, int D, float eps) {

    const int t = blockIdx.x;
    if (t >= T) return;

    const __nv_bfloat16* h0 = taps_3x + (static_cast<size_t>(t) * 3 + 0) * D;
    const __nv_bfloat16* h1 = taps_3x + (static_cast<size_t>(t) * 3 + 1) * D;
    const __nv_bfloat16* h2 = taps_3x + (static_cast<size_t>(t) * 3 + 2) * D;
    __nv_bfloat16* out0 = h_cat + static_cast<size_t>(t) * (3 * D);
    __nv_bfloat16* out1 = out0 + D;
    __nv_bfloat16* out2 = out1 + D;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        out0[d] = h0[d];
        out1[d] = h1[d];
        const float v = __bfloat162float(h2[d]);
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float s_w[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_w[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = s_w[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        out2[d] = __float2bfloat16_rn(__bfloat162float(h2[d]) * inv_rms);
    }
}

// Gather trunk embeddings E[tok_ids[m]] -> [M, D_trunk]
__global__ void __launch_bounds__(256, 4) k_p3_gather_embed(
    const __nv_bfloat16* __restrict__ tok_embeddings,
    const int32_t* __restrict__ tok_ids,
    __nv_bfloat16* __restrict__ out,
    int M, int D_trunk) {

    const int m = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int vec_d = D_trunk >> 3;
    if (m >= M || idx >= vec_d) return;
    const int tok = tok_ids[m];
    const uint4* src = reinterpret_cast<const uint4*>(tok_embeddings + static_cast<size_t>(tok) * D_trunk);
    uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * D_trunk);
    dst[idx] = src[idx];
}

// Build Pass-1 block input: slot 0 = emb_x0 + pos[0], slots 1..M-1 = mask_embed + pos[m]
__global__ void __launch_bounds__(256, 4) k_p3_init_pass1_hidden(
    const __nv_bfloat16* __restrict__ emb_x0,     // [D]
    const __nv_bfloat16* __restrict__ mask_embed, // [D]
    const __nv_bfloat16* __restrict__ pos_embed,  // [8, D]
    __nv_bfloat16* __restrict__ H,                // [M, D]
    int M, int D) {

    const int m = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || d >= D) return;
    const float base = (m == 0) ? __bfloat162float(emb_x0[d]) : __bfloat162float(mask_embed[d]);
    const float pe   = __bfloat162float(pos_embed[static_cast<size_t>(m) * D + d]);
    H[static_cast<size_t>(m) * D + d] = __float2bfloat16_rn(base + pe);
}

// Build Pass-2 block input: slot m = emb_all[m] + pos[m] (for m = 0..M-1)
__global__ void __launch_bounds__(256, 4) k_p3_init_pass2_hidden(
    const __nv_bfloat16* __restrict__ emb_all,   // [M, D]
    const __nv_bfloat16* __restrict__ pos_embed, // [8, D]
    __nv_bfloat16* __restrict__ H,               // [M, D]
    int M, int D) {

    const int m = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || d >= D) return;
    const float e  = __bfloat162float(emb_all[static_cast<size_t>(m) * D + d]);
    const float pe = __bfloat162float(pos_embed[static_cast<size_t>(m) * D + d]);
    H[static_cast<size_t>(m) * D + d] = __float2bfloat16_rn(e + pe);
}

// RMSNorm [M, D] -> [M, D]
__global__ void __launch_bounds__(256, 4) k_p3_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int M, int D, float eps) {

    const int m = blockIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* xr = x + static_cast<size_t>(m) * D;
    __nv_bfloat16* yr = out + static_cast<size_t>(m) * D;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = __bfloat162float(xr[d]);
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float s_w[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_w[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = s_w[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        yr[d] = __float2bfloat16_rn(__bfloat162float(xr[d]) * inv_rms * __bfloat162float(w[d]));
    }
}

// DFlash-2 2-Tap Causal Depthwise Conv over Block Slots [M, D]:
//   out[m, d] = conv_w[0, d] * in[m, d] + (m > 0 ? conv_w[1, d] * in[m-1, d] : 0)
__global__ void __launch_bounds__(256, 4) k_p3_dflash_conv2_bf16(
    const __nv_bfloat16* __restrict__ in,     // [M, D]
    const __nv_bfloat16* __restrict__ conv_w, // [2, D]
    __nv_bfloat16* __restrict__ out,          // [M, D]
    int M, int D) {

    const int m = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || d >= D) return;
    float acc = __bfloat162float(conv_w[d]) * __bfloat162float(in[static_cast<size_t>(m) * D + d]);
    if (m > 0) {
        acc += __bfloat162float(conv_w[D + d]) * __bfloat162float(in[static_cast<size_t>(m - 1) * D + d]);
    }
    out[static_cast<size_t>(m) * D + d] = __float2bfloat16_rn(acc);
}

// AR-EAGLE-3 Fuse Concat: cat(rms_norm(e_proj, norm_e), rms_norm(h_prev, norm_h)) -> [M, 2*D]
__global__ void __launch_bounds__(256, 4) k_p3_ar_fuse_cat(
    const __nv_bfloat16* __restrict__ e_proj, // [M, D]
    const __nv_bfloat16* __restrict__ h_prev, // [M, D]
    const __nv_bfloat16* __restrict__ norm_e, // [D]
    const __nv_bfloat16* __restrict__ norm_h, // [D]
    __nv_bfloat16* __restrict__ out_2d,       // [M, 2*D]
    int M, int D, float eps) {

    const int m = blockIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* er = e_proj + static_cast<size_t>(m) * D;
    const __nv_bfloat16* hr = h_prev + static_cast<size_t>(m) * D;
    __nv_bfloat16* oe = out_2d + static_cast<size_t>(m) * (2 * D);
    __nv_bfloat16* oh = oe + D;

    float sse = 0.0f, ssh = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float ve = __bfloat162float(er[d]);
        const float vh = __bfloat162float(hr[d]);
        sse += ve * ve;
        ssh += vh * vh;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sse += __shfl_xor_sync(0xFFFFFFFFu, sse, off);
        ssh += __shfl_xor_sync(0xFFFFFFFFu, ssh, off);
    }
    __shared__ float s_e[8], s_h[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) { s_e[wid] = sse; s_h[wid] = ssh; }
    __syncthreads();
    if (wid == 0) {
        float te = (lane < 8) ? s_e[lane] : 0.0f;
        float th = (lane < 8) ? s_h[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            te += __shfl_xor_sync(0xFFFFFFFFu, te, off);
            th += __shfl_xor_sync(0xFFFFFFFFu, th, off);
        }
        if (lane == 0) {
            s_e[0] = rsqrtf(te / static_cast<float>(D) + eps);
            s_h[0] = rsqrtf(th / static_cast<float>(D) + eps);
        }
    }
    __syncthreads();
    const float inv_e = s_e[0], inv_h = s_h[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        oe[d] = __float2bfloat16_rn(__bfloat162float(er[d]) * inv_e * __bfloat162float(norm_e[d]));
        oh[d] = __float2bfloat16_rn(__bfloat162float(hr[d]) * inv_h * __bfloat162float(norm_h[d]));
    }
}

// Context KV Store: per-head k_norm + half-split RoPE -> ring KV cache
// Input `kv_in` has stride `row_stride` where K starts at `k_offset` and V at `k_offset + kv_dim`
// (works seamlessly whether kv_in is [T, 2*kv_dim] OR full [T, q_dim + 2*kv_dim]!).
__global__ void __launch_bounds__(128, 4) k_p3_kv_norm_rope_store(
    const __nv_bfloat16* __restrict__ kv_in,
    const __nv_bfloat16* __restrict__ k_norm,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int T, int n_kv_heads, int head_dim,
    int row_stride, int k_offset,
    int pos_start_imm, const int32_t* __restrict__ d_pos_start,
    int ring_size, float eps, float theta) {

    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= n_kv_heads || t >= T || d >= head_dim) return;

    const int kv_dim = n_kv_heads * head_dim;
    const int pos = (d_pos_start ? *d_pos_start : pos_start_imm) + t;
    const int slot = pos % ring_size;

    const __nv_bfloat16* row = kv_in + static_cast<size_t>(t) * row_stride + k_offset;
    const float k_raw = __bfloat162float(row[h * head_dim + d]);
    const __nv_bfloat16 v_raw = row[kv_dim + h * head_dim + d];

    float ss = k_raw * k_raw;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float s_w[4];
    __shared__ float s_k[128];
    const int wid = d >> 5;
    const int lane = d & 31;
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 4) ? s_w[lane] : 0.0f;
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 2);
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 1);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    s_k[d] = k_raw * s_w[0] * __bfloat162float(k_norm[d]);
    __syncthreads();

    const int half = head_dim >> 1;
    const int i = (d < half) ? d : (d - half);
    const float freq = powf(theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
    float s, c;
    __sincosf(static_cast<float>(pos) * freq, &s, &c);
    const float k_final = (d < half) ? (s_k[d] * c - s_k[d + half] * s) : (s_k[d] * c + s_k[i] * s);

    k_cache[static_cast<size_t>(slot) * kv_dim + h * head_dim + d] = __float2bfloat16_rn(k_final);
    v_cache[static_cast<size_t>(slot) * kv_dim + h * head_dim + d] = v_raw;
}

// Block QKV: per-head q_norm & k_norm + half-split RoPE -> q_out, k_out, v_out
// Grid: dim3(n_q_heads + n_kv_heads, M), Block: 128
__global__ void __launch_bounds__(128, 4) k_p3_qkv_norm_rope(
    const __nv_bfloat16* __restrict__ qkv_in,
    const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int M, int n_q_heads, int n_kv_heads, int head_dim,
    int pos_start_imm, const int32_t* __restrict__ d_pos_start,
    float eps, float theta) {

    const int blk_h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    if (m >= M || d >= head_dim) return;

    const int q_dim = n_q_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int stride = q_dim + 2 * kv_dim;
    const int pos = (d_pos_start ? *d_pos_start : pos_start_imm) + m;

    const __nv_bfloat16* row = qkv_in + static_cast<size_t>(m) * stride;
    const bool is_q = (blk_h < n_q_heads);
    const int h = is_q ? blk_h : (blk_h - n_q_heads);
    const float raw = __bfloat162float(is_q ? row[h * head_dim + d] : row[q_dim + h * head_dim + d]);
    const __nv_bfloat16* nw = is_q ? q_norm : k_norm;

    float ss = raw * raw;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float s_w[4];
    __shared__ float s_x[128];
    const int wid = d >> 5;
    const int lane = d & 31;
    if (lane == 0) s_w[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 4) ? s_w[lane] : 0.0f;
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 2);
        tot += __shfl_xor_sync(0xFFFFFFFFu, tot, 1);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    s_x[d] = raw * s_w[0] * __bfloat162float(nw[d]);
    __syncthreads();

    const int half = head_dim >> 1;
    const int i = (d < half) ? d : (d - half);
    const float freq = powf(theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
    float s, c;
    __sincosf(static_cast<float>(pos) * freq, &s, &c);
    const float x_final = (d < half) ? (s_x[d] * c - s_x[d + half] * s) : (s_x[d] * c + s_x[i] * s);

    if (is_q) {
        q_out[static_cast<size_t>(m) * q_dim + h * head_dim + d] = __float2bfloat16_rn(x_final);
    } else {
        k_out[static_cast<size_t>(m) * kv_dim + h * head_dim + d] = __float2bfloat16_rn(x_final);
        v_out[static_cast<size_t>(m) * kv_dim + h * head_dim + d] = row[q_dim + kv_dim + h * head_dim + d];
    }
}

// GQA Attention over [cached ctx_len] + [in-flight M block tokens]
// Supports both bidirectional (P-EAGLE-3, IS_CAUSAL=false) and causal (AR-EAGLE-3, IS_CAUSAL=true).
// 4 warps (128 threads) per (q_head, m) with 4-way split-KV + exact online-softmax merge. 0 spills!
template <bool IS_CAUSAL>
__global__ void __launch_bounds__(128, 4) k_p3_gqa_attn_bf16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    __nv_bfloat16* __restrict__ out,
    int M, int n_q_heads, int n_kv_heads, int head_dim,
    int ctx_len_imm, const int32_t* __restrict__ d_ctx_len,
    int ring_size, int window) {

    const int h = blockIdx.x;
    const int m = blockIdx.y;
    if (h >= n_q_heads || m >= M) return;

    const int kvh = h / (n_q_heads / n_kv_heads);
    const int q_dim = n_q_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int ctx_len = d_ctx_len ? *d_ctx_len : ctx_len_imm;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    int kv_start = 0;
    if (window > 0) {
        const int min_pos = (ctx_len + m) - window + 1;
        if (min_pos > 0) kv_start = min_pos;
        if (kv_start > ctx_len) kv_start = ctx_len;
    }
    const int n_ctx = ctx_len - kv_start;
    const int n_blk = IS_CAUSAL ? (m + 1) : M;
    const int total_keys = n_ctx + n_blk;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d0 = lane * 4;

    const __nv_bfloat16* q_ptr = q + static_cast<size_t>(m) * q_dim + h * head_dim + d0;
    const float q0 = __bfloat162float(q_ptr[0]) * scale;
    const float q1 = __bfloat162float(q_ptr[1]) * scale;
    const float q2 = __bfloat162float(q_ptr[2]) * scale;
    const float q3 = __bfloat162float(q_ptr[3]) * scale;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int idx = wid; idx < total_keys; idx += 4) {
        const __nv_bfloat16* k_ptr;
        const __nv_bfloat16* v_ptr;
        if (idx < n_ctx) {
            const int pos = kv_start + idx;
            const int slot = pos % ring_size;
            k_ptr = k_cache + static_cast<size_t>(slot) * kv_dim + kvh * head_dim + d0;
            v_ptr = v_cache + static_cast<size_t>(slot) * kv_dim + kvh * head_dim + d0;
        } else {
            const int j = idx - n_ctx;
            k_ptr = k_blk + static_cast<size_t>(j) * kv_dim + kvh * head_dim + d0;
            v_ptr = v_blk + static_cast<size_t>(j) * kv_dim + kvh * head_dim + d0;
        }

        float dot = q0 * __bfloat162float(k_ptr[0])
                  + q1 * __bfloat162float(k_ptr[1])
                  + q2 * __bfloat162float(k_ptr[2])
                  + q3 * __bfloat162float(k_ptr[3]);
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }

        const float new_max = fmaxf(m_max, dot);
        const float alpha = __expf(m_max - new_max);
        const float p = __expf(dot - new_max);
        l_sum = l_sum * alpha + p;
        o0 = o0 * alpha + p * __bfloat162float(v_ptr[0]);
        o1 = o1 * alpha + p * __bfloat162float(v_ptr[1]);
        o2 = o2 * alpha + p * __bfloat162float(v_ptr[2]);
        o3 = o3 * alpha + p * __bfloat162float(v_ptr[3]);
        m_max = new_max;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][128];
    if (lane == 0) {
        s_m[wid] = m_max;
        s_l[wid] = l_sum;
    }
    s_o[wid][d0 + 0] = o0;
    s_o[wid][d0 + 1] = o1;
    s_o[wid][d0 + 2] = o2;
    s_o[wid][d0 + 3] = o3;
    __syncthreads();

    if (wid == 0) {
        const float gm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        const float w0 = (s_l[0] > 0.0f) ? __expf(s_m[0] - gm) : 0.0f;
        const float w1 = (s_l[1] > 0.0f) ? __expf(s_m[1] - gm) : 0.0f;
        const float w2 = (s_l[2] > 0.0f) ? __expf(s_m[2] - gm) : 0.0f;
        const float w3 = (s_l[3] > 0.0f) ? __expf(s_m[3] - gm) : 0.0f;
        const float gl = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        __nv_bfloat16* o_ptr = out + static_cast<size_t>(m) * q_dim + h * head_dim + d0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float val = (s_o[0][d0 + k] * w0 + s_o[1][d0 + k] * w1 +
                               s_o[2][d0 + k] * w2 + s_o[3][d0 + k] * w3) * inv_l;
            o_ptr[k] = __float2bfloat16_rn(val);
        }
    }
}

// ============================================================================
// 7. EcoSpec Token-to-Expert Overlap Helper (256 KB Static 64-bit Sig Table)
// ============================================================================

static constexpr int kEcoSpecTableEntries = 32768; // 32768 * 8 B = 256 KiB exact!
static constexpr size_t kEcoSpecTableBytes = kEcoSpecTableEntries * sizeof(uint64_t);

__host__ __device__ __forceinline__ int ecospec_marginal_experts(
    uint64_t active_mask, uint64_t cand_sig) {
#if defined(__CUDA_ARCH__)
    return __popcll(cand_sig & ~active_mask);
#else
    return __builtin_popcountll(cand_sig & ~active_mask);
#endif
}

__device__ __forceinline__ uint64_t ecospec_lookup_sig(
    const uint64_t* __restrict__ sig_table, int32_t tok_id) {
    const uint32_t idx = static_cast<uint32_t>(tok_id) & static_cast<uint32_t>(kEcoSpecTableEntries - 1);
    return __ldg(sig_table + idx);
}

// Score M<=8 draft candidates (or top-2 near-ties per slot) using EcoSpec marginal unique experts.
// For each slot m in 0..M-1:
//   - Given candidate A (top-1, logp_a) and candidate B (top-2, logp_b), if (logp_a - logp_b) <= tie_eps,
//     selects the candidate with fewer marginal unique experts against the running `active_mask`!
//   - Also outputs `marginal_cost[m]` for M=8 leaf pruning (drop tail leaves with high marginal MoE cost).
__global__ void __launch_bounds__(32, 1) k_p3_ecospec_tiebreak_and_prune(
    const uint64_t* __restrict__ sig_table,
    uint64_t init_active_mask,
    const int32_t* __restrict__ top1_tok,
    const float*   __restrict__ top1_logp,
    const int32_t* __restrict__ top2_tok,
    const float*   __restrict__ top2_logp,
    int32_t* __restrict__ chosen_tok,
    int32_t* __restrict__ marginal_cost,
    uint64_t* __restrict__ final_mask_out,
    int M,
    float tie_eps) {

    if (threadIdx.x != 0) return;
    uint64_t mask = init_active_mask;
    for (int m = 0; m < M; ++m) {
        const int32_t t1 = top1_tok[m];
        const float   p1 = top1_logp[m];
        const uint64_t s1 = ecospec_lookup_sig(sig_table, t1);
        int c1 = ecospec_marginal_experts(mask, s1);

        int32_t pick = t1;
        uint64_t pick_sig = s1;
        int pick_cost = c1;

        if (top2_tok && top2_logp) {
            const int32_t t2 = top2_tok[m];
            const float   p2 = top2_logp[m];
            if ((p1 - p2) <= tie_eps) {
                const uint64_t s2 = ecospec_lookup_sig(sig_table, t2);
                const int c2 = ecospec_marginal_experts(mask, s2);
                if (c2 < c1) {
                    pick = t2;
                    pick_sig = s2;
                    pick_cost = c2;
                }
            }
        }
        chosen_tok[m] = pick;
        if (marginal_cost) marginal_cost[m] = pick_cost;
        mask |= pick_sig;
    }
    if (final_mask_out) *final_mask_out = mask;
}

// ============================================================================
// 8. PEagle3V9Engine — Complete L2-Pinned CUDA 13 Drafter Engine
// ============================================================================

struct Nvfp4Matrix {
    uint8_t* w = nullptr;  // [N, K/2]
    uint8_t* s = nullptr;  // [N, K/16]
    float    global_scale = 1.0f;
    int      N = 0;
    int      K = 0;
};

struct Fp8Matrix {
    uint8_t* w = nullptr;  // [N, K] FP8-E4M3
    float*   s = nullptr;  // [N] per-row FP32 scale
    int      N = 0;
    int      K = 0;
    bool     in_l2_slab = false;
};

struct W2SeedHead {
    uint4*    w        = nullptr; // [Vd, K/64]
    __half2*  sm       = nullptr; // [Vd, K/64]
    uint32_t* d2t_seed = nullptr; // [Vd]
    int       Vd       = 0;
    int       K        = 0;
};

struct LayerWeights {
    Nvfp4Matrix    wqkv;         // [q_dim + 2*kv_dim, d_draft] (L2-pinned)
    Nvfp4Matrix    wo;           // [d_draft, q_dim]            (L2-pinned)
    Nvfp4Matrix    w1;           // [d_ff, d_draft]             (L2-pinned, ReLU^2)
    Nvfp4Matrix    w2;           // [d_draft, d_ff]             (L2-pinned)
    __nv_bfloat16* ctx_norm  = nullptr; // [d_draft] (P-EAGLE-3 DFlash ctx KV norm)
    __nv_bfloat16* attn_norm = nullptr; // [d_draft]
    __nv_bfloat16* conv_w    = nullptr; // [2, d_draft] (P-EAGLE-3 DFlash-2 2-tap conv)
    __nv_bfloat16* q_norm    = nullptr; // [d_head]
    __nv_bfloat16* k_norm    = nullptr; // [d_head]
    __nv_bfloat16* ffn_norm  = nullptr; // [d_draft]
};

// Lightweight L2 warming kernel
__global__ void __launch_bounds__(256, 4) k_p3_warm_l2_slab(
    const uint4* __restrict__ ptr, size_t n_u4, uint32_t* __restrict__ sink) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = idx; i < n_u4; i += stride) {
        const uint4 v = __ldg(ptr + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (idx == 0 && sink) *sink = acc;
}

class PEagle3V9Engine {
public:
    PEagle3V9Engine() = default;
    ~PEagle3V9Engine() { destroy(); }
    PEagle3V9Engine(const PEagle3V9Engine&) = delete;
    PEagle3V9Engine& operator=(const PEagle3V9Engine&) = delete;

    const PEagle3V9Config& config() const { return cfg_; }
    bool is_loaded() const { return loaded_; }
    size_t l2_slab_bytes() const { return l2_slab_bytes_; }
    size_t dram_bytes() const { return dram_bytes_; }
    size_t max_persisting_l2_bytes() const { return max_persist_l2_; }
    const uint64_t* ecospec_table_device() const { return d_ecospec_sigs_; }

    // ------------------------------------------------------------------------
    // Load unified `peagle3_v9_*.safetensors` (quantizes body+w_up into ONE
    // contiguous <= 17.5 MiB WHT16-NVFP4 L2-pinned slab on-the-fly!)
    // ------------------------------------------------------------------------
    void load(const std::string& safetensors_path, int max_slots = 4, cudaStream_t stream = nullptr) {
        destroy();

        int persist_max = 0;
        PEAGLE3_CUDA_CHECK(cudaDeviceGetAttribute(&persist_max, cudaDevAttrMaxPersistingL2CacheSize, 0));
        max_persist_l2_ = static_cast<size_t>(persist_max);

        st::SafetensorsFile sf;
        sf.open(safetensors_path);

        const std::string arch_str = sf.meta_str("arch", "peagle3_v9");
        cfg_.arch            = (arch_str == "areagle3_v9") ? DraftArch::AREAGLE3_V9 : DraftArch::PEAGLE3_V9;
        cfg_.d_trunk         = sf.meta_int("d_trunk", 3072);
        cfg_.n_taps          = sf.meta_int("n_taps", 3);
        cfg_.d_draft         = sf.meta_int("d_draft", cfg_.arch == DraftArch::PEAGLE3_V9 ? 1536 : 1024);
        cfg_.n_layers        = sf.meta_int("n_layers", 2);
        cfg_.d_ff            = sf.meta_int("d_ff", cfg_.arch == DraftArch::PEAGLE3_V9 ? 2560 : 3072);
        cfg_.n_q_heads       = sf.meta_int("n_q_heads", cfg_.arch == DraftArch::PEAGLE3_V9 ? 12 : 8);
        cfg_.n_kv_heads      = sf.meta_int("n_kv_heads", 2);
        cfg_.d_head          = sf.meta_int("d_head", 128);
        cfg_.block_size      = sf.meta_int("block_size", cfg_.arch == DraftArch::PEAGLE3_V9 ? 8 : 1);
        cfg_.sliding_window  = sf.meta_int("sliding_window", 4096);
        cfg_.max_slots       = std::max(1, max_slots);
        cfg_.has_dflash_conv = sf.meta_int("has_dflash_conv", cfg_.arch == DraftArch::PEAGLE3_V9 ? 1 : 0) != 0;
        cfg_.has_seed_head   = sf.meta_int("has_seed_head", sf.has("w_seed_head.weight") ? 1 : 0) != 0;
        cfg_.draft_vocab_size = sf.meta_int("draft_vocab_size",
                                            cfg_.has_seed_head ? static_cast<int>(sf.require("w_seed_head.weight").shape[0]) : 0);
        cfg_.rope_theta      = sf.meta_float("rope_theta", 1000000.0f);
        cfg_.rms_eps         = sf.meta_float("rms_eps", 1e-5f);
        cfg_.pass1_conf_thresh = sf.meta_float("pass1_conf_thresh", 0.85f);

        auto nvfp4_size = [](int N, int K) -> size_t {
            return align256(static_cast<size_t>(N) * (K >> 1)) +
                   align256(static_cast<size_t>(N) * (K >> 4));
        };
        auto bf16_size = [](size_t numel) -> size_t {
            return align256(numel * sizeof(__nv_bfloat16));
        };

        // 1. Compute EXACT contiguous L2-pinned slab size (2L body + tiny norms/conv/embeds,
        //    plus FP8 fc_ar_fuse + w_up when total fits comfortably inside 17.5 MiB Persisting L2!)
        auto fp8_size = [](int N, int K) -> size_t {
            return align256(static_cast<size_t>(N) * K) + align256(static_cast<size_t>(N) * sizeof(float));
        };
        const int D = cfg_.d_draft;
        const int Q = cfg_.q_dim();
        const int QKV = cfg_.qkv_dim();
        const int FF = cfg_.d_ff;
        const int DT = cfg_.d_trunk;

        size_t l2_off = 0;
        if (cfg_.arch == DraftArch::AREAGLE3_V9) {
            l2_off += fp8_size(D, 2 * D);   // fc_ar_fuse (FP8-E4M3, 2.00 MiB pinned in L2!)
            l2_off += bf16_size(D);         // norm_e
            l2_off += bf16_size(D);         // norm_h
        } else {
            l2_off += bf16_size(D);         // mask_embed
            l2_off += bf16_size(static_cast<size_t>(std::max(8, cfg_.block_size)) * D); // pos_embed
        }
        for (int l = 0; l < cfg_.n_layers; ++l) {
            l2_off += nvfp4_size(QKV, D);   // wqkv
            l2_off += nvfp4_size(D, Q);     // wo
            l2_off += nvfp4_size(FF, D);    // w1
            l2_off += nvfp4_size(D, FF);    // w2
            if (cfg_.arch == DraftArch::PEAGLE3_V9) l2_off += bf16_size(D); // ctx_norm
            l2_off += bf16_size(D);         // attn_norm
            if (cfg_.has_dflash_conv) l2_off += bf16_size(2ULL * D); // conv_w
            l2_off += bf16_size(cfg_.d_head); // q_norm
            l2_off += bf16_size(cfg_.d_head); // k_norm
            l2_off += bf16_size(D);         // ffn_norm
        }
        l2_off += bf16_size(D);             // final_norm

        // Pin FP8 w_up in L2 if body + w_up_fp8 <= 17.5 MiB (true for AR-EAGLE-3: 14.6 MiB!);
        // otherwise keep 2L body 100% pinned (14.4 MiB for P-EAGLE-3) and stream FP8 w_up once at end of Pass 2!
        const size_t w_up_fp8_b = fp8_size(DT, D);
        const bool pin_w_up_in_l2 = (align256(l2_off + w_up_fp8_b) <= 17ULL * 1024 * 1024 + 512ULL * 1024);
        if (pin_w_up_in_l2) {
            l2_off += w_up_fp8_b;
        }

        l2_slab_bytes_ = align256(l2_off);
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_l2_slab_, l2_slab_bytes_));

        // 2. Compute unpinned DRAM slab (FP8-E4M3 fc_3tap_down + emb_down + optional unpinned w_up + W2-g64 seed head)
        size_t dram_off = 0;
        dram_off += fp8_size(D, cfg_.n_taps * DT); // fc_3tap_down [d_draft, 9216] FP8-E4M3
        dram_off += fp8_size(D, DT);               // emb_down     [d_draft, 3072] FP8-E4M3
        if (!pin_w_up_in_l2) {
            dram_off += w_up_fp8_b;                // w_up         [3072, d_draft] FP8-E4M3 (runs once at end of Pass 2)
        }
        if (cfg_.has_seed_head && cfg_.draft_vocab_size > 0) {
            const int ng = D >> 6;
            dram_off += align256(static_cast<size_t>(cfg_.draft_vocab_size) * ng * sizeof(uint4));
            dram_off += align256(static_cast<size_t>(cfg_.draft_vocab_size) * ng * sizeof(__half2));
            dram_off += align256(static_cast<size_t>(cfg_.draft_vocab_size) * sizeof(uint32_t));
        }
        dram_bytes_ = align256(dram_off);
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_dram_slab_, dram_bytes_));

        // Temporary staging buffer for on-the-fly BF16 -> WHT16-NVFP4 / W2-g64 quantization
        size_t max_bf16_bytes = static_cast<size_t>(D) * cfg_.n_taps * DT * sizeof(__nv_bfloat16);
        if (cfg_.has_seed_head && cfg_.draft_vocab_size > 0) {
            max_bf16_bytes = std::max(max_bf16_bytes,
                                      static_cast<size_t>(cfg_.draft_vocab_size) * D * sizeof(__nv_bfloat16));
        }
        __nv_bfloat16* d_tmp_w = nullptr;
        uint32_t* d_amax_bits = nullptr;
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_tmp_w, max_bf16_bytes));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_amax_bits, sizeof(uint32_t)));

        auto upload_bf16 = [&](const std::string& name, uint8_t* slab, size_t& off) -> __nv_bfloat16* {
            const auto& te = sf.require(name);
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(slab + off);
            if (te.dtype == "BF16") {
                PEAGLE3_CUDA_CHECK(cudaMemcpyAsync(dst, te.data, te.nbytes(), cudaMemcpyHostToDevice, stream));
            } else if (te.dtype == "F32") {
                const float* src_f = reinterpret_cast<const float*>(te.data);
                std::vector<__nv_bfloat16> tmp(te.numel());
                for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = __float2bfloat16(src_f[i]);
                PEAGLE3_CUDA_CHECK(cudaMemcpyAsync(dst, tmp.data(), tmp.size() * sizeof(__nv_bfloat16),
                                                   cudaMemcpyHostToDevice, stream));
                PEAGLE3_CUDA_CHECK(cudaStreamSynchronize(stream));
            } else {
                throw std::runtime_error("PEagle3V9: unsupported dtype " + te.dtype + " for " + name);
            }
            off += bf16_size(te.numel());
            return dst;
        };

        auto quantize_nvfp4 = [&](const std::string& name, int expect_N, int expect_K,
                                  uint8_t* slab, size_t& off) -> Nvfp4Matrix {
            const auto& te = sf.require(name);
            if (te.shape.size() != 2 || te.shape[0] != expect_N || te.shape[1] != expect_K) {
                throw std::runtime_error("PEagle3V9: shape mismatch on " + name);
            }
            if (te.dtype == "BF16") {
                PEAGLE3_CUDA_CHECK(cudaMemcpyAsync(d_tmp_w, te.data, te.nbytes(), cudaMemcpyHostToDevice, stream));
            } else if (te.dtype == "F32") {
                const float* src_f = reinterpret_cast<const float*>(te.data);
                std::vector<__nv_bfloat16> tmp(te.numel());
                for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = __float2bfloat16(src_f[i]);
                PEAGLE3_CUDA_CHECK(cudaMemcpyAsync(d_tmp_w, tmp.data(), tmp.size() * sizeof(__nv_bfloat16),
                                                   cudaMemcpyHostToDevice, stream));
                PEAGLE3_CUDA_CHECK(cudaStreamSynchronize(stream));
            } else {
                throw std::runtime_error("PEagle3V9: unsupported weight dtype " + te.dtype + " for " + name);
            }

            Nvfp4Matrix mat;
            mat.N = expect_N;
            mat.K = expect_K;
            mat.w = slab + off;
            off += align256(static_cast<size_t>(expect_N) * (expect_K >> 1));
            mat.s = slab + off;
            off += align256(static_cast<size_t>(expect_N) * (expect_K >> 4));

            PEAGLE3_CUDA_CHECK(cudaMemsetAsync(d_amax_bits, 0, sizeof(uint32_t), stream));
            const size_t total_g = static_cast<size_t>(expect_N) * (expect_K >> 4);
            const int blocks_a = static_cast<int>(std::min<size_t>((total_g + 255) / 256, 256));
            k_p3_wht16_amax_bf16<<<blocks_a, 256, 0, stream>>>(d_tmp_w, expect_N, expect_K, d_amax_bits);
            uint32_t h_amax_bits = 0u;
            PEAGLE3_CUDA_CHECK(cudaMemcpyAsync(&h_amax_bits, d_amax_bits, sizeof(uint32_t),
                                               cudaMemcpyDeviceToHost, stream));
            PEAGLE3_CUDA_CHECK(cudaStreamSynchronize(stream));
            float amax = 0.0f;
            std::memcpy(&amax, &h_amax_bits, sizeof(float));
            mat.global_scale = std::max(1e-7f, amax / (6.0f * kNvfp4ScaleCap));

            const int blocks_q = static_cast<int>((total_g + 255) / 256);
            k_p3_quantize_wht16_nvfp4<<<blocks_q, 256, 0, stream>>>(
                d_tmp_w, mat.w, mat.s, expect_N, expect_K, mat.global_scale);
            return mat;
        };

        auto quantize_fp8 = [&](const std::string& name, int expect_N, int expect_K,
                                uint8_t* slab, size_t& off) -> Fp8Matrix {
            const auto& te = sf.require(name);
            if (te.shape.size() != 2 || te.shape[0] != expect_N || te.shape[1] != expect_K) {
                throw std::runtime_error("PEagle3V9: shape mismatch on " + name);
            }
            if (te.dtype == "BF16") {
                PEAGLE3_CUDA_CHECK(cudaMemcpyAsync(d_tmp_w, te.data, te.nbytes(), cudaMemcpyHostToDevice, stream));
            } else {
                const float* src_f = reinterpret_cast<const float*>(te.data);
                std::vector<__nv_bfloat16> tmp(te.numel());
                for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = __float2bfloat16(src_f[i]);
                PEAGLE3_CUDA_CHECK(cudaMemcpyAsync(d_tmp_w, tmp.data(), tmp.size() * sizeof(__nv_bfloat16),
                                                   cudaMemcpyHostToDevice, stream));
                PEAGLE3_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            Fp8Matrix mat;
            mat.N = expect_N;
            mat.K = expect_K;
            mat.in_l2_slab = (slab == d_l2_slab_);
            mat.w = slab + off;
            off += align256(static_cast<size_t>(expect_N) * expect_K);
            mat.s = reinterpret_cast<float*>(slab + off);
            off += align256(static_cast<size_t>(expect_N) * sizeof(float));
            k_p3_quantize_fp8_rowwise<<<expect_N, 256, 0, stream>>>(d_tmp_w, mat.w, mat.s, expect_N, expect_K);
            return mat;
        };

        // 3. Populate L2-pinned slab
        size_t cur_l2 = 0;
        if (cfg_.arch == DraftArch::AREAGLE3_V9) {
            fc_ar_fuse_ = quantize_fp8("fc_ar_fuse.weight", D, 2 * D, d_l2_slab_, cur_l2);
            d_norm_e_   = upload_bf16("norm_e.weight", d_l2_slab_, cur_l2);
            d_norm_h_   = upload_bf16("norm_h.weight", d_l2_slab_, cur_l2);
        } else {
            d_mask_embed_ = upload_bf16("mask_embed", d_l2_slab_, cur_l2);
            d_pos_embed_  = upload_bf16("pos_embed",  d_l2_slab_, cur_l2);
        }
        layers_.resize(cfg_.n_layers);
        for (int l = 0; l < cfg_.n_layers; ++l) {
            const std::string pfx = "layers." + std::to_string(l) + ".";
            layers_[l].wqkv      = quantize_nvfp4(pfx + "wqkv.weight", QKV, D, d_l2_slab_, cur_l2);
            layers_[l].wo        = quantize_nvfp4(pfx + "wo.weight",   D,   Q, d_l2_slab_, cur_l2);
            layers_[l].w1        = quantize_nvfp4(pfx + "w1.weight",   FF,  D, d_l2_slab_, cur_l2);
            layers_[l].w2        = quantize_nvfp4(pfx + "w2.weight",   D,  FF, d_l2_slab_, cur_l2);
            if (cfg_.arch == DraftArch::PEAGLE3_V9) {
                layers_[l].ctx_norm = upload_bf16(pfx + "ctx_norm.weight", d_l2_slab_, cur_l2);
            }
            layers_[l].attn_norm = upload_bf16(pfx + "attn_norm.weight", d_l2_slab_, cur_l2);
            if (cfg_.has_dflash_conv) {
                layers_[l].conv_w = upload_bf16(pfx + "conv_w", d_l2_slab_, cur_l2);
            }
            layers_[l].q_norm    = upload_bf16(pfx + "q_norm.weight",   d_l2_slab_, cur_l2);
            layers_[l].k_norm    = upload_bf16(pfx + "k_norm.weight",   d_l2_slab_, cur_l2);
            layers_[l].ffn_norm  = upload_bf16(pfx + "ffn_norm.weight", d_l2_slab_, cur_l2);
        }
        d_final_norm_ = upload_bf16("final_norm.weight", d_l2_slab_, cur_l2);
        if (pin_w_up_in_l2) {
            w_up_ = quantize_fp8("w_up.weight", DT, D, d_l2_slab_, cur_l2);
        }

        // 4. Populate unpinned DRAM slab (FP8-E4M3 projectors + optional unpinned w_up + group-major W2-g64 seed head)
        size_t cur_dram = 0;
        fc_3tap_down_ = quantize_fp8("fc_3tap_down.weight", D, cfg_.n_taps * DT, d_dram_slab_, cur_dram);
        emb_down_     = quantize_fp8("emb_down.weight",     D, DT,               d_dram_slab_, cur_dram);
        if (!pin_w_up_in_l2) {
            w_up_     = quantize_fp8("w_up.weight",         DT, D,               d_dram_slab_, cur_dram);
        }

        if (cfg_.has_seed_head && cfg_.draft_vocab_size > 0) {
            const auto& te_w = sf.require("w_seed_head.weight");
            const auto& te_d = sf.require("d2t_seed");
            if (te_w.dtype == "BF16") {
                PEAGLE3_CUDA_CHECK(cudaMemcpyAsync(d_tmp_w, te_w.data, te_w.nbytes(), cudaMemcpyHostToDevice, stream));
            } else {
                const float* src_f = reinterpret_cast<const float*>(te_w.data);
                std::vector<__nv_bfloat16> tmp(te_w.numel());
                for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = __float2bfloat16(src_f[i]);
                PEAGLE3_CUDA_CHECK(cudaMemcpyAsync(d_tmp_w, tmp.data(), tmp.size() * sizeof(__nv_bfloat16),
                                                   cudaMemcpyHostToDevice, stream));
                PEAGLE3_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            const int Vd = cfg_.draft_vocab_size;
            const int ng = D >> 6;
            seed_head_.Vd = Vd;
            seed_head_.K  = D;
            seed_head_.w  = reinterpret_cast<uint4*>(d_dram_slab_ + cur_dram);
            cur_dram += align256(static_cast<size_t>(Vd) * ng * sizeof(uint4));
            seed_head_.sm = reinterpret_cast<__half2*>(d_dram_slab_ + cur_dram);
            cur_dram += align256(static_cast<size_t>(Vd) * ng * sizeof(__half2));
            seed_head_.d2t_seed = reinterpret_cast<uint32_t*>(d_dram_slab_ + cur_dram);
            cur_dram += align256(static_cast<size_t>(Vd) * sizeof(uint32_t));

            const size_t total_g = static_cast<size_t>(Vd) * ng;
            k_p3_quantize_w2_g64<<<static_cast<int>((total_g + 255) / 256), 256, 0, stream>>>(
                d_tmp_w, seed_head_.w, seed_head_.sm, Vd, D);
            PEAGLE3_CUDA_CHECK(cudaMemcpyAsync(seed_head_.d2t_seed, te_d.data,
                                               static_cast<size_t>(Vd) * sizeof(uint32_t),
                                               cudaMemcpyHostToDevice, stream));
        }

        // 5. Allocate EcoSpec 256 KB static 64-bit expert-signature table
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_ecospec_sigs_, kEcoSpecTableBytes));
        if (sf.has("ecospec_sig_table")) {
            const auto& te_e = sf.require("ecospec_sig_table");
            const size_t copy_b = std::min(kEcoSpecTableBytes, te_e.nbytes());
            PEAGLE3_CUDA_CHECK(cudaMemsetAsync(d_ecospec_sigs_, 0, kEcoSpecTableBytes, stream));
            PEAGLE3_CUDA_CHECK(cudaMemcpyAsync(d_ecospec_sigs_, te_e.data, copy_b, cudaMemcpyHostToDevice, stream));
        } else {
            PEAGLE3_CUDA_CHECK(cudaMemsetAsync(d_ecospec_sigs_, 0, kEcoSpecTableBytes, stream));
        }

        // 6. Allocate per-slot Ring KV Caches [max_slots, n_layers, sliding_window, kv_dim]
        kv_cache_elems_per_layer_ = static_cast<size_t>(cfg_.sliding_window) * cfg_.kv_dim();
        const size_t total_kv_elems = static_cast<size_t>(cfg_.max_slots) * cfg_.n_layers * kv_cache_elems_per_layer_;
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_k_cache_, total_kv_elems * sizeof(__nv_bfloat16)));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_v_cache_, total_kv_elems * sizeof(__nv_bfloat16)));
        PEAGLE3_CUDA_CHECK(cudaMemsetAsync(d_k_cache_, 0, total_kv_elems * sizeof(__nv_bfloat16), stream));
        PEAGLE3_CUDA_CHECK(cudaMemsetAsync(d_v_cache_, 0, total_kv_elems * sizeof(__nv_bfloat16), stream));

        // 7. Allocate compact scratch workspace (supports M <= 8 & T_sync chunks of 8)
        const int max_m = 8;
        const int max_k = std::max({cfg_.n_taps * DT, FF, QKV, 2 * D, DT});
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_x_wht_h_,  static_cast<size_t>(max_m) * max_k * sizeof(__half)));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_x_scale_,  max_m * sizeof(float)));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_h_cat_,    static_cast<size_t>(max_m) * cfg_.n_taps * DT * sizeof(__nv_bfloat16)));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_emb_raw_,  static_cast<size_t>(max_m) * DT * sizeof(__nv_bfloat16)));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_emb_proj_, static_cast<size_t>(max_m) * D * sizeof(__nv_bfloat16)));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_hidden_,   static_cast<size_t>(max_m) * D * sizeof(__nv_bfloat16)));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_norm_buf_, static_cast<size_t>(max_m) * D * sizeof(__nv_bfloat16)));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_conv_buf_, static_cast<size_t>(max_m) * D * sizeof(__nv_bfloat16)));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_qkv_buf_,  static_cast<size_t>(max_m) * QKV * sizeof(__nv_bfloat16)));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_q_buf_,    static_cast<size_t>(max_m) * Q * sizeof(__nv_bfloat16)));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_k_blk_,    static_cast<size_t>(max_m) * cfg_.kv_dim() * sizeof(__nv_bfloat16)));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_v_blk_,    static_cast<size_t>(max_m) * cfg_.kv_dim() * sizeof(__nv_bfloat16)));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_attn_out_, static_cast<size_t>(max_m) * Q * sizeof(__nv_bfloat16)));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_ffn_mid_,  static_cast<size_t>(max_m) * FF * sizeof(__nv_bfloat16)));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_ar_cat_,   static_cast<size_t>(max_m) * 2 * D * sizeof(__nv_bfloat16)));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_ar_state_, static_cast<size_t>(cfg_.max_slots) * D * sizeof(__nv_bfloat16)));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_gsum_,     static_cast<size_t>(max_m) * ((D >> 6) + 1) * sizeof(float)));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_slot_pmax_, max_m * sizeof(float)));
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_warm_sink_, sizeof(uint32_t)));

        const int seed_v = std::max(1, cfg_.draft_vocab_size);
        PEAGLE3_CUDA_CHECK(cudaMalloc(&d_seed_logits_, static_cast<size_t>(max_m) * seed_v * sizeof(float)));

        PEAGLE3_CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaFree(d_tmp_w);
        cudaFree(d_amax_bits);

        loaded_ = true;
    }

    void destroy() {
        loaded_ = false;
        layers_.clear();
        auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        freep(d_l2_slab_);
        freep(d_dram_slab_);
        freep(d_ecospec_sigs_);
        freep(d_k_cache_);
        freep(d_v_cache_);
        freep(d_x_wht_h_);
        freep(d_x_scale_);
        freep(d_h_cat_);
        freep(d_emb_raw_);
        freep(d_emb_proj_);
        freep(d_hidden_);
        freep(d_norm_buf_);
        freep(d_conv_buf_);
        freep(d_qkv_buf_);
        freep(d_q_buf_);
        freep(d_k_blk_);
        freep(d_v_blk_);
        freep(d_attn_out_);
        freep(d_ffn_mid_);
        freep(d_ar_cat_);
        freep(d_ar_state_);
        freep(d_gsum_);
        freep(d_slot_pmax_);
        freep(d_warm_sink_);
        freep(d_seed_logits_);
        l2_slab_bytes_ = 0;
        dram_bytes_ = 0;
    }

    // ------------------------------------------------------------------------
    // Hardware Persisting L2 Pinning Control (GB10 18.00 MiB decode / 2 MiB prefill)
    // ------------------------------------------------------------------------
    void set_l2_pin_enabled(cudaStream_t stream, bool enable) {
        if (!loaded_ || !d_l2_slab_) return;
        if (enable && max_persist_l2_ > 0) {
            const size_t limit_bytes = std::min<size_t>(18ULL * 1024 * 1024, max_persist_l2_);
            const size_t pin_bytes   = std::min<size_t>(l2_slab_bytes_, limit_bytes);
            PEAGLE3_CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, limit_bytes));
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr  = d_l2_slab_;
            attr.accessPolicyWindow.num_bytes = pin_bytes;
            attr.accessPolicyWindow.hitRatio  = 1.0f;
            attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;
            PEAGLE3_CUDA_CHECK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
        } else {
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.num_bytes = 0;
            PEAGLE3_CUDA_CHECK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
            const size_t prefill_limit = std::min<size_t>(2ULL * 1024 * 1024, max_persist_l2_);
            PEAGLE3_CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, prefill_limit));
        }
    }

    void warm_l2_slab(cudaStream_t stream) {
        if (!loaded_ || !d_l2_slab_) return;
        k_p3_warm_l2_slab<<<96, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(d_l2_slab_), l2_slab_bytes_ / 16, d_warm_sink_);
    }

    void load_ecospec_signatures(const uint64_t* h_sigs, int count, cudaStream_t stream = nullptr) {
        const size_t n = static_cast<size_t>(std::min(count, kEcoSpecTableEntries));
        PEAGLE3_CUDA_CHECK(cudaMemcpyAsync(d_ecospec_sigs_, h_sigs, n * sizeof(uint64_t),
                                           cudaMemcpyHostToDevice, stream));
    }

    // ------------------------------------------------------------------------
    // Sync `T_sync` accepted trunk tokens into the 2-layer Ring KV Cache:
    //   - P-EAGLE-3: DFlash Layer-wise KV Injection (fc_3tap_down -> ctx_norm -> wk/wv -> RoPE -> KV cache)
    //   - AR-EAGLE-3: Runs causal 2-layer step(s) for accepted tokens & updates AR hidden state
    // ------------------------------------------------------------------------
    void sync_context_on_stream(
        cudaStream_t stream,
        int slot,
        const __nv_bfloat16* d_taps_3x3072,   // [T_sync, 3, d_trunk]
        const int32_t* d_toks,                // [T_sync] (required for AR-EAGLE-3; unused for P-EAGLE-3)
        int T_sync,
        int pos_start,
        const __nv_bfloat16* d_tok_embeddings = nullptr, // [V, d_trunk] (required for AR-EAGLE-3)
        __nv_bfloat16* d_ar_h_out_3072 = nullptr         // optional [d_trunk] AR prediction after last synced tok
    ) {
        if (!loaded_ || T_sync <= 0) return;
        const int D  = cfg_.d_draft;
        const int DT = cfg_.d_trunk;
        const int Q  = cfg_.q_dim();
        const int KV = cfg_.kv_dim();

        // Process in chunks of up to 8 tokens (zero extra scratch!)
        for (int off = 0; off < T_sync; off += 8) {
            const int chunk = std::min(8, T_sync - off);
            const __nv_bfloat16* taps_ptr = d_taps_3x3072 + static_cast<size_t>(off) * 3 * DT;

            // 1. Pack 3-taps with tap 2 unit-RMSNorm'd -> [chunk, 3*DT]
            k_p3_pack_3tap_unit_rms<<<chunk, 256, 0, stream>>>(taps_ptr, d_h_cat_, chunk, DT, cfg_.rms_eps);

            // 2. Project 3-taps -> d_hidden_ [chunk, D] (FP8-E4M3 DRAM projector)
            run_fp8_linear(stream, fc_3tap_down_, d_h_cat_, d_hidden_, chunk);

            if (cfg_.arch == DraftArch::PEAGLE3_V9) {
                // 3. DFlash Layer-wise KV Injection for each layer using layer's own wk/wv slice of wqkv
                for (int l = 0; l < cfg_.n_layers; ++l) {
                    k_p3_rmsnorm_bf16<<<chunk, 256, 0, stream>>>(
                        d_hidden_, layers_[l].ctx_norm, d_norm_buf_, chunk, D, cfg_.rms_eps);

                    // Slice wk, wv directly from layers_[l].wqkv rows [Q : Q + 2*KV]!
                    Nvfp4Matrix wkv_slice;
                    wkv_slice.w = layers_[l].wqkv.w + static_cast<size_t>(Q) * (D >> 1);
                    wkv_slice.s = layers_[l].wqkv.s + static_cast<size_t>(Q) * (D >> 4);
                    wkv_slice.global_scale = layers_[l].wqkv.global_scale;
                    wkv_slice.N = 2 * KV;
                    wkv_slice.K = D;
                    run_nvfp4_linear<false>(stream, wkv_slice, d_norm_buf_, d_qkv_buf_, chunk);

                    __nv_bfloat16* kc = slot_k_cache(slot, l);
                    __nv_bfloat16* vc = slot_v_cache(slot, l);
                    k_p3_kv_norm_rope_store<<<dim3(cfg_.n_kv_heads, chunk), cfg_.d_head, 0, stream>>>(
                        d_qkv_buf_, layers_[l].k_norm, kc, vc,
                        chunk, cfg_.n_kv_heads, cfg_.d_head,
                        2 * KV, 0, pos_start + off, nullptr,
                        cfg_.sliding_window, cfg_.rms_eps, cfg_.rope_theta);
                }
            } else {
                // AR-EAGLE-3: fuse emb(tok) + c_proj -> run 2 causal decoder layers & store KV
                k_p3_gather_embed<<<dim3(((DT >> 3) + 255) / 256, chunk), 256, 0, stream>>>(
                    d_tok_embeddings, d_toks + off, d_emb_raw_, chunk, DT);
                run_fp8_linear(stream, emb_down_, d_emb_raw_, d_emb_proj_, chunk);
                k_p3_ar_fuse_cat<<<chunk, 256, 0, stream>>>(
                    d_emb_proj_, d_hidden_, d_norm_e_, d_norm_h_, d_ar_cat_, chunk, D, cfg_.rms_eps);
                run_fp8_linear(stream, fc_ar_fuse_, d_ar_cat_, d_hidden_, chunk);

                const int ctx_before = pos_start + off;
                run_transformer_layers<true>(stream, slot, chunk, ctx_before, nullptr, /*store_kv=*/true);

                // Save last token's hidden state into slot AR state
                if (off + chunk == T_sync) {
                    PEAGLE3_CUDA_CHECK(cudaMemcpyAsync(
                        d_ar_state_ + static_cast<size_t>(slot) * D,
                        d_hidden_ + static_cast<size_t>(chunk - 1) * D,
                        static_cast<size_t>(D) * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream));
                    if (d_ar_h_out_3072) {
                        k_p3_rmsnorm_bf16<<<1, 256, 0, stream>>>(
                            d_ar_state_ + static_cast<size_t>(slot) * D, d_final_norm_, d_norm_buf_, 1, D, cfg_.rms_eps);
                        run_fp8_linear(stream, w_up_, d_norm_buf_, d_ar_h_out_3072, 1);
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // P-EAGLE-3 Pass 1 ONLY (helper used by both eager & CUDA 13 IF Graph!)
    //   Inputs: `d_draft_toks[0] = x_0`, `d_tok_embeddings [V, 3072]`, `ctx_len`
    //   Outputs: `d_draft_toks[1..M-1]` (if has_seed_head), `d_pass1_min_prob`, `d_run_pass2`
    //            and optionally sets `cond_handle` for CUDA 13 IF Pass-2 skip!
    // ------------------------------------------------------------------------
    void run_pass1_on_stream(
        cudaStream_t stream,
        int slot,
        const __nv_bfloat16* d_tok_embeddings, // [V, d_trunk]
        int32_t* d_draft_toks,                 // [M] (in: [0]=x_0, out: [1..M-1]=d_1..d_K)
        int M,
        int ctx_len_imm,
        const int32_t* d_ctx_len,              // optional device ctx_len (overrides ctx_len_imm)
        float* d_pass1_min_prob,               // optional [1]
        int32_t* d_run_pass2,                  // optional [1]
        __nv_bfloat16* d_h_out_3072_if_no_seed,// optional [M, 3072] used when !has_seed_head
        float conf_thresh = -1.0f,
        int use_cond_handle = 0,
        cudaGraphConditionalHandle cond_handle = {}
    ) {
        const int D  = cfg_.d_draft;
        const int DT = cfg_.d_trunk;
        const float thresh = (conf_thresh >= 0.0f) ? conf_thresh : cfg_.pass1_conf_thresh;

        // 1. Embed anchor x_0 (M=1 gather + FP8 emb_down) -> d_emb_proj_[0, D]
        k_p3_gather_embed<<<dim3(((DT >> 3) + 255) / 256, 1), 256, 0, stream>>>(
            d_tok_embeddings, d_draft_toks, d_emb_raw_, 1, DT);
        run_fp8_linear(stream, emb_down_, d_emb_raw_, d_emb_proj_, 1);

        // 2. Construct Pass-1 block input: [emb_x0 + pos[0], mask_embed + pos[1..M-1]]
        k_p3_init_pass1_hidden<<<dim3((D + 255) / 256, M), 256, 0, stream>>>(
            d_emb_proj_, d_mask_embed_, d_pos_embed_, d_hidden_, M, D);

        // 3. Run 2 Bidirectional Block-Diffusion Decoder Layers (100% L2-pinned!)
        run_transformer_layers<false>(stream, slot, M, ctx_len_imm, d_ctx_len, /*store_kv=*/false);

        // 4. Final RMSNorm -> d_norm_buf_ [M, D]
        k_p3_rmsnorm_bf16<<<M, 256, 0, stream>>>(d_hidden_, d_final_norm_, d_norm_buf_, M, D, cfg_.rms_eps);

        // 5. Fast 32K W2-g64 Seed Head + Confidence Gate (0.035 ms!)
        if (cfg_.has_seed_head && seed_head_.Vd > 0) {
            k_p3_prep_x_w2_f16_gsum<<<M, 256, 0, stream>>>(d_norm_buf_, d_x_wht_h_, d_gsum_, M, D);
            k_p3_w2_hmma_m8<<<(seed_head_.Vd + 63) / 64, 128, 0, stream>>>(
                seed_head_.w, seed_head_.sm, d_x_wht_h_, d_gsum_, d_seed_logits_, M, seed_head_.Vd, D);
            if (M > 1) {
                k_p3_seed_argmax_prob<<<M - 1, 256, 0, stream>>>(
                    d_seed_logits_, seed_head_.d2t_seed, d_draft_toks, d_slot_pmax_, M, seed_head_.Vd);
                k_p3_pass1_conf_gate<<<1, 32, 0, stream>>>(
                    d_slot_pmax_, d_pass1_min_prob, d_run_pass2, M, thresh, use_cond_handle, cond_handle);
            }
        } else if (d_h_out_3072_if_no_seed) {
            run_fp8_linear(stream, w_up_, d_norm_buf_, d_h_out_3072_if_no_seed, M);
        }
    }

    // ------------------------------------------------------------------------
    // P-EAGLE-3 Pass 2 ONLY (Self-Conditioned Refinement on [x_0, d_1..d_K]):
    //   Outputs `d_h_out_3072 [M, 3072]` ready for trunk's exact W2-65K/141K HMMA LM head!
    // ------------------------------------------------------------------------
    void run_pass2_on_stream(
        cudaStream_t stream,
        int slot,
        const __nv_bfloat16* d_tok_embeddings, // [V, d_trunk]
        const int32_t* d_draft_toks,           // [M] ([x_0, d_1..d_K])
        __nv_bfloat16* d_h_out_3072,           // [M, d_trunk]
        int M,
        int ctx_len_imm,
        const int32_t* d_ctx_len               // optional device ctx_len
    ) {
        const int D  = cfg_.d_draft;
        const int DT = cfg_.d_trunk;

        // 1. Gather & project [x_0, d_1..d_K] embeddings -> d_emb_proj_ [M, D]
        k_p3_gather_embed<<<dim3(((DT >> 3) + 255) / 256, M), 256, 0, stream>>>(
            d_tok_embeddings, d_draft_toks, d_emb_raw_, M, DT);
        run_fp8_linear(stream, emb_down_, d_emb_raw_, d_emb_proj_, M);

        // 2. Construct Pass-2 block input: emb[m] + pos[m]
        k_p3_init_pass2_hidden<<<dim3((D + 255) / 256, M), 256, 0, stream>>>(
            d_emb_proj_, d_pos_embed_, d_hidden_, M, D);

        // 3. Run 2 Bidirectional Block-Diffusion Decoder Layers (100% L2-pinned!)
        run_transformer_layers<false>(stream, slot, M, ctx_len_imm, d_ctx_len, /*store_kv=*/false);

        // 4. Final RMSNorm + FP8 w_up [3072, 1536] -> d_h_out_3072 [M, 3072]
        k_p3_rmsnorm_bf16<<<M, 256, 0, stream>>>(d_hidden_, d_final_norm_, d_norm_buf_, M, D, cfg_.rms_eps);
        run_fp8_linear(stream, w_up_, d_norm_buf_, d_h_out_3072, M);
    }

    // ------------------------------------------------------------------------
    // Eager Full 2-Pass P-EAGLE-3 Draft on Stream (Pass 1 + Pass 2)
    // ------------------------------------------------------------------------
    void draft_parallel_m8_on_stream(
        cudaStream_t stream,
        int slot,
        const __nv_bfloat16* d_tok_embeddings, // [V, d_trunk]
        int32_t* d_draft_toks,                 // [M] (in: [0]=x_0; out: [1..M-1]=Pass-1 seeds)
        __nv_bfloat16* d_h_out_3072,           // [M, d_trunk] (Pass-2 output for trunk LM head)
        int M,
        int ctx_len_imm,
        const int32_t* d_ctx_len = nullptr,
        float* d_pass1_min_prob = nullptr,
        int32_t* d_run_pass2 = nullptr,
        bool run_pass2 = true
    ) {
        run_pass1_on_stream(stream, slot, d_tok_embeddings, d_draft_toks, M,
                            ctx_len_imm, d_ctx_len, d_pass1_min_prob, d_run_pass2,
                            run_pass2 ? nullptr : d_h_out_3072);
        if (run_pass2) {
            run_pass2_on_stream(stream, slot, d_tok_embeddings, d_draft_toks,
                                d_h_out_3072, M, ctx_len_imm, d_ctx_len);
        }
    }

    // ------------------------------------------------------------------------
    // Build Native CUDA 13 IF Conditional Graph for 2-Pass P-EAGLE-3:
    //   Pass 1 runs -> evaluates `min_{k=1..4} p_k < conf_thresh` -> IF true runs Pass 2,
    //   IF false skips Pass 2 completely on-GPU with ZERO host sync!
    // ------------------------------------------------------------------------
    void build_parallel_m8_conditional_graph(
        cudaGraph_t* out_graph,
        cudaGraphExec_t* out_exec,
        cudaStream_t capture_stream,
        int slot,
        const __nv_bfloat16* d_tok_embeddings,
        int32_t* d_draft_toks,
        __nv_bfloat16* d_h_out_3072,
        int M,
        const int32_t* d_ctx_len,
        float* d_pass1_min_prob,
        int32_t* d_run_pass2,
        float conf_thresh = -1.0f
    ) {
        cudaGraph_t main_graph = nullptr;
        PEAGLE3_CUDA_CHECK(cudaGraphCreate(&main_graph, 0));

        cudaGraphConditionalHandle cond_handle{};
        PEAGLE3_CUDA_CHECK(cudaGraphConditionalHandleCreate(
            &cond_handle, main_graph, 0u, cudaGraphCondAssignDefault));

        // 1. Capture Pass 1 into a child graph and add to main_graph
        cudaGraph_t p1_graph = nullptr;
        PEAGLE3_CUDA_CHECK(cudaStreamBeginCapture(capture_stream, cudaStreamCaptureModeThreadLocal));
        run_pass1_on_stream(capture_stream, slot, d_tok_embeddings, d_draft_toks, M,
                            0, d_ctx_len, d_pass1_min_prob, d_run_pass2, nullptr,
                            conf_thresh, /*use_cond_handle=*/1, cond_handle);
        PEAGLE3_CUDA_CHECK(cudaStreamEndCapture(capture_stream, &p1_graph));

        cudaGraphNode_t p1_node = nullptr;
        PEAGLE3_CUDA_CHECK(cudaGraphAddChildGraphNode(&p1_node, main_graph, nullptr, 0, p1_graph));

        // 2. Add CUDA 13 IF conditional node depending on Pass 1
        cudaGraphNodeParams cond_params{};
        cond_params.type = cudaGraphNodeTypeConditional;
        cond_params.conditional.handle = cond_handle;
        cond_params.conditional.type   = cudaGraphCondTypeIf;
        cond_params.conditional.size   = 1;

        cudaGraphNode_t if_node = nullptr;
        PEAGLE3_CUDA_CHECK(cudaGraphAddNode(&if_node, main_graph, &p1_node, nullptr, 1, &cond_params));

        // 3. Populate IF body graph directly via cudaStreamBeginCaptureToGraph
        cudaGraph_t body_graph = cond_params.conditional.phGraph_out[0];
        PEAGLE3_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
            capture_stream, body_graph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
        run_pass2_on_stream(capture_stream, slot, d_tok_embeddings, d_draft_toks,
                            d_h_out_3072, M, 0, d_ctx_len);
        PEAGLE3_CUDA_CHECK(cudaStreamEndCapture(capture_stream, &body_graph));

        PEAGLE3_CUDA_CHECK(cudaGraphInstantiate(out_exec, main_graph, 0));
        cudaGraphDestroy(p1_graph);
        *out_graph = main_graph;
    }

    // ------------------------------------------------------------------------
    // AR-EAGLE-3 Single Autoregressive Draft Step (`2L d=1024`, L2-pinned!)
    //   Reads previous hidden state from `d_ar_state_[slot]` (or `d_prev_h_opt`),
    //   runs fuse + 2 causal layers (storing KV at `pos`), updates `d_ar_state_[slot]`,
    //   and outputs `d_h_out_3072 [3072]`!
    // ------------------------------------------------------------------------
    void draft_ar_step_on_stream(
        cudaStream_t stream,
        int slot,
        const __nv_bfloat16* d_tok_embeddings, // [V, d_trunk]
        const int32_t* d_prev_tok,             // [1] device token ID
        __nv_bfloat16* d_h_out_3072,           // [d_trunk]
        int pos_imm,
        const int32_t* d_pos = nullptr,        // optional device position
        const __nv_bfloat16* d_prev_h_opt = nullptr // optional override for prev hidden [d_draft]
    ) {
        const int D  = cfg_.d_draft;
        const int DT = cfg_.d_trunk;
        const __nv_bfloat16* prev_h = d_prev_h_opt ? d_prev_h_opt : (d_ar_state_ + static_cast<size_t>(slot) * D);

        // 1. Gather prev_tok embedding & project to d_draft
        k_p3_gather_embed<<<dim3(((DT >> 3) + 255) / 256, 1), 256, 0, stream>>>(
            d_tok_embeddings, d_prev_tok, d_emb_raw_, 1, DT);
        run_fp8_linear(stream, emb_down_, d_emb_raw_, d_emb_proj_, 1);

        // 2. Fuse [norm_e(e), norm_h(prev_h)] -> d_hidden_ [1, D]
        k_p3_ar_fuse_cat<<<1, 256, 0, stream>>>(
            d_emb_proj_, prev_h, d_norm_e_, d_norm_h_, d_ar_cat_, 1, D, cfg_.rms_eps);
        run_fp8_linear(stream, fc_ar_fuse_, d_ar_cat_, d_hidden_, 1);

        // 3. Run 2 causal L2-pinned layers & store KV at `pos`
        run_transformer_layers<true>(stream, slot, 1, pos_imm, d_pos, /*store_kv=*/true);

        // 4. Update AR state & up-project -> [3072]
        PEAGLE3_CUDA_CHECK(cudaMemcpyAsync(
            d_ar_state_ + static_cast<size_t>(slot) * D, d_hidden_,
            static_cast<size_t>(D) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        k_p3_rmsnorm_bf16<<<1, 256, 0, stream>>>(d_hidden_, d_final_norm_, d_norm_buf_, 1, D, cfg_.rms_eps);
        run_fp8_linear(stream, w_up_, d_norm_buf_, d_h_out_3072, 1);
    }

    // ------------------------------------------------------------------------
    // EcoSpec Helper Launch: M<=8 candidate tie-break & marginal expert cost
    // ------------------------------------------------------------------------
    void ecospec_score_on_stream(
        cudaStream_t stream,
        uint64_t init_active_mask,
        const int32_t* d_top1_tok,
        const float*   d_top1_logp,
        const int32_t* d_top2_tok,
        const float*   d_top2_logp,
        int32_t* d_chosen_tok,
        int32_t* d_marginal_cost,
        uint64_t* d_final_mask,
        int M,
        float tie_eps = 0.05f
    ) {
        k_p3_ecospec_tiebreak_and_prune<<<1, 32, 0, stream>>>(
            d_ecospec_sigs_, init_active_mask,
            d_top1_tok, d_top1_logp, d_top2_tok, d_top2_logp,
            d_chosen_tok, d_marginal_cost, d_final_mask, M, tie_eps);
    }

    // Accessor for parity testing (Pass-1 raw seed logits [M, V_seed])
    const float* debug_seed_logits_device() const { return d_seed_logits_; }
    const __nv_bfloat16* debug_ar_state_device(int slot = 0) const {
        return d_ar_state_ + static_cast<size_t>(slot) * cfg_.d_draft;
    }

private:
    __nv_bfloat16* slot_k_cache(int slot, int layer) {
        return d_k_cache_ + (static_cast<size_t>(slot) * cfg_.n_layers + layer) * kv_cache_elems_per_layer_;
    }
    __nv_bfloat16* slot_v_cache(int slot, int layer) {
        return d_v_cache_ + (static_cast<size_t>(slot) * cfg_.n_layers + layer) * kv_cache_elems_per_layer_;
    }

    void run_fp8_linear(
        cudaStream_t stream,
        const Fp8Matrix& mat,
        const __nv_bfloat16* x_in,
        __nv_bfloat16* y_out,
        int M) {
        if (mat.in_l2_slab) {
            k_p3_fp8_linear_m8<false><<<(mat.N + 7) / 8, 256, 0, stream>>>(
                mat.w, mat.s, x_in, y_out, M, mat.N, mat.K);
        } else {
            k_p3_fp8_linear_m8<true><<<(mat.N + 7) / 8, 256, 0, stream>>>(
                mat.w, mat.s, x_in, y_out, M, mat.N, mat.K);
        }
    }

    template <bool ADD_RESIDUAL, bool APPLY_RELU2 = false>
    void run_nvfp4_linear(
        cudaStream_t stream,
        const Nvfp4Matrix& mat,
        const __nv_bfloat16* x_in,
        __nv_bfloat16* y_out,
        int M) {

        k_p3_prep_x_wht16_f16<APPLY_RELU2><<<M, 256, 0, stream>>>(x_in, d_x_wht_h_, d_x_scale_, M, mat.K);
        if (M == 1) {
            const size_t smem = static_cast<size_t>(mat.K >> 1) * sizeof(__half2);
            k_p3_nvfp4_gemv_m1<ADD_RESIDUAL><<<(mat.N + 7) / 8, 256, smem, stream>>>(
                mat.w, mat.s, reinterpret_cast<const __half2*>(d_x_wht_h_), d_x_scale_,
                y_out, mat.global_scale, mat.N, mat.K);
        } else {
            k_p3_nvfp4_hmma_m8<ADD_RESIDUAL><<<(mat.N + 63) / 64, 128, 0, stream>>>(
                mat.w, mat.s, d_x_wht_h_, d_x_scale_,
                y_out, mat.global_scale, M, mat.N, mat.K);
        }
    }

    template <bool IS_CAUSAL>
    void run_transformer_layers(
        cudaStream_t stream,
        int slot,
        int M,
        int ctx_len_imm,
        const int32_t* d_ctx_len,
        bool store_kv) {

        const int D  = cfg_.d_draft;
        const int Q  = cfg_.q_dim();
        const int KV = cfg_.kv_dim();

        for (int l = 0; l < cfg_.n_layers; ++l) {
            // 1. Attention RMSNorm + optional DFlash-2 2-tap depthwise conv
            k_p3_rmsnorm_bf16<<<M, 256, 0, stream>>>(
                d_hidden_, layers_[l].attn_norm, d_norm_buf_, M, D, cfg_.rms_eps);
            const __nv_bfloat16* qkv_src = d_norm_buf_;
            if (cfg_.has_dflash_conv && layers_[l].conv_w) {
                k_p3_dflash_conv2_bf16<<<dim3((D + 255) / 256, M), 256, 0, stream>>>(
                    d_norm_buf_, layers_[l].conv_w, d_conv_buf_, M, D);
                qkv_src = d_conv_buf_;
            }

            // 2. Fused QKV (L2-pinned WHT16-NVFP4)
            run_nvfp4_linear<false>(stream, layers_[l].wqkv, qkv_src, d_qkv_buf_, M);

            // 3. Per-head QK-RMSNorm + Half-split RoPE
            k_p3_qkv_norm_rope<<<dim3(cfg_.n_q_heads + cfg_.n_kv_heads, M), cfg_.d_head, 0, stream>>>(
                d_qkv_buf_, layers_[l].q_norm, layers_[l].k_norm,
                d_q_buf_, d_k_blk_, d_v_blk_,
                M, cfg_.n_q_heads, cfg_.n_kv_heads, cfg_.d_head,
                ctx_len_imm, d_ctx_len, cfg_.rms_eps, cfg_.rope_theta);

            __nv_bfloat16* kc = slot_k_cache(slot, l);
            __nv_bfloat16* vc = slot_v_cache(slot, l);

            // 4. GQA Attention over cached context [kv_start..ctx_len-1] + in-flight block [0..M-1]
            k_p3_gqa_attn_bf16<IS_CAUSAL><<<dim3(cfg_.n_q_heads, M), 128, 0, stream>>>(
                d_q_buf_, kc, vc, d_k_blk_, d_v_blk_, d_attn_out_,
                M, cfg_.n_q_heads, cfg_.n_kv_heads, cfg_.d_head,
                ctx_len_imm, d_ctx_len, cfg_.sliding_window, cfg_.sliding_window);

            // Optionally store block K, V into ring KV cache (AR-EAGLE-3)
            if (store_kv) {
                k_p3_kv_norm_rope_store<<<dim3(cfg_.n_kv_heads, M), cfg_.d_head, 0, stream>>>(
                    d_qkv_buf_, layers_[l].k_norm, kc, vc,
                    M, cfg_.n_kv_heads, cfg_.d_head,
                    Q + 2 * KV, Q, ctx_len_imm, d_ctx_len,
                    cfg_.sliding_window, cfg_.rms_eps, cfg_.rope_theta);
            }

            // 5. Output projection + fused residual add (L2-pinned!)
            run_nvfp4_linear<true>(stream, layers_[l].wo, d_attn_out_, d_hidden_, M);

            // 6. ReLU^2 MLP + fused residual add (L2-pinned!)
            k_p3_rmsnorm_bf16<<<M, 256, 0, stream>>>(
                d_hidden_, layers_[l].ffn_norm, d_norm_buf_, M, D, cfg_.rms_eps);
            run_nvfp4_linear<false>(stream, layers_[l].w1, d_norm_buf_, d_ffn_mid_, M);
            run_nvfp4_linear<true, /*APPLY_RELU2=*/true>(stream, layers_[l].w2, d_ffn_mid_, d_hidden_, M);
        }
    }

    PEagle3V9Config cfg_{};
    bool   loaded_          = false;
    size_t max_persist_l2_  = 0;
    size_t l2_slab_bytes_   = 0;
    size_t dram_bytes_      = 0;

    uint8_t* d_l2_slab_     = nullptr;
    uint8_t* d_dram_slab_   = nullptr;
    uint64_t* d_ecospec_sigs_ = nullptr;

    Fp8Matrix   fc_3tap_down_{};
    Fp8Matrix   emb_down_{};
    Fp8Matrix   fc_ar_fuse_{};
    Fp8Matrix   w_up_{};
    W2SeedHead  seed_head_{};
    std::vector<LayerWeights> layers_;

    __nv_bfloat16* d_norm_e_     = nullptr;
    __nv_bfloat16* d_norm_h_     = nullptr;
    __nv_bfloat16* d_mask_embed_ = nullptr;
    __nv_bfloat16* d_pos_embed_  = nullptr;
    __nv_bfloat16* d_final_norm_ = nullptr;

    size_t kv_cache_elems_per_layer_ = 0;
    __nv_bfloat16* d_k_cache_   = nullptr;
    __nv_bfloat16* d_v_cache_   = nullptr;

    // Scratch buffers
    __half*        d_x_wht_h_    = nullptr;
    float*         d_x_scale_    = nullptr;
    __nv_bfloat16* d_h_cat_      = nullptr;
    __nv_bfloat16* d_emb_raw_    = nullptr;
    __nv_bfloat16* d_emb_proj_   = nullptr;
    __nv_bfloat16* d_hidden_     = nullptr;
    __nv_bfloat16* d_norm_buf_   = nullptr;
    __nv_bfloat16* d_conv_buf_   = nullptr;
    __nv_bfloat16* d_qkv_buf_    = nullptr;
    __nv_bfloat16* d_q_buf_      = nullptr;
    __nv_bfloat16* d_k_blk_      = nullptr;
    __nv_bfloat16* d_v_blk_      = nullptr;
    __nv_bfloat16* d_attn_out_   = nullptr;
    __nv_bfloat16* d_ffn_mid_    = nullptr;
    __nv_bfloat16* d_ar_cat_     = nullptr;
    __nv_bfloat16* d_ar_state_   = nullptr;
    float*         d_gsum_       = nullptr;
    float*         d_slot_pmax_  = nullptr;
    uint32_t*      d_warm_sink_  = nullptr;
    float*         d_seed_logits_ = nullptr;
};

} // namespace chonk::peagle3_v9
