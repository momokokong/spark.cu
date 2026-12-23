#pragma once

// =============================================================================
// spark.cu — Native C++17 / CUDA 13 Pixtral Vision Tower
// =============================================================================
// Implements the exact 276-tensor Pixtral Vision Encoder + Patch Merger +
// Vision-Language Adapter embedded inside Mistral 5 Nano
// (mistralai/NemoChonk-Nano-95B-A7B-Preview):
//   - 30-layer bidirectional ViT (hidden_size=2048, 16 heads, head_dim=128,
//     SwiGLU intermediate=6144, RMSNorm eps=1e-5, 2D interleaved RoPE theta=10000)
//   - Pre-projector RMSNorm (eps=1e-5) -> 2x2 channel-major PatchMerger (8192->2048)
//   - 2-layer VisionLanguageAdapter (2048 -> 3072 -> GELU_tanh -> 3072, no bias)
//   - Exact Tekken v15 placeholder tokens: [IMG]=10, [IMG_BREAK]=12, [IMG_END]=13
//   - Total BF16 vision weights: 276 tensors = 3,339,231,232 bytes (~3.11 GiB)
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "safetensors.hpp"

namespace chonk {

struct PreprocessedImage;

struct VisionConfig {
    int hidden_size = 2048;
    int num_hidden_layers = 30;
    int num_attention_heads = 16;
    int intermediate_size = 6144;
    int num_channels = 3;
    int patch_size = 14;
    int image_size = 1540;
    int max_image_size = 1540;
    int spatial_merge_size = 2;
    int text_hidden_size = 3072; // Top-level params.json "dim"

    float rope_theta = 10000.0f;
    float norm_eps = 1e-5f;

    bool add_pre_mm_projector_layer_norm = true;
    bool adapter_bias = false;
    bool projector_gelu_tanh_approximate = true;
    std::string mm_projector_id = "patch_merge";

    // Exact Tekken v15 special token IDs from params.json / tekken.json
    int32_t image_token_id = 10;       // [IMG]
    int32_t image_break_token_id = 12; // [IMG_BREAK]
    int32_t image_end_token_id = 13;   // [IMG_END]

    int head_dim() const { return hidden_size / num_attention_heads; }
    int patch_dim() const { return num_channels * patch_size * patch_size; } // 588
    int merge_in_dim() const { return hidden_size * spatial_merge_size * spatial_merge_size; } // 8192

    // Parse vision_encoder + dim + norm_eps from params.json
    static bool load_from_params_json(const std::string& params_json_path,
                                      VisionConfig& out,
                                      std::string* err = nullptr);
};

// Output of PixtralVisionEncoder: GPU BF16 embeddings [n_tokens, text_hidden_size]
// plus the exact Tekken v15 placeholder token sequence [IMG]..[IMG_BREAK]..[IMG_END].
// Move-only RAII wrapper (also supports explicit free() or release() for manual ownership).
struct EncodedImage {
    __nv_bfloat16* d_embeds = nullptr; // [n_tokens, 3072] BF16 row-major on GPU
    int n_tokens = 0;                  // = grid_h * grid_w (matches count of [IMG] tokens)
    int grid_h = 0;
    int grid_w = 0;
    int text_hidden_size = 3072;
    std::vector<int32_t> placeholder_tokens; // grid_h * (grid_w + 1) Tekken token IDs

    EncodedImage() = default;
    ~EncodedImage() { free(); }

    EncodedImage(const EncodedImage&) = delete;
    EncodedImage& operator=(const EncodedImage&) = delete;

    EncodedImage(EncodedImage&& other) noexcept
        : d_embeds(other.d_embeds),
          n_tokens(other.n_tokens),
          grid_h(other.grid_h),
          grid_w(other.grid_w),
          text_hidden_size(other.text_hidden_size),
          placeholder_tokens(std::move(other.placeholder_tokens)) {
        other.d_embeds = nullptr;
        other.n_tokens = 0;
        other.grid_h = 0;
        other.grid_w = 0;
    }

    EncodedImage& operator=(EncodedImage&& other) noexcept {
        if (this != &other) {
            free();
            d_embeds = other.d_embeds;
            n_tokens = other.n_tokens;
            grid_h = other.grid_h;
            grid_w = other.grid_w;
            text_hidden_size = other.text_hidden_size;
            placeholder_tokens = std::move(other.placeholder_tokens);
            other.d_embeds = nullptr;
            other.n_tokens = 0;
            other.grid_h = 0;
            other.grid_w = 0;
        }
        return *this;
    }

    void free() {
        if (d_embeds != nullptr) {
            cudaFree(d_embeds);
            d_embeds = nullptr;
        }
        n_tokens = 0;
        grid_h = 0;
        grid_w = 0;
    }

    // Relinquish ownership of d_embeds to caller (caller must cudaFree it).
    __nv_bfloat16* release() {
        __nv_bfloat16* ptr = d_embeds;
        d_embeds = nullptr;
        return ptr;
    }
};

class PixtralVisionEncoder {
public:
    PixtralVisionEncoder();
    ~PixtralVisionEncoder();

    PixtralVisionEncoder(const PixtralVisionEncoder&) = delete;
    PixtralVisionEncoder& operator=(const PixtralVisionEncoder&) = delete;
    PixtralVisionEncoder(PixtralVisionEncoder&&) noexcept;
    PixtralVisionEncoder& operator=(PixtralVisionEncoder&&) noexcept;

    // Load all 276 vision tensors from an opened SafetensorsLoader onto GPU.
    // Calls loader.advise_dontneed_tensor() after each upload to avoid unified-memory bloat.
    // When `fp8_weights == true`, quantizes the 30-layer ViT linear projections (wq, wk, wv,
    // wo, w1, w2, w3) on-load from BF16 to FP8-E4M3 (saving ~1.52 GiB VRAM) and runs native
    // cuBLASLt FP8 Tensor Core GEMMs during encode_preprocessed().
    bool load(const SafetensorsLoader& loader,
              const std::string& params_json_path,
              std::string* err = nullptr,
              bool fp8_weights = false);

    // Release all GPU weight/scratch buffers and cuBLAS/cuBLASLt handles.
    void unload();

    // Decode raw PNG/JPEG/BMP/GIF bytes, preprocess, and encode on GPU -> out.d_embeds [n_tokens, 3072] BF16.
    // Note: synchronizes stream only when host->device staging buffer needs protection;
    // the final out.d_embeds write is queued on `stream`.
    bool encode_image_bytes(const uint8_t* raw_bytes, size_t nbytes,
                            EncodedImage& out,
                            cudaStream_t stream,
                            std::string* err = nullptr);

    // Decode a `data:image/<fmt>;base64,...` URI (or raw base64), preprocess, and encode on GPU.
    bool encode_data_uri(const std::string& data_uri,
                         EncodedImage& out,
                         cudaStream_t stream,
                         std::string* err = nullptr);

    // Encode an already-preprocessed Pixtral CHW FP32 image directly on GPU.
    bool encode_preprocessed(const PreprocessedImage& prep,
                             EncodedImage& out,
                             cudaStream_t stream,
                             std::string* err = nullptr);

    bool is_loaded() const;
    bool is_fp8() const;
    size_t vram_bytes() const;
    const VisionConfig& config() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace chonk
