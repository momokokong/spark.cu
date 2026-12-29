# spark.cu Makefile — Bare-Metal C++17 + CUDA 13 (sm_121a, Grace ARMv9 aarch64)

# Runtime + build config (shell env / make CLI args take precedence)
-include .env.local
-include .env
-include .env.example

CXX      ?= g++
NVCC     ?= $(shell command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
ARCH     ?= sm_121a

BUILD_DIR := build
SRC_DIR   := src
TEST_DIR  := tests

CXXFLAGS  := -std=c++17 -O3 -Wall -Wextra -pthread -I$(SRC_DIR)
LDFLAGS   := -pthread

# Opt-in so the default build stays self-contained.
ifeq ($(IMAGE_CODECS),1)
    IMAGE_FLAGS := -DCHONK_IMAGE_CODECS $(shell pkg-config --cflags libwebp libheif)
    IMAGE_LIBS  := $(shell pkg-config --libs libwebp libheif)
endif

# CUDA build modes:
#   Default (EXACT=0): IEEE-accurate Blackwell sm_121a (-O3, hardware fmaf, NO --use_fast_math
#                      so tanhf in clamped_relu2 stays exact on GB10!)
#   EXACT=1:           strict non-FMA verification mode (--fmad=false)
EXACT ?= 0

ARCH_NUM    := $(patsubst sm_%,%,$(ARCH))
CUDA_INC    ?= $(abspath $(dir $(NVCC))/../include)
NVCC_COMMON := -gencode arch=compute_$(ARCH_NUM),code=$(ARCH) -O3 -std=c++17 -I$(SRC_DIR) -Xcompiler -Wall,-Wextra,-pthread -Xcompiler -isystem,$(CUDA_INC)
NVCC_FAST   := $(NVCC_COMMON)
NVCC_EXACT  := $(NVCC_COMMON) -DCHONK_EXACT_MATH=1 --fmad=false

ifeq ($(EXACT),1)
    NVCCFLAGS := $(NVCC_EXACT)
else
    NVCCFLAGS := $(NVCC_FAST)
endif

CORE_SRCS   := $(SRC_DIR)/safetensors.cpp
HOST_SRCS   := $(SRC_DIR)/tekken.cpp $(SRC_DIR)/http_server.cpp $(SRC_DIR)/scheduler.cpp
CORE_HDRS   := $(SRC_DIR)/json_min.hpp $(SRC_DIR)/config.hpp $(SRC_DIR)/safetensors.hpp \
               $(SRC_DIR)/think_guard.hpp $(SRC_DIR)/tool_name_guard.hpp $(SRC_DIR)/scheduler.hpp $(SRC_DIR)/vision.hpp \
               $(SRC_DIR)/prefix_plan.hpp $(SRC_DIR)/kv_budget.hpp $(SRC_DIR)/draft_context.hpp \
               $(SRC_DIR)/image_decode.hpp $(SRC_DIR)/suffix_automaton.hpp \
               $(SRC_DIR)/vmm_slab.hpp $(SRC_DIR)/kv_disk_store.hpp $(SRC_DIR)/cpu_affinity.hpp \
               $(SRC_DIR)/env_utils.hpp $(SRC_DIR)/content_hint.hpp $(SRC_DIR)/mxfp8_chunk.hpp \
               $(SRC_DIR)/prefill_chunk.hpp $(SRC_DIR)/batched_suffix.hpp \
               $(SRC_DIR)/scratch_policy.hpp $(SRC_DIR)/scratch_vram_budget.hpp $(SRC_DIR)/mtp_adaptive.hpp $(SRC_DIR)/zh_tw_tables.hpp \
               $(SRC_DIR)/stop_sequences.hpp $(SRC_DIR)/hybrid_radix_cache.hpp \
               $(SRC_DIR)/dflash_batch_state.hpp $(SRC_DIR)/graph_cache_state.hpp $(SRC_DIR)/vision_positions_policy.hpp
KERNEL_HDRS := $(SRC_DIR)/kernels_mxfp4.cuh $(SRC_DIR)/kernels_int4.cuh $(SRC_DIR)/kernels_fp8.cuh \
               $(SRC_DIR)/kernels_gdp.cuh $(SRC_DIR)/kernels_dsa.cuh $(SRC_DIR)/kernels_misc.cuh \
               $(SRC_DIR)/kernels_sm121_prefill.cuh $(SRC_DIR)/prefill_fp8.cuh $(SRC_DIR)/prefill_nvfp4.cuh \
               $(SRC_DIR)/prefill_mxfp8.cuh \
               $(SRC_DIR)/kernels_mxfp4_w25.cuh $(SRC_DIR)/kernels_moe_adaptive.cuh \
               $(SRC_DIR)/kernels_q3nl_linear.cuh $(SRC_DIR)/kernels_dflash2.cuh \
               $(SRC_DIR)/kernels_sparse_w2.cuh $(SRC_DIR)/kernels_nvfp4_wht16.cuh \
               $(SRC_DIR)/kernels_pdl_gdp_v8.cuh $(SRC_DIR)/kernels_prefill_v8.cuh \
               $(SRC_DIR)/kernels_spectral_w1_v9.cuh $(SRC_DIR)/kernels_peagle3_v9.cuh \
               $(SRC_DIR)/kernels_bitplane_w1_v10.cuh $(SRC_DIR)/kernels_silicon_v10.cuh \
               $(SRC_DIR)/kernels_moe_v10_fast.cuh $(SRC_DIR)/kernels_gdp_proj_v10.cuh \
               $(SRC_DIR)/kernels_tree_dosa_v10.cuh $(SRC_DIR)/kernels_dflash_dspark_v10.cuh \
               $(SRC_DIR)/v10_qtip_eora_format.hpp $(SRC_DIR)/kernels_qtip_eora_w1_v10.cuh \
               $(SRC_DIR)/v11_fitq_eora_format.hpp $(SRC_DIR)/kernels_fitq_eora_v11.cuh \
               $(SRC_DIR)/kernels_tree_seeds_v12.cuh \
               $(SRC_DIR)/kernels_moe_v13_mxfp4.cuh $(SRC_DIR)/kernels_dflash_verify_v13.cuh

.PHONY: all host cuda bench engine spark-cu test_host test_loader test_tekken test_http_server test_scheduler \
        test_spec_tree test_suffix_automaton test_scratch_policy test_scratch_vram_budget test_json_min test_think_guard test_tool_name_guard test_stop_sequences test_sparse_w2 test_nvfp4_wht16 test_gdp_v8 test_prefill_v8 \
        test_topk_equiv test_v107_wr_race test_router_bias_fix test_v11_env_chunk test_affq4_lm_head test_v11_prefill_wave2c test_v11_prefill_12k test_v11_prefill_125k test_v11_tree_dflash_dosa test_v11_entropy_k16 test_v11_decode_b16 test_v11_fitq_hmma_m16 test_v11_fitq_races test_draft_context test_batched_suffix test_mtp_adaptive bench_indexer test_gemv_bf16_m32 test_c32_lm_moe \
        test_v12_evict test_v12_prefix_plan test_v12_sam_tree test_hybrid_radix_cache \
        test_dflash_batch_state test_dflash2_head_dim test_batch_mtp_ext test_vision_host test_vision_positions test_v13_mxfp4_moe clean

all: engine

host: $(BUILD_DIR)/test_loader $(BUILD_DIR)/test_tekken $(BUILD_DIR)/test_http_server $(BUILD_DIR)/test_scheduler $(BUILD_DIR)/test_suffix_automaton $(BUILD_DIR)/test_scratch_policy $(BUILD_DIR)/test_scratch_vram_budget $(BUILD_DIR)/test_json_min $(BUILD_DIR)/test_think_guard $(BUILD_DIR)/test_tool_name_guard $(BUILD_DIR)/test_stop_sequences $(BUILD_DIR)/test_mtp_adaptive $(BUILD_DIR)/test_v11_env_chunk $(BUILD_DIR)/test_prefix_plan $(BUILD_DIR)/test_kv_headroom $(BUILD_DIR)/test_draft_context $(BUILD_DIR)/test_batched_suffix $(BUILD_DIR)/test_v12_evict $(BUILD_DIR)/test_v12_prefix_plan $(BUILD_DIR)/test_v12_sam_tree $(BUILD_DIR)/test_hybrid_radix_cache $(BUILD_DIR)/test_dflash_batch_state $(BUILD_DIR)/test_vision_host $(BUILD_DIR)/test_vision_positions

cuda: bench engine

bench: $(BUILD_DIR)/bench_mxfp4_fp8 $(BUILD_DIR)/bench_mxfp4_fp8_exact

engine: $(BUILD_DIR)/spark-cu
spark-cu: $(BUILD_DIR)/spark-cu
test_loader: $(BUILD_DIR)/test_loader
test_tekken: $(BUILD_DIR)/test_tekken
test_http_server: $(BUILD_DIR)/test_http_server
test_spec_tree: $(BUILD_DIR)/test_spec_tree
test_suffix_automaton: $(BUILD_DIR)/test_suffix_automaton
test_sparse_w2: $(BUILD_DIR)/test_sparse_w2
test_nvfp4_wht16: $(BUILD_DIR)/test_nvfp4_wht16
test_gdp_v8: $(BUILD_DIR)/test_gdp_v8
test_prefill_v8: $(BUILD_DIR)/test_prefill_v8
test_prefix_plan: $(BUILD_DIR)/test_prefix_plan
	./$(BUILD_DIR)/test_prefix_plan
test_scheduler: $(BUILD_DIR)/test_scheduler
test_kv_headroom: $(BUILD_DIR)/test_kv_headroom
	./$(BUILD_DIR)/test_kv_headroom
test_v107_wr_race: $(BUILD_DIR)/test_v107_wr_race
test_router_bias_fix: $(BUILD_DIR)/test_router_bias_fix
test_affq4_lm_head: $(BUILD_DIR)/test_affq4_lm_head
test_v11_prefill_wave2c: $(BUILD_DIR)/test_v11_prefill_wave2c
test_v11_prefill_12k: $(BUILD_DIR)/test_v11_prefill_12k
test_v11_prefill_125k: $(BUILD_DIR)/test_v11_prefill_125k
test_v11_tree_dflash_dosa: $(BUILD_DIR)/test_v11_tree_dflash_dosa
test_v11_entropy_k16: $(BUILD_DIR)/test_v11_entropy_k16
test_v11_decode_b16: $(BUILD_DIR)/test_v11_decode_b16
test_v11_fitq_hmma_m16: $(BUILD_DIR)/test_v11_fitq_hmma_m16
test_v11_fitq_races: $(BUILD_DIR)/test_v11_fitq_races
test_draft_context: $(BUILD_DIR)/test_draft_context
	./$(BUILD_DIR)/test_draft_context
test_batched_suffix: $(BUILD_DIR)/test_batched_suffix
	./$(BUILD_DIR)/test_batched_suffix
test_mtp_adaptive: $(BUILD_DIR)/test_mtp_adaptive
	./$(BUILD_DIR)/test_mtp_adaptive
test_v11_env_chunk: $(BUILD_DIR)/test_v11_env_chunk
	./$(BUILD_DIR)/test_v11_env_chunk
test_v12_evict: $(BUILD_DIR)/test_v12_evict
	./$(BUILD_DIR)/test_v12_evict
test_v12_prefix_plan: $(BUILD_DIR)/test_v12_prefix_plan
	./$(BUILD_DIR)/test_v12_prefix_plan
test_v12_sam_tree: $(BUILD_DIR)/test_v12_sam_tree
	./$(BUILD_DIR)/test_v12_sam_tree
test_hybrid_radix_cache: $(BUILD_DIR)/test_hybrid_radix_cache
	./$(BUILD_DIR)/test_hybrid_radix_cache
test_dflash_batch_state: $(BUILD_DIR)/test_dflash_batch_state
	./$(BUILD_DIR)/test_dflash_batch_state
test_dflash2_head_dim: $(BUILD_DIR)/test_dflash2_head_dim
	./$(BUILD_DIR)/test_dflash2_head_dim
test_batch_mtp_ext: $(BUILD_DIR)/test_batch_mtp_ext
	./$(BUILD_DIR)/test_batch_mtp_ext
test_gemv_bf16_m32: $(BUILD_DIR)/test_gemv_bf16_m32
test_c32_lm_moe: $(BUILD_DIR)/test_c32_lm_moe
test_v13_mxfp4_moe: $(BUILD_DIR)/test_v13_mxfp4_moe
	./$(BUILD_DIR)/test_v13_mxfp4_moe
test_scratch_policy: $(BUILD_DIR)/test_scratch_policy
test_vision_positions: $(BUILD_DIR)/test_vision_positions
	./$(BUILD_DIR)/test_vision_positions
test_json_min: $(BUILD_DIR)/test_json_min
	./$(BUILD_DIR)/test_json_min
test_think_guard: $(BUILD_DIR)/test_think_guard
	./$(BUILD_DIR)/test_think_guard
test_tool_name_guard: $(BUILD_DIR)/test_tool_name_guard
	./$(BUILD_DIR)/test_tool_name_guard
test_stop_sequences: $(BUILD_DIR)/test_stop_sequences
	./$(BUILD_DIR)/test_stop_sequences

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/test_loader: $(TEST_DIR)/test_loader.cpp $(CORE_SRCS) $(CORE_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(TEST_DIR)/test_loader.cpp $(CORE_SRCS) $(LDFLAGS) -o $@

$(BUILD_DIR)/test_tekken: $(TEST_DIR)/test_tekken.cpp $(SRC_DIR)/tekken.cpp $(SRC_DIR)/tekken.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(TEST_DIR)/test_tekken.cpp $(SRC_DIR)/tekken.cpp $(LDFLAGS) -o $@

$(BUILD_DIR)/test_http_server: $(TEST_DIR)/test_http_server.cpp $(SRC_DIR)/http_server.cpp $(SRC_DIR)/http_server.hpp $(SRC_DIR)/tool_name_guard.hpp $(SRC_DIR)/stop_sequences.hpp $(SRC_DIR)/tekken.cpp $(SRC_DIR)/tekken.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(TEST_DIR)/test_http_server.cpp $(SRC_DIR)/http_server.cpp $(SRC_DIR)/tekken.cpp $(LDFLAGS) -o $@

$(BUILD_DIR)/test_prefix_plan: $(TEST_DIR)/test_prefix_plan.cpp $(SRC_DIR)/prefix_plan.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(TEST_DIR)/test_prefix_plan.cpp $(LDFLAGS) -o $@

$(BUILD_DIR)/test_scheduler: $(TEST_DIR)/test_scheduler.cpp $(SRC_DIR)/scheduler.cpp $(SRC_DIR)/scheduler.hpp $(SRC_DIR)/prefill_chunk.hpp $(SRC_DIR)/think_guard.hpp $(SRC_DIR)/http_server.cpp $(SRC_DIR)/http_server.hpp $(SRC_DIR)/tool_name_guard.hpp $(SRC_DIR)/stop_sequences.hpp $(SRC_DIR)/tekken.cpp $(SRC_DIR)/tekken.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(TEST_DIR)/test_scheduler.cpp $(SRC_DIR)/scheduler.cpp $(SRC_DIR)/http_server.cpp $(SRC_DIR)/tekken.cpp $(LDFLAGS) -o $@

$(BUILD_DIR)/test_kv_headroom: $(TEST_DIR)/test_kv_headroom.cpp $(SRC_DIR)/kv_budget.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(TEST_DIR)/test_kv_headroom.cpp $(LDFLAGS) -o $@

$(BUILD_DIR)/test_draft_context: $(TEST_DIR)/test_draft_context.cpp $(SRC_DIR)/draft_context.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(TEST_DIR)/test_draft_context.cpp $(LDFLAGS) -o $@

$(BUILD_DIR)/test_batched_suffix: $(TEST_DIR)/test_batched_suffix.cpp $(SRC_DIR)/batched_suffix.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(TEST_DIR)/test_batched_suffix.cpp $(LDFLAGS) -o $@

$(BUILD_DIR)/test_mtp_adaptive: $(TEST_DIR)/test_mtp_adaptive.cpp $(SRC_DIR)/mtp_adaptive.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(TEST_DIR)/test_mtp_adaptive.cpp $(LDFLAGS) -o $@

$(BUILD_DIR)/test_v11_env_chunk: $(TEST_DIR)/test_v11_env_chunk.cpp $(SRC_DIR)/env_utils.hpp $(SRC_DIR)/mxfp8_chunk.hpp $(SRC_DIR)/content_hint.hpp $(SRC_DIR)/prefill_chunk.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(TEST_DIR)/test_v11_env_chunk.cpp $(LDFLAGS) -o $@

$(BUILD_DIR)/test_v12_evict: $(TEST_DIR)/test_v12_evict.cpp $(SRC_DIR)/mtp_adaptive.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(TEST_DIR)/test_v12_evict.cpp $(LDFLAGS) -o $@

$(BUILD_DIR)/test_v12_prefix_plan: $(TEST_DIR)/test_v12_prefix_plan.cpp $(SRC_DIR)/prefix_plan.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(TEST_DIR)/test_v12_prefix_plan.cpp $(LDFLAGS) -o $@

$(BUILD_DIR)/test_v12_sam_tree: $(TEST_DIR)/test_v12_sam_tree.cpp $(SRC_DIR)/suffix_automaton.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(TEST_DIR)/test_v12_sam_tree.cpp $(LDFLAGS) -o $@

$(BUILD_DIR)/test_hybrid_radix_cache: $(TEST_DIR)/test_hybrid_radix_cache.cpp $(SRC_DIR)/hybrid_radix_cache.hpp $(SRC_DIR)/kv_disk_store.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(TEST_DIR)/test_hybrid_radix_cache.cpp $(LDFLAGS) -o $@

$(BUILD_DIR)/test_dflash_batch_state: $(TEST_DIR)/test_dflash_batch_state.cpp $(SRC_DIR)/dflash_batch_state.hpp $(SRC_DIR)/graph_cache_state.hpp $(SRC_DIR)/mtp_adaptive.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(TEST_DIR)/test_dflash_batch_state.cpp $(LDFLAGS) -o $@

$(BUILD_DIR)/test_dflash2_head_dim: $(TEST_DIR)/test_dflash2_head_dim.cu $(SRC_DIR)/kernels_dflash2.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD_DIR)/test_batch_mtp_ext: $(TEST_DIR)/test_batch_mtp_ext.cu $(SRC_DIR)/kernels_misc.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD_DIR)/test_scratch_policy: $(TEST_DIR)/test_scratch_policy.cpp $(SRC_DIR)/scratch_policy.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(TEST_DIR)/test_scratch_policy.cpp $(LDFLAGS) -o $@

$(BUILD_DIR)/test_scratch_vram_budget: $(TEST_DIR)/test_scratch_vram_budget.cpp $(SRC_DIR)/scratch_vram_budget.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(TEST_DIR)/test_scratch_vram_budget.cpp $(LDFLAGS) -o $@

$(BUILD_DIR)/test_vision_positions: $(TEST_DIR)/test_vision_positions.cpp $(SRC_DIR)/vision_positions_policy.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(TEST_DIR)/test_vision_positions.cpp $(LDFLAGS) -o $@

test_scratch_vram_budget: $(BUILD_DIR)/test_scratch_vram_budget

$(BUILD_DIR)/test_json_min: $(TEST_DIR)/test_json_min.cpp $(SRC_DIR)/json_min.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(TEST_DIR)/test_json_min.cpp $(LDFLAGS) -o $@

$(BUILD_DIR)/test_think_guard: $(TEST_DIR)/test_think_guard.cpp $(SRC_DIR)/think_guard.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(TEST_DIR)/test_think_guard.cpp $(LDFLAGS) -o $@

$(BUILD_DIR)/test_tool_name_guard: $(TEST_DIR)/test_tool_name_guard.cpp $(SRC_DIR)/tool_name_guard.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(TEST_DIR)/test_tool_name_guard.cpp $(LDFLAGS) -o $@

$(BUILD_DIR)/test_stop_sequences: $(TEST_DIR)/test_stop_sequences.cpp $(SRC_DIR)/stop_sequences.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(TEST_DIR)/test_stop_sequences.cpp $(LDFLAGS) -o $@

$(BUILD_DIR)/test_vision_host: $(TEST_DIR)/test_vision_host.cpp $(SRC_DIR)/image_decode.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(IMAGE_FLAGS) $(TEST_DIR)/test_vision_host.cpp $(LDFLAGS) $(IMAGE_LIBS) -o $@

TEKKEN_JSON ?= $(firstword $(wildcard ../meta/tekken.json) $(wildcard models/NemoChonk-Nano-95B-A7B-Preview/tekken.json))

test_host: $(BUILD_DIR)/test_loader $(BUILD_DIR)/test_tekken $(BUILD_DIR)/test_http_server $(BUILD_DIR)/test_scheduler $(BUILD_DIR)/test_suffix_automaton $(BUILD_DIR)/test_prefix_plan $(BUILD_DIR)/test_kv_headroom $(BUILD_DIR)/test_draft_context $(BUILD_DIR)/test_batched_suffix $(BUILD_DIR)/test_mtp_adaptive $(BUILD_DIR)/test_v11_env_chunk $(BUILD_DIR)/test_scratch_policy $(BUILD_DIR)/test_scratch_vram_budget $(BUILD_DIR)/test_json_min $(BUILD_DIR)/test_think_guard $(BUILD_DIR)/test_tool_name_guard $(BUILD_DIR)/test_stop_sequences $(BUILD_DIR)/test_v12_evict $(BUILD_DIR)/test_v12_prefix_plan $(BUILD_DIR)/test_v12_sam_tree $(BUILD_DIR)/test_hybrid_radix_cache $(BUILD_DIR)/test_dflash_batch_state $(BUILD_DIR)/test_vision_host $(BUILD_DIR)/test_vision_positions
	./$(BUILD_DIR)/test_loader
	./$(BUILD_DIR)/test_suffix_automaton
	./$(BUILD_DIR)/test_prefix_plan
	./$(BUILD_DIR)/test_kv_headroom
	./$(BUILD_DIR)/test_draft_context
	./$(BUILD_DIR)/test_batched_suffix
	./$(BUILD_DIR)/test_mtp_adaptive
	./$(BUILD_DIR)/test_v11_env_chunk
	./$(BUILD_DIR)/test_scratch_policy
	./$(BUILD_DIR)/test_scratch_vram_budget
	./$(BUILD_DIR)/test_json_min
	./$(BUILD_DIR)/test_think_guard
	./$(BUILD_DIR)/test_tool_name_guard
	./$(BUILD_DIR)/test_stop_sequences
	./$(BUILD_DIR)/test_vision_host
	./$(BUILD_DIR)/test_v12_evict
	./$(BUILD_DIR)/test_v12_prefix_plan
	./$(BUILD_DIR)/test_v12_sam_tree
	./$(BUILD_DIR)/test_hybrid_radix_cache
	./$(BUILD_DIR)/test_dflash_batch_state
	./$(BUILD_DIR)/test_vision_positions
	@if [ -n "$(TEKKEN_JSON)" ] && [ -f "$(TEKKEN_JSON)" ]; then \
	  ./$(BUILD_DIR)/test_tekken "$(TEKKEN_JSON)" && \
	  ./$(BUILD_DIR)/test_http_server "$(TEKKEN_JSON)" && \
	  ./$(BUILD_DIR)/test_scheduler "$(TEKKEN_JSON)"; \
	else \
	  echo "SKIP tokenizer tests: set TEKKEN_JSON=/path/to/tekken.json (default ../meta/tekken.json)"; \
	fi

$(BUILD_DIR)/bench_mxfp4_fp8: $(TEST_DIR)/bench_mxfp4_fp8.cu $(KERNEL_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD_DIR)/bench_mxfp4_fp8_exact: $(TEST_DIR)/bench_mxfp4_fp8.cu $(KERNEL_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_EXACT) $< -o $@

# Incremental engine build: one object per source, linked at the end (so -j can
# compile the sources in parallel and a small edit rebuilds one object only).
ENGINE_HOST_OBJS := $(patsubst $(SRC_DIR)/%.cpp,$(BUILD_DIR)/eng_%.o,$(CORE_SRCS) $(HOST_SRCS))
ENGINE_CUDA_OBJS := $(BUILD_DIR)/eng_model.o $(BUILD_DIR)/eng_vision.o $(BUILD_DIR)/eng_main.o
ENGINE_COMMON_HDRS := $(SRC_DIR)/model.hpp $(SRC_DIR)/tekken.hpp $(SRC_DIR)/http_server.hpp $(CORE_HDRS)
# Parallelize nvcc backend optimization phases for the large CUDA engine TUs
# (model.cu dominates wall time on a single target architecture).
# NVCC_SPLIT_JOBS is the per-process thread cap passed to --split-compile:
#   empty (default) = flag omitted (zero ptxas local-memory spills, maximum performance),
#   0 = one thread per CPU (fast dev builds, ~4x faster compile), N = cap at N.
# WARNING: CUDA 13.0 `--split-compile=0` can cause severe ptxas register spills
# (up to 872 B/thread in k_gdp_wy_cluster2_fp8_t32_v12, costing -1,268 tok/s prefill!).
# Keep empty for release/benchmark builds; opt in with `make NVCC_SPLIT_JOBS=0 spark-cu`.
NVCC_SPLIT_JOBS ?=
NVCC_ENGINE := $(NVCCFLAGS) $(if $(NVCC_SPLIT_JOBS),--split-compile=$(NVCC_SPLIT_JOBS))

$(BUILD_DIR)/spark-cu: $(ENGINE_HOST_OBJS) $(ENGINE_CUDA_OBJS)
	$(NVCC) $(NVCCFLAGS) $(IMAGE_FLAGS) $(ENGINE_HOST_OBJS) $(ENGINE_CUDA_OBJS) -lcublas -lcublasLt $(IMAGE_LIBS) -o $@

$(BUILD_DIR)/eng_%.o: $(SRC_DIR)/%.cpp $(CORE_HDRS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -isystem $(CUDA_INC) $(IMAGE_FLAGS) -c $< -o $@

$(BUILD_DIR)/eng_model.o: $(SRC_DIR)/model.cu $(ENGINE_COMMON_HDRS) $(KERNEL_HDRS) $(SRC_DIR)/safetensors_cuda.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCC_ENGINE) $(IMAGE_FLAGS) -c $< -o $@

$(BUILD_DIR)/eng_vision.o: $(SRC_DIR)/vision.cu $(ENGINE_COMMON_HDRS) $(KERNEL_HDRS) $(SRC_DIR)/safetensors_cuda.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCC_ENGINE) $(IMAGE_FLAGS) -c $< -o $@

$(BUILD_DIR)/eng_main.o: $(SRC_DIR)/main.cpp $(ENGINE_COMMON_HDRS) $(KERNEL_HDRS) $(SRC_DIR)/safetensors_cuda.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCC_ENGINE) $(IMAGE_FLAGS) -c $< -o $@

.PHONY: test_vision_host
test_vision_host: | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(IMAGE_FLAGS) $(TEST_DIR)/test_vision_host.cpp $(IMAGE_LIBS) -o $(BUILD_DIR)/test_vision_host
	./$(BUILD_DIR)/test_vision_host

$(BUILD_DIR)/bench_prefill_v2: $(TEST_DIR)/bench_prefill_v2.cu $(KERNEL_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -lcublas -lcublasLt -o $@

$(BUILD_DIR)/test_spec_tree: $(TEST_DIR)/test_spec_tree.cu $(KERNEL_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD_DIR)/test_suffix_automaton: $(TEST_DIR)/test_suffix_automaton.cpp $(SRC_DIR)/suffix_automaton.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< $(LDFLAGS) -o $@

$(BUILD_DIR)/test_sparse_w2: $(TEST_DIR)/test_sparse_w2.cu $(KERNEL_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD_DIR)/test_nvfp4_wht16: $(TEST_DIR)/test_nvfp4_wht16.cu $(KERNEL_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD_DIR)/test_gdp_v8: $(TEST_DIR)/test_gdp_v8.cu $(KERNEL_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD_DIR)/test_prefill_v8: $(TEST_DIR)/test_prefill_v8.cu $(KERNEL_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -lcublas -o $@

test_topk_equiv: $(BUILD_DIR)/test_topk_equiv
	./$(BUILD_DIR)/test_topk_equiv

bench_indexer: $(BUILD_DIR)/bench_indexer
	./$(BUILD_DIR)/bench_indexer

$(BUILD_DIR)/bench_indexer: $(TEST_DIR)/bench_indexer.cu $(KERNEL_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD_DIR)/test_topk_equiv: $(TEST_DIR)/test_topk_equiv.cu $(KERNEL_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD_DIR)/test_v107_wr_race: $(TEST_DIR)/test_v107_wr_race.cu $(KERNEL_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD_DIR)/test_affq4_lm_head: $(TEST_DIR)/test_affq4_lm_head.cu $(KERNEL_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD_DIR)/test_v11_prefill_wave2c: $(TEST_DIR)/test_v11_prefill_wave2c.cu $(KERNEL_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD_DIR)/test_v11_prefill_12k: $(TEST_DIR)/test_v11_prefill_12k.cu $(KERNEL_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -lcublas -lcublasLt -o $@

$(BUILD_DIR)/test_v11_prefill_125k: $(TEST_DIR)/test_v11_prefill_125k.cu $(KERNEL_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -lcublas -lcublasLt -o $@

$(BUILD_DIR)/test_v11_tree_dflash_dosa: $(TEST_DIR)/test_v11_tree_dflash_dosa.cu $(KERNEL_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD_DIR)/test_v11_entropy_k16: $(TEST_DIR)/test_v11_entropy_k16.cu $(KERNEL_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD_DIR)/test_v11_decode_b16: $(TEST_DIR)/test_v11_decode_b16.cu $(KERNEL_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD_DIR)/test_v11_fitq_hmma_m16: $(TEST_DIR)/test_v11_fitq_hmma_m16.cu $(KERNEL_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD_DIR)/test_v11_fitq_races: $(TEST_DIR)/test_v11_fitq_races.cu $(KERNEL_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD_DIR)/test_gemv_bf16_m32: $(TEST_DIR)/test_gemv_bf16_m32.cu $(KERNEL_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD_DIR)/test_router_bias_fix: $(TEST_DIR)/test_router_bias_fix.cu $(KERNEL_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD_DIR)/test_c32_lm_moe: $(TEST_DIR)/test_c32_lm_moe.cu $(KERNEL_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD_DIR)/test_v13_mxfp4_moe: $(TEST_DIR)/test_v13_mxfp4_moe.cu $(KERNEL_HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

clean:
	rm -rf $(BUILD_DIR)
