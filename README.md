# spark.cu

![spark.cu v10 — Bare-Metal CUDA 13 Inference Engine for NVIDIA DGX Spark](assets/benchmark_card.png)

**Bare-Metal C++17 / CUDA 13 LLM Inference Engine Engineered for NVIDIA DGX Spark (`GB10 sm_121a`)**

No Python. No PyTorch. No Docker. No vLLM. One static CUDA 13 binary (`build/spark-cu`) built from scratch to saturate GB10's `273 GB/s` unified LPDDR5X memory bus and Blackwell `sm_121a` `W4A4` NVFP4/MXFP4 Tensor Cores.

**Flagship Architecture (`v10.0`):** **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`, 95B total / 6.7B active, Pixtral Vision, 1M context)** — hitting **`131.1 tok/s`** strict exact `k=10` native 4-bit lossless (`0.0089 KL`, `100.0%` Top-5), **`137.6 tok/s`** recommended `v10-crown` native 4-bit (`0.0100 KL`, **`79.47%` across 962 hard problems — `-0.13 pp` vs Native BF16**), **`144.1 tok/s`** `v10-turbo` (**`80.64%` 962-problem certified — beating Native BF16!**), **`373.8 tok/s` at C32**, and **`8,045 tok/s` Cold 8K / `5.5 ms` Warm 8K** on a single desktop DGX Spark.

### What's New in `spark.cu v10.0` (3 Clean Certified Presets)
- **`v10-crown` *(Recommended Daily Default · Native 4-Bit · 0 Extra Quant Files)*:** **`137.6 tok/s` C1 median** (`math 176.2`, `html 160.1`, `format 155.2`, `prose 139.2`, `sql 137.7`, `coding 137.6`, `reasoning 132.1`) | **`0.0100 KL` (`100.0%` Top-5)** | **962-problem certified `79.47%`** (`65.0%` LCB exact tie, `94.5%` HumanEval, `80.6%` MMLU-Pro, `77.8%` GPQA-D — **`-0.13 pp` vs Native BF16!**) | **`7/7` Production Parity**.
- **`v10-lossless` *(Strict Exact `k=10` Native 4-Bit · 0 Extra Quant Files)*:** **`131.1 tok/s` C1 median** (`format 169.9`, `math 153.7`, `html 148.6`, `coding 136.6`, `sql 134.5`) | **`0.0089 KL` (`100.0%` Top-5)** — cleaner than `v9` (`0.0093`) and `+14.3 tok/s` faster | **`288.4` C16 · `373.8` C32** | **`7/7` Parity**.
- **`v10-turbo` *(Max Speed + 962-Problem Certified · `10.31 GiB` W1 Pack)*:** **`144.1 tok/s` C1 median** (`math 168.0`, `html 164.5`, `format 157.6`, `json 155.8`, `prose 144.2`, `coding 144.1`) | **`103.2 tok/s` Code 512t** · **`89.6 tok/s` `T=1.0` Prose** | **`292.0` C16 · `373.5` C32** | **962-problem certified `79.12%` exact / `80.64%` adaptive (`81.82%` GPQA-D, `95.73%` HumanEval ATH — beating Native BF16+MXFP4 `79.60%`!)**.
- **Bijective MXFP4 Bit-Plane `W1` (`-41.7%` W1 DRAM, `0.0089 KL`, 0 Extra Files):** Exploits ReLU²'s ~85% MoE sparsity by splitting native MXFP4 `W1` into exponent + upper/lower bit-planes and skipping lower bits for provably-dead neurons (`-3.19 ms` across 28 MoE layers, `0 B` register spill).
- **100K-Trace `K=7` HASS EAGLE-3 + 3-Tier `FR-Spec 32K` + Renewal-Reward Morph (`0.0000` Trunk KL):** New `209 MB` 3-tap drafter (`eagle3_v10_crown.safetensors`, trained on **100,000 real trajectories = 51.15M tokens**, `WHT16-NVFP4` QAT, `E[L]@K7 = 3.299`), paired with a UTF-8-safe 3-tier `FR-Spec 32K` shortlist + `DynOOV-64` and zero-sync CUDA 13 Renewal-Reward switching between Tree-5, Chain-4, and Chain-6.
- **Full Silicon, Prefill & Concurrency Overhaul (`0` IMAs across 1,925 `C=16` Requests):** Single-read `M=32` FP8 Tensor Core GEMMs (`2.02×` faster), hardware FP16 GDP state across all 32 slots, **`0.00 ms` in-flight mid-chunk prefix snapshots** (`5.5 ms` exact / `150.8 ms` changed-tail Warm 8K, `8,045` Cold 8K kernel / `7,256` HTTP E2E), **`DoSA++`** pruning `93.7%` of pages at long context, `519–587 ms` FP8 Pixtral Vision, and `0`-UAF static GPU batch commit tables.

---

## Verified Speed Scoreboard on 1× DGX Spark (`GB10 sm_121a`, `273 GB/s`)

All numbers measured end-to-end over live HTTP/SSE on a single DGX Spark (`128 GB` unified memory, CUDA 13.0) using the standardized **Tech2Wild 10-category mix** (`temp=0.0`, `reasoning_effort=low`, `max_tokens=600`) and **SparkDash C1–C32 / Cold & Warm 8K** (`benchmarks/eval_suite.py`).

| Engine / Profile | Tech2Wild C1 Median | C8 Agg | C16 Agg | C32 Agg | Cold 8K Prefill | Warm 8K Cache | Extra Quant Files | Vision + Parity |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Stock vLLM | `29.0 tok/s` | — | — | — | — | — | None | vLLM |
| TensorFold (MXFP4) | `61.2 tok/s` | `142.8` | — | — | — | — | None | TensorFold |
| Tech2Wild E32 (vLLM) | `71.9 tok/s` | — | — | — | `3,208` | — | None | vLLM |
| `spark.cu v9-lossless` *(prev)* | `116.8 tok/s` | `179.9` | `276.0` | `351.7` | `8,045` | `5.5 ms` | `63 MiB` Spectral | 7/7 + Vision |
| **`spark.cu v10-lossless`** *(Exact `k=10`)* | **`131.1 tok/s`** | **`196.3`** | **`288.4`** | **`373.8`** | **`8,045`** *(7,256 E2E)* | **`5.5 ms`** / `151 ms` tail | **None (`0 B`)** | **7/7 + `519 ms` Vision** |
| **`spark.cu v10-crown`** *(DEFAULT · Native 4-Bit)* | **`137.6 tok/s`** | **`196.3`** | **`288.4`** | **`373.8`** | **`8,045`** *(7,256 E2E)* | **`5.5 ms`** / `151 ms` tail | **None (`0 B`)** | **7/7 + `587 ms` Vision** |
| **`spark.cu v10-turbo`** *(QTIP-2b+EoRA W1)* | **`144.1 tok/s`** | **`197.6`** | **`292.0`** | **`373.5`** | **`7,109`** E2E | **`5.5 ms`** / `190 ms` tail | `10.31 GiB` W1 pack | **7/7 + `523 ms` Vision** |

### Per-Category C1 Breakdown (Tech2Wild 10-Category Mix, `temp=0`, `effort=low`)

| Category | Tech2Wild E32 (vLLM) | `v9-lossless` *(prev)* | **`v10-lossless`** *(Exact `k=10`)* | **`v10-crown`** *(Default 4-Bit)* | **`v10-turbo`** *(962-Cert)* | `v10-turbo` vs E32 |
|---|---:|---:|---:|---:|---:|---:|
| `math` | `73.6` | `151.7` | `153.7` | **`176.2`** | **`168.0`** | **+128.3%** |
| `html` | `73.7` | `124.7` | `148.6` | **`160.1`** | **`164.5`** | **+123.2%** |
| `format` | `74.6` | `132.5` | **`169.9`** | `155.2` | `157.6` | **+111.3%** |
| `json` | `75.6` | `118.1` | `127.4` | `123.1` | **`155.8`** | **+106.1%** |
| `prose` | `62.9` | `117.1` | `127.7` | `139.2` | **`144.2`** | **+129.3%** |
| `coding` | `76.1` | `107.2` | `136.6` | `137.6` | **`144.1`** | **+89.4%** |
| `sql` | `65.5` | `104.1` | `134.5` | `137.7` | **`140.4`** | **+114.4%** |
| `reasoning` | `75.9` | `112.3` | `123.2` | `132.1` | **`135.4`** | **+78.4%** |
| `summary` | `69.2` | `116.4` | `118.8` | `120.5` | **`126.8`** | **+83.2%** |
| `narrative` | `53.0` | `95.8` | `103.2` | `106.3` | **`115.5`** | **+117.9%** |
| **MEDIAN** | **`71.9`** | **`116.8`** | **`131.1`** | **`137.6`** | **`144.1`** | **+100.4%** |

---

## Verified Fidelity & 962-Problem Multi-Domain Quality (All 3 `v10.0` Tiers Certified!)

Full 262,144-vocab KL-divergence measured against unmodified **Native `BF16 Non-MoE + MXFP4 top-10`** (FP32 logits), alongside the exact apples-to-apples **962-problem hard suite** (**GPQA-Diamond `n=198`**, **MMLU-Pro `n=500`**, **HumanEval `n=164`**, **LiveCodeBench `n=100`**, `effort=low`, `temp=0.0`, `concurrency=16`, `0` IMAs / `0` crashes across all runs).

| Configuration | Mean KL (262K) | Top-5 Match | GPQA-Diamond (`n=198`) | MMLU-Pro (`n=500`) | HumanEval (`n=164`) | LiveCodeBench (`n=100`) | **4-Bench Avg** | Δ vs Native |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Native Reference (`BF16 + MXFP4 k=10`)** | `0.00000` | `100.00%` | `78.28%` | `81.20%` | `93.90%` | `65.00%` | **`79.60%`** | `0.00 pp` |
| **`v10-lossless`** *(Exact `k=10` Native 4-Bit)* | **`0.00891`** | **`100.00%`** | **`79.29%`** (`157/198`) | `80.20%` (`401/500`) | **`94.51%`** (`155/164`) | `59.00%` (`59/100`) | **`78.25%`** | `-1.35 pp` |
| **`v10-crown`** *(Recommended Native 4-Bit)* | **`0.01003`** | **`100.00%`** | `77.78%` (`154/198`) | **`80.60%`** (`403/500`) | **`94.51%`** (`155/164`) | **`65.00%`** (`65/100`) | **`79.47%`** | **`-0.13 pp`** |
| **`v10-turbo`** *(QTIP-2b+EoRA W1, exact `k=10`)* | `0.0340` | `99.8%` | `77.78%` (`154/198`) | `79.20%` (`396/500`) | **`94.51%`** (`155/164`) | **`65.00%`** (`65/100`) | **`79.12%`** | `-0.48 pp` |
| **`v10-turbo-adaptive`** *(QTIP-2b+EoRA W1)* | `0.0377` | `99.7%` | **`81.82%`** (`162/198`) | `80.00%` (`400/500`) | **`95.73%`** (`157/164`) | **`65.00%`** (`65/100`) | **`80.64%`** | **`+1.04 pp`** |
| *Legacy `v7-turbo` (`2.25 bpw` LDLQ)* | `0.4495` | — | `69.19%` | `77.20%` | `95.73%` | `55.00%` | `74.28%` | `-5.32 pp` |

---

## Quickstart (2 Commands on DGX Spark)

### 1. Build (Zero Python Dependencies — CUDA 13 + `g++`)

```bash
git clone https://github.com/andginja/spark.cu.git
cd spark.cu
make -j
```

> **Note:** On GB10 (`sm_121a`), `Makefile` compiles with `-gencode arch=compute_121a,code=sm_121a` to enable native Blackwell `W4A4` NVFP4/MXFP4 Tensor Core MMA instructions. For RTX PRO 6000 Blackwell (`sm_120a`), pass `make -j ARCH=sm_120a`.

#### DSA Indexer Pipeline (default: certified streaming top-2048)

The DSA indexer now uses the **certified streaming top-2048** pipeline by default: a pilot pass derives a per-query threshold, a compact pass fills a bounded candidate arena, and a certified compact select emits the exact top-k; rows outside the certified band are recomputed and repaired through the proven row selector. The score row is not materialised on the common path.

- `SPARK_LEGACY_INDEXER=1` restores the legacy materialised score-row path.
- `SPARK_SHORTLIST=1` opts the **legacy row path** into the block-bound shortlist selector (it is a no-op while streaming is the default).
- The streaming, fast and compact selectors use 49-81 KiB of static shared memory (the default fast selector is ~61 KiB). With CUDA 13 this requires an architecture-specific `a` target (`sm_90a`, `sm_100a/103a/110a`, `sm_120a`, `sm_121a`); the project's supported builds are the Blackwell `sm_120a` (RTX 50 / RTX PRO) and `sm_121a` (DGX Spark GB10) targets.
- Equivalence and pipeline fault-injection tests: `make test_topk_equiv`; stage microbenchmark: `make bench_indexer`.

### 2. Run

#### Recommended Default — `v10-crown` (`137.6 C1`, `373.8 C32`, `0.010 KL`, `79.47%` 962-Cert, 0 Extra Quant Files)

Download the base checkpoint + `209 MB` 100K-trace `v10` EAGLE-3 drafter:
```bash
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ./models/NemoChonk-Nano-95B-A7B-Preview
hf download andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap \
  eagle3_v10_crown.safetensors --local-dir ./models

MODEL_DIR=./models/NemoChonk-Nano-95B-A7B-Preview \
EAGLE3_FILE=./models/eagle3_v10_crown.safetensors \
  ./scripts/launch.sh v10-crown 8080
```

#### Strict Exact `k=10` Lossless — `v10-lossless` (`131.1 C1`, `373.8 C32`, `0.0089 KL`, `100%` Top-5, 0 Extra Quant Files)
```bash
MODEL_DIR=./models/NemoChonk-Nano-95B-A7B-Preview \
EAGLE3_FILE=./models/eagle3_v10_crown.safetensors \
  ./scripts/launch.sh v10-lossless 8080
```

> **Tip (Lower VRAM Mode):** Pass `SPARK_BITPLANE_INPLACE=1` to pack Bit-Plane W1 in-place (`~55 GiB` VRAM instead of `75.4 GiB`).

#### Max Speed + 962-Problem Certified — `v10-turbo` (`144.1 C1`, `292.0 C16`, `373.5 C32`, `80.64%` Adaptive / `79.12%` Exact)
```bash
hf download andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap \
  eagle3_v10_crown.safetensors v10_turbo_qtip2b_eora16_6lprot.bin --local-dir ./models

MODEL_DIR=./models/NemoChonk-Nano-95B-A7B-Preview \
EAGLE3_FILE=./models/eagle3_v10_crown.safetensors \
QTIP_W1_FILE=./models/v10_turbo_qtip2b_eora16_6lprot.bin \
  ./scripts/launch.sh v10-turbo 8080
```
*(Use `v10-turbo-adaptive` for the `80.64%` 962-problem certified adaptive routing mode.)*

#### Uncensored (`Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked`)
Point `MODEL_DIR` at `NemoChonk-Nano-95B-A7B-Blackfrost-Derisked` with `v10-crown` or `v10-lossless` (and `eagle3_v10_crown.safetensors` or `eagle3_v8_blackfrost_wild10k.safetensors`).

---

## Core Engineering Breakthroughs Inside `spark.cu v10.0`

1. **Bijective MXFP4 Bit-Plane `W1` (`src/kernels_bitplane_w1_v10.cuh`, `src/kernels_moe_v10_fast.cuh`)**
   - Splits native MXFP4 `W1` weights into exponent + high/low bit-planes, mathematically pruning provably-zero ReLU² MoE neurons before fetching lower bits (`-41.7%` W1 DRAM, `-3.19 ms` across 28 MoE layers, **`0.0089 KL`**, `0 B` spills, zero extra files).
2. **100K-Trace `K=7` HASS EAGLE-3 + 3-Tier `FR-Spec 32K` + Zero-Sync Renewal-Reward Morph (`tools/train_eagle3_v10_crown.py`, `src/model.cu`)**
   - `eagle3_v10_crown.safetensors` (`209.48 MiB`, 51.15M tokens, `WHT16-NVFP4` QAT) pushes held-out `E[L]@K7 = 3.299`, paired with a UTF-8-safe 3-tier `FR-Spec 32K` + `DynOOV-64` draft head and CUDA 13 Renewal-Reward switching between Tree-5, Chain-4, and Chain-6 (`0.0000` trunk KL).
3. **Surgical `QTIP-2b + SVD-EoRA r=16` `W1` Engine (`v10-turbo`)**
   - Compresses *only* `W1` on 22 deep MoE layers with a zero-spill 3-instruction `QTIP-2b` trellis + rank-16 `SVD-EoRA` error-correction adapter while keeping 6 sensitive layers and **100% of `W2` in exact native MXFP4** — jumping `v7-turbo`'s `74.28%` up to **`80.64%`** across 962 hard problems at **`144.1 tok/s`**.
4. **Zero-Overhead Concurrency, Prefill & 1M Context (`src/kernels_gdp_proj_v10.cuh`, `src/kernels_prefill_v8.cuh`, `src/kernels_tree_dosa_v10.cuh`)**
   - Single-read `M=32` FP8 Tensor Core GEMMs (`2.02×` faster → **`373.8 tok/s` C32**), hardware FP16 RNE GDP state across all 32 slots, **`0.00 ms` in-flight mid-chunk prefix snapshots** (`5.5 ms` exact / `150.8 ms` changed-tail Warm 8K, `8,045` Cold 8K), **`DoSA++`** pruning `93.7%` of pages at long context, and `0`-UAF static GPU batch commit tables (`0` IMAs across 1,925 `C=16` requests).
5. **Full Production Serving Stack (`src/http_server.cpp`, `src/vision.cu`, `src/suffix_automaton.hpp`)**
   - Native CUDA 13 FP8 Pixtral Vision (`1.67 GiB`, `519–587 ms` live QA), `K=31` Suffix Automaton, exact `0.0000 KL` Block/Tree-5 GPU Leviathan `T>0` sampling (`89.6 tok/s` prose), `[TOOL_CALLS]`, OpenAI + Anthropic `/v1/messages`, Think-Guard, and `7/7` production parity.

---

## Reproducing Our Benchmarks & Unit Tests

```bash
# 1. Run bit-exact CUDA unit tests (Speculative Tree, Suffix Automaton)
make test_spec_tree && ./build/test_spec_tree
make test_suffix_automaton && ./build/test_suffix_automaton

# 2. Run Tech2Wild 10-Category C1 + SparkDash C1..C32 + Cold/Warm 8K against live server
python3 benchmarks/eval_suite.py --url http://127.0.0.1:8080 --suite tech2wild --levels 1
python3 benchmarks/eval_suite.py --url http://127.0.0.1:8080 --suite sparkdash --levels 1,4,8,16,32 --prefill-tokens 8192

# 3. Run 7/7 Production Parity Suite (OpenClaw usage, HTTP 400 overflow, Tool Calls, Think-Guard, Pixtral Vision, 35K Needle)
python3 benchmarks/test_parity.py --base-url http://127.0.0.1:8080 --needle-tokens 35000
```

---

## Credits & Acknowledgments

- **Mistral AI** for releasing `mistralai/NemoChonk-Nano-95B-A7B-Preview` (hybrid GDP + DSA + 512-expert LatentMoE + MTP-3 + Pixtral Vision).
- **[@Tech2Wild](https://x.com/Tech2Wild)** (`tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark`) and **[@MiaAI_lab](https://x.com/MiaAI_lab)** (`sparkDash`) for pioneering DGX Spark benchmarks and the standardized 10-category evaluation mix.
- **Blackfrost Research** for `NemoChonk-Nano-95B-A7B-Preview-Derisked`.
- **EAGLE-3 / HASS / QuIP# / QTIP / EoRA / FR-Spec / LExI** authors for foundational speculative decoding, quantization, and adaptive routing research.

## License

`spark.cu` engine source code is licensed under the **MIT License** ([LICENSE](LICENSE)). Model weights (`NemoChonk-Nano-95B-A7B-Preview` and derived QTIP-EoRA / LDLQ / EAGLE-3 / Spectral weights) remain subject to the **Mistral 5 Ecosystem Open-Weight License**.
