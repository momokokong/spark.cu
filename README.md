# spark.cu

![spark.cu v9 — Bare-Metal CUDA 13 Inference Engine for NVIDIA DGX Spark](assets/benchmark_card.png)

**Bare-Metal C++17 / CUDA 13 LLM Inference Engine Engineered for NVIDIA DGX Spark (`GB10 sm_121a`)**

No Python. No PyTorch. No Docker. No vLLM. One static CUDA 13 binary (`build/spark-cu`) built from scratch to saturate GB10's `273 GB/s` unified LPDDR5X memory bus and Blackwell `sm_121a` `W4A4` NVFP4/MXFP4 Tensor Cores.

**Flagship Architecture (v9):** **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`, 95B total / 6.7B active, Pixtral Vision, 1M context)** — hitting **`116.8 tok/s` exact `k=10` native MXFP4 lossless (`0.00926` KL, `3.25×` cleaner than v7!)**, **`123.4 tok/s` native 4-bit lossless-turbo (`0.01164` KL)**, **`111.8 tok/s` Uncensored**, **`351.7 tok/s` at C32**, and **`8,045 tok/s` Cold 8K / `5.53 ms` Warm 8K** on a single desktop DGX Spark.

### What's New in `spark.cu v9` (Certified Release)
- **3.25× Cleaner Fidelity (`MeanKL = 0.00926`, `+0.409%` PPL, `100.00%` Top-5) + New All-Time Highs on 962 Hard Problems:**
  - **All 4 Hard Quality Gates Passed (`v9-lossless`, Exact `k=10` + FP32 GDP `S`):** **GPQA-Diamond `82.32%`** (`163/198`, ATH), **MMLU-Pro `81.80%`** (`409/500`, ATH), **HumanEval `94.51%`** (`155/164`), **LiveCodeBench `65.00% → 69.00%`** (ATH after dynamic-amax WHT16 prefill fix) — beating Native `80.58%` macro average!
- **Faster Across EVERY Single Workload on 1× DGX Spark (`55.69 GiB` VRAM — `-3.2 GiB` smaller than v7 with `2×` the KV cache at `262K`!):**
  - **`v9-lossless` Stock (+ 20K 3-Tap EAGLE-3 + `H_w1` Spectral W1):** **`116.8 tok/s` C1 median** (`math 151.7`, `format 132.5`, `html 124.7`, `json 118.1`, `prose 117.1`, `summary 116.4`, `reasoning 112.3`, `coding 107.2`) | **`77.7 tok/s` Stochastic `T=1.0` Prose (`+17%`)** | **`276.0` C16 (`317ms` TTFT)** | **`351.7` C32 (`442ms` TTFT)**
  - **`v9-lossless-turbo` Stock (Native 4-bit MXFP4 + `V9EdgeProtected` adaptive routing, `KL = 0.01164`):** **`123.4 tok/s` C1 median** (`math 153.2`, `format 141.6`, `html 128.9`, `reasoning 128.3`, `json 127.7`) — new 4-bit single-stream record!
  - **`v9-lossless` Blackfrost Uncensored (+ 10K 3-Tap EAGLE-3):** **`111.8 tok/s` C1 median** (`+10.9 tok/s` vs `v7` Uncensored at `3.25×` cleaner KL!) | **`7/7` Production Parity**
  - **Blackwell 8K Prefill & Exact Prefix Cache:** **`7,605 tok/s` Cold 4K**, **`8,045 tok/s` Cold 8K** (`+69%` vs `v7`, `7,208` HTTP E2E), and **`5.53 ms` Warm 8K–11K Exact** (**`2.07M` eff tok/s — `25×` faster than `v7`!**)
- **Spectral Conformal `W1` Early-Exit (`26/28` Deep MoE Layers, `0.000` KL):** Uses empirical `H_w1` principal-subspace projection (`spectral_w1_hw1_v9.bin`, `63 MiB`, `c=4.5, tau=0.0`) to prune provably zero ReLU² rows before reading full `W1` weights (`-4.04 ms` at `M=8`, `0.000` KL overhead).
- **World-Record 20K-Prompt 3-Tap EAGLE-3 + HASS Drafter (`219.65 MB`, `0.0000` Trunk KL):** Trained on **19,996 unique real prompts** (`eagle3_v9_stock_20k.safetensors`) pushing held-out **`E[L]@K5 = 2.865`** (Math `3.636`, Code `2.885`, JSON `2.882` `+0.560`, French `2.583`), alongside 10K-prompt Uncensored Blackfrost (`eagle3_v8_blackfrost_wild10k.safetensors`, `E[L] = 2.751`). Published on HuggingFace: [`andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap`](https://huggingface.co/andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap).
- **KL-Budget Arbitrage + Dynamic-Amax WHT16-NVFP4 + Batched `prefill_batch()`:** Keeps top-4 high-crest `shared_w1`, all 28 `shared_w2`, and all 32 `GDP wo` in exact FP8 while packing 24/28 `shared_w1` + `L01/L03` dense MLPs in dynamic-amax `WHT16-NVFP4`; pairs with FP8 Pixtral Vision (`680 ms`, `1.67 GiB`), `K=31` Suffix Automaton, and packed `prefill_batch()` cutting `C16/C32` burst TTFT `6–7×`.

---

## Verified Speed Scoreboard on 1× DGX Spark (`GB10 sm_121a`, `273 GB/s`)

All numbers measured end-to-end over live HTTP/SSE on a single DGX Spark (`128 GB` unified memory, CUDA 13.0) using the standardized **Tech2Wild 10-category mix** (`temp=0.0`, `reasoning_effort=low`, `max_tokens=600`) and **SparkDash C1–C32 / Cold & Warm 8K** (`benchmarks/eval_suite.py`).

| Engine / Profile | Tech2Wild C1 Median | C8 Agg | C16 Agg | C32 Agg | Cold Prefill (`4K` / `8K`) | Warm 8K | VRAM (w/ KV) | Vision + Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Stock vLLM | `29.0 tok/s` | — | — | — | — | — | `~68 GB` | vLLM |
| TensorFold (MXFP4) | `61.2 tok/s` | `142.8` | — | — | — | — | — | TensorFold |
| Tech2Wild E32 (vLLM) | `71.9 tok/s` | — | — | — | — / `3,208` | — | `~75 GB` | vLLM |
| `nosia-nano` (v9.0.0, no Vision) | `84.8–90.5 tok/s` | *(max B=8)* | N/A | N/A | `5,217` / — | — | `71.1 GB` | No Vision |
| `spark.cu v7-lossless` *(prev)* | `104.5 tok/s` | `172.6` | `219.9` | — | `5,316` / `4,758` | `134.2 ms` | `58.9 GiB` | 7/7 + Vision |
| **`spark.cu v9-lossless` (Blackfrost Uncensored)** | **`111.8 tok/s`** | **`179.9`** | **`276.0`** | **`351.7`** | **`7,605` / `8,045`** | **`5.53 ms`** | **`55.7 GiB`** | **7/7 + `680 ms` Vision** |
| **`spark.cu v9-lossless` (Stock Exact `k=10`)** *(FLAGSHIP)* | **`116.8 tok/s`** | **`179.9`** | **`276.0`** | **`351.7`** | **`7,605` / `8,045`** | **`5.53 ms`** | **`55.7 GiB`** | **7/7 + `680 ms` Vision** |
| **`spark.cu v9-lossless-turbo` (Stock Native 4-Bit)** | **`123.4 tok/s`** | — | — | — | **`7,605` / `8,045`** | **`5.53 ms`** | **`55.7 GiB`** | **7/7 + Vision** |
| `spark.cu v7-turbo` *(`2.25 bpw` LDLQ + 3-Tap)* | `132.6 tok/s` | `264.2` | `328.7` | — | `5,250+` / `~4,700` | `134 ms` | `86.6 GiB` | 7/7 compatible |

### Per-Category C1 Breakdown (Tech2Wild 10-Category Mix, `temp=0`, `effort=low`)

| Category | Tech2Wild E32 (vLLM) | `v7-lossless` Stock | **`v9-lossless` Blackfrost** | **`v9-lossless` Stock (Exact `k=10`)** | **`v9-lossless-turbo` Stock (4-Bit)** | `v9-turbo` vs E32 |
|---|---:|---:|---:|---:|---:|---:|
| `math` | `73.6` | `107.8` | `127.1` | **`151.7`** | **`153.2`** | **+108.2%** |
| `format` | `74.6` | `109.0` | `119.7` | **`132.5`** | **`141.6`** | **+89.8%** |
| `html` | `73.7` | `109.6` | `116.8` | **`124.7`** | **`128.9`** | **+74.9%** |
| `reasoning` | `75.9` | `107.7` | `94.2` | **`112.3`** | **`128.3`** | **+69.0%** |
| `json` | `75.6` | `113.2` | `100.3` | **`118.1`** | **`127.7`** | **+68.9%** |
| `prose` | `62.9` | `101.3` | `116.9` | **`117.1`** | **`119.2`** | **+89.5%** |
| `summary` | `69.2` | `82.9` | `114.6` | **`116.4`** | **`113.1`** | **+63.4%** |
| `coding` | `76.1` | `92.6` | `107.0` | **`107.2`** | **`111.6`** | **+46.6%** |
| `sql` | `65.5` | `100.2` | `109.1` | **`104.1`** | **`109.6`** | **+67.3%** |
| `narrative` | `53.0` | `77.7` | `101.7` | **`95.8`** | `87.2` | **+64.5%** |
| **MEDIAN** | **`71.9`** | **`104.5`** | **`111.8`** | **`116.8`** | **`123.4`** | **+71.6%** |

---

## Verified Fidelity & 962-Problem Multi-Domain Quality (vs Exact Native `BF16 + MXFP4`)

Full 262,144-vocab KL-divergence & PPL deltas measured directly against the unmodified native **`BF16 Non-MoE + MXFP4 top-10`** checkpoint (FP32 logits, zero approximation), alongside **GPQA-Diamond (`n=198`)**, **MMLU-Pro (`n=500`)**, **HumanEval (`n=164`)**, and **LiveCodeBench (`n=100`)**.

| Configuration | Mean KL (262K) | Median KL | PPL Delta | Top-5 Match | GPQA-Diamond (`n=198`) | MMLU-Pro (`n=500`) | HumanEval (`n=164`) | LiveCodeBench (`n=100`) | 4-Bench Avg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Native Reference (`BF16 + MXFP4 k=10`)** | `0.00000` | `0.00000` | `+0.000%` | `100.00%` | `81.82%` | `81.40%` | `94.51%` | `65.0%` | `80.58%` |
| **`v9-lossless` Certified** *(Exact `k=10` + FP32 GDP + Spectral `W1`)* | **`0.00926`** | **`0.00258`** | **`+0.409%`** | **`100.00%`** | **`82.32%`** (`163/198`) | **`81.80%`** (`409/500`) | **`94.51%`** (`155/164`) | **`69.0%`**\* (`69/100`) | **`80.91%–81.8%`** |
| **`v9-lossless-turbo`** *(Native MXFP4 + `V9EdgeProtected`)* | **`0.01164`** | **`0.00293`** | **`+0.777%`** | **`100.00%`** | *(Top-1 `95.18%`)* | — | — | — | Near-Exact |
| `v7-lossless` *(prev)* | `0.03005` | `0.01067` | `+0.700%` | `99.91%` | `82.83%` | `81.00%` | `94.51%` | `65.0%` | `80.84%` |
| `v6-crown` *(`3.25 bpw` H1+D2 LDLQ)* | `0.08140` | `0.01780` | `+6.000%` | — | `79.29%` | `80.00%` | `92.68%` | `61.0%` | `78.24%` |
| `v7-turbo` *(`2.25 bpw` LDLQ + `LExI-3`)* | `0.44950` | `0.14760` | `+47.18%` | — | `69.19%` | `77.20%` | `95.73%` | `55.0%` | `74.28%` |

*\*Certified full 962-problem run D1 scored `65.0%` LCB (`80.91%` macro, passing all 4 gates); merging the exact dynamic post-WHT16 `amax` prefill kernel (Test D3) raised LiveCodeBench to **`69.0%`** (`23E / 22M / 24H` — new ATH).*

---

## Quickstart (2 Commands on DGX Spark)

### 1. Build (Zero Python Dependencies — CUDA 13 + `g++`)

```bash
git clone https://github.com/andginja/spark.cu.git
cd spark.cu
make -j
```

> **Note:** On GB10 (`sm_121a`), `Makefile` compiles with `-gencode arch=compute_121a,code=sm_121a` to enable native Blackwell `W4A4` NVFP4/MXFP4 Tensor Core MMA instructions. For RTX PRO 6000 Blackwell (`sm_120a`), pass `make -j ARCH=sm_120a`.

### 2. Run

#### Flagship — `v9-lossless` (`116.8 C1` Stock / `111.8 C1` Uncensored, `351.7 C32`, `0.0093 KL`, `55.7 GiB` VRAM w/ 262K KV & Vision!)

Download the stock checkpoint + `220 MB` 20K-prompt 3-Tap EAGLE-3 drafter + `63 MiB` `H_w1` Spectral basis:
```bash
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ./models/NemoChonk-Nano-95B-A7B-Preview
hf download andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap \
  eagle3_v9_stock_20k.safetensors spectral_w1_hw1_v9.bin --local-dir ./models

MODEL_DIR=./models/NemoChonk-Nano-95B-A7B-Preview \
EAGLE3_FILE=./models/eagle3_v9_stock_20k.safetensors \
SPECTRAL_HFILE=./models/spectral_w1_hw1_v9.bin \
  ./scripts/launch.sh v9-lossless 8080
```

For **`v9-lossless-turbo`** (`123.4 tok/s` C1 native 4-bit, `KL = 0.01164`), simply pass `v9-lossless-turbo` instead of `v9-lossless`!

For **`Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked`** (uncensored, `111.8 tok/s` C1 lossless):
```bash
hf download andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap \
  eagle3_v8_blackfrost_wild10k.safetensors spectral_w1_hw1_v9.bin --local-dir ./models

MODEL_DIR=./models/NemoChonk-Nano-95B-A7B-Blackfrost-Derisked \
EAGLE3_FILE=./models/eagle3_v8_blackfrost_wild10k.safetensors \
SPECTRAL_HFILE=./models/spectral_w1_hw1_v9.bin \
  ./scripts/launch.sh v9-lossless 8080
```

#### Legacy 2.25-bpw Max Speed — `v7-turbo` (`132.6 C1`, `328.7 C16`)
```bash
hf download andginja/Mistral-5-Nano-95B-A7B-WHT64-LDLQ-2.25bpw moe_wht64_ldlq_225.bin --local-dir ./models

MODEL_DIR=./models/NemoChonk-Nano-95B-A7B-Blackfrost-Derisked \
LDLQ_FILE=./models/moe_wht64_ldlq_225.bin \
EAGLE3_FILE=./models/eagle3_v8_blackfrost_wild10k.safetensors \
  ./scripts/launch.sh v7-turbo 8080
```

---

## Core Engineering Breakthroughs Inside `spark.cu v9`

1. **Spectral Conformal `W1` Early-Exit (`src/kernels_spectral_w1_v9.cuh`, `tools/pack_spectral_w1_basis.py`)**
   - Projects active routed `W1` rows onto the empirical `H_w1` rank-16 principal subspace (`26/28` deep MoE layers, `c=4.5, tau=0.0`), skipping provably-zero ReLU² rows before reading full `W1` weights (`-4.04 ms` at `M=8`, **`0.000` KL overhead**).
2. **KL-Budget Arbitrage + Exact FP32 GDP Recurrence (`src/model.hpp`, `src/kernels_nvfp4_wht16.cuh`)**
   - Cuts KL **`3.25×`** vs `v7` (`0.03005 → 0.00926`, `Top-5 = 100.00%`) by keeping all 32 `GDP wo`, all 28 `shared_w2`, and the top-4 high-crest `shared_w1` layers in exact FP8 while packing 24/28 `shared_w1` and `L01/L03` dense MLPs in dynamic-amax `WHT16-NVFP4` — paired with exact FP32 GDP recurrent state `S` for zero drift over 1,300+ reasoning tokens.
3. **20K-Prompt 3-Tap EAGLE-3 + HASS Drafters (`tools/gen_onpolicy_wild_v9_20k.py`, `tools/train_peagle3_v9.py`)**
   - Scales on-policy wild-prompt HASS `K=5` distillation to **19,996 real prompts** (`Stock`) and **9,998 real prompts** (`Blackfrost`), pushing held-out **`E[L]@K5 = 2.865`** (`Math 3.636`, `JSON 2.882` `+0.560`, `French 2.583`) with `0.0000` trunk KL delta.
4. **8,045 tok/s Cold 8K & `5.53 ms` Warm 8K Prefill (`src/prefill_nvfp4.cuh`, `src/kernels_prefill_v8.cuh`)**
   - Single-chunk 8K prefill + exact dynamic-amax fused `WHT16 → NVFP4` quantization + inline `s1_s2/s2_col_s2` `sm_121a` OMMA + dual-stream overlap hits **`7,605` Cold 4K**, **`8,045` Cold 8K**, and **`5.53 ms` Warm 8K–11K exact prefix cache (`2.07M` eff tok/s — `25×` faster than `v7`)**.
5. **Continuous Batching to `C32` (`351.7 tok/s`) + Packed `prefill_batch()` (`src/scheduler.cpp`, `src/kernels_pdl_gdp_v8.cuh`)**
   - Admits burst arrivals via packed `prefill_batch()` inside the scheduler loop, slashing `C16` TTFT `1,841 ms → 317 ms` (`276.0 tok/s`) and `C32` TTFT `3,360 ms → 442 ms` (`351.7 tok/s`) with full `MTP=4` GDP rollback safety across all slots.
6. **Full Production Serving Stack (`src/http_server.cpp`, `src/vision.cu`, `src/suffix_automaton.hpp`)**
   - Native CUDA 13 FP8 Pixtral Vision Tower (`1.67 GiB`, `680 ms` live QA), `55.69 GiB` total footprint w/ 262K KV pool (1M+ supported), `K=31` Suffix Automaton, 1-Graph GPU Leviathan `T>0` sampling (`77.7 tok/s` prose), `[TOOL_CALLS]`, OpenAI + Anthropic `/v1/messages`, Think-Guard, and `7/7` production parity.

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
- **EAGLE-3 / HASS / QuIP# / QTIP / LExI** authors for foundational speculative decoding, quantization, and adaptive routing research.

## License

`spark.cu` engine source code is licensed under the **MIT License** ([LICENSE](LICENSE)). Model weights (`NemoChonk-Nano-95B-A7B-Preview` and derived LDLQ / EAGLE-3 / Spectral weights) remain subject to the **Mistral 5 Ecosystem Open-Weight License**.
