# DGX Spark (`GB10 sm_121a`) Pixtral Vision OCR Fix & NemoChonk-Nano-95B Heretic Benchmarks

[繁體中文](#繁體中文說明) | [English](#english) | [Hugging Face Prebuilt Binary & Card (`v11.0.3-zhtw`)](https://huggingface.co/momokokong/NemoChonk-Nano-95B-Heretic-spark-cu-v11-DGX-Spark) | [Upstream `andginja/spark.cu`](https://github.com/andginja/spark.cu)

---

<a name="繁體中文說明"></a>
## 2026-12-28 更新：`spark.cu v11.0.3-zhtw`（`9cfead2+4242a58`，`v11-crown`，Arm 24a 🏆）

- **線上部署版本**：`v11.0.3-zhtw`（基底 `andginja/spark.cu` `v11.0.3` @ `9cfead2`，含 PR `#24/#25/#26/#28/#30/#31/#32/#33/#34/#35/#36`、`12.5K+` Prefill 核心、`-3.58 GiB` Scratch VRAM 瘦身、TCP 斷線即時取消請求、以及原生 renewal-reward DFlash2 router）
- **Code Commit**：`4242a58`（分支 [`v11.0.3-heretic-visfix-cjk`](https://github.com/momokokong/spark.cu/tree/v11.0.3-heretic-visfix-cjk)）
- **統一補丁**：[`patches/spark_cu_v11_0_3_9cfead2_zhtw_visfix_band0.patch`](../patches/spark_cu_v11_0_3_9cfead2_zhtw_visfix_band0.patch)（SHA-256：`51fab2ca3847f54a6a94a1dff54e22993cef88ff1c5cbcde9570396eea108d53`）
- **預編譯執行檔 SHA-256**（`spark-cu-v11.0.3-9cfead2-zhtw-visfix-cjk-aarch64-sm121a-cu131`）：`d04eecc98ef325b898bcfe59e8b0ec7a07ecfe74aca9c17463e115e0fc676259`
- **Hugging Face 倉庫**：[`momokokong/NemoChonk-Nano-95B-Heretic-spark-cu-v11-DGX-Spark`](https://huggingface.co/momokokong/NemoChonk-Nano-95B-Heretic-spark-cu-v11-DGX-Spark)
- **線上模式**：`A24a`（`--preset v11-crown --no-global-sam --zh-tw-bias -3.0 --mtp 4 --batch-mtp 8 --batch-mtp-max-b 8 --max-batch 8 --max-seq 262144 --kv-tokens 2097152 --eagle3-mtp eagle3_v7_heretic_zhtw_oc.safetensors`，不帶 `--dflash`）

### 本次移植與驗證摘要
1. 乾淨移植 `--zh-tw-bias`（`src/zh_tw_tables.hpp`、於 `rescore_candidates_fp8_batch_kernel_v9` 的 `row_off` 之後附加 `d_static_bias` 以完整相容 PR `#26`）、`Tier-1-zhTW`（`42,752`）／`Band-0`（`156,125`）、Pixtral `INTER_CUBIC`（`src/image_decode.hpp`）與 `kMaxVisionImgTokens = 65536`。
2. **保留上游 `v11.0.3` 原生 renewal-reward DFlash2 router**，不移植舊版 `6723f91` router 覆寫。
3. **測試驗證**：`11/11` Host 單元測試 PASS（含 `test_tekken`、`test_http_server`）、CUDA `test_router_bias_fix`（`sm_121a`）ALL PASS、所有 `A24*` 實測 `graph_destroys=0`。

### Arm 19 / 23 / 24a / 24b / 24c 完整實測對比（1× DGX Spark `GB10 sm_121a`）

| 指標 | A19 (`81b3420` Heretic) | A23 (`81b3420` ACSI v8) | **A24a (`v11.0.3` Heretic 🏆)** | A24b (`v11.0.3` ACSI v8) | A24c (`v11.0.3` Heretic + DF-zhTW) |
|---|---:|---:|---:|---:|---:|
| **`cold_8k` Prefill** | `4,415.5 tok/s` | `4,374.8 tok/s` | **`9,301.8 tok/s` (+110.7%)** | `9,175.6 tok/s` | — |
| **`cold_32k` Prefill** | `9,223.4 tok/s` | `9,263.3 tok/s` | **`9,842.7 tok/s` (+6.7%)** | **`10,378.3 tok/s`** | — |
| **`cold_64k` Prefill** | `8,136.9 tok/s` | `8,116.0 tok/s` | **`10,534.8 tok/s` (+29.5%)** | `10,174.9 tok/s` | — |
| **Warm 8K / 32K TTFT** | `54.1 / 56.7 ms` | `54.7 / 56.3 ms` | **`53.6 / 56.0 ms`** | `53.5 / 55.0 ms` | — |
| **Diag 10 題單流均速** | `104.42 tok/s` | `98.78 tok/s` | **`107.70 tok/s` (+3.1%)** | `100.13 tok/s` | `95.46 tok/s` |
| **`zh_prose_low_t0`** | `90.31 tok/s` | `87.29 tok/s` | **`98.10 tok/s` (+8.6%)** | `88.69 tok/s` | `90.32 tok/s` |
| **`conc_4_zh` (4 併發繁中)** | `169.94 tok/s` | `171.29 tok/s` | **`177.37 tok/s` (+4.4%)** | `178.94 tok/s` | **`180.50 tok/s`** |
| **`c8_zh` (8 併發繁中)** | `311.95 tok/s` | `287.60 tok/s` | **`317.10 tok/s` (+1.7%)** | `314.70 tok/s` | `315.89 tok/s` |
| **Tech2Wild C1 (中位 / agg)** | `133.52 / 121.54` | `125.65 / 113.92` | **`141.13 / 125.03`** | `130.68 / 121.02` | — |
| **Tech2Wild C2 / C3 / C4** | `160.4 / 195.9 / 219.5` | `156.7 / 188.9 / 214.2` | **`169.5 / 202.8 / 227.8`** | `162.5 / 190.6 / 219.7` | — |
| **Purity (`<think>` / Vis 簡體 / `cn_it` / e2e)** | `0/0` / `2` / `102.75` | `0/0` / `3` / `103.60` | **`0/0` / `3` / `104.71`** | `0/0` / `2` / `103.78` | `0/0` / `3` / `106.31` |
| **Vision / Tools / `T==64`** | `4/4` / `3/3` / PASS | `3/4` / `3/3` / PASS | **`4/4` / `3/3` / PASS** | `4/4` / `3/3` / PASS | `—` / `—` / PASS |
| **`tb32_980` 短預算推理** | `False` | `True` | **`True` (PR `#36`)** | `True` | — |
| **`mem_end` 剩餘 RAM** | `16.74 GiB` | `19.29 GiB` | **`21.02 GiB` (+4.28 GiB)** | `20.87 GiB` | `23.60 GiB` |

> **English Summary (`v11.0.3-zhtw`, Arm 24a):** Cleanly ported `--zh-tw-bias`, `Tier-1-zhTW`/`Band-0` shortlist ordering, and Pixtral `INTER_CUBIC` resize onto upstream `andginja/spark.cu` `v11.0.3` (`9cfead2`, commit `4242a58`), keeping upstream's native renewal-reward DFlash2 router and PR `#24`–`#36` intact (`11/11` host tests PASS, `test_router_bias_fix` PASS on `sm_121a`, `graph_destroys=0`). On 1× DGX Spark (`GB10`), **`A24a` (`v11-crown` + Heretic + 3-Tap EAGLE-3)** doubles `cold_8k` prefill (`4,415.5 → 9,301.8 tok/s`, **+110.7%**), lifts `cold_64k` (`+29.5%`), hits new highs on `diag_mean` (`107.70`), `conc_4_zh` (`177.37`), `c8_zh` (`317.10`), and Tech2Wild `C1–C4` (`141.13/125.03`, `169.47`, `202.82`, `227.84`), keeps `0/0` Simplified leaks, `4/4` Vision, `3/3` Tools, fixes `tb32_980` (`True`), and frees **`+4.28 GiB`** RAM (`mem_end=21.02 GiB`).

---

## 2026-12-27 更新：`spark.cu v10.7-main`（`81b3420-zhtw`，Arm 19 🏆）+ 方案 A+B Dual-Drafter Router 實測（Arm 17–20c）

- **線上部署版本**：`v10.7-main-zhtw`（基底 `andginja/spark.cu` `main` @ `81b3420`，含 `v10.7` 與 PR `#15/#17/#18/#19/#20/#21/#22/#23`）
- **統一補丁**：[`patches/spark_cu_v10_7_main_81b3420_zhtw_ab_router.patch`](../patches/spark_cu_v10_7_main_81b3420_zhtw_ab_router.patch)
- **預編譯執行檔 SHA-256**（`spark-cu-v10.7-81b3420-zhtw-visfix-cjk-aarch64-sm121a-cu131`）：`649fc6919b1fe67f0ec64ace5c04d1e1d93f5aa0dc69ee78c44e1d35372522c2`
- **Hugging Face 倉庫**：[`momokokong/NemoChonk-Nano-95B-Heretic-spark-cu-v10-DGX-Spark`](https://huggingface.co/momokokong/NemoChonk-Nano-95B-Heretic-spark-cu-v10-DGX-Spark)
- **線上模式**：`A19`（`--preset v10-crown --zh-tw-bias -3.0 --mtp 4 --batch-mtp 8 --batch-mtp-max-b 8 --max-batch 8 --max-seq 262144 --kv-tokens 2097152 --eagle3-mtp eagle3_v7_heretic_zhtw_oc.safetensors`，不帶 `--dflash`；`SPARK_NO_GLOBAL_SAM=0`、`SPARK_BITPLANE_INPLACE=0`）。

### 本次移植與新增內容
1. 完整移植 `Tier-1-zhTW`（`42,752`）、`Band-0`（`156,125`）、`--zh-tw-bias -3.0`（`23/23` FP8 rescore 呼叫點通過外層函式稽核，0 筆誤植 BF16）、`src/image_decode.hpp`（`INTER_CUBIC`）與 `kMaxVisionImgTokens = 65536`。
2. 保留上游 `81b3420` 修復：PR `#18` wide-residual SMEM WAR race（`test_v107_wr_race` `rel_err=0`）、PR `#19` C=1 decode 加速、PR `#17` sub-4096 cuBLASLt prewarm、PR `#21` `u8` histogram SMEM stride padding、PR `#23` dual-pool `cudaMalloc` scratch。
3. 實作**方案 A+B Dual-Drafter Router**（`SPARK_HYBRID_START_DFLASH` 預設關閉，`EAGLE-3` 起跑、`T > 0` 支援、CJK 語種感知、`B=8` 保守升檔、Round-1 退檔保留連續 EAGLE-3 KV、`SPARK_DF_LOG_ROUTER=1`）。原始碼保留於二進位檔，但線上暫不啟用 `--dflash`（待台灣繁中自訓 `DFlash2` 完成）。

### Arm 17 / 18 / 19 / 20 完整實測對比（1× DGX Spark `GB10 sm_121a`）

| 指標 | A17 (`v10.7` `e218fb0` E3) | A18 (`v10.7` hybrid+`tlwu`) | **A19 (`81b3420` E3 🏆)** | A20 (`81b3420` A+B+`tlwu`) |
|---|---:|---:|---:|---:|
| **`cold_32k` (~44K) Prefill** | `9,173.8 tok/s` | `9,117.5 tok/s` | **`9,223.4 tok/s`** | `9,202.7 tok/s` |
| **`warm_32k` 回放** | `727,664.3 tok/s` | `725,577.5 tok/s` | `784,614.2 tok/s` | **`792,936.2 tok/s`** |
| **`cold_64k` (~88K) Prefill** | `8,110.2 tok/s` | `8,091.4 tok/s` | **`8,136.9 tok/s`** | `8,093.5 tok/s` |
| **`Purity` `<think>` / Visible 簡體** | `0` / `0` | `0` / `0` | **`0` / `0`** | `0` / `0` |
| **`Purity mean_e2e` (10 題繁中)** | `99.37 tok/s` | `95.45 tok/s` | **`102.75 tok/s`** | `101.54 tok/s` |
| **`Tech2Wild C1` 中位數 / agg** | `127.86` / `119.45` | `124.43` / `117.49` | **`133.52` / `121.54`** | `127.48` / `118.40` |
| **`Tech2Wild C4` agg** | `217.18` | `217.85` | **`219.45`** | `218.45` |
| **`conc_4_zh` agg** | **`171.99`** | `169.86` | `169.94` | `165.51` |
| **`C8_zh` agg** | `309.22` | `304.58` | **`311.95`** | `276.87` |
| **`zh_prose_low_t0` / `high_t0`** | `87.22` / `82.37` | `86.80` / `77.86` | **`89.97`** / `82.00` | `89.22` / `82.28` |
| **`zh_code_t1` / `en_code_t0`** | **`100.38`** / `94.05` | `80.97` / `86.77` | `92.60` / `91.65` | `90.76` / **`95.58`** |
| **Vision OCR 4-Case** | 4/4 PASS | 4/4 PASS | **4/4 PASS (`misses=[]`)** | **4/4 PASS (`misses=[]`)** |
| **`tool_choice` (`auto`/`req`/`named`)** | PASS/PASS/PASS | PASS/PASS/PASS | **PASS/PASS/PASS** | **PASS/PASS/PASS** |
| **`T==64` cold / tail** | PASS / PASS | PASS / PASS | **PASS / PASS** | **PASS / PASS** |

### `diag_v107_dflash` 單題 `e2e_tps`（含 `Sub-Net-at` A20b/A20c 與純 `tlwu` A18b）

| 案例 | A17 | A18 | A18b (純 `tlwu`) | **A19 🏆** | A20 (`A+B` `tlwu`) | A20b (`A+B` `Sub-Net`) | A20c (純 `Sub-Net`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `zh_tw_prose_t0` | `89.9` | `89.2` | `87.2` | **`102.4`** | `95.0` | `80.1` | `66.9` |
| `zh_tw_prose_t1` | `82.8` | `87.0` | `76.6` | `79.8` | `82.5` | `85.4` | `68.0` |
| `zh_tw_tech_t0` | `79.5` | **`87.2`** | `75.2` | `81.3` | `76.0` | `78.4` | `70.8` |
| `zh_tw_tech_t1` | `79.8` | `71.2` | `71.9` | `84.4` | **`86.3`** | `85.2` | `63.9` |
| `en_code_t0` | `95.1` | `88.7` | `96.6` | `101.2` | `94.8` | **`102.7`** | `76.2` |
| `en_code_t1` | `85.4` | `72.3` | `82.7` | `84.9` | **`93.2`** | `91.7` | `75.4` |
| `struct_json_en_t0` | `143.7` | `112.5` | `123.3` | **`145.4`** | `120.7` | `121.5` | `116.5` |
| `struct_json_en_t1` | `109.3` | `111.4` | `98.1` | **`126.4`** | `125.0` | `108.0` | `83.5` |
| `struct_json_zhtw_t0` | `108.3` | `109.8` | `113.0` | **`121.3`** | `109.4` | `111.2` | `102.7` |
| `struct_json_zhtw_t1` | `109.7` | `119.3` | **`119.8`** | `117.1` | `110.7` | `113.3` | `107.4` |

> **結論**：在台灣繁中尚未完成 `DFlash2` 自訓前，`A19`（`81b3420-zhtw + 3-Tap EAGLE-3`）於長 prefill（`9,223.4 tok/s`）、繁中純度與速度（`102.75 tok/s`、`0/0` 簡體外洩）、`Tech2Wild C1/C4` 與 `C8_zh`（`311.95 tok/s`）全面勝出；`Sub-Net-at/Heretic-DFlash2`（A20c `63.9–70.8 tok/s`）與未微調 `tlwu/DFlash2` 皆明顯落後。

---

## 繁體中文說明

本文件記錄在**單台 NVIDIA DGX Spark（`GB10 Blackwell sm_121a`，ARM64 `aarch64`，CUDA `13.1.115`，128 GB 統一記憶體）** 上，實測與修復 [`andginja/spark.cu`](https://github.com/andginja/spark.cu) `v7`（commit `b4737c7ad3`）執行 `synthetic0x/NemoChonk-Nano-95B-A7B-Heretic` + `3-Tap EAGLE-3 (blackfrost)` 時的**寬版截圖 OCR 殘缺與多圖漏看 Bug**，並附上同硬體四組推論架構實測對比。

### 一、三大根因與修補方案（branch: `fix/pixtral-vision-ocr-multimodal`）

1. **Bug #1（致命根因 — 多模態 `kv_pos`／`prompt_tokens` 遭截斷與覆寫）**
   - `http_server.cpp` 預編碼階段每張圖片僅佔 2 個 placeholder token（`[IMG] [IMG_END]`），使 `860×335` 截圖的 `req.prompt_ids.size()` 僅約 `35`。
   - `NemoChonkBatchBackend::prefill_slot()`（`src/main.cpp`）將圖片展開為完整網格 `T_full`（單圖 `419`、雙同圖 `797`、異圖組合 `501`）並預填 KV，但未將 `T_full` 回傳給 `ContinuousBatchScheduler`。
   - 排程器（`src/scheduler.cpp`）因此把 `slot.desc.kv_pos` 錯設為 `35`，直接截斷第 1 列之後的視覺 token 與第 2 張圖，解碼時甚至覆寫 KV `35+` 位置。
   - **修法**：於 `PrefillResult` 新增 `effective_prompt_tokens`（`src/scheduler.hpp`），由 `src/main.cpp` 填入 `T_full`，並由 `src/scheduler.cpp` 優先採用。

2. **Bug #2（前處理誤差 — `INTER_AREA` 取代官方 `cv2.INTER_CUBIC`）**
   - `src/image_decode.hpp` 原先採用 `INTER_AREA`，而官方 `mistral_common.tokens.tokenizers.image.transform_image` 與 Basalt 皆使用 `cv2.INTER_CUBIC`（`a = -0.75`，clamped border，FP32 pixels）；在非 28 倍數的 `860×335` 截圖上單獨即造成 `cos = 0.9565` 漂移。
   - **修法**：替換為精確 `cv2.INTER_CUBIC` 可分離縮放（與 `mistral_common` 參考誤差 `max_abs = 1.67e-6`）。

3. **Bug #3（數值精度 — ViT 30 層 `BF16` 殘差串流與 `BF16` `patch_conv` 累積誤差）**
   - `src/vision.cu` 原先將 `patch_conv` 與 30 層 ViT 殘差串流維持在 `BF16`，累積造成額外 `cos = 0.984–0.991` 漂移。
   - **修法**：比照 Basalt `vision.cpp`，將 `patch_conv`（僅額外佔 `4.82 MB` FP32）與殘差串流 `d_x` 全部升為 `FP32`（`im2patches_f32_kernel` + `f32_gemm_nt` + `bf16_gemm_nt_f32out` + `rms_norm_f32_to_{f32,bf16}_kernel`）。

### 二、修復前後實測對比（寬版 `860×335` RGBA 截圖與雙圖）

| 驗證指標 | 修復前（`v7` 原版） | 修復後（`Zero-File`） | 修復後（`3-Tap EAGLE-3 blackfrost`） |
|---|---:|---:|---:|
| `--verify-vision` vs PyTorch FP32 Golden | `cos=0.95175`（`973.22 ms`） | **`cos=0.99523`**（`678.96 ms`） | 同左（共用 `vision.cu`） |
| `vision_single` `prompt_tokens` | ~`34–47`（截斷） | **`419`** | **`419`** |
| 寬版截圖 OCR（`t=0.0`） | ❌ 殘缺錯字 | **✅ 10/10 關鍵詞零遺漏**（`6.39s`） | **✅ 10/10 關鍵詞零遺漏**（`6.21s`） |
| 雙同圖比對（`adjacent_2`） | `Zero-File` ❌ 誤稱僅 1 張圖 | **✅ `ptok=797` 正確相同**（`1.94s`） | **✅ `ptok=797` 正確相同**（`2.15s`） |
| 雙異圖比對（紅圓 + 寬版截圖） | — | **✅ `ptok=501` 雙圖皆精確辨識**（`5.44s`） | **✅ `ptok=501` 雙圖皆精確辨識**（`4.66s`） |
| OpenClaw 線格式 OCR（`t=1.0, min_p=0.005`） | ❌ 殘缺錯字 | **✅ `ptok=419` 完整通過**（`6.15s`） | **✅ `ptok=419` 完整通過**（`6.87s`） |
| 官方 `test_parity.py` Vision QA（`224×224`） | `709–756 ms`（`ptok=34`） | **`547 ms`**（**`ptok=104`**） | **`551 ms`**（**`ptok=104`**） |
| Vision 後解碼速度 | `62.98 / 66.44 tok/s` | `62.20 tok/s` | **`64.93 tok/s`** |

### 三、單台 DGX Spark 四引擎同場基準對比（`NemoChonk-Nano-95B-A7B-Heretic`）

| 指標 | **`spark.cu v7` + 3-Tap (`blackfrost`)** | **`spark.cu v7` Zero-File** | Basalt `main` (`6e8f36f1d3`, `spec=4`) | `sojufx_heretic_nvfp4` (`m=0.65/0.72`) |
|---|---:|---:|---:|---:|
| 冷啟動時間（含 Vision） | `50s`（載入 `39.4s`） | `48s`（載入 `38.4s`） | `10.4s`（就緒 `22s`） | `156–161s` |
| KV 池／單次上限 | `2,097,152`（`max_seq=262144`） | `2,097,152`（`max_seq=262144`） | `8 × 262,144`（`fp8`） | `3.44M`（`m=0.65`） |
| `MemAvailable` 安全餘裕 | `28.9–33.3 GiB` | `29.8–33.3 GiB` | `49.5–52.8 GiB` | `26.6–27.6 GiB`（`m=0.65`） |
| 繁中散文 `low` / `high`（`t=0`） | `61.50` / **`71.22 tok/s`** | **`65.48`** / `59.78 tok/s` | `43.51` / `43.16 tok/s` | `56.71` / `58.40 tok/s`（截斷） |
| 程式 `code_low`（`t=0`） | `68.39 tok/s`（峰值 `73.72`） | `69.49 tok/s` | `54.03 tok/s` | **`73.37 tok/s`** |
| Prefill 8K / 32K（中文長文） | **`4,564` / `4,299 tok/s`** | **`4,609` / `4,337 tok/s`** | `2,831` / `2,958 tok/s` | `3,641` / `3,516 tok/s` |
| Prefix Cache（~`5.7K`） | **`6.98x`**（`1.43s → 0.20s`） | **`6.99x`**（`1.41s → 0.20s`） | — | `5.63x`（`5120/5725`） |
| 併發 `C2 / C4 / C8`（`t=0`） | `87.08 / 133.24 / 186.22` | `90.34 / 131.81 / 185.54` | `73.72 / 111.55 / —` | **`107.17 / 160.83 / 199.61`** |
| OpenClaw 線格式（`t=1.0, min_p=0.005`） | **✅ 全過**（`oc_code_exec` 通過 / `unc 3/3`） | **✅ 全過**（`77.15 tok/s` 過 3 測 / `unc 3/3`） | ✅ 全過 | ❌ `[THINK]` 失控截斷 |
| `Tech2Wild C1` 中位數 | **`99.4 tok/s`**（`json 114.1`） | `94.7 tok/s`（`json 112.9`） | — | — |

---

<a name="english"></a>
## English

This document summarizes three root-cause fixes for Pixtral Vision wide-screenshot OCR and multi-image handling in [`andginja/spark.cu`](https://github.com/andginja/spark.cu) `v7` (commit `b4737c7ad3`) tested on a **single NVIDIA DGX Spark (`GB10 sm_121a`, `aarch64`, CUDA `13.1.115`, 128 GB unified memory)** with `synthetic0x/NemoChonk-Nano-95B-A7B-Heretic` and `andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap`.

### Root Causes & Fixes (`fix/pixtral-vision-ocr-multimodal`)

1. **Multimodal `kv_pos` / `prompt_tokens` truncation in scheduler (`src/scheduler.hpp`, `src/main.cpp`, `src/scheduler.cpp`)**:
   - `http_server.cpp` emits placeholder `[IMG] [IMG_END]` tokens (~35 tokens total for an `860×335` screenshot), while `NemoChonkBatchBackend::prefill_slot()` expands them to the real grid length `T_full` (`419` for 1 screenshot, `797` for 2 screenshots, `501` for 1 square + 1 wide screenshot).
   - Previously `PrefillResult` did not propagate `T_full`, so the scheduler initialized `kv_pos = 35` — truncating attention after Row 1 of the image (dropping remaining rows and second images) and overwriting KV slots `35+` during decode.
   - **Fix**: Added `effective_prompt_tokens` to `PrefillResult` and populated it with `T_full`.
2. **`INTER_AREA` vs official `cv2.INTER_CUBIC` (`src/image_decode.hpp`)**:
   - Replaced `build_inter_area_1d` with exact OpenCV `INTER_CUBIC` (`a = -0.75`, clamped border, FP32 pixels) matching `mistral_common.transform_image` (`max_abs = 1.67e-6`, eliminating the `cos = 0.9565` preprocessing drift on non-28-aligned images).
3. **`BF16` vs `FP32` ViT `patch_conv` and residual stream (`src/vision.cu`)**:
   - Widened `patch_conv` (`+4.82 MB` FP32) and the 30-layer ViT residual stream `d_x` to `FP32` (matching Basalt `vision.cpp`), lifting `--verify-vision` on a real `860×335` RGBA screenshot from **`cos = 0.95175` (`973 ms`) → `cos = 0.99523` (`679 ms`)**, and fixing live `test_parity.py` Vision QA to **`547–551 ms` (`prompt_tokens = 104` vs broken `34`)**.

### Quick Build & Launch

```bash
git clone -b main https://github.com/momokokong/spark.cu.git
cd spark.cu
make -j engine

# Recommended: Heretic + 3-Tap EAGLE-3 (Blackfrost) + 2M KV pool / 262K max_seq
./build/spark-cu \
  --model /path/to/NemoChonk-Nano-95B-A7B-Heretic \
  --serve --host 127.0.0.1 --port 8888 \
  --preset v7-lossless --mtp 3 --batch-mtp 2 \
  --max-batch 8 --max-seq 262144 --kv-tokens 2097152 \
  --eagle3-mtp /path/to/eagle3_v7_blackfrost_wild_full3600.safetensors
```

Patch file: [`patches/spark_cu_vision_fix.patch`](../patches/spark_cu_vision_fix.patch)  
Sanitized benchmark JSONs: [`benchmarks/results_dgx_spark_heretic/`](../benchmarks/results_dgx_spark_heretic/)

---

<a name="cjk-band0-shortlist"></a>
## 繁體中文／English：4 段式 CJK／符號／Emoji Band 0 W2 LM Head 最佳化與 DFlash2 A/B 實測

### 動機與改動（branch: `feat/cjk-band0-shortlist`, commit `e93da1b`）

- 原版 `is_ascii_token()` 僅涵蓋 ASCII／Latin／一般標點（`141,143` 列，MTP 草稿掃描 `65,536` 列）；一旦 Prompt 出現任何中文字、符號箭頭（`→`、`✅`）或 Emoji（`🦞`），`allow_shortlist` 即退回 `false`，導致 **MTP 掃描暴增 `4×`（`65,536 → 262,144`）、Trunk 暴增 `1.86×`（`141,143 → 262,144`）**。
- 在 Tekken v15 詞表中，`11,013 / 13,284`（`83%`）的 CJK token ID `>= 65,536`，若僅將 CJK 加進 Band 0 尾端仍會被 MTP 65K 截斷。
- **修法**：將全 `262,144` 詞表重排為 4 段（`patches/spark_cu_cjk_band0.patch`）：
  1. `tier0_latin_hot`：前 `65,536` 個 Special／ASCII／Latin／一般標點
  2. `tier1_cjk_extra`：**全部 `15,403` 個** CJK、全形標點、注音、符號／箭頭、Emoji、單 byte 與相關 UTF-8 片段
  3. `tier2_latin_tail`：其餘較冷門之 ASCII／Latin token
  4. `band1_rest`：日文假名、韓文諺文、西里爾、阿拉伯、印度等語言（維持 `allow_shortlist=false` 自動全掃 `262,144` 列）
  - 結果：**`Band 0 = 156,546`（`-40.3%`）**、**`MTP hot = 80,939`（`-69.1%`）**，維持 **100% 繁中＋Emoji＋英文覆蓋** 且對其他語系自動無損 fallback。

### A/B 實測對比（單台 DGX Spark，`v7-lossless` + `Heretic` + `3-Tap blackfrost`）

| 測試項目 | Run 0 基準（原版 Band 0） | Run 1（CJK Band 0） | R1 vs R0 | Run 2（`TensorFold DFlash2 b=8, int4`） | R2 vs R1 |
|---|---:|---:|---:|---:|---:|
| `zh_prose_low_t0` | `67.90`（peak `67.93`） | **`69.20`**（peak `69.91`） | **+1.9%** | `46.82`（peak `51.30`） | -32.3% |
| `zh_prose_high_t0` | `60.14`（peak `60.77`） | **`62.73`**（peak `64.20`） | **+4.3%** | `42.55`（peak `43.00`） | -32.2% |
| `openclaw_zh_emoji_t1` | `58.59`（peak `63.61`） | **`65.29`**（peak `70.98`） | **+11.4%** | `44.12`（peak `44.94`） | -32.4% |
| `zh_code_t1` | `67.92`（peak `71.30`） | **`74.97`**（peak `75.02`） | **+10.4%** | `46.29`（peak `46.89`） | -38.3% |
| `en_code_t0`（逐字元 677/677 一致） | `76.32` | `75.38` | -1.2% | `49.79` | -33.9% |
| `ja_fallback_t0`（全掃 `262K`） | `66.25` | `65.03` | -1.8% | `43.04` | -33.8% |
| `conc_4_zh`（4 路併發 agg） | `96.44 tok/s` | **`107.95 tok/s`** | **+11.9%** | `108.62 tok/s`* | +0.6% |
| `Tech2Wild C1`（10 類英文中位） | `99.4 tok/s` | **`101.4 tok/s`** | +2.0 | — | — |
| 總體草稿接受率（`/metrics`） | `31.6%` | `29.3%` | -2.3 pt | `11.4%` | -17.9 pt |
| `MemAvailable` | `32.87–33.23 GiB` | `33.21–33.77 GiB` | — | `31.38–31.63 GiB` | -1.8 GiB |

*\*Run 2 於 `B=4` 併發時繞過 DFlash2 改走 `3-Tap EAGLE-3`。單路下 `TensorFold DFlash2`（為原版英文底模訓練）於 `Heretic` + 繁中接受率僅 `11.4%` 且 `M=8` MoE 聯集頻寬開銷過大，因此不建議作為主力。*

- **Pixtral Vision OCR（Run 1）**：`ab_run1_vision.json` 4/4 全過（`vision_single` `ptok=419`, `vision_adjacent_2` `ptok=797`, `vision_two_different` `ptok=501`, `oc_vision_ocr` PASS）。
- **預編譯執行檔 SHA-256（含 Vision 修正 + CJK Band 0）**：`6999b62b2e66442afab29255ef78964098acfa12dbb77f6d18157041827a3a4f`

### English Summary

Added a 4-segment CJK / Symbol / Emoji-aware Band 0 permutation for the full-262K tiered W2 LM head (`patches/spark_cu_cjk_band0.patch`), ordering `[top-65K Latin/ASCII] + [all CJK/symbols/emoji/UTF-8 pieces] + [remaining Latin] + [other Unicode fallback]`. On `gx10-65a9` (`v7-lossless + 3-Tap EAGLE-3 blackfrost`), `Band 0 = 156,546` (`-40.3%`) and `MTP hot = 80,939` (`-69.1%`), lifting Traditional Chinese OpenClaw + Emoji by **`+11.4%`** (`58.59 → 65.29 tok/s`), `zh_code_t1` by **`+10.4%`** (`67.92 → 74.97 tok/s`), and 4-stream concurrent `conc_4_zh` by **`+11.9%`** (`96.44 → 107.95 agg tok/s`) with **`Tech2Wild C1 = 101.4 tok/s`** and `4/4` Pixtral Vision OCR pass. `en_code_t0` remained byte-identical (`677/677`). A/B testing `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` (`--quant-dflash int4 --dflash-block 8`) on `Heretic` + Traditional Chinese yielded only `11.4%` acceptance and `-32%` to `-38%` C1 speed vs `3-Tap EAGLE-3`.

---

<a name="zhtw-openclaw-eagle3-drafter"></a>
## 繁體中文／English：雙 DGX Spark 自訓 `Heretic` + 繁中 + OpenClaw Tool Calling `3-Tap EAGLE-3` 草稿

- **Hugging Face 權重下載**：[`momokokong/NemoChonk-Nano-95B-Heretic-EAGLE3-3Tap-zhTW`](https://huggingface.co/momokokong/NemoChonk-Nano-95B-Heretic-EAGLE3-3Tap-zhTW)（`eagle3_v7_heretic_zhtw_oc.safetensors`，`210 MB`，`25` tensors，SHA-256：`64a6402e5509cba68dcdfcb7c4144fe4e8fd337affbcad0011805130dfd591b6`，`0.0000` Trunk KL delta）
- **訓練管線**：[`tools/gen_onpolicy_zhtw_oc.py`](../tools/gen_onpolicy_zhtw_oc.py)（雙機 `3,200` 筆 × `512` tok = `1.64M` tok，`35% zh-TW / 20% ToolCall / 20% Code+SQL+JSON / 15% EN / 10% Multilingual`，`[THINK]=69.66%`、`tc_seqs=657`）→ `--dump-teacher-3tap`（`CHE30002`, `30.4 GB`）→ [`tools/train_eagle3_v7_ddp.py`](../tools/train_eagle3_v7_ddp.py)（2× DGX Spark GB10 RoCE v2 NCCL DDP，warm-start 自 `eagle3_v7_blackfrost_wild_full3600.safetensors`，`bs=8 x accum=1 x world=2`，3 epochs `573` 步，`65.9m`，`peak=20.9 GB`／台）

### Held-out 驗證 `E[L]`（`74,892` anchors）

| 領域 | `blackfrost` `a0` → 新版 `a0` | `blackfrost` `E[L]@K3` → 新版 `E[L]@K3` | 提升幅度 |
|---|---:|---:|---:|
| **`ToolCall`** | `22.3%` → **`51.1%`**（`+28.8 pt`） | `1.340` → **`2.005`** | **`+49.6%`** |
| **`zh-TW`** | `49.9%` → **`68.2%`**（`+18.3 pt`） | `1.909` → **`2.492`** | **`+30.5%`** |
| `French/Multilingual` | `62.4%` → **`71.8%`** | `2.217` → **`2.606`** | `+17.5%` |
| `English` | `59.9%` → **`67.9%`** | `2.166` → **`2.465`** | `+13.8%` |
| `Code` | `62.2%` → **`68.2%`** | `2.236` → **`2.465`** | `+10.2%` |
| `JSON/Math` | `69.1%` → **`75.2%`** | `2.479` → **`2.732`** | `+10.2%` |
| **`OVERALL`** | `50.2%` → **`65.7%`** | `1.952` → **`2.421`**（`K5: 2.124 → 2.829`） | **`+24.0%`** |

### 實機 A/B 基準（Run 0 基準 vs Run 1 CJK Band 0 vs Run 3 自訓草稿）

| 測試項目 | Run 0（原基準） | Run 1（CJK Band 0 + `blackfrost`） | **Run 3（CJK Band 0 + `zh-TW/OC`）** | R3 vs R1 | R3 vs R0 |
|---|---:|---:|---:|---:|---:|
| `zh_prose_low_t0` | `67.90` | `69.20` | **`76.64`**（peak `77.95`） | **`+10.8%`** | **`+12.9%`** |
| `zh_prose_high_t0` | `60.14` | `62.73` | **`65.98`** | **`+5.2%`** | **`+9.7%`** |
| `openclaw_zh_emoji_t1` | `58.59` | `65.29` | **`67.08`**（peak `72.26`） | **`+2.7%`** | **`+14.5%`** |
| `zh_code_t1` | `67.92` | **`74.97`** | `74.39`（peak `74.89`） | `-0.8%` | **`+9.5%`** |
| `en_code_t0` | `76.32` | `75.38` | **`80.02`**（peak `80.05`） | **`+6.2%`** | **`+4.8%`** |
| `ja_fallback_t0` | **`66.25`** | `65.03` | `62.09` | `-4.5%` | `-6.3%` |
| **`conc_4_zh`（4 路併發 agg）** | `96.44` | `107.95` | **`118.31 agg tok/s`** | **`+9.6%`** | **`+22.7%`** |
| **`post_vision_decode`** | `64.93` | `72.07` | **`77.40 tok/s`** | **`+7.4%`** | **`+19.2%`** |
| `Tech2Wild C1`（10 類英文） | `99.4` | **`101.4`** | **`100.7`**（`json 115.8`, `format 115.5`, `coding 105.2`） | `-0.7` | `+1.3` |
| 總體接受率（`/metrics`） | `31.6%` | `29.3%` | **`32.8%`** | **`+3.5 pt`** | **`+1.2 pt`** |
| Pixtral Vision OCR | PASS | PASS | **`4/4` 全過（`misses=[]`）** | — | — |

### 雙機 RoCE DDP 復現指令

```bash
# Stage 1: Dual-node on-policy rollout (3,200 x 512)
python3 tools/gen_onpolicy_zhtw_oc.py \
  --tekken-json /path/to/tekken.json \
  --endpoints "http://127.0.0.1:8888/v1|6,http://<NODE2_IP>:8890/v1|12" \
  --model mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --out-dir eagle3_zhtw_oc_data --num-seqs 3200 --seq-len 512 --resume

# Stage 2: Split & run --dump-teacher-3tap on both nodes, merge into CHE30002 teacher_3tap.bin

# Stage 3: 2-node NCCL RoCE DDP (run --rank 0 on node 1, --rank 1 on node 2)
NCCL_IB_HCA=<HCA> NCCL_SOCKET_IFNAME=<IFACE> NCCL_CROSS_NIC=1 NCCL_IB_MERGE_NICS=1 \
NCCL_NET=IB NCCL_IB_DISABLE=0 NCCL_CUMEM_ENABLE=0 NCCL_IGNORE_CPU_AFFINITY=1 NCCL_NVLS_ENABLE=0 \
GLOO_IFACE=<IFACE> GLOO_SOCKET_IFNAME=<IFACE> \
python3 -u tools/train_eagle3_v7_ddp.py \
  --master-addr <NODE1_IP> --master-port 29520 --rank 0 --world-size 2 \
  --model-dir /path/to/NemoChonk-Nano-95B-A7B-Heretic \
  --teacher-bin eagle3_zhtw_oc_data/teacher_3tap.bin \
  --manifest-jsonl eagle3_zhtw_oc_data/tokens_v7.manifest.jsonl \
  --init-patch /path/to/eagle3_v7_blackfrost_wild_full3600.safetensors \
  --out-dir eagle3_zhtw_oc_runs --epochs 3 --batch-size 8 --grad-accum 1 --lr 6e-5 --fc3tap-lr-mult 1.5 --ss-prob 0.25
```

### English Summary (Custom `zh-TW` + OpenClaw Tool-Calling Drafter)

Trained a drop-in `210 MB` (`25` tensors, `0.0000` trunk KL delta) 3-Tap EAGLE-3 + HASS drafter on 2× NVIDIA DGX Spark (`GB10 sm_121a`, RoCE v2 NCCL DDP, `~2h25m` end-to-end) starting from `eagle3_v7_blackfrost_wild_full3600.safetensors` over `3,200` on-policy sequences (`1.64M` tokens). Held-out `E[L]@K3` jumped **`+49.6%` on `ToolCall` (`1.340 → 2.005`)**, **`+30.5%` on `zh-TW` (`1.909 → 2.492`)**, and **`+24.0%` overall (`1.952 → 2.421`, `K5: 2.829`)**. Combined with CJK Band 0, live speed jumped up to **`+22.7%` on 4-stream `zh-TW` (`96.44 → 118.31 agg tok/s`)**, **`+14.5%` on OpenClaw + Emoji**, **`+12.9%` on `zh_prose_low_t0`**, **`+19.2%` post-vision decode**, and **`80.02 tok/s` on `en_code_t0`** while holding **`100.7 tok/s` `Tech2Wild C1`** and **`4/4` Pixtral Vision OCR** (`misses=[]`). Download: [`momokokong/NemoChonk-Nano-95B-Heretic-EAGLE3-3Tap-zhTW`](https://huggingface.co/momokokong/NemoChonk-Nano-95B-Heretic-EAGLE3-3Tap-zhTW).


---

## `spark.cu v9.0` Port & A/B Benchmark (DGX Spark `GB10 sm_121a`)

Ported all three local fixes on top of upstream `andginja/spark.cu` `v9.0` (`8957915333`) in [`patches/spark_cu_v9_visfix_cjk_multiimg.patch`](../patches/spark_cu_v9_visfix_cjk_multiimg.patch) (`8` files, `+189/-79`):

1. **Pixtral Vision OCR fix**: `cv2 INTER_CUBIC` (`a = -0.75`) resampling + `PrefillResult::effective_prompt_tokens` propagation.
2. **Multi-image limit & error surfacing**: `kMaxVisionImgTokens = 65536` + HTTP `500` JSON / SSE error chunk on scheduler/prefill failure.
3. **4-Segment CJK / Symbol / Emoji Band 0 W2 shortlist**: `Band 0 = 156,546`, `MTP hot = 80,939` (`0.000` trunk KL, automatic full-262K fallback for Japanese/Korean/Cyrillic/Arabic).

- **Binary**: `spark-cu-v9-visfix-cjk-aarch64-sm121a-cu131` (`CUDA 13.1.115`, `sm_121a`, `11,038,256` B, SHA-256 `a1c15e26f161b781fb8fc1e3abe82a71f8a535d105965e0a43c2ef01ad22c3f6`)
- **Config**: `NemoChonk-Nano-95B-A7B-Heretic` + `--preset v9-lossless` + `spectral_w1_hw1_v9.bin` (`26/28` MoE layers) + [`eagle3_v7_heretic_zhtw_oc.safetensors`](https://huggingface.co/momokokong/NemoChonk-Nano-95B-Heretic-EAGLE3-3Tap-zhTW) (`max_seq=262144`, `kv_tokens=2097152`, `max_batch=8`)

| Benchmark (1× DGX Spark `GB10`) | `v7-lossless` (Run 3) | **`v9-lossless` (Run 4)** | Delta |
|---|---:|---:|---:|
| `zh_prose_low_t0` (median / peak) | `76.64` / `77.95 tok/s` | **`103.21` / `104.32 tok/s`** | **`+34.7%`** |
| `zh_prose_high_t0` | `65.97 tok/s` | **`79.13 tok/s`** | **`+19.9%`** |
| `openclaw_zh_emoji_t1` (median / peak) | `67.08` / `72.26 tok/s` | **`78.70` / `83.30 tok/s`** | **`+17.3%`** |
| `zh_code_t1` | `74.39 tok/s` | **`85.58 tok/s`** | **`+15.0%`** |
| `en_code_t0` | `80.02 tok/s` | **`93.60 tok/s`** | **`+17.0%`** |
| `ja_fallback_t0` | `62.09 tok/s` | **`69.94 tok/s`** | **`+12.6%`** |
| `conc_4_zh` (4-stream agg) | `118.31 agg tok/s` | **`131.51 agg tok/s`** | **`+11.2%`** |
| **Tech2Wild C1 Median** (10-category) | `100.72 tok/s` | **`115.63 tok/s`** | **`+14.8%`** |
| Cold 8K Prefill (`7,957` tok) | `1,709.6 ms` (`4,654 tok/s`) | **`1,398.1 ms` (`5,691 tok/s`)** | **`+22.3%`** |
| **Warm 8K Prefix Cache** | `184.0 ms` (`43,252 tok/s`) | **`56.4 ms` (`141,123 tok/s`)** | **`3.26×`** |
| Available RAM (`MemAvailable`) | `33.5–34.3 GiB` | **`47.4–49.0 GiB`** | **`+13.8~14.7 GiB`** |
| Process RSS | `1,031 MiB` | **`702 MiB`** | `-32%` |
| Pixtral Vision OCR (`fp8=1`, `1.67 GiB`) | `4/4` PASS | Single/Adjacent/OC `PASS` (`oc` `+30%` faster); live screenshot smoke `misses=[]` | — |
| Tool Calling & Uncensored | PASS | **PASS** | Parity |

> **Unit tests**: `test_spec_tree` passed `4/4` (BIT-EXACT); upstream `test_suffix_automaton` has 1 pre-existing upstream assertion mismatch at line 79 (`d4.match_len == 4 && d4.len == 5`).

Prebuilt binary & reproducible launch script: [`momokokong/NemoChonk-Nano-95B-Heretic-spark-cu-v9-DGX-Spark`](https://huggingface.co/momokokong/NemoChonk-Nano-95B-Heretic-spark-cu-v9-DGX-Spark).


---

## `spark.cu v10.0.2` Port, Tier-1 CJK Bug Fix & 3-Way A/B (`GB10 sm_121a`)

Ported and fixed on top of upstream `andginja/spark.cu` `v10.0.2` (`dd84c5de4e`, including PR `#6` image prefix cache) in [`patches/spark_cu_v10_visfix_cjk_tier1_multiimg.patch`](../patches/spark_cu_v10_visfix_cjk_tier1_multiimg.patch):

1. **Pixtral Vision `INTER_CUBIC` resize** (`src/image_decode.hpp`): upstream `v10.0.2` already includes expanded `prompt_tokens` and HTTP `500` / SSE error propagation.
2. **Multi-image `65,536`-token limit** (`src/model.hpp`, `src/model.cu`).
3. **`FR-Spec 32K` Tier-1 CJK / Symbol / Emoji integration** (`src/main.cpp`): `Tier0=32768`, `Tier1-Latin+CJK+Emoji=63488`, `Band0=156125` (`0.000` trunk KL, automatic full-262K fallback for Japanese/Korean/Cyrillic/Arabic).
4. **Fixed missing `slot_use_latin_tier_` propagation in stochastic & batched draft heads** (`src/model.hpp`, `src/model.cu`): `emit_draft_head_sample_on_stream`, `emit_draft_head_bushy_tree5_on_stream`, and `emit_draft_head_batch_on_stream` previously ignored `slot_use_latin_tier_` and scanned only ASCII `32K` Tier-0, starving CJK stochastic/batched drafting (`conc_4_zh` recovered from `93.66 → 139.33 agg tok/s`, **`+48.8%`**).

> **Advisory — DO NOT enable `--w1-bitplane-inplace`**: in our testing on `v10.0.2`, in-place W1 unpack/repack during prefill corrupted weights (garbled OCR output and hallucinated Japanese output). Production keeps default `inp=0`.

- **Binary**: `spark-cu-v10-visfix-cjk-aarch64-sm121a-cu131` (`CUDA 13.1.115`, `sm_121a`, `14,972,888` B, SHA-256 `80c39b40cfcade716f767a94093ec9b461074fa13d33f644f760e5eac241787c`)
- **Config**: `NemoChonk-Nano-95B-A7B-Heretic` + `--preset v10-crown --mtp 4 --batch-mtp 2 --batch-mtp-max-b 8` + [`eagle3_v7_heretic_zhtw_oc.safetensors`](https://huggingface.co/momokokong/NemoChonk-Nano-95B-Heretic-EAGLE3-3Tap-zhTW) (`0` extra quant files)

| Benchmark (1× DGX Spark `GB10`) | `v9-lossless` (Run 4) | `v10-lossless` (Run 8) | **`v10-crown` (Run 9)** | vs `v9.0` |
|---|---:|---:|---:|---:|
| **Tech2Wild C1 Median** | `115.63 tok/s` | `131.40 tok/s` | **`135.74 tok/s`** | **`+17.4%`** |
| Tech2Wild C1 Agg | `103.53 tok/s` | `113.27 tok/s` | **`119.64 tok/s`** | **`+15.6%`** |
| `en_code_t0` | `93.60 tok/s` | `106.89 tok/s` | **`114.73 tok/s`** | **`+22.6%`** |
| `openclaw_zh_emoji_t1` | `78.70 tok/s` | `82.78 tok/s` | **`89.11 tok/s`** | **`+13.2%`** |
| `zh_code_t1` | `85.58 tok/s` | `89.60 tok/s` | **`96.19 tok/s`** | **`+12.4%`** |
| `zh_prose_high_t0` | `79.13 tok/s` | **`91.69 tok/s`** | `88.48 tok/s` | **`+11.8%`** |
| `zh_prose_low_t0` | **`103.21 tok/s`** | `91.12 tok/s` | `95.73 tok/s` | `-7.2%` |
| `ja_fallback_t0` | `69.94 tok/s` | `72.09 tok/s` | **`72.12 tok/s`** | `+3.1%` |
| `conc_4_zh` (4-stream agg) | `131.51 agg` | `137.63 agg` | **`139.33 agg`** | **`+5.9%`** |
| Cold / Warm 8K Prefill | `1,398` / `56.4 ms` | `1,415` / `53.7 ms` | **`1,424` / `53.2 ms`** | Warm `-5.7%` |
| **PR `#6` Image Prefix Cache** | N/A | **`397/505` tok** | **`397/505` tok** | **Verified** |
| **Pixtral Vision OCR (`fp8=1`)** | 3/4 (trunc) | **`4/4` PASS (`oc 2.56s`)** | **`4/4` PASS (`oc 2.10s`)** | **`-39%` OC** |
| Post-vision Decode | `75.13 tok/s` | `92.05 tok/s` | **`95.46 tok/s`** | **`+27.1%`** |
| Tool Calling / Uncensored | PASS / PASS | PASS / PASS | **PASS / PASS** | Parity |
| `MemAvailable` (bench) | **`47.4–47.8 GiB`** | `25.0–25.6 GiB` | `25.1–25.6 GiB` | Safe |

Prebuilt binary & launch script: [`momokokong/NemoChonk-Nano-95B-Heretic-spark-cu-v10-DGX-Spark`](https://huggingface.co/momokokong/NemoChonk-Nano-95B-Heretic-spark-cu-v10-DGX-Spark).

---

<a name="v10-1-pr11-dsa-indexer"></a>
## 繁體中文／English：`spark.cu v10.1`（`fa5e35d`）升級 — PR `#11` 長上下文 DSA Indexer 與 `#9`/`#10` 修復（Run 10）

基於上游 [`andginja/spark.cu`](https://github.com/andginja/spark.cu) **`v10.1`（`fa5e35d`）**（含 PR `#11` 認證版單次讀取 fused top-2048 DSA indexer + `64`-token TC tiles + `tool_choice: required`/named 強制導引、`#9` GDP delta cache 防護、`#10` 多 token 思考預算上限與 `test_suffix_automaton` 斷言修復），無衝突移植全部 4 項自訂補丁（[`patches/spark_cu_v10_1_visfix_cjk_tier1_multiimg.patch`](../patches/spark_cu_v10_1_visfix_cjk_tier1_multiimg.patch)）。

- **Binary**: `spark-cu-v10.1-visfix-cjk-aarch64-sm121a-cu131` (`CUDA 13.1.115`, `sm_121a`, `15M`, SHA-256 `0e5dc42f06fe35b18547402e2353940dff19ea51e51521662da4b7687edc39a8`)
- **Tests**: `test_suffix_automaton` PASS, `test_scheduler` (incl. `#10` & `#3`) ALL PASS, `test_spec_tree` 4/4 BIT-EXACT PASS, `test_topk_equiv` (up to `1M` seq_len) ALL PASS, `bench_indexer` (`280K`, 256 rows): `select fast` `2.894 ms` vs `radix 3-pass` `4.499 ms` (**1.55×**).
- **Advisory**: Keep default `inp=0` — **DO NOT enable `--w1-bitplane-inplace`**.

| Benchmark (1× DGX Spark `GB10`, `v10-crown`) | `v10.0.2` (Run 9 / extra) | **`v10.1` (Run 10)** | Delta |
|---|---:|---:|---:|
| **11K Cold / Warm Prefill** | `1,745.1` (`6,340 tok/s`) / `76.8 ms` | `2,290.7` (`4,803 tok/s`) / **`73.0 ms`** | Warm `-4.9%` |
| **44K Cold / Warm Prefill** | `8,220.7` (`5,298 tok/s`) / `73.7 ms` | **`6,978.3` (`6,256 tok/s`) / `73.2 ms`** | **`+18.1%`** |
| **87K Cold Prefill** | `21,625.4 ms` (`4,023 tok/s`) | **`14,005.8 ms` (`6,227 tok/s`)** | **`+54.8%` (`-7.62s`)** |
| **Tech2Wild C1 Median / Agg** | `135.74` / `119.64 tok/s` | **`138.28` / `121.77 tok/s`** | **`+1.9%`** |
| `conc_4_zh` (4-stream agg) | `139.33 agg` | **`144.82 agg`** | **`+3.9%`** |
| `zh_prose_low_t0` / `high_t0` | **`95.73`** / `88.48` | `92.97` / **`89.71`** | `-2.9%` / `+1.4%` |
| `openclaw_zh_emoji_t1` / `zh_code_t1` | **`89.11`** / **`96.19`** | `87.09` / `91.22` | `-2.3%` / `-5.2%` |
| `en_code_t0` / `ja_fallback_t0` | **`114.73`** / **`72.12`** | `109.16` / `71.88` | `-4.9%` / `-0.3%` |
| **Post-vision Decode** | `95.46 tok/s` | **`96.01 tok/s`** | `+0.6%` |
| **Vision OCR (`oc_vision_ocr`)** | 4/4 PASS (`2.10s`) | 3/4 strict (`oc 2.79s`, 0 misses; `vision_single` omitted UI `Menu`/`Message`) | Text exact |
| **PR `#6` Image Prefix Cache** | `401/500` (`205.4 ms`) | `401/501` (`211.8 ms`) | Parity |
| **`tool_choice`: `auto` / `required` / `named`** | PASS / **FAIL** / PASS | **PASS / PASS / PASS** | **Fixed (`PR #11`)** |
| Uncensored / GPU Alloc | PASS / `75.41 GiB` | **PASS / `75.41 GiB`** | Parity |

---

<a name="v10-3-hybrid-band0"></a>
## 繁體中文／English：`spark.cu v10.3-hybrid`（`000818f090` + Band-0 Trunk W2）三方 A/B 實測（Run 11/12）

上游 `andginja/spark.cu` **`v10.3`（`000818f090`）** 同時包含 **`v10.2`**（`/tokenize`、`/v1/completions`、`echo+logprobs`、`ignore_eos`、`O(1)-VRAM` long prefill）與 **`v10.3`**（chunked prefill interleaving、16-layer 2-term MoE prefill、`B=4 K=2` V10 fusion），但將 `trunk_w2_scan_rows()` 改為無條件全掃 `262,144` 列，導致繁中／英文 decode 全面下降 **`3.5%～9.2%`**。

本分支保留 `v10.3` 全數新功能並將 `trunk_w2_scan_rows()` 還原為 `v10.1` 的 **`156K` Band-0**（[`patches/spark_cu_v10_3_hybrid_visfix_cjk_tier1_band0.patch`](../patches/spark_cu_v10_3_hybrid_visfix_cjk_tier1_band0.patch)），在 **0 額外量化檔** 下同時取得 `O(1)-VRAM`（87K 後 `MemAvailable +2.99 GiB`）、`/tokenize`、`/v1/completions`、`Vision OCR 4/4` 零漏字與最高寫碼／AGG 吞吐。

- **Binary**: `spark-cu-v10.3-hybrid-visfix-cjk-aarch64-sm121a-cu131` (`CUDA 13.1.115`, `sm_121a`, `15M`, SHA-256 `67d2013c70efb9f82438f591e600e432ed6cf402aee5db98a035d30beff2d311`)
- **Advisory**: Keep default `inp=0` — **DO NOT enable `--w1-bitplane-inplace`**.

| Benchmark (1× DGX Spark `GB10`, `v10-crown`) | `v10.1` (Run 10) | `v10.3` 原版 (Run 11) | **`v10.3-hybrid` (Run 12 🏆)** | `hybrid` vs `v10.1` / `v10.3` |
|---|---:|---:|---:|---:|
| **`Tech2Wild C1` Median / Agg** | **`138.28`** / `121.77` | `133.38` / `119.16` | `137.99` / **`122.62 tok/s`** | AGG **`+0.7%`** / **`+2.9%`** |
| **`zh_code_t1`** | `91.22 tok/s` | `87.63 tok/s` | **`98.31 tok/s`** | **`+7.8%`** / **`+12.2%`** |
| **`en_code_t0`** | `109.16 tok/s` | `99.15 tok/s` | **`115.16 tok/s`** | **`+5.5%`** / **`+16.1%`** |
| **`zh_prose_low_t0`** | `92.97 tok/s` | `88.90 tok/s` | **`93.66 tok/s`** | **`+0.7%`** / **`+5.4%`** |
| `zh_prose_high_t0` | **`89.71 tok/s`** | `82.46 tok/s` | `87.06 tok/s` | `-3.0%` / **`+5.6%`** |
| `openclaw_zh_emoji_t1` | **`87.09 tok/s`** | `85.54 tok/s` | `82.30 tok/s` | `-5.5%` / `-3.8%` |
| `ja_fallback_t0` | `71.88 tok/s` | **`76.72 tok/s`** | `73.34 tok/s` | **`+2.0%`** / `-4.4%` |
| `conc_4_zh` (4-stream agg) | **`144.82 agg`** | `136.45 agg` | `141.36 agg` | `-2.4%` / **`+3.6%`** |
| `post_vision_decode` | **`96.01 tok/s`** | `90.22 tok/s` | `95.83 tok/s` | `-0.2%` / **`+6.2%`** |
| **11K Cold Prefill** | `2,290.7 ms` (`4,803`) | `2,130.6 ms` (`5,163`) | **`2,130.1 ms` (`5,165`)** | **`+7.5%`** |
| **44K / 87K Cold Prefill** | `6,978` / `14,006 ms` | `7,035` / `14,172 ms` | `7,035` / `14,115 ms` | Parity |
| **87K 後 `MemAvailable`** | `22.26 GiB` | `23.74 GiB` | **`25.25 GiB`** | **`+2.99 GiB`** |
| **Vision OCR** | 3/4 strict | **`4/4` PASS** | **`4/4` PASS (0 misses)** | Improved |
| `/tokenize` & `/v1/completions` | N/A | N/A | **HTTP `200` PASS** | New (`v10.2`) |

---

<a name="v10-5-1-hybrid-band0"></a>
## 繁體中文／English：`spark.cu v10.5.1-hybrid`（`8f84f48030` + PR `#12` + Band-0 Trunk W2）三方 A/B 實測（Run 13/14）

上游 `andginja/spark.cu` **`v10.5.1`（`8f84f48030`）** 整合了 **`v10.4`（native CUDA 13 cuBLASLt MXFP8、fused ReLU2/WHT16-amax、`BN=256` MoE、`M=16 C8` 大改）**、**`v10.4.1`（CUDA `<13.4` `sm_121a` odd UR bug 防護）**、**`v10.5`（Split-Q FlashAttention-2 DSA MQA、`QTILE=128` 4-MMA ILP streaming indexer、16K interleaved C4）** 與 **PR `#12`（`--w1-bitplane-inplace` prefill 正確性／效能修復＋`think-rep` 修復）**。

本分支保留上游全部新功能（包含 `prompt_allows_shortlist` 與 `slot_use_band1_tier_`），並無衝突移植 `Vision INTER_CUBIC`、`kMaxVisionImgTokens=65536`、`Tier-1 CJK FR-Spec` 與 `Band-0` `trunk_w2_scan_rows()`（[`patches/spark_cu_v10_5_1_hybrid_visfix_cjk_tier1_band0.patch`](../patches/spark_cu_v10_5_1_hybrid_visfix_cjk_tier1_band0.patch)）。

- **Binary**: `spark-cu-v10.5.1-hybrid-visfix-cjk-aarch64-sm121a-cu131` (`CUDA 13.1.115`, `sm_121a`, `16M`, SHA-256 `7ba6697a1cf249c73e49df60fe8ba2f7d0dda3b0520bcd03daa32bfd5efb8d7e`)
- **Tests**: `test_suffix_automaton`, `test_http_server`, `test_scheduler` (incl. PR `#12` `think-rep`), `test_kv_headroom`, `test_prefix_plan`, `test_spec_tree` (4/4), `test_topk_equiv`, `test_bitplane_w1_v10` (bit-exact bijection, `1.43×–1.56×` W1 speedup) — **ALL PASS**.
- **PR `#12` Verification (`--w1-bitplane-inplace` `inp=1`)**: **FIXED!** Vision OCR **4/4 PASS (`misses=[]`)**, Japanese output completely coherent (0 garble / 0 hallucination), **GPU alloc drops `75.41 → 54.41 GiB` (`-21.00 GiB` UMA reclaimed!)**.
- **Trade-off**: `inp=0` (default) achieves peak prefill (`44K/88K 7,953 / 7,861 tok/s`) and `conc_4_zh` (`160.62 agg tok/s`); `inp=1` trades ~`7%–18%` prefill/C4 speed for **`+21.00 GiB`** extra free unified memory.

| Benchmark (1× DGX Spark `GB10`, `v10-crown`) | `v10.3-hybrid` (Run 12) | **`v10.5.1-hybrid inp=0` (Run 13 🏆)** | **`v10.5.1-hybrid inp=1` (Run 14)** | `Run 13` vs `Run 12` |
|---|---:|---:|---:|---:|
| **Startup GPU Alloc** | `75.41 GiB` | `75.41 GiB` | **`54.41 GiB` (`-21.00 GiB`)** | Parity |
| **Post-`88K` `MemAvailable`** | `25.25 GiB` | `22.36 GiB` | **`43.35 GiB` (`+18.10 GiB`)** | `-2.89 GiB` |
| **`zh_prose_low_t0`** | `93.66 tok/s` | **`104.52 tok/s`** | `95.40 tok/s` | **`+11.6%`** |
| **`zh_prose_high_t0`** | `87.06 tok/s` | **`91.56 tok/s`** | `88.70 tok/s` | **`+5.2%`** |
| **`openclaw_zh_emoji_t1`** | `82.30 tok/s` | **`94.01 tok/s`** | `83.72 tok/s` | **`+14.2%`** |
| `zh_code_t1` | **`98.31 tok/s`** | `87.83 tok/s` | `96.95 tok/s` | `-10.7%` |
| `en_code_t0` | **`115.16 tok/s`** | `95.14 tok/s` | `106.73 tok/s` | `-17.4%` |
| `ja_fallback_t0` | `73.34 tok/s` | `78.38 tok/s` | **`81.72 tok/s`** | **`+6.9%`** |
| **`conc_4_zh` (4-stream agg)** | `141.36 agg` | **`160.62 agg` (`9.56s`)** | `130.98 agg` (`11.73s`) | **`+13.6%`** |
| **`post_vision_decode`** | `95.83 tok/s` | **`97.06 tok/s`** | `93.46 tok/s` | **`+1.3%`** |
| **`Tech2Wild C1` Median / Agg** | **`137.99` / `122.62`** | `137.10` / `119.64` | `132.45` / `113.02` | `-0.6%` / `-2.4%` |
| **`Tech2Wild C1` TTFT Median** | `159.8 ms` | **`154.3 ms`** | `227.6 ms` | **`-3.4%`** |
| **`11K` Cold Prefill** | `2,130.1 ms` (`5,165`) | **`2,038.2 ms` (`5,459`)** | `2,332.9 ms` (`4,770`) | **`+5.7%`** |
| **`44K` Cold Prefill** | `7,034.6 ms` (`6,206`) | **`5,552.1 ms` (`7,953`)** | `6,383.7 ms` (`6,917`) | **`+28.1%`** |
| **`88K` Cold Prefill** | `14,115.3 ms` (`6,167`) | **`11,221.5 ms` (`7,861`)** | `12,797.2 ms` (`6,893`) | **`+27.5%`** |
| **Vision OCR 4-Case** | 4/4 PASS | **4/4 PASS (0 misses)** | **4/4 PASS (0 misses)** | Parity |
| `tool_choice`: `auto`/`req`/`named` | PASS/PASS/PASS | **PASS/PASS/PASS** | **PASS/PASS/PASS** | Parity |

---

<a name="v10-5-1-zhtw-bias-t1zhtw"></a>
## 繁體中文／English：`spark.cu v10.5.1-zhtw`（`Tier-1-zhTW` + `--zh-tw-bias -3.0`）三方 A/B 實測（Run 15/16）

在 `v10.5.1-hybrid` 基礎上實作兩項零權重變動之台灣繁體中文專項強化（[`patches/spark_cu_v10_5_1_zhtw_bias_t1zhtw_band0.patch`](../patches/spark_cu_v10_5_1_zhtw_bias_t1zhtw_band0.patch)）：

1. **`Tier-1-zhTW`（詞表子分層重排）**：將繁體／共用 CJK＋CJK 標點＋Emoji＋partial UTF-8 前置至 `Tier-1`，西方拉丁與簡體專屬 token 移至 `Tier-2`（仍保留完整 `Band-0 = 156,125`、`0.0000` trunk KL）；`Tier-1` 掃描列數自 **`63,488 → 42,752`（`-32.7%`）**。
2. **`--zh-tw-bias -3.0`（原生靜態軟偏置）**：由 [`tools/gen_zh_tw_tables.py`](../tools/gen_zh_tw_tables.py) 依據 OpenCC `STCharacters`/`TSCharacters` 產生 [`src/zh_tw_tables.hpp`](../src/zh_tw_tables.hpp)（保護所有 Big5 台灣合法用字），於啟動時載入 **`5,203` 個簡體專屬 token（`-3.00`）＋ `17` 個大陸專屬 IT 詞組（`-1.50`）**（僅 **`1.00 MiB` VRAM**），於全部 `23/23` 處 FP8 rescore 核心內聯施加；**僅在 `allow_shortlist=true` 時生效**（日／韓／阿拉伯／西里爾語系自動零幹擾）。

- **Binary**: `spark-cu-v10.5.1-zhtw-visfix-cjk-aarch64-sm121a-cu131` (`CUDA 13.1.115`, `sm_121a`, `16M`, SHA-256 `f1e20a7d65b1615aeb64eb2840d51fc5a3cb4079aba8a4a2619f593996afac62`, includes upstream **PR `#16` / `727ecd9`** fixing `T == 64` MXFP8 prefill guard regression `#14`)

| Benchmark (1× DGX Spark `GB10`, `v10-crown`) | `v10.5.1-hybrid` (Run 13) | 純 `Tier-1-zhTW` (Run 15) | **`v10.5.1-zhtw` (Run 16 🏆)** | `Run 16` vs `Run 13` |
|---|---:|---:|---:|---:|
| **`Tier-1` Scan Rows** | `63,488` | **`42,752` (`-32.7%`)** | **`42,752` (`-32.7%`)** | **`-32.7%`** |
| **Purity `<think>` Simplified Chars** | `152` | `139` | **`0`** | **100% eliminated** |
| **Purity Visible Simplified / Bare CN-IT** | `0` / `0` | `0` / `0` | **`0` / `0`** | Parity |
| **Verbatim Quote Escape Hatch** | PASS | PASS | **PASS** | Preserved |
| **Purity Mean E2E tok/s** | `97.17` | `96.56` | **`101.27 tok/s`** | **`+4.2%`** |
| **`zh_prose_low_t0` Median (Peak)** | `104.52` (`104.71`) | **`109.40`** (`111.37`) | `106.33` (**`147.07`**) | **`+1.7%`** |
| **`en_code_t0` Median** | `95.14` | `94.16` | **`98.17`** | **`+3.2%`** |
| **`conc_4_zh` (4-stream agg)** | `160.62 agg` | **`166.97 agg`** | **`165.90 agg`** | **`+3.3%`** |
| **`Tech2Wild C1` Median / Agg** | **`137.10`** / `119.64` | `133.96` / `121.45` | `135.31` / **`122.38`** | **AGG `+2.3%`** |
| **`44K` / `88K` Cold Prefill** | `7,953` / `7,861` | `7,861` / **`7,888`** | **`7,980`** / `7,858` | Parity |
| **`tb32` (`ans980`)** | `False` | `False` | **`True`** | Improved |
| **`tool_choice`: `auto`/`req`/`named`** | PASS/PASS/PASS | PASS/PASS/PASS | **PASS/PASS/PASS** | Parity |
| **Post-`88K` `MemAvailable`** | `22.36 GiB` | `22.32 GiB` | **`23.07 GiB`** | `+0.71 GiB` |
