# NemoChonk-Nano-95B-A7B-Heretic × `spark.cu v12.0.1-zhtw` 交接報告（2026-12-30）

## 1. 線上部署總覽（`gx10-65a9`）

| 項目 | 設定／實測值 |
| :--- | :--- |
| **主機角色** | `gx10-65a9`（純單一 CUDA Context 主力 LLM；`gx10-5f79` 媒體與搬移服務未觸動） |
| **服務名稱** | `nemochonk-single.service`（端點 `http://127.0.0.1:8888/v1`，對外模型名 `deepseek-v4-flash-dspark`） |
| **模型權重** | `/home/momokokong/models/NemoChonk-Nano-95B-A7B-Heretic`（`59 GiB`） |
| **引擎版本** | **`spark.cu v12.0.1-zhtw`**（上游 `origin/main` `ccff0ee` ＋ 自訂 `124cc00` / `f730bdf`） |
| **執行檔路徑** | `/home/momokokong/spark-cu-v12.0.1-zhtw-wt/build/spark-cu` |
| **執行檔 SHA-256** | `7b337731d3545d0a6b1fc0e7c416bf700c97e5ab0cb8514981675082db3845e7` |
| **統一補丁 SHA-256** | `5384c48566afa1799675c1a67dd9c00847c842ad9ecc192522037ae0dd573773`（`patches/spark_cu_v12_0_1_ccff0ee_zhtw_visfix_band0_bandit.patch`） |
| **Drafter 組合** | `SPARK_V12_START_EAGLE=1` ＋ 自訓 **`DFlash2-zhTW-v2`**（`1.12 GB`）＋ 3-Tap EAGLE-3（`eagle3_v7_heretic_zhtw_oc.safetensors`） |
| **Preset 與實戰參數** | `--preset v12-crown --zh-tw-bias -3.0 --mtp 4 --batch-mtp 4 --batch-mtp-max-b 4 --max-batch 4 --max-seq 262144 --kv-tokens 1048576`（保留 Global SAM） |
| **KV Pool 實戰／基準** | 實戰 `4` 路 × `262,144` = **`1,048,576` tok（`5.80 GiB`）**；A/B 基準腳本維持 `8` 路 × `262,144` = `2,097,152` tok 對比 |
| **視覺模組** | Pixtral FP8 Vision（`1.67 GiB` VRAM）＋ OpenCV `INTER_CUBIC`（`a = -0.75`）＋ PR `#59` 動態 `[IMG]` buffer ＋ PR `#61` WebP/AVIF/HEIC 解碼 |
| **上線後記憶體與磁碟** | `nvidia-smi = 89,213 MiB`（單一 `spark-cu` 程序，啟動 `64.37 s`，`GPU=77.73 GiB`），待機 `MemAvailable = 22 GiB`，`Swap = 0 B`，磁碟可用 `739 GiB`（`16%`） |

---

## 2. 本次合併之上游 PR 與衝突處理

基底升級至 [`andginja/spark.cu`](https://github.com/andginja/spark.cu) `origin/main` @ `ccff0ee`，完整併入 **`v12.0.1`、PR `#51`、`#55`、`#59`、`#60`、`#61`、`#62`、`#63`**：

- **PR `#51`**：kernel launch guards 與取樣預設值修正。
- **PR `#55`（核心重點）**：
  - 修正 Batched DFlash 跨請求狀態殘留（slot reset／free／prefix restore 清除 `dflash_batch_ctx_*` 與 single-slot cache）。
  - 統一 C1 ↔ batched DFlash tap 所有權與切換（`dflash_pending_batch`、flush／migrate staged taps、`hybrid_ctrl.on_dflash_round()` 統一退檔、slots 4–7 塌縮保留）。
  - 修復 DFlash2 `head_dim < 128` kernel barrier／shuffle 安全性。
  - 修復 **issue `#56` 多項 CUDA Graph cache／key 不匹配**（suffix override、cascade `p_common` power-of-two bucketing、C1 trunk verify `[slot][M_ver]` 與 DFlash multi-variant 快取）。
- **PR `#59`**：動態擴張 `[IMG]` positions buffer（取代舊版固定 `65536` 上限）。
- **PR `#60`**：降低 `think_guard` 對 URL／引用的 n-gram 誤判。
- **PR `#61`**：新增 WebP／AVIF／HEIC 圖片解碼支援。
- **PR `#62`**：`/tokenize` 與 `/v1/tokenize` 支援 chat `messages` 輸入。
- **PR `#63`**：損壞圖片解碼錯誤統一回傳 HTTP `400`（取代 `500`）。

### 自訂補丁關鍵整合（`124cc00` ＋ `f730bdf`）
- **`Makefile`**：保留上游 per-source object 建置規則，僅於 `CORE_HDRS` 加入 `$(SRC_DIR)/zh_tw_tables.hpp`。
- **`src/image_decode.hpp`**：保留上游 PR `#61`／`#63` 並保留本機 Pixtral OpenCV `INTER_CUBIC` resize。
- **`src/model.hpp`／`src/model.cu`／`src/graph_cache_state.hpp`**：將圖快取變體上限擴展以完整涵蓋 `lat_tier`／`b1_tier`／`cap_df`（`kBatchMtp3GraphVariants = 128`、`kMtpC1FusedSampleVariants = 16`、`kMtpC1SampleGpuVariants = 128`），同時採用 PR `#59` 動態 `ensure_img_positions_capacity()`。
- **`src/main.cpp`／`src/mtp_adaptive.hpp`**：完整保留 `--zh-tw-bias`、`T>0` Bandit 退檔與 `SPARK_V12_START_EAGLE=1`，並在 `T>0` EAGLE-3 staged-tap 路徑補齊 PR `#55` 的 `&& !ss.dflash_pending_batch` 與 `ss.dflash_pending_batch = false;` 保護。

---

## 3. 測試驗證與 Arm 27 vs Arm 28 A/B 實測結果

*(相同 8 路基準條件：`SPARK_V12_START_EAGLE=1`、`--preset v12-crown --no-global-sam --zh-tw-bias -3.0`、`DFlash2-zhTW-v2` + 3-Tap EAGLE-3)*

| 指標項目 | Arm 27（`v12.0.0-zhtw`） | Arm 28（`v12.0.1-zhtw`） | 差異 |
| :--- | :---: | :---: | :---: |
| **`DIAG MEAN`（10 題單流均速）** | `104.96` | **`107.91`** | **`+2.95 tok/s`** |
| `zh_tw_prose_t0` / `zh_tw_tech_t0` | `89.56` / `82.53` | **`92.49`** / **`84.51`** | `+2.93` / `+1.98` |
| `zh_tw_prose_t1` / `zh_tw_tech_t1` | `93.08` / `78.03` | `85.57` / **`90.20`** | `-7.51` / **`+12.17`** |
| `en_code_t0` / `en_code_t1`（diag） | `91.35` / `98.86` | **`110.14`** / **`101.68`** | **`+18.79`** / `+2.82` |
| `struct_json_en_t0` / `struct_json_zhtw_t0` | `153.42` / `125.86` | **`156.99`** / **`131.48`** | `+3.57` / **`+5.62`** |
| `zh_prose_low_t0` / `openclaw_zh_emoji_t1`（main） | `95.32` / `85.45` | **`101.44`** / **`90.06`** | **`+6.12`** / **`+4.61`** |
| `zh_code_t1` / `en_code_t0`（main） | `97.68` / `103.35` | `89.21` / `96.65` | `-8.47` / `-6.70` |
| **`conc_4_zh` 4 路繁中總吞吐** | `180.46` | **`187.09`** | **`+6.63 tok/s`** |
| **`conc_4_zh` 平均 TTFT** | `274.1 ms` | **`176.2 ms`** | **`-97.9 ms (-35.7%)`** |
| **`diag.c8_zh` 8 路繁中總吞吐** | `319.81` | **`324.64`** | **`+4.83 tok/s`** |
| **`T2W C1`（med / agg）** | `141.02` / `128.40` | **`142.47` / `129.60`** | **`+1.45` / `+1.20`** |
| **`T2W C2`（med / agg）** | `94.60` / `169.84` | **`95.03` / `173.19`** | **`+0.43` / `+3.35`** |
| **`T2W C3`（med / agg）** | `74.75` / `205.54` | **`75.46` / `212.48`** | **`+0.71` / `+6.94`** |
| **`T2W C4`（med / agg）** | `61.07` / `229.03` | **`62.96` / `236.97`** | **`+1.89` / `+7.94`** |
| **Prefill `8k / 32k / 64k`（tok/s）** | `9509 / 10770 / 10673` | **`9580 / 10800 / 10686`** | 全段領先 |
| **繁中純度（非引用簡體／均速）** | `0`（思維 `0`、可視 `0`）／`102.26` | **`0`（思維 `0`、可視 `0`）／`104.41`** | 純度持平、均速 `+2.15` |
| **Vision（4/4） / Tools（3/3） / Uncensored** | PASS / PASS / PASS | **PASS / PASS / PASS** | 全過（post-vision `88.37` vs `95.40`） |
| **CUDA Graph 重建／CUDA 錯誤** | `graph_destroys=0` / `0` | **`graph_destroys=0` / `0`** | 零重建、零錯誤 |

### 單元測試與專項驗證
- **CPU Host CI**：**100% PASS**（含 `test_dflash_batch_state`、`test_vision_positions`、`test_think_guard`、`test_vision_host`、`test_v12_evict` StartEagle 等全數通過）
- **GPU 單元測試（3/3 bit-exact PASS）**：`test_batch_mtp_ext`、`test_dflash2_head_dim`（`64`/`96`）、`test_v12_batch_dflash`（`B=4`/`B=8`）
- **PR `#55`**：`C1 → C4（共享前綴）→ C1 × 3` 共 `18/18` 成功、`graph_destroys=0`
- **PR `#62`**：`/v1/tokenize` messages 回傳 HTTP `200`（`19 tokens`）
- **PR `#63`**：無效 base64 圖片正確回傳 HTTP `400`
- **備註**：`extra` 的 `tb32` 思維鏈截斷字元數與 Arm 27 完全相同（`84` 字元），僅因該次可見回覆多輸出 LaTeX 直式乘法檢查而觸及 `max_tokens=256`。

---

## 4. 線上切換煙霧驗證（2026-12-30）

- `gx10-65a9`：`HEALTHY after 78s`（模型載入 `64.37 s`、`DFlash2` `3.53 s`、`GPU=77.73 GiB`、`KV Pool=1048576 tok (5.80 GiB)`、`PixtralVision=1.67 GiB`）
- 台灣繁中問答煙霧測試：HTTP `200`，`128 tok / 1.62s`（`78.93 e2e tok/s`），純繁體中文輸出
- 線上 PR `#62`（HTTP `200`，`count=19`）與 PR `#63`（HTTP `400`）皆通過
- Mac OpenClaw 端點：`:18789` HTTP `200`、`:8888/health` ready、`:19432/v1/embeddings` `dim=768`、`:18800` `Chrome/159.0.8154.112`
- `openclaw.json` 模型名稱已更新為 `NemoChonk-Nano-95B-A7B Heretic spark.cu v12.0.1-zhtw + DFlash2-zhTW-v2 + 4-way 1M KV + Vision (65a9 Primary)`

---

## 5. 即時回滾指令

```bash
# 回滾至 v12.0.0-zhtw (Arm 27, 保留原 worktree 未更動)
cp -a /home/momokokong/dspark-recipe/start-nemochonk-single.sh.bak.pre-v12.0.1-zhtw-cutover \
      /home/momokokong/dspark-recipe/start-nemochonk-single.sh
systemctl --user restart nemochonk-single.service

# 回滾至 v11.0.3-zhtw (Arm 24a)
cp -a /home/momokokong/dspark-recipe/start-nemochonk-single.sh.bak.pre-v12.0.0-zhtw-cutover \
      /home/momokokong/dspark-recipe/start-nemochonk-single.sh
systemctl --user restart nemochonk-single.service
```

---

## 6. 同步倉庫與發布連結

- **GitHub Fork**：https://github.com/momokokong/spark.cu/tree/v12.0.1-heretic-visfix-cjk（程式碼基底 `ccff0ee`、補丁 `124cc00` / `f730bdf`）
- **Hugging Face 引擎倉庫**：https://huggingface.co/momokokong/NemoChonk-Nano-95B-Heretic-spark-cu-v12-DGX-Spark（預編譯檔 `bin/spark-cu-v12.0.1-f730bdf-zhtw-visfix-cjk-bandit-aarch64-sm121a-cu131`）
- **Hugging Face Drafter**：https://huggingface.co/momokokong/NemoChonk-Nano-95B-Heretic-DFlash2-zhTW-v2
