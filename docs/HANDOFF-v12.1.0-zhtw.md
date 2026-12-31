# NemoChonk-Nano-95B-A7B-Heretic × `spark.cu v12.1.0-zhtw` + `DFlash2-zhTW-v2-Soup70-v13` 交接報告（2026-12-31）

## 1. 線上部署總覽（`gx10-65a9`）

| 項目 | 設定／實測值 |
| :--- | :--- |
| **主機角色** | `gx10-65a9`（純單一 CUDA Context 主力 LLM；`gx10-5f79` 媒體與搬移服務未觸動） |
| **服務名稱** | `nemochonk-single.service`（端點 `http://127.0.0.1:8888/v1`，對外模型名 `deepseek-v4-flash-dspark`） |
| **模型權重** | `/home/momokokong/models/NemoChonk-Nano-95B-A7B-Heretic`（`59 GiB`） |
| **引擎版本** | **`spark.cu v12.1.0-zhtw`**（上游 `origin/main` `f2097a3` ＋ 自訂 `a9517ac` / `865a2cb` / `46be211`） |
| **執行檔路徑** | `/home/momokokong/spark-cu-v12.1.0-zhtw-wt/build/spark-cu` |
| **執行檔 SHA-256** | `797515174df66720d7fbd2b552a7f48a45da819dd82f36c2212dff240878005f` |
| **統一補丁 SHA-256** | `67bb26829defd0b90062f903c8dc36fb0ed6c836907cc04cacf6f3917b18f49d`（`patches/spark_cu_v12_1_0_f2097a3_zhtw_visfix_band0_bandit.patch`） |
| **Drafter 組合** | `SPARK_V12_START_EAGLE=1` ＋ **`DFlash2-zhTW-v2-Soup70-v13`**（`0.70 × DFlash2-zhTW-v2 ＋ 0.30 × andginja/DFlash2-v13`，`1.12 GB`，SHA-256 `291be108f2aa35730aab22c60857bdf96a61ab5b82a9bb33b56802d1c12a2b62`）＋ 3-Tap EAGLE-3 |
| **Preset 與實戰參數** | `--preset v12-crown --zh-tw-bias -3.0 --mtp 4 --batch-mtp 4 --batch-mtp-max-b 4 --max-batch 4 --max-seq 262144 --kv-tokens 1048576`（保留 Global SAM） |
| **KV Pool 實戰／基準** | 實戰 `4` 路 × `262,144` = **`1,048,576` tok（`5.86 GiB`）**；A/B 基準腳本維持 `8` 路 × `262,144` = `2,097,152` tok 對比 |
| **上線後啟動與資源** | **`HEALTHY after 40s`**（模型載入 **`34.37 s`**、`DFlash2` **`0.26 s`**，`GPU=77.73 GiB`，`nvidia-smi=89,217 MiB`），待機 `MemAvailable = 21 GiB`，`Swap = 0 B`，磁碟可用 `739 GiB` |

---

## 2. 本次升級亮點（`v12.0.1-zhtw` → `v12.1.0-zhtw`）

併入上游 [`andginja/spark.cu v12.1.0`](https://github.com/andginja/spark.cu/releases/tag/v12.1.0)（`f2097a3`）：
- **PR `#80` 平行管線載入**：磁碟 I/O 與 GPU packing 重疊，冷啟動 **`64.61 s → 34.37 s`（1.88×）**，`DFlash2` 載入 **`3.76 s → 0.26 s`（14×）**。
- **PR `#76`（修復 `v12.0.2` 重大 regression）**：修正串流 `/v1/chat/completions` 結尾 SSE chunk 缺 `}` 的問題，實測 **`57/57` chunk、`parse_errors=0`**。
- **PR `#72`**：`think_guard` 新增 8-gram novelty tracker，避免誤截斷結構化表格／JSON。
- **PR `#75`**：`safetensors`／`PEagle3V9` mmap prefault（提升 UMA driver 模式穩定度）。
- **CUDA 13.0 `--split-compile=0` 修復**：消除 GDP Chunk-WY prefill stack spill。
- **PR `#57/#64/#68/#70/#78`**：N1X `sm_121a` 文件、opt-in per-stream telemetry、nvcc 平行化、架構文件與 Prometheus `model_name` label。
- **Model Soup（`DFlash2-zhTW-v2-Soup70-v13`）**：與自訓 `DFlash2-zhTW-v2` 100% 同構（`5L / 16Q-2KV / inter=6144 / B=16 / taps=[5,21,39,57,72]`，`81/81` 張量對齊、零 NaN/Inf），以 `float32` 做 `0.70/0.30` 融合後轉回 `bfloat16`。

---

## 3. 四方 A/B 實測結果（Arm 28 線上 vs Arm 29a／29b／29c）

*(相同 8 路基準條件：`SPARK_V12_START_EAGLE=1`、`--preset v12-crown --no-global-sam --zh-tw-bias -3.0`)*

| 指標項目 | **A28**（`v12.0.1` + `zhTW-v2`） | **A29a**（`v12.1.0` + `zhTW-v2`） | **A29b**（`v12.1.0` + 純 `v13`） | **A29c 線上**（`v12.1.0` + `Soup70-v13`） |
| :--- | :---: | :---: | :---: | :---: |
| **冷啟動 (`Loaded in`)** | `64.61 s` | `34.35 s` | `34.76 s` | **`34.53 s`** |
| **DFlash2 載入** | `3.76 s` | `0.27 s` | `0.27 s` | **`0.27 s`** |
| **`DIAG MEAN`（10 題單流）** | `107.91` | **`109.50`** | `104.99` | `106.30` |
| `diag.zh_tw_prose_t0` / `t1` | `92.49` / `85.57` | **`96.30`** / `90.45` | `95.33` / `91.13` | `93.35` / **`92.24`** |
| `main.openclaw_zh_emoji_t1` | `90.06` | `90.95` | `91.11` | **`91.50`** |
| **`conc_4_zh` 4 路繁中總吞吐** | `187.09` | `183.17` | `179.05` | **`195.65` (`+8.56`)** |
| **`conc_4_zh` 平均 TTFT** | `176.3 ms` | `178.1 ms` | `202.1 ms` | `183.0 ms` |
| **`diag.c8_zh` 8 路繁中總吞吐** | `324.64` | `329.46` | `335.44` | **`372.97` (`+48.33`)** |
| **`T2W C1` (med / agg)** | `142.47` / `129.60` | `141.91` / `128.23` | `140.38` / `128.56` | `142.16` / **`130.39`** |
| **`T2W C2 / C3 / C4` (agg)** | `173.19 / 212.48 / 236.97` | `174.48 / 213.88 / 239.48` | `171.62 / 216.56 / 240.20` | `171.45 / 211.92 / 239.45` |
| **Prefill `8k / 32k / 64k`** | `9580 / 10800 / 10686` | `9589 / 10794 / 10691` | `9650 / 10793 / 10696` | `9627 / 10793 / 10681` |
| **繁中純度（非引用簡體／均速）** | `0 / 0` (`104.4`) | `0 / 0` (`104.0`) | `0 / 0` (`105.6`) | **`0 / 0` (`105.0`)** |
| **Vision (4/4) / Tools (3/3)** | PASS / `3/3` | PASS / `3/3` | PASS / `3/3` | **PASS / `3/3`** |
| **`tb32_980` / Uncensored** | `False` / `True` | `False` / `True` | `False` / `True` | **`True` / `True`** |
| **`graph_destroys` / CUDA 錯誤** | `0 / 0` | `0 / 0` | `0 / 0` | **`0 / 0`** |

- **單元測試**：CPU Host CI **100% PASS**；GPU 單元測試 **`3/3` bit-exact PASS**（`test_batch_mtp_ext`、`test_dflash2_head_dim`、`test_v12_batch_dflash`）。
- **線上煙霧**：繁中問答 HTTP `200`（`128 tok / 1.31s = 97.93 e2e tok/s`）、PR `#76` live SSE `chunks=57 parse_errors=0 finish_reasons=['stop']`、Mac 端點 `:18789` HTTP `200`、`:8888/health` ready、`:19432` `dim=768`、`:18800` `Chrome/159.0.8154.112`。

---

## 4. 即時回滾指令

```bash
# 回滾至 v12.0.1-zhtw + DFlash2-zhTW-v2 (Arm 28)
cp -a /home/momokokong/dspark-recipe/start-nemochonk-single.sh.bak.pre-v12.1.0-zhtw-cutover \
      /home/momokokong/dspark-recipe/start-nemochonk-single.sh
systemctl --user restart nemochonk-single.service

# 回滾至 v12.0.0-zhtw + DFlash2-zhTW-v2 (Arm 27)
cp -a /home/momokokong/dspark-recipe/start-nemochonk-single.sh.bak.pre-v12.0.1-zhtw-cutover \
      /home/momokokong/dspark-recipe/start-nemochonk-single.sh
systemctl --user restart nemochonk-single.service
```

---

## 5. 發布倉庫連結

- **GitHub Fork**：https://github.com/momokokong/spark.cu/tree/v12.1.0-heretic-visfix-cjk
- **Hugging Face 引擎倉庫**：https://huggingface.co/momokokong/NemoChonk-Nano-95B-Heretic-spark-cu-v12-DGX-Spark（`bin/spark-cu-v12.1.0-46be211-zhtw-visfix-cjk-bandit-aarch64-sm121a-cu131`）
- **Hugging Face Drafter 倉庫**：https://huggingface.co/momokokong/NemoChonk-Nano-95B-Heretic-DFlash2-zhTW-v2（新增 `soup70-v13/`）
