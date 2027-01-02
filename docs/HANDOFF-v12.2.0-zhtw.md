# NemoChonk-Nano-95B-A7B-Heretic × `spark.cu v12.2.0-zhtw` 交接報告

- **切換日期**：`2027-01-01`（`21:20 PST` / `2027-01-02T05:20Z`）
- **主力主機**：`gx10-65a9`（DGX Spark GB10 `sm_121a`，`121.63 GiB` UMA，純單一 CUDA Context）
- **服務狀態**：`nemochonk-single.service` `active`（`PID 2342713`，`89,217 MiB`，`MemAvailable = 21 GiB`，`Swap = 0 B`）

---

## 1. 版本、Commit 與雜湊值

- **Worktree / Branch**：`/home/momokokong/spark-cu-v12.2.0-zhtw-wt`（branch `v12.2.0-zhtw`）
- **Upstream 基準**：`andginja/spark.cu` **`v12.2.0`** @ `c5287f95`（含 PR `#82`、`#84`、`#85`、`#86`、`#87`、`#89`）
- **自訂 Commits**：
  - `57f8e85`：`zh-TW bias` / `Tier-1-zhTW` / `Band-0` / `Pixtral INTER_CUBIC`（含 `kMtpC1SampleGpuVariants=128` 整合 PR `#84` `cap_df_taps`）
  - `7b0c2ec`：`d_batch_ban_tok=nullptr` 對齊 `launch_rescore_candidates_fp8_batch_v9`
  - `8182259`：移植 opt-in `SPARK_V12_START_EAGLE=1`（`src/mtp_adaptive.hpp` + `tests/test_v12_evict.cpp`；`T > 0` 隨機取樣 Bandit 交由上游 PR `#84` 原生 `SPARK_V13_HYBRID_STOCH=true` 處理）
- **執行檔**：`/home/momokokong/spark-cu-v12.2.0-zhtw-wt/build/spark-cu`
  - SHA-256：`01720de6fb30a95402f54ee9782c6abf6ec2b2cc95e4d5c962d0b79b92b90104`
- **統一 Patch**：`patches/spark_cu_v12_2_0_c5287f95_zhtw_visfix_band0_starteagle.patch`
  - SHA-256：`ffdb599ff7f5cfdc6b8b54f3f774803e0e115d4cf06b08fe5d283db835363dc2`
- **Drafter 組合**：
  - `DFlash2-zhTW-v2-Soup70-v13`（`0.70 × DFlash2-zhTW-v2 + 0.30 × DFlash2-v13`，SHA-256 `291be108f2aa35730aab22c60857bdf96a61ab5b82a9bb33b56802d1c12a2b62`）
  - `eagle3_v7_heretic_zhtw_oc.safetensors`（3-Tap EAGLE-3）

## 2. 線上啟動參數（`start-nemochonk-single.sh`）

- `--preset v12-crown --no-global-sam --zh-tw-bias -3.0`
- `SPARK_V12_START_EAGLE=1`（`/proc/2342713/environ` 已確認）
- `--mtp 4 --batch-mtp 4 --batch-mtp-max-b 4 --max-batch 4 --max-seq 262144 --kv-tokens 1048576`（實戰 4 路 `1M` KV Pool，`5.86 GiB`）
- 啟動日誌：`Loaded in 34.47 s | GPU=77.73 GiB | KV Pool=1048576 tok (16384 pages x 64, 5.86 GiB)`，`DFlash2` `0.27 s`
- Live 煙霧測試：
  - 台灣繁中：`128 tok / 1.62 s (79.12 e2e tok/s)`、`chunks=126`、`parse_errors=0`、`finish_reasons=['length']`
  - `thinking: false`：**`first_kind=content`、`53.6 ms`、`reason_ch=0`、`ctok=2`、`finish_reasons=['stop']`、`text='玉山'`**

## 3. 上游 `v12.2.0` 主要更新與單元測試

- **PR `#89`（fixes `#88`）**：關閉思考時改於預填 `[THINK][/THINK]` **之前**存檔 prefix-cache snapshot，徹底修復 `v12.1.1` 多輪圖文 Turn 2 快取斷裂（`0/503 → 401/503 @ 154.81 ms`）。
- **PR `#82`**：圖片請求 snapshot segment 切為 `32K` 分段，防止長圖文釘住數 GiB 隱藏緩衝記憶體。
- **PR `#84`**：`sm_121a` Dense MMA / QTIP HMMA（`v12-turbo` 用）＋上游原生 `T > 0` DFlash2/EAGLE-3 隨機取樣 Bandit（`SPARK_V13_HYBRID_STOCH=true`、`cap_df_taps`）。
- **PR `#85` + `#87`**：`[TOOL_CALLS]` 工具名稱防護（避免 `T > 0` 輸出未宣告工具名）＋選用 `SPARK_REASONING_REPLAY_TURNS`（預設 `0`）。
- **PR `#86`**：`>524K` 長文分塊 prefill prefix-cache 檢查點。
- **CPU Host CI**：100% PASS（含 `test_tool_name_guard`、`test_v12_prefix_plan`、`test_v12_evict`、`test_tekken`、`test_http_server`、`test_scheduler`）。
- **GPU 回歸測試**：`test_batch_mtp_ext`、`test_dflash2_head_dim`、`test_v12_batch_dflash` 3/3 bit-exact PASS。

## 4. 四方 A/B 實測總表（皆搭 `DFlash2-zhTW-v2-Soup70-v13`、`B=8` / `2M KV`）

| 指標 | A29c (`v12.1.0`) | A30 (`v12.1.1+PR#82`) | **A31a (`v12.2.0 SE=1`，線上)** | A31b (`v12.2.0 SE=0`) |
| :--- | :---: | :---: | :---: | :---: |
| `img_prefix_cache` Turn 2 | `401 / 501` (`174.4 ms`) | `0 / 503` (`391.4 ms`) | **`401 / 503` (`154.8 ms`)** | — |
| `enable_thinking: false` TTFT | `128.8 ms` (`4 tok`) | `86.5 ms` (`2 tok`) | **`84.6 ms` (`2 tok`)** | — |
| `thinking: false` TTFT | `396.4 ms` (`107 ch`) | `65.8 ms` (`0 ch`) | **`63.1 ms` (`0 ch`)** | — |
| Staggered C4 (`~16.2K`) TTFT | `[7155, 6126, 5209, 4153]` | `[1504, 2056, 2604, 3161]` | **`[1613, 2383, 3134, 3891]`** | — |
| `warm_8k / warm_32k` TTFT | `45.98 / 49.77 ms` | `6.34 / 6.36 ms` | **`23.78 / 26.37 ms`** | — |
| `cold_8k / 32k / 64k` prefill | `9627 / 10793 / 10681` | `10008 / 10944 / 10804` | **`9820 / 10826 / 10735`** | — |
| `DIAG` 10-case 平均 | `106.30` | `104.60` | `100.52` | **`106.74`** |
| `openclaw_zh_emoji_t1` | **`91.50`** | `90.75` | `90.03` | `86.84` |
| `DIAG c8_zh`（8 路繁中） | **`372.97`** (`748/1326`) | `321.88` (`664/1400`) | `351.07` (`755/1343`) | `328.02` (`678/1396`) |
| `CJK conc_4_zh`（4 路繁中） | **`195.65`** | `182.71` | `187.20` | `187.83` |
| `T2W C1 agg`（med） | **`130.39`** (`142.16`) | `126.07` (`137.27`) | `130.16` (**`143.60`**) | `127.44` (`136.63`) |
| `T2W C4 agg`（med） | **`239.45`** (`64.73`) | `237.91` (`63.14`) | `238.30` (`63.63`) | `236.34` (`62.56`) |
| Purity / Vision / Tools / SSE | `v=0,t=0` / `4/4` / `3/3` / `ok` | `v=0,t=0` / `4/4` / `3/3` / `ok` | **`v=0,t=0` / `4/4` / `3/3` / `ok`** | — |
| `graph_destroys` / `CUDA err` | `0` / `0` | `0` / `0` | **`0` / `0`** | **`0` / `0`** |

## 5. 即時回滾指令

```bash
# 回滾至 v12.1.0-zhtw + Soup70-v13 (Arm 29c)
cp -a /home/momokokong/dspark-recipe/start-nemochonk-single.sh.bak.pre-v12.2.0-zhtw-cutover \
      /home/momokokong/dspark-recipe/start-nemochonk-single.sh
systemctl --user restart nemochonk-single.service

# 再往前一級：回滾至 v12.0.1-zhtw + DFlash2-zhTW-v2 (Arm 28)
cp -a /home/momokokong/dspark-recipe/start-nemochonk-single.sh.bak.pre-v12.1.0-zhtw-cutover \
      /home/momokokong/dspark-recipe/start-nemochonk-single.sh
systemctl --user restart nemochonk-single.service
```

保留的回滾目錄：`/home/momokokong/spark-cu-v12.1.0-zhtw-wt`、`/home/momokokong/spark-cu-v12.0.1-zhtw-wt`、`/home/momokokong/spark-cu/models/NemoChonk-Nano-95B-A7B-Heretic-DFlash2-zhTW-v2`。

## 6. 三機服務拓撲確認

- **`gx10-65a9`**：純單一 CUDA Context 主力 `nemochonk-single.service`（`:8888`）。
- **`gx10-5f79`**：未觸動（`openclaw-embedding:19432`、`openclaw-browser:18800`、`qwen-web:5050`、`nsfw-worker:5099`、`qwen-web-llm-tunnel:8888`）。
- **Mac OpenClaw（`100.109.194.70`）**：`:18789`、`:8888/health`、`:19432/health`、`:18800/json/version` 全數 `HTTP 200`；`openclaw.json` 已更新為 `v12.2.0-zhtw + DFlash2-Soup70-v13`。
