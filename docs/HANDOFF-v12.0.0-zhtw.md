# OpenClaw 交接報告：`gx10-65a9` 正式線升級至 `spark.cu v12.0.0-zhtw` + `DFlash2-zhTW-v2`、服務搬移至 `5f79`、`qwen-web` 與 Watchdog 全面改動

- **交接日期**：2026-12-29（PST）
- **狀態**：✅ 已切換上線並完成 `65a9`／Mac OpenClaw／`5f79` 全跨機煙霧測試；`gx10-65a9` 已回歸**純單一 CUDA Context（僅 `spark-cu`）**；Mac OpenClaw 已回連 `LLM_MODE=nemochonk`（`:18789` HTTP `200`）
- **未觸動項目**：`gx10-5f79` 既有媒體三引擎（`comfyui.service` `:8188`、`ltx25-worker.service` `:8189`、`acestep-api.service` `:8001`、`antigravity-cli-daemon.service`）全程維持運作未重啟
- **已確認刪除項目**：
  - `NemoChonk-Nano-95B-A7B-DFlash2-v12`（`1.12 GB`，`/home/momokokong/spark-cu/models/NemoChonk-Nano-95B-A7B-DFlash2-v12` 已刪除確認不存在）
  - `DFlash2-Soup70`（`Arm 26b` 實測退步後已依指示刪除）

---

## 1. 目前正式線主力配置（`gx10-65a9` `nemochonk-single.service`）

| 項目 | 設定值 |
| :--- | :--- |
| **端點 / 模型別名** | `http://127.0.0.1:8888`（`deepseek-v4-flash-dspark`，經 Mac `com.openclaw.gx10-tunnel` 轉發） |
| **推論引擎** | `spark.cu v12.0.0-zhtw`（基底 `andginja/spark.cu` `ec12ece` + 移植／Bandit 補丁 commit `22ae5ea`） |
| **執行檔路徑** | `/home/momokokong/spark-cu-v12.0.0-zhtw-wt/build/spark-cu` |
| **執行檔 SHA-256** | `a92e7e76f1971088fb500b93725ed3c2225ad9e0f93ce8234653de6b7f20a503` |
| **主模型權重** | `/home/momokokong/models/NemoChonk-Nano-95B-A7B-Heretic` |
| **DFlash2 草稿模型（新增主力）** | `/home/momokokong/spark-cu/models/NemoChonk-Nano-95B-A7B-Heretic-DFlash2-zhTW-v2` |
| **DFlash2 權重 SHA-256** | `168c81e52797d5767dd138f5bc964854397579f59af313d1ff74f04ebe3c0fa8` |
| **EAGLE-3 草稿模型（起手／退檔）** | `/home/momokokong/spark-cu/models/eagle3_v7_heretic_zhtw_oc.safetensors`（3-Tap EAGLE-3） |
| **關鍵環境變數** | `SPARK_V12_START_EAGLE=1`（已於 live PID `3425993` `/proc/<pid>/environ` 驗證） |
| **Preset 與實戰參數** | `--preset v12-crown --zh-tw-bias -3.0 --mtp 4 --batch-mtp 4 --batch-mtp-max-b 4 --max-batch 4 --max-seq 262144 --kv-tokens 1048576`（保留 Global SAM） |
| **KV Pool 實戰／基準分離** | 實戰 `start-nemochonk-single.sh` 採用 **4 路 × 262,144 = `1,048,576` tok（`5.80 GiB`）**；A/B 基準腳本仍獨立帶入 `--max-batch 8 --kv-tokens 2097152` 維持 8 路對比 |
| **CUDA Context 純淨度** | **`nvidia-smi` 僅 1 個運算程序**：PID `3425993`（`spark-cu`，`88,951 MiB`） |
| **啟動腳本 / systemd Unit** | `/home/momokokong/dspark-recipe/start-nemochonk-single.sh` / `~/.config/systemd/user/nemochonk-single.service` |
| **保留的回滾／備用資產** | `v11.0.3-zhtw`（`d04eecc9...6259`）、`A19`（`649fc691...22c2`）、`DFlash2-zhTW`（v1）、`ACSI v8`、`dflash2_zhtw_10m/data/`（`155 GB`） |
| **磁碟可用空間** | `517 GiB`（`/dev/nvme0n1p2`，`353G / 916G`，使用率 `41%`） |

---

## 2. 被搬移之服務清單（`gx10-65a9` → `gx10-5f79`）與 `qwen-web` 完整改動

為徹底釋放 `gx10-65a9` 統一記憶體並讓主力 LLM 獨享單一 CUDA Context，下列服務已全數搬移至 `gx10-5f79`（已啟用 `Linger=yes`）並於 `65a9` 停用、備份 unit 檔後執行 **`mask`** 防止誤重啟：

### 2.1 搬移服務總表（`5f79` 現行運作中）

| 服務 Unit | 埠位 / 端點 | 資源 / 規格 | 在 `5f79` 狀態 | 在 `65a9` 狀態 |
| :--- | :--- | :--- | :--- | :--- |
| `openclaw-embedding.service` | `127.0.0.1:19432`（經 Mac 通道轉發） | `llama-server` + `embeddinggemma-2-BF16.gguf`，GPU `~724 MiB`，`dim=768` | `active` / `enabled` | `inactive` / **`masked`** |
| `openclaw-browser.service` | `127.0.0.1:18800`（經 Mac 通道轉發） | `/snap/bin/chromium` headless CDP（`Chrome/159.0.8154.112`），`openclaw-profile`（已清除遷移殘留之 `Singleton*` 鎖檔） | `active` / `enabled` | `inactive` / **`masked`** |
| `nsfw-worker.service` | `127.0.0.1:5099` | `Falconsai/nsfw_image_detection`，GPU `~552 MiB` | `active` / `enabled` | `inactive` / **`masked`** |
| `qwen-web.service` | **`0.0.0.0:5050`** | Gunicorn（`-w 1 --threads 4`）託管 Media Lab Web UI／API | `active` / `enabled` | `inactive` / **`masked`** |
| `qwen-web-llm-tunnel.service` | `127.0.0.1:8888 → 192.168.200.17:8888` | **新增**：透過 200GbE QSFP 直連與 `~/.ssh/id_ed25519_shared` 反向橋接 `65a9` 主力 LLM | `active` / `enabled` | （僅需於 `5f79` 運行） |
| `cloudflared-qwenweb.service` | 按需開啟（`trycloudflare.com`） | 已改用 `/usr/local/bin/cloudflared`，預設停用 | `inactive` / `disabled` | 已遷出（停用） |

> **註**：`65a9` 原始 4 個 `.service` 檔案已完整保留於 `/home/momokokong/.config/systemd/user.migrated-to-5f79-backup/`（並建立 `/dev/null` mask 符號連結），資料目錄亦未刪除，可隨時 `unmask` 復原回滾。

### 2.2 `qwen-web`（Media Lab Studio 3.5）完整改動明細

1. **新連線網址（舊 `65a9:5050` 已退役並 `mask`）**
   - 區域網路（LAN）：**`http://192.168.86.56:5050/`**（實測 HTTP `200`）
   - Tailscale：**`http://100.115.245.22:5050/`**（實測 HTTP `200`）
2. **環境設定檔改動（`5f79:~/.config/qwen-web/env`）**
   - `COMFY_HOST=127.0.0.1`（`comfyui:8188`、`ltx25-worker:8189`、`acestep-api:8001` 改走 `5f79` 本機 loopback，免跨機傳輸）
   - `LLM_API=http://127.0.0.1:8888/v1`
   - `LLM_FALLBACK_API=http://127.0.0.1:8888/v1`（供 `--enhance` 與 `--auto-subtitle` 透過 `qwen-web-llm-tunnel.service` 連回 `65a9:8888`）
3. **`qwen-web.service` 相依關係更新（`5f79`）**
   - `After=network.target nsfw-worker.service qwen-web-llm-tunnel.service`
   - `Wants=nsfw-worker.service qwen-web-llm-tunnel.service`
4. **`qwen-web/scripts/ctl.sh` 腳本改動（`5f79`，備份 `ctl.sh.bak-pre-5f79-local`）**
   - 新增本機 `gx10-5f79` 自動偵測（`LOCAL_HOSTNAME == "gx10-5f79"` 時預設 `COMFY_HOST=127.0.0.1`、`IS_LOCAL_5F79=1`），透過 `run_5f79()`／`run_5f79_script()` 直接本機執行 `systemctl --user` 與 `gc` 清理，消除對自身 `192.168.200.16` SSH 造成之 `Host key verification failed`。
   - `cmd_status` 新增顯示 `qwen-web-llm-tunnel` 單元狀態，並將 `:8888` 標籤由舊版 `Qwen4 SGLang+DFlash2` 更新為 `65a9 Primary NemoChonk spark.cu via qwen-web-llm-tunnel`。
   - `cmd_start`／`cmd_restart` 同步納入 `qwen-web-llm-tunnel`。
   - 實測 `./scripts/ctl.sh status` 與 `.venv/bin/python cli/qwen_gen.py --engine-status` 全數 `UP`。
5. **OpenClaw 呼叫端與文件同步（Mac `mokokong@100.109.194.70`，均留 `.bak-20261229` 備份）**
   - `~/.openclaw/workspace/AGENTS.md`：更新主機拓撲與 CLI 範例為 `ssh gx10-5f79 "cd /home/momokokong/.openclaw/workspace/qwen-web && .venv/bin/python cli/qwen_gen.py ..."`。
   - `~/.openclaw/workspace/skills/qwen-image-generate/SKILL.md`：更新 `ssh`／`scp` 對象由 `gx10-65a9` 改為 `gx10-5f79`。
   - `~/.openclaw/workspace/notes/ops-reference.md`：更新雙通道與服務分布說明。

---

## 3. Mac OpenClaw 通道拆分與 Watchdog 全面更新

### 3.1 Mac LaunchAgent SSH 通道拆分（備份 `com.openclaw.gx10-tunnel.plist.bak-pre-5f79-split`）

| LaunchAgent | 目標主機 | 轉發埠位 |
| :--- | :--- | :--- |
| `com.openclaw.gx10-tunnel` | `momokokong@192.168.86.57`（`gx10-65a9`） | `:8888`（主力 LLM）、`:18891`（Google Maps MCP 代理） |
| `com.openclaw.gx10-5f79-tunnel` | `momokokong@192.168.86.56`（`gx10-5f79`） | `:19432`（Embedding）、`:18800`（Chromium CDP） |

### 3.2 Watchdog 誤報與服務復活根因修復

- **根因**：13:30 PST 收到兩則 Telegram 自癒通知（`65a9 語意搜尋引擎`、`65a9 Chromium CDP`）係因 Mac 端 OpenClaw cron `f914543a`（每 30 分鐘）執行之 `mac-llm-watchdog.sh` 仍針對 `gx10-65a9` 巡檢並執行 `systemctl --user restart`，導致已搬移的兩個服務在 `65a9` 被重新拉起。
- **已完成修改**：
  1. **Mac `~/.openclaw/workspace/scripts/mac-llm-watchdog.sh`**（備份 `.bak-pre-5f79-split`）：
     - 分離 `HOST_65A9`／`HOST_5F79` SSH 存活檢查（`65a9` 離線不再提早中斷 `5f79` 巡檢）。
     - 拆分 `TUNNEL_65A9`（`8888/18891`）與 `TUNNEL_5F79`（`19432/18800`）檢查與獨立 `kickstart`。
     - `:19432`（`openclaw-embedding.service`）與 `:18800`（`openclaw-browser.service`）健康檢查與自癒重啟全數改指向 **`gx10-5f79`**，Telegram 報告文字同步更正為 `5f79`。
     - 新增 `Step D3`（以 `systemctl --user is-enabled` 防護，絕不觸動 `comfyui`/`ltx25-worker`/`acestep-api`）：巡檢並自癒 `5f79` 之 `qwen-web-llm-tunnel.service`、`nsfw-worker.service`（`:5099`）與 `qwen-web.service`（`:5050`）。
  2. **Mac `~/.openclaw/workspace/scripts/mac-gateway-liveness.sh`**（備份 `.bak-pre-5f79-split`）：Check 1 拆為 `TUNNEL_65A9`（`8888/18891`）與 `TUNNEL_5F79`（`19432/18800`）。
  3. **`65a9:/home/momokokong/dspark-recipe/llm-watchdog.sh`**（備份 `.bak.pre-v12.0.0-zhtw`）：更新自癒通知文案為 `spark.cu v12.0.0-zhtw + START_EAGLE + DFlash2-zhTW-v2 + 4-way 1M KV + Vision`。
  4. **`65a9:/home/momokokong/dspark-recipe/switch-llm-mode.sh`**（備份 `.bak.pre-v12.0.0-zhtw`）：切換 `nemochonk` 時同步更新 Mac `openclaw.json` 之 `vllm.models[0].name`，並移除 status 行舊版 `v7` 字樣。

---

## 4. 上線煙霧驗證結果（2026-12-29 13:41–13:42 PST）

- **`gx10-65a9` 啟動與記憶體**：
  - `HEALTHY after 66s`（引擎載入 `64.75 s`、`DFlash2` 載入 `3.53 s`、`GPU=77.73 GiB`、`KV Pool=1048576 tok (16384 pages x 64, 5.80 GiB)`、`PixtralVision=1.67 GiB`、`B=1..4`、`DFlash2=1(B=16,nvfp4)`、`eagle3_3tap=1`）
  - `/proc/3425993/environ`：確認含 `SPARK_V12_START_EAGLE=1`
  - `nvidia-smi`：**僅 1 個運算程序** `3425993, spark-cu, 88951 MiB`
  - 待機剩餘 `MemAvailable = 24,197 MiB`（`23.63 GiB`）、`Swap used = 197 MiB`
- **`gx10-65a9` API 與功能測試**：
  - `GET /health`：HTTP `200`（`{"status":"ok","ready":true,"model":"deepseek-v4-flash-dspark"}`）
  - `GET /v1/models`：HTTP `200`（`max_model_len: 262144`）
  - `GET /metrics`：HTTP `200`（`19,176 bytes`，`vllm:=127`、`spark_cu_=47`）
  - **繁體中文短問答（`max_tokens=128`）**：HTTP `200`，`128 tok / 1.39s`（`92.01 e2e tok/s`），純台灣繁中輸出（零簡體字）
  - **Tool Calling（`tool_choice: "auto"`）**：HTTP `200`，`0.66s`，正確呼叫 `get_host_status({"host": "gx10-65a9"})`
  - `nemochonk-watchdog.sh --check-only`：`rc=0`（靜音）；`llm-watchdog.sh`：`rc=0`（靜音）
- **Mac OpenClaw（`pshs-mbp.lan` / `100.109.194.70`）**：
  - `mac-llm-watchdog.sh`：`rc=0`（靜音）；`mac-gateway-liveness.sh`：`rc=0`（靜音）
  - `:18789` HTTP `200`、`:8888/health` HTTP `200`、`:19432/v1/embeddings` `dim=768`、`:18800/json/version` `Chrome/159.0.8154.112`
  - `openclaw.json`：`primary = vllm/deepseek-v4-flash-dspark`，名稱已同步為 `NemoChonk-Nano-95B-A7B Heretic spark.cu v12.0.0-zhtw + DFlash2-zhTW-v2 + 4-way 1M KV + Vision (65a9 Primary)`
- **`gx10-5f79` 媒體與搬移服務驗證**：
  - `qwen-web/scripts/ctl.sh status`：`comfyui`／`ltx25-worker`／`acestep-api`／`qwen-web-llm-tunnel`／`qwen-web`／`nsfw-worker` 全數 `UP`（`cloudflared` 依預期 `INACTIVE`）
  - `5f79:8888/health` HTTP `200`、`5f79:5050/api/health` HTTP `200`、`5f79:5099/health` HTTP `200`、`LAN 5f79:5050` HTTP `200`、`Tailscale 5f79:5050` HTTP `200`
  - `5f79` 待機 `MemAvailable = 111,124,436 kB`（`105.98 GiB`）
- **CPU Host CI 驗證（`spark-cu-v12.0.0-zhtw-wt`）**：`20/20` 單元測試全數通過（含 3 項 `StartEagle` 與 3 項 Tekken/HTTP/Scheduler）、`bash -n` 與 `py_compile` 皆通過、無超過 `5 MB` 之版控外檔案。

---

## 5. `v12.0.0-zhtw` + `DFlash2-zhTW-v2` 新能力與 A/B 實測總表

### 5.1 `DFlash2-zhTW-v2` 雙機 6-Epoch QAT + EMA 續訓驗證（`val.df5`，`7,840` blocks）
- Step 0 BF16：`AL_K15_T0 = 2.5992`、`AL_K15_T1 = 2.2260`、綜合 `2.4126`
- Step 0 QAT（NVFP4）：`AL_K15_T0 = 2.5869`、`AL_K15_T1 = 2.2157`、綜合 `2.4013`（`nvfp4_gap = -0.0113`）
- **Ep 6 Live QAT（贏家 `live_ep6`）**：**`AL_K15_T0 = 2.7437 (+0.1568)`**、**`AL_K15_T1 = 2.3701 (+0.1544)`**、**綜合 `2.5569 (+0.1556)`**
- Winner BF16 參考：`2.7408 / 2.3704 / 2.5556` → **完全消除 NVFP4 量化折損（`+0.0013`）**
- `alpha_T0[0..4]`：`[0.6480, 0.4804, 0.3897, 0.3311, 0.2800]`

### 5.2 同條件 8 路基準測試對比（`--max-batch 8 --kv-tokens 2097152 --zh-tw-bias -3.0`）

| 指標 | A24a (`v11.0.3` E3) | A25a (`v12.0.0` E3) | A25b (`v12` DFv12) | A25c (`v12` DF-zhTW) | A26a (`v12` Bandit+v1) | A26b (`v12` Bandit+Soup70) | **A27 (`v12` Bandit+v2 🏆)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`diag_mean` (10 題單流)** | `107.70` | `102.45` | `95.89` | `100.18` | `105.49` | `99.83` | **`104.96`** |
| **`zh_tw_prose_t1`** | `88.46` | `79.01` | `76.83` | `77.72` | `83.34` | `84.38` | **`93.08` (+4.62)** |
| **`struct_json_en_t0`** | `148.40` | `141.98` | `128.90` | `137.80` | `150.39` | `143.52` | **`153.42` (+5.02)** |
| **`struct_json_zhtw_t0 / t1`** | `115.25 / 111.38` | `110.98 / 109.87` | `113.93 / 118.03` | `128.41 / 92.19` | `123.99 / 103.73` | `106.23 / 106.26` | **`125.86 / 118.01`** |
| **`zh_code_t1 / en_code_t0`** | `94.41 / 94.10` | `97.22 / 98.51` | `89.25 / 99.29` | `90.88 / 95.12` | `94.07 / 99.52` | `95.93 / 101.49` | **`97.68 / 103.35`** |
| **`conc_4_zh` (4 併發繁中)** | `177.37` | `180.80` | `181.30` | `174.82` | `176.82` | `177.19` | **`180.46` (+3.09)** |
| **`c8_zh` (8 併發繁中)** | `317.10` | `324.93` | `311.81` | `319.17` | `320.67` | `317.05` | **`319.81` (+2.71)** |
| **Tech2Wild C1 (中位 / agg)** | `141.13 / 125.03` | `140.10 / 128.31` | `135.38 / 125.01` | `135.46 / 123.00` | `142.70 / 125.24` | `141.53 / 125.58` | **`141.02 / 128.40`** |
| **Tech2Wild C2 / C3 / C4** | `169.47 / 202.82 / 227.84` | `167.59 / 204.22 / 225.40` | `167.99 / 203.54 / 229.99` | `168.42 / 201.73 / 229.57` | `167.29 / 203.24 / 229.68` | `169.39 / 205.00 / 228.72` | **`169.84 / 205.54 / 229.03`** |
| **Prefill `8k / 32k / 64k`** | `9301.8 / 9842.7 / 10534.8` | `9526.7 / 10772.8 / 10671.6` | `9517.1 / 10742.8 / 10669.7` | `9549.1 / 10774.3 / 10650.6` | `9431.2 / 10771.1 / 10667.0` | `9507.0 / 10796.7 / 10683.0` | **`9509.4 / 10769.6 / 10673.4`** |
| **Purity (`<think>` / Vis 簡體 / `cn_it`)** | `0/0` / `3` | `0/0` / `2` | `0/0` / `2` | `0/0` / `3` | `0/0` / `2` | `0/0` / `2` | **`0/0` / `2`** |
| **Vision / Tools / `tb32_980`** | PASS / `3/3` / `True` | PASS / `3/3` / `True` | PASS / `3/3` / `False` | PASS / `3/3` / `False` | — / `3/3` / `False` | PASS / `3/3` / `True` | **PASS / `3/3` / `True`** |
| **`mem_end` (`extra` 剩餘 RAM)** | `21.02 GiB` | `21.10 GiB` | `19.83 GiB` | `19.74 GiB` | `19.84 GiB` | `19.91 GiB` | **`20.16 GiB`** |
| **`graph_destroys`** | `0` | `0` | `0` | `0` | `0` | `0` | **`0`** |

---

## 6. 多層即時回滾 SOP

### 6.1 回滾推論引擎（`v12.0.0-zhtw` → `v11.0.3-zhtw` / `A19` / 關閉 DFlash2）
```bash
# 方式 A：還原 v11.0.3-zhtw (A24a, 4 路 1M KV)
cp -a /home/momokokong/dspark-recipe/start-nemochonk-single.sh.bak.pre-v12.0.0-zhtw-cutover \
      /home/momokokong/dspark-recipe/start-nemochonk-single.sh
cp -a /home/momokokong/.config/systemd/user/nemochonk-single.service.bak.pre-v12.0.0-zhtw-cutover \
      /home/momokokong/.config/systemd/user/nemochonk-single.service
systemctl --user daemon-reload && systemctl --user restart nemochonk-single.service

# 方式 B：暫時關閉 DFlash2（僅留 v12.0.0-zhtw + 3-Tap EAGLE-3）
SPARK_DFLASH="" bash /home/momokokong/dspark-recipe/start-nemochonk-single.sh

# 方式 C：回滾至 A19（81b3420-zhtw）
SPARK_BIN=/home/momokokong/spark-cu-v10.7-main-zhtw/build/spark-cu \
SPARK_PRESET=v10-crown SPARK_DFLASH="" \
bash /home/momokokong/dspark-recipe/start-nemochonk-single.sh
```

### 6.2 回滾 KV Pool（4 路 1M → 8 路 2M）
```bash
cp -a /home/momokokong/dspark-recipe/start-nemochonk-single.sh.bak.pre-4way-kv \
      /home/momokokong/dspark-recipe/start-nemochonk-single.sh
systemctl --user restart nemochonk-single.service
```

### 6.3 將搬移服務由 `5f79` 復原回 `65a9`
```bash
# 1) 在 5f79 停用搬移服務
ssh momokokong@192.168.200.16 'systemctl --user disable --now openclaw-embedding openclaw-browser qwen-web nsfw-worker qwen-web-llm-tunnel'

# 2) 在 65a9 解除 mask 並還原原始 unit 檔
systemctl --user unmask openclaw-embedding.service openclaw-browser.service qwen-web.service nsfw-worker.service
cp -a /home/momokokong/.config/systemd/user.migrated-to-5f79-backup/*.service /home/momokokong/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now openclaw-embedding.service openclaw-browser.service qwen-web.service nsfw-worker.service

# 3) 在 Mac 還原單通道 plist 與 watchdog 備份
#    - ~/Library/LaunchAgents/com.openclaw.gx10-tunnel.plist.bak-pre-5f79-split（卸載並移除 com.openclaw.gx10-5f79-tunnel）
#    - ~/.openclaw/workspace/scripts/mac-llm-watchdog.sh.bak-pre-5f79-split
#    - ~/.openclaw/workspace/scripts/mac-gateway-liveness.sh.bak-pre-5f79-split
```

---

## 7. GitHub / Hugging Face 同步連結與 SHA-256

- **GitHub 分支**：https://github.com/momokokong/spark.cu/tree/v12.0.0-heretic-visfix-cjk（code `22ae5ea` / docs+patch+results：見本分支最新 commit）
- **統一補丁**：`patches/spark_cu_v12_0_0_ec12ece_zhtw_visfix_band0_bandit.patch`（SHA-256：`2d832ae1fb07f092a841ef8ffbf5d9f6e151e953fe13de6b143051ff4afdcefd`）
- **Hugging Face `DFlash2-zhTW-v2` 倉庫**：https://huggingface.co/momokokong/NemoChonk-Nano-95B-Heretic-DFlash2-zhTW-v2（commit `89f689ebbe359ca4ac5d3cbd6e178f992b527697`）
- **Hugging Face `spark.cu v12.0.0-zhtw` 倉庫**：https://huggingface.co/momokokong/NemoChonk-Nano-95B-Heretic-spark-cu-v12-DGX-Spark（commit `f5009f22b129c6fed507dd331091074c6c332770`）
