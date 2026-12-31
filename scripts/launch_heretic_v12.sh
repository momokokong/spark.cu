#!/usr/bin/env bash
# Launch NemoChonk-Nano-95B-A7B-Heretic with spark.cu v12.1.0-zhtw (f2097a3+46be211, PR #57/#64/#68/#70/#72/#75/#76/#78/#80) + START_EAGLE + DFlash2-zhTW-v2-Soup70-v13
# Default: 4-way 1M KV Pool (live OpenClaw serving). Override PARALLEL=8 SPARK_KV_TOKENS=2097152 for 8-way benchmarks.
set -euo pipefail

SPARK_BIN="${SPARK_BIN:-$(dirname "$0")/../build/spark-cu}"
SPARK_MODEL="${SPARK_MODEL:-/home/momokokong/models/NemoChonk-Nano-95B-A7B-Heretic}"
SPARK_EAGLE3="${SPARK_EAGLE3:-/home/momokokong/spark-cu/models/eagle3_v7_heretic_zhtw_oc.safetensors}"
SPARK_DFLASH="${SPARK_DFLASH:-/home/momokokong/spark-cu/models/NemoChonk-Nano-95B-A7B-Heretic-DFlash2-zhTW-v2-Soup70-v13}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8888}"
ALIAS="${ALIAS:-deepseek-v4-flash-dspark}"
PARALLEL="${PARALLEL:-4}"
CTX_PER_SLOT="${CTX_PER_SLOT:-262144}"
SPARK_KV_TOKENS="${SPARK_KV_TOKENS:-1048576}"
SPARK_MTP="${SPARK_MTP:-4}"
SPARK_BATCH_MTP="${SPARK_BATCH_MTP:-$PARALLEL}"
SPARK_BATCH_MTP_MAX_B="${SPARK_BATCH_MTP_MAX_B:-$PARALLEL}"
SPARK_ZH_TW_BIAS="${SPARK_ZH_TW_BIAS:--3.0}"
SPARK_PRESET="${SPARK_PRESET:-v12-crown}"
export SPARK_V12_START_EAGLE="${SPARK_V12_START_EAGLE:-1}"

ARGS=(
  --model "$SPARK_MODEL"
  --serve
  --host "$HOST"
  --port "$PORT"
  --served-model-name "$ALIAS"
  --preset "$SPARK_PRESET"
  --mtp "$SPARK_MTP"
  --batch-mtp "$SPARK_BATCH_MTP"
  --batch-mtp-max-b "$SPARK_BATCH_MTP_MAX_B"
  --max-batch "$PARALLEL"
  --max-seq "$CTX_PER_SLOT"
  --kv-tokens "$SPARK_KV_TOKENS"
)
if [ -n "$SPARK_ZH_TW_BIAS" ] && [ "$SPARK_ZH_TW_BIAS" != "0" ]; then
  ARGS+=(--zh-tw-bias "$SPARK_ZH_TW_BIAS")
fi
if [ -n "$SPARK_EAGLE3" ]; then
  ARGS+=(--eagle3-mtp "$SPARK_EAGLE3")
fi
if [ -n "$SPARK_DFLASH" ]; then
  ARGS+=(--dflash "$SPARK_DFLASH")
fi

exec "$SPARK_BIN" "${ARGS[@]}" "$@"
