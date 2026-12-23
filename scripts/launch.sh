#!/usr/bin/env bash
# spark.cu — Bare-Metal C++17 / CUDA 13 Launcher for Mistral 5 Nano (95B-A7B) on 1x DGX Spark
#
# Usage:
#   MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview ./scripts/launch.sh [profile] [port]
#   MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview EAGLE3_FILE=/path/to/eagle3_v9_stock_20k.safetensors SPECTRAL_HFILE=/path/to/spectral_w1_hw1_v9.bin ./scripts/launch.sh v9-lossless 8080
#   MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Blackfrost-Derisked EAGLE3_FILE=/path/to/eagle3_v8_blackfrost_wild10k.safetensors SPECTRAL_HFILE=/path/to/spectral_w1_hw1_v9.bin ./scripts/launch.sh v9-lossless 8080
#
# Profiles:
#   v9-lossless (RECOMMENDED FLAGSHIP)      : Certified Exact k=10 Native MXFP4-S2 + 26/28 Spectral Conformal W1 (H_w1) + KL-Budget Arbitrage + FP32 GDP + 8K Prefill + 5.5ms Warm 8K + FP8 Vision
#                                             Stock + 20K 3-Tap:      116.8 C1 (Math 151.7) | 276.0 C16 | 351.7 C32 | 8,045 Cold 8K | KL=0.00926 | 82.3% GPQA | 81.8% MMLU-Pro | 69% LCB | 55.7 GiB
#                                             Uncensored + 10K 3-Tap: 111.8 C1 | KL=0.00926 | 7/7 Parity
#   v9-lossless-turbo (4-BIT SPEED RECORD)  : v9-lossless + V9EdgeProtected adaptive routing (sched=6, k_min=6, mass=0.955, ratio=0.045)
#                                             Stock + 20K 3-Tap:      123.4 C1 (Math 153.2, Format 141.6) | KL=0.01164 (Top5 100.0%)
#   v9-exact                                : Pure Exact k=10 + FP32 GDP + KL-Budget Arbitrage (no Spectral W1 basis needed)
#   v7-lossless                             : v7 Native MXFP4-S2 + Dual-Stream + INT4/FP8 (104.5 C1, KL=0.030)
#   v7-turbo    (2.25-BPW MAX SPEED)        : 2.25 bpw LDLQ MoE + Q3_NL TC + LExI-3 + MXFP4-S2 + Dual-Stream + 3-Tap EAGLE-3 (132.6 C1 / 328.7 C16)
#   v6-crown / v6-lossless / v6-turbo       : Legacy v6 profiles
#
# Optional env vars:
#   SPARK_HOST=0.0.0.0 SPARK_MAX_SEQ=65536 SPARK_KV_TOKENS=1048576 SPARK_MAX_BATCH=32 SPARK_BATCH_MTP=2 SPARK_NO_VISION=0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN="${SPARK_BIN:-$ROOT_DIR/build/spark-cu}"
MODEL_DIR="${MODEL_DIR:-}"
LDLQ_FILE="${LDLQ_FILE:-}"
EAGLE3_FILE="${EAGLE3_FILE:-}"
SPECTRAL_HFILE="${SPECTRAL_HFILE:-}"

if [ -z "$MODEL_DIR" ]; then
  echo "ERROR: Set MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview" >&2
  exit 1
fi

DEFAULT_MODE="v9-lossless"
MODE="${1:-$DEFAULT_MODE}"
PORT="${2:-8080}"
HOST="${SPARK_HOST:-0.0.0.0}"
MAX_SEQ="${SPARK_MAX_SEQ:-65536}"
KV_TOKENS="${SPARK_KV_TOKENS:-1048576}"
MAX_BATCH="${SPARK_MAX_BATCH:-32}"
BATCH_MTP="${SPARK_BATCH_MTP:-2}"
SERVED_NAME="${SPARK_SERVED_NAME:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"

require_ldlq() {
  if [ -z "$LDLQ_FILE" ] || [ ! -f "$LDLQ_FILE" ]; then
    echo "ERROR: Profile '$MODE' requires LDLQ_FILE=/path/to/moe_wht64_ldlq_225.bin (or _325.bin for v6-crown)" >&2
    echo "       Download it from HuggingFace or run profile 'v9-lossless' (native MXFP4)." >&2
    exit 1
  fi
}

E3_FLAGS=()
if [ -n "$EAGLE3_FILE" ]; then
  if [ ! -f "$EAGLE3_FILE" ]; then
    echo "ERROR: EAGLE3_FILE not found: $EAGLE3_FILE" >&2
    exit 1
  fi
  E3_FLAGS=(--eagle3-mtp "$EAGLE3_FILE")
fi

SP_FLAGS=()
if [ -n "$SPECTRAL_HFILE" ]; then
  if [ ! -f "$SPECTRAL_HFILE" ]; then
    echo "ERROR: SPECTRAL_HFILE not found: $SPECTRAL_HFILE" >&2
    exit 1
  fi
  SP_FLAGS=(--w1-spectral-hfile "$SPECTRAL_HFILE")
fi

case "$MODE" in
  v9-lossless)
    FLAGS=(--preset v9-lossless --mtp 4 --no-mtp-morph --batch-mtp "$BATCH_MTP" "${SP_FLAGS[@]}" "${E3_FLAGS[@]}") ;;
  v9-lossless-turbo)
    FLAGS=(--preset v9-lossless-turbo --mtp 4 --no-mtp-morph --batch-mtp "$BATCH_MTP" "${SP_FLAGS[@]}" "${E3_FLAGS[@]}") ;;
  v9-exact)
    FLAGS=(--preset v9-exact --mtp 4 --no-mtp-morph --batch-mtp "$BATCH_MTP" "${E3_FLAGS[@]}") ;;
  v7-lossless)
    FLAGS=(--preset v7-lossless --mtp 3 --batch-mtp "$BATCH_MTP" "${E3_FLAGS[@]}") ;;
  v7-lossless-k10)
    FLAGS=(--preset v7-lossless-k10 --mtp 3 --batch-mtp "$BATCH_MTP" "${E3_FLAGS[@]}") ;;
  v7-turbo)
    require_ldlq
    FLAGS=(--preset v6-turbo --moe-wht64-file "$LDLQ_FILE" --mxfp4-s2 --dual-stream-moe --quant-router fp8 --quant-mtp int4 --mtp-moe-quant mxfp4 --mtp-moe-k 8 --mtp-fp8-kv --draft-vocab 65536 --mtp 3 --batch-mtp "$BATCH_MTP" "${E3_FLAGS[@]}") ;;
  v6-lossless|v6-lossless-k8)
    FLAGS=(--preset v6-lossless --mtp 3 --batch-mtp "$BATCH_MTP") ;;
  v6-lossless-k10)
    FLAGS=(--preset v6-lossless-k10 --mtp 3 --batch-mtp "$BATCH_MTP") ;;
  v6-crown|v6-crown-q3-ldlq)
    require_ldlq
    FLAGS=(--preset v6-crown --moe-wht64-file "$LDLQ_FILE" --mtp 3 --batch-mtp "$BATCH_MTP") ;;
  v6-turbo|v6-turbo-max)
    require_ldlq
    FLAGS=(--preset v6-turbo --moe-wht64-file "$LDLQ_FILE" --mtp 3 --batch-mtp "$BATCH_MTP") ;;
  v4|v4-crown99|crown99)
    require_ldlq
    FLAGS=(--preset hyper --quant-mtp bf16 --moe-wht64-file "$LDLQ_FILE" --moe-k-min 6 --moe-tail-thresh 1.0 --mtp 3 --batch-mtp "$BATCH_MTP" --fast-lm-head --prompt-lookup) ;;
  lossless)
    FLAGS=(--preset hyper --mtp 3 --batch-mtp "$BATCH_MTP" --fast-lm-head --prompt-lookup) ;;
  *)
    echo "Unknown profile: $MODE (use v9-lossless|v9-lossless-turbo|v9-exact|v7-lossless|v7-turbo|v6-lossless|v6-crown|v6-turbo)" >&2
    exit 1 ;;
esac

EXTRA=()
if [ "${SPARK_NO_VISION:-0}" = "1" ]; then
  EXTRA+=(--no-vision)
fi
if [ "${SPARK_FREE_MXFP4_PREFILL:-0}" = "1" ]; then
  EXTRA+=(--free-mxfp4-prefill)
fi

exec "$BIN" \
  --model "$MODEL_DIR" \
  --serve --host "$HOST" --port "$PORT" \
  --max-batch "$MAX_BATCH" \
  --max-seq "$MAX_SEQ" \
  --kv-tokens "$KV_TOKENS" \
  --served-model-name "$SERVED_NAME" \
  "${FLAGS[@]}" "${EXTRA[@]}"
