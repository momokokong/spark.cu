#!/usr/bin/env bash
# spark.cu — Bare-Metal C++17 / CUDA 13 Launcher for Mistral 5 Nano (95B-A7B) on 1x DGX Spark
#
# Usage:
#   MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview EAGLE3_FILE=/path/to/eagle3_v10_crown.safetensors ./scripts/launch.sh [profile] [port]
#   MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview EAGLE3_FILE=/path/to/eagle3_v10_crown.safetensors QTIP_W1_FILE=/path/to/v10_turbo_qtip2b_eora16_6lprot.bin ./scripts/launch.sh v10-turbo 8080
#
# Flagship v10.0 Profiles:
#   v10-crown    (RECOMMENDED DEFAULT)      : Native 4-bit MXFP4 + Edge-Protected Adaptive Routing + Bit-Plane W1 + 3-Tier FR-Spec + Renewal-Reward Morph + FP16 GDP + DoSA++ + Vision
#                                             136.7 C1 median (Coding 141.0, Math 152.8, Prose 138.6) | 0.0100 KL (100.0% Top-5) | 0 extra quant files
#   v10-lossless (STRICT EXACT k=10)        : Pure Native 4-bit MXFP4 Exact k=10 + Bit-Plane W1 (c=0.45) + 3-Tier FR-Spec + Renewal-Reward Morph + FP16 GDP + DoSA++ + Vision
#                                             131.1 C1 median (Format 169.9, Math 153.7, Coding 136.6) | 288.4 C16 | 373.8 C32 | 0.00891 KL (100.0% Top-5) | 7/7 Parity
#   v10-turbo    (MAX SPEED + 962-CERT)     : 3INST QTIP-2b + SVD-EoRA r=16 (22L W1, 6L MXFP4-protected) + 100% Native MXFP4 W2 (requires QTIP_W1_FILE, 10.31 GiB)
#                                             144.1 C1 median (Math 168.0, HTML 164.5, Coding 144.1) | Code 512t 103.2 | 292.0 C16 | 373.5 C32 | 0.034 KL | 79.12% / 80.64% 962-Cert
#   v10-exact                               : Bit-exact Bit-Plane W1 (c=1.0) + exact k=10 native 4-bit MXFP4
#
# Legacy Profiles:
#   v9-lossless / v9-lossless-turbo / v9-exact / v7-lossless / v7-turbo / v6-crown / v6-lossless / v6-turbo
#
# Optional env vars:
#   SPARK_HOST=0.0.0.0 SPARK_MAX_SEQ=65536 SPARK_KV_TOKENS=1048576 SPARK_MAX_BATCH=32 SPARK_BATCH_MTP=8 SPARK_NO_VISION=0 SPARK_BITPLANE_INPLACE=0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN="${SPARK_BIN:-$ROOT_DIR/build/spark-cu}"
MODEL_DIR="${MODEL_DIR:-}"
QTIP_W1_FILE="${QTIP_W1_FILE:-}"
LDLQ_FILE="${LDLQ_FILE:-}"
EAGLE3_FILE="${EAGLE3_FILE:-}"
SPECTRAL_HFILE="${SPECTRAL_HFILE:-}"

if [ -z "$MODEL_DIR" ]; then
  echo "ERROR: Set MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview" >&2
  exit 1
fi

DEFAULT_MODE="v10-crown"
MODE="${1:-$DEFAULT_MODE}"
PORT="${2:-8080}"
HOST="${SPARK_HOST:-0.0.0.0}"
MAX_SEQ="${SPARK_MAX_SEQ:-65536}"
KV_TOKENS="${SPARK_KV_TOKENS:-1048576}"
MAX_BATCH="${SPARK_MAX_BATCH:-32}"
BATCH_MTP="${SPARK_BATCH_MTP:-}"
SERVED_NAME="${SPARK_SERVED_NAME:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"

require_qtip_w1() {
  if [ -z "$QTIP_W1_FILE" ] || [ ! -f "$QTIP_W1_FILE" ]; then
    echo "ERROR: Profile '$MODE' requires QTIP_W1_FILE=/path/to/v10_turbo_qtip2b_eora16_6lprot.bin" >&2
    echo "       Download it from HuggingFace or run 'v10-crown' / 'v10-lossless' (0 extra quant files)." >&2
    exit 1
  fi
}

require_ldlq() {
  if [ -z "$LDLQ_FILE" ] || [ ! -f "$LDLQ_FILE" ]; then
    echo "ERROR: Profile '$MODE' requires LDLQ_FILE=/path/to/moe_wht64_ldlq_225.bin (or _325.bin for v6-crown)" >&2
    echo "       Download it from HuggingFace or run profile 'v10-crown' / 'v10-lossless' (native MXFP4)." >&2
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

V10_BMTP="${BATCH_MTP:-8}"
LEGACY_BMTP="${BATCH_MTP:-2}"

case "$MODE" in
  v10-crown|v10-lossless-turbo)
    FLAGS=(--preset v10-crown --mtp 4 --batch-mtp "$V10_BMTP" "${E3_FLAGS[@]}") ;;
  v10-lossless)
    FLAGS=(--preset v10-lossless --mtp 4 --batch-mtp "$V10_BMTP" "${E3_FLAGS[@]}") ;;
  v10-turbo)
    require_qtip_w1
    FLAGS=(--preset v10-turbo --qtip-eora-w1 "$QTIP_W1_FILE" --mtp 4 --batch-mtp "$V10_BMTP" "${E3_FLAGS[@]}") ;;
  v10-turbo-adaptive)
    require_qtip_w1
    FLAGS=(--preset v10-turbo --qtip-eora-w1 "$QTIP_W1_FILE" --v10-turbo-adaptive --mtp 4 --batch-mtp "$V10_BMTP" "${E3_FLAGS[@]}") ;;
  v10-exact)
    FLAGS=(--preset v10-exact --mtp 4 --batch-mtp "$V10_BMTP" "${E3_FLAGS[@]}") ;;
  v9-lossless)
    FLAGS=(--preset v9-lossless --mtp 4 --no-mtp-morph --batch-mtp "$LEGACY_BMTP" "${SP_FLAGS[@]}" "${E3_FLAGS[@]}") ;;
  v9-lossless-turbo)
    FLAGS=(--preset v9-lossless-turbo --mtp 4 --no-mtp-morph --batch-mtp "$LEGACY_BMTP" "${SP_FLAGS[@]}" "${E3_FLAGS[@]}") ;;
  v9-exact)
    FLAGS=(--preset v9-exact --mtp 4 --no-mtp-morph --batch-mtp "$LEGACY_BMTP" "${E3_FLAGS[@]}") ;;
  v7-lossless)
    FLAGS=(--preset v7-lossless --mtp 3 --batch-mtp "$LEGACY_BMTP" "${E3_FLAGS[@]}") ;;
  v7-lossless-k10)
    FLAGS=(--preset v7-lossless-k10 --mtp 3 --batch-mtp "$LEGACY_BMTP" "${E3_FLAGS[@]}") ;;
  v7-turbo)
    require_ldlq
    FLAGS=(--preset v6-turbo --moe-wht64-file "$LDLQ_FILE" --mxfp4-s2 --dual-stream-moe --quant-router fp8 --quant-mtp int4 --mtp-moe-quant mxfp4 --mtp-moe-k 8 --mtp-fp8-kv --draft-vocab 65536 --mtp 3 --batch-mtp "$LEGACY_BMTP" "${E3_FLAGS[@]}") ;;
  v6-lossless|v6-lossless-k8)
    FLAGS=(--preset v6-lossless --mtp 3 --batch-mtp "$LEGACY_BMTP") ;;
  v6-lossless-k10)
    FLAGS=(--preset v6-lossless-k10 --mtp 3 --batch-mtp "$LEGACY_BMTP") ;;
  v6-crown|v6-crown-q3-ldlq)
    require_ldlq
    FLAGS=(--preset v6-crown --moe-wht64-file "$LDLQ_FILE" --mtp 3 --batch-mtp "$LEGACY_BMTP") ;;
  v6-turbo|v6-turbo-max)
    require_ldlq
    FLAGS=(--preset v6-turbo --moe-wht64-file "$LDLQ_FILE" --mtp 3 --batch-mtp "$LEGACY_BMTP") ;;
  v4|v4-crown99|crown99)
    require_ldlq
    FLAGS=(--preset hyper --quant-mtp bf16 --moe-wht64-file "$LDLQ_FILE" --moe-k-min 6 --moe-tail-thresh 1.0 --mtp 3 --batch-mtp "$LEGACY_BMTP" --fast-lm-head --prompt-lookup) ;;
  lossless)
    FLAGS=(--preset hyper --mtp 3 --batch-mtp "$LEGACY_BMTP" --fast-lm-head --prompt-lookup) ;;
  *)
    echo "Unknown profile: $MODE (use v10-crown|v10-lossless|v10-turbo|v10-exact|v9-lossless|v9-lossless-turbo|v7-lossless|v7-turbo)" >&2
    exit 1 ;;
esac

EXTRA=()
if [ "${SPARK_NO_VISION:-0}" = "1" ]; then
  EXTRA+=(--no-vision)
fi
if [ "${SPARK_FREE_MXFP4_PREFILL:-0}" = "1" ]; then
  EXTRA+=(--free-mxfp4-prefill)
fi
if [ "${SPARK_BITPLANE_INPLACE:-0}" = "1" ]; then
  EXTRA+=(--w1-bitplane-inplace)
fi

exec "$BIN" \
  --model "$MODEL_DIR" \
  --serve --host "$HOST" --port "$PORT" \
  --max-batch "$MAX_BATCH" \
  --max-seq "$MAX_SEQ" \
  --kv-tokens "$KV_TOKENS" \
  --served-model-name "$SERVED_NAME" \
  "${FLAGS[@]}" "${EXTRA[@]}"
