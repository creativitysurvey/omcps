#!/usr/bin/env bash
# run_rq4_queue_vllm.sh —— 本地多模型串行跑 RQ4 跨模型泛化并汇总全套论文表
#
# 用法示例：
#   bash code/scripts/run_rq4_queue_vllm.sh
#
# 可通过环境变量覆盖默认配置：
#   VLLM_BIN=/path/to/veritas/bin/vllm \
#   MODELS_ROOT=/data/liwei/models \
#   GPU_ID=0 PORT=8000 WORKERS=24 TIMEOUT=30 SEEDS=3 TEMPERATURE=0.7 \
#   MAX_MODEL_LEN=16384 PRIMARY_TAG=qwen25-coder-32b-awq \
#   bash code/scripts/run_rq4_queue_vllm.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

VLLM_BIN="${VLLM_BIN:-/home/liwei/miniconda3/envs/veritas/bin/vllm}"
MODELS_ROOT="${MODELS_ROOT:-/data/liwei/models}"
CACHE_ROOT="${CACHE_ROOT:-/data/liwei/.cache}"
TMP_ROOT="${TMP_ROOT:-/data/liwei/tmp}"
DAFNY_BIN="${OMCPS_DAFNY:-/data/liwei/tools/dafny-4.11.0/dafny/dafny}"
RESULTS_ROOT="${RESULTS_ROOT:-$REPO_ROOT/results/vllm_suite}"

GPU_ID="${GPU_ID:-0}"
PORT="${PORT:-8000}"
WORKERS="${WORKERS:-24}"
TIMEOUT="${TIMEOUT:-30}"
SEEDS="${SEEDS:-3}"
TEMPERATURE="${TEMPERATURE:-0.7}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
PRIMARY_TAG="${PRIMARY_TAG:-qwen25-coder-32b-awq}"

export PATH="$(dirname "$VLLM_BIN"):$PATH"
export HF_HOME="${HF_HOME:-$CACHE_ROOT/huggingface}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$CACHE_ROOT}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$CACHE_ROOT/vllm}"
export TMPDIR="${TMPDIR:-$TMP_ROOT}"
export OMCPS_DAFNY="$DAFNY_BIN"

mkdir -p "$TMPDIR" "$RESULTS_ROOT"

VLLM_PID=""
stop_vllm() {
  if [[ -n "${VLLM_PID:-}" ]]; then
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
    VLLM_PID=""
  fi
  pkill -f "vllm serve.*--port ${PORT}" 2>/dev/null || true
  sleep 5
}
trap stop_vllm EXIT

run_one_model() {
  local local_dir="$1"
  local served_name="$2"
  local tag="$3"
  local gpu_util="$4"
  local extra_body="$5"

  echo ""
  echo "======================================================================"
  echo "[RQ4 Queue] Starting $served_name (tag=$tag, gpu_util=$gpu_util)"
  echo "======================================================================"
  stop_vllm

  local vllm_log="$TMPDIR/vllm_${tag}.log"
  CUDA_VISIBLE_DEVICES="$GPU_ID" "$VLLM_BIN" serve \
    "$local_dir" \
    --served-model-name "$served_name" \
    --tensor-parallel-size 1 \
    --dtype half \
    --host 127.0.0.1 --port "$PORT" \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$gpu_util" \
    >"$vllm_log" 2>&1 &
  VLLM_PID=$!

  echo "[RQ4 Queue] Waiting for vLLM ($served_name, pid=$VLLM_PID)..."
  local ready=0
  for i in $(seq 1 180); do
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
      echo "[ERROR] vLLM exited early! Tail of $vllm_log:" >&2
      tail -n 40 "$vllm_log" >&2
      exit 1
    fi
    if curl -fsS -m 3 "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null | grep -Fq "\"$served_name\""; then
      ready=1
      echo "[RQ4 Queue] vLLM ready for $served_name (~$((i*2))s)"
      break
    fi
    sleep 2
  done
  if [[ "$ready" != "1" ]]; then
    echo "[ERROR] Timed out waiting for vLLM! Tail of $vllm_log:" >&2
    tail -n 40 "$vllm_log" >&2
    exit 1
  fi

  local vllm_url="http://127.0.0.1:${PORT}/v1/chat/completions"
  if [[ -n "$extra_body" ]]; then
    OMCPS_EXTRA_BODY="$extra_body" \
    MODEL="$served_name" MODEL_TAG="$tag" \
    VLLM_URL="$vllm_url" \
    WORKERS="$WORKERS" TIMEOUT="$TIMEOUT" SEEDS="$SEEDS" TEMPERATURE="$TEMPERATURE" \
    RESULTS_ROOT="$RESULTS_ROOT" RQ_LIST="rq4" \
    bash "$SCRIPT_DIR/run_rqs_vllm.sh"
  else
    env -u OMCPS_EXTRA_BODY \
    MODEL="$served_name" MODEL_TAG="$tag" \
    VLLM_URL="$vllm_url" \
    WORKERS="$WORKERS" TIMEOUT="$TIMEOUT" SEEDS="$SEEDS" TEMPERATURE="$TEMPERATURE" \
    RESULTS_ROOT="$RESULTS_ROOT" RQ_LIST="rq4" \
    bash "$SCRIPT_DIR/run_rqs_vllm.sh"
  fi

  stop_vllm
}

run_one_model \
  "$MODELS_ROOT/Qwen2.5-Coder-14B-Instruct-AWQ" \
  "Qwen/Qwen2.5-Coder-14B-Instruct-AWQ" \
  "qwen25-coder-14b-awq" \
  "0.40" \
  ""

run_one_model \
  "$MODELS_ROOT/Qwen2.5-Coder-7B-Instruct-AWQ" \
  "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ" \
  "qwen25-coder-7b-awq" \
  "0.40" \
  ""

run_one_model \
  "$MODELS_ROOT/Qwen3-32B-AWQ" \
  "Qwen/Qwen3-32B-AWQ" \
  "qwen3-32b-awq" \
  "0.55" \
  '{"chat_template_kwargs":{"enable_thinking":false}}'

echo ""
echo "======================================================================"
echo "[ALL DONE] Aggregating paper tables"
echo "======================================================================"
python3 "$SCRIPT_DIR/aggregate_paper_tables.py" \
  --root "$RESULTS_ROOT" --primary-tag "$PRIMARY_TAG"
