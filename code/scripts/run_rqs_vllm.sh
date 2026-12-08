#!/usr/bin/env bash
# run_rqs_vllm.sh —— 本地 vLLM 一键排齐 RQ1–RQ4（支持断点续跑与多并发）
#
# 用法示例：
#   # 1) 跑主模型的 RQ1 + RQ1-oracle + RQ2 + RQ3（连到已启动的 vLLM 8000 端口）
#   export OMCPS_DAFNY=/data/liwei/tools/dafny-4.11.0/dafny/dafny
#   MODEL="Qwen/Qwen2.5-Coder-32B-Instruct" MODEL_TAG="qwen25-coder-32b" \
#   VLLM_URL="http://127.0.0.1:8000/v1/chat/completions" WORKERS=24 \
#   RQ_LIST="rq1 rq1_oracle rq2 rq3" \
#   bash code/scripts/run_rqs_vllm.sh
#
#   # 2) 切换模型跑 RQ4（跨模型泛化，每个模型启动 vLLM 后跑一次即可）
#   MODEL="deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct" MODEL_TAG="ds-coder-v2-lite" \
#   VLLM_URL="http://127.0.0.1:8000/v1/chat/completions" WORKERS=24 \
#   RQ_LIST="rq4" \
#   bash code/scripts/run_rqs_vllm.sh
#
# 说明：
#   - evaluate.py 默认支持断点续跑（读取 out_dir/runs.jsonl 跳过已完成项）。
#   - 若模型是思考型（如 Qwen3），启动前 export OMCPS_DISABLE_THINKING=1 或
#     export OMCPS_EXTRA_BODY='{"chat_template_kwargs":{"enable_thinking":false}}'。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

VLLM_URL="${VLLM_URL:-http://127.0.0.1:8000/v1/chat/completions}"
MODEL="${MODEL:?Please set MODEL=<served-model-name-in-vllm>}"
MODEL_TAG="${MODEL_TAG:-$(echo "$MODEL" | tr '/:' '__' | tr -cd 'A-Za-z0-9._-')}"
DAFNY_BIN="${OMCPS_DAFNY:-${DAFNY_BIN:-/data/liwei/tools/dafny-4.11.0/dafny/dafny}}"
RESULTS_ROOT="${RESULTS_ROOT:-$REPO_ROOT/results/vllm_suite}"

WORKERS="${WORKERS:-24}"
SEEDS="${SEEDS:-3}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TIMEOUT="${TIMEOUT:-60}"
LMAX="${LMAX:-10}"
RQ1_LIMIT="${RQ1_LIMIT:-150}"
RQ1_ORACLE_LIMIT="${RQ1_ORACLE_LIMIT:-50}"
HIGH_LIMIT="${HIGH_LIMIT:-0}"          # 0 = all 103 active High tasks
RQ_LIST="${RQ_LIST:-rq1 rq2 rq3}"
NO_ARTIFACTS="${NO_ARTIFACTS:-1}"      # 1 = skip per-call .dfy dump to save disk/inodes

export OMCPS_API_KEY="${OMCPS_API_KEY:-EMPTY}"
export OMCPS_DAFNY="$DAFNY_BIN"

MODELS_URL="${VLLM_URL%/chat/completions}/models"
echo "======================================================================"
echo "OMCPS / EL-MCTS Local vLLM Suite"
echo "  VLLM_URL     : $VLLM_URL"
echo "  MODEL        : $MODEL (tag=$MODEL_TAG)"
echo "  DAFNY_BIN    : $DAFNY_BIN"
echo "  WORKERS      : $WORKERS"
echo "  SEEDS        : $SEEDS | TEMP=$TEMPERATURE | TIMEOUT=${TIMEOUT}s"
echo "  RQ_LIST      : $RQ_LIST"
echo "  RESULTS_ROOT : $RESULTS_ROOT"
echo "======================================================================"

echo "[Check] Verifying Dafny binary..."
"$DAFNY_BIN" --version

echo "[Check] Verifying local vLLM endpoint ($MODELS_URL)..."
curl -fsS -m 10 "$MODELS_URL" | head -c 500
echo ""

echo "[Check] Verifying single LLM round-trip via llm_client.py..."
python3 "$SCRIPT_DIR/llm_client.py" \
  --backend openai-compatible \
  --base-url "$VLLM_URL" \
  --model "$MODEL" \
  --temperature "$TEMPERATURE" \
  --prompt "Reply with exactly: OK"

mkdir -p "$RESULTS_ROOT"

AUDIT_JSON="${AUDIT_JSON:-$RESULTS_ROOT/verifiability_audit_4.11.json}"
AUDIT_WORKERS="${AUDIT_WORKERS:-32}"
if [[ ! -f "$AUDIT_JSON" ]]; then
  echo "[Check] Running one-time Dafny 4.11 ground-truth verifiability audit (1-10 invariants, workers=$AUDIT_WORKERS)..."
  python3 "$SCRIPT_DIR/audit_verifiability.py" \
    --min-inv 1 --max-inv 10 --limit 0 \
    --timeout "$TIMEOUT" --workers "$AUDIT_WORKERS" \
    --dafny "$DAFNY_BIN" --out "$AUDIT_JSON"
else
  echo "[Check] Using cached Dafny 4.11 verifiability audit: $AUDIT_JSON"
fi

COMMON_ARGS=(
  --backend openai-compatible
  --base-url "$VLLM_URL"
  --model "$MODEL"
  --dafny "$DAFNY_BIN"
  --audit-json "$AUDIT_JSON"
  --seeds "$SEEDS"
  --lmax "$LMAX"
  --temperature "$TEMPERATURE"
  --timeout "$TIMEOUT"
  --workers "$WORKERS"
)
if [[ "$NO_ARTIFACTS" == "1" ]]; then
  COMMON_ARGS+=(--no-artifacts)
fi

for rq in $RQ_LIST; do
  case "$rq" in
    pilot)
      echo ""
      echo ">>> [PILOT] Stratified 10 tasks (all) x 1 seed (iterative_repair vs el_mcts)"
      python3 "$SCRIPT_DIR/evaluate.py" \
        "${COMMON_ARGS[@]}" \
        --seeds 1 \
        --mode loop_block --stratum all --limit 10 --nmax 25 \
        --mechanisms iterative_repair,el_mcts \
        --compare iterative_repair:el_mcts \
        --out-dir "$RESULTS_ROOT/pilot_${MODEL_TAG}"
      ;;
    rq1)
      echo ""
      echo ">>> [RQ1 + RQ5] Main comparison (loop_block, all limit=$RQ1_LIMIT, 5 mechanisms)"
      python3 "$SCRIPT_DIR/evaluate.py" \
        "${COMMON_ARGS[@]}" \
        --mode loop_block --stratum all --limit "$RQ1_LIMIT" --nmax 25 \
        --mechanisms one_shot,best_of_n,iterative_repair,random_hill_climb,el_mcts \
        --compare iterative_repair:el_mcts \
        --out-dir "$RESULTS_ROOT/rq1_loop_block_${MODEL_TAG}"
      ;;
    rq1_oracle)
      echo ""
      echo ">>> [RQ1-oracle] Controlled oracle_slot reference (high limit=$RQ1_ORACLE_LIMIT)"
      python3 "$SCRIPT_DIR/evaluate.py" \
        "${COMMON_ARGS[@]}" \
        --mode oracle_slot --stratum high --limit "$RQ1_ORACLE_LIMIT" --nmax 25 \
        --mechanisms iterative_repair,el_mcts \
        --compare iterative_repair:el_mcts \
        --out-dir "$RESULTS_ROOT/rq1_oracle_slot_${MODEL_TAG}"
      ;;
    rq2)
      echo ""
      echo ">>> [RQ2] Strict single-variable component ablations (high limit=$HIGH_LIMIT, 6 arms)"
      python3 "$SCRIPT_DIR/evaluate.py" \
        "${COMMON_ARGS[@]}" \
        --mode loop_block --stratum high --limit "$HIGH_LIMIT" --nmax 25 \
        --mechanisms el_mcts,mcts_uniform,el_mcts_no_loc,el_mcts_no_pw,el_mcts_raw_reward,el_mcts_no_joint \
        --compare mcts_uniform:el_mcts \
        --out-dir "$RESULTS_ROOT/rq2_ablation_${MODEL_TAG}"
      ;;
    rq3)
      echo ""
      echo ">>> [RQ3] Test-time compute scaling & Pareto (high limit=$HIGH_LIMIT, Nmax in 10 25 50 100)"
      for nmax in 10 25 50 100; do
        echo "  --- RQ3 Nmax=$nmax ---"
        python3 "$SCRIPT_DIR/evaluate.py" \
          "${COMMON_ARGS[@]}" \
          --mode loop_block --stratum high --limit "$HIGH_LIMIT" --nmax "$nmax" \
          --mechanisms best_of_n,iterative_repair,el_mcts \
          --compare iterative_repair:el_mcts \
          --out-dir "$RESULTS_ROOT/rq3_scaling_nmax${nmax}_${MODEL_TAG}"
      done
      ;;
    rq4)
      echo ""
      echo ">>> [RQ4] Cross-model generalization (high limit=$HIGH_LIMIT, model=$MODEL_TAG)"
      python3 "$SCRIPT_DIR/evaluate.py" \
        "${COMMON_ARGS[@]}" \
        --mode loop_block --stratum high --limit "$HIGH_LIMIT" --nmax 25 \
        --mechanisms best_of_n,iterative_repair,el_mcts \
        --compare iterative_repair:el_mcts \
        --out-dir "$RESULTS_ROOT/rq4_xmodel_${MODEL_TAG}"
      ;;
    *)
      echo "Unknown RQ target: $rq (expected: pilot, rq1, rq1_oracle, rq2, rq3, rq4)" >&2
      exit 2
      ;;
  esac
done

echo ""
echo "======================================================================"
echo "Completed RQ_LIST=[$RQ_LIST] for $MODEL_TAG."
echo "Run aggregator:"
echo "  python3 $SCRIPT_DIR/aggregate_paper_tables.py --root $RESULTS_ROOT --primary-tag $MODEL_TAG"
echo "======================================================================"
