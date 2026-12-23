#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/root/CSC5051_B11_v3_grpo_refusal
PERSIST=/mnt/CSC5051_B11_v3_grpo_refusal
mkdir -p "$ROOT/logs" "$ROOT/runs" "$PERSIST/logs" "$PERSIST/runs"
cd "$ROOT/finance_llm_project"
source .venv/bin/activate

if [[ -d /root/CSC5051_B11_v3/hf_cache ]]; then
    export HF_HOME=/root/CSC5051_B11_v3/hf_cache
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
else
    export HF_HOME="$ROOT/hf_cache"
fi
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

SMOKE_RUN="$ROOT/runs/a100_qwen7b_v3_grpo_refusal_smoke"
rm -f "$ROOT/logs/smoke.done" "$ROOT/logs/smoke.fail"
trap 'ret=$?; echo "FAILED exit=$ret line=$LINENO" > "$ROOT/logs/smoke.fail"; cp "$ROOT/logs/smoke.log" "$PERSIST/logs/smoke_grpo_refusal.log" 2>/dev/null || true; exit $ret' ERR

echo "[$(date -Is)] Starting isolated GRPO-refusal Smoke on local /root..."
echo "SMOKE_RUN=$SMOKE_RUN (local disk, zero /mnt adapter usage)"
rm -rf "$SMOKE_RUN"
python -m finance_llm.run all --config configs/qwen7b_a100.json --run "$SMOKE_RUN" --smoke
python -m finance_llm.run oracle --config configs/qwen7b_a100.json --run "$SMOKE_RUN" --smoke
python -m finance_llm.smoke_review --run "$SMOKE_RUN"

cp "$SMOKE_RUN/smoke_review.json" "$PERSIST/logs/smoke_review_grpo_refusal.json"
cp "$SMOKE_RUN/stage_comparison.csv" "$PERSIST/logs/smoke_stage_comparison_grpo_refusal.csv"
cp "$ROOT/logs/smoke.log" "$PERSIST/logs/smoke_grpo_refusal.log"
touch "$ROOT/logs/smoke.done"
echo "[$(date -Is)] ISOLATED GRPO-REFUSAL SMOKE COMPLETE (formal training NOT auto-started)"
