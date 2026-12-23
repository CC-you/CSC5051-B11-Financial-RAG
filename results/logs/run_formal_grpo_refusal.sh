#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/root/CSC5051_B11_v3_grpo_refusal
PERSIST=/mnt/CSC5051_B11_v3_grpo_refusal
RUN_ID=a100_qwen7b_v3_grpo_refusal
FORMAL_RUN="$PERSIST/runs/$RUN_ID"
CFG=configs/qwen7b_a100.json

mkdir -p "$ROOT/logs" "$PERSIST/logs" "$PERSIST/runs"
exec 9>"$ROOT/logs/runner_grpo_refusal.lock"
flock -n 9 || { echo "GRPO-refusal formal pipeline already active"; exit 1; }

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

status() {
    date -Is | tr '\n' ' ' > "$ROOT/logs/status.next"
    echo "$*" >> "$ROOT/logs/status.next"
    mv "$ROOT/logs/status.next" "$ROOT/logs/status.txt"
    cat "$ROOT/logs/status.txt"
    cp "$ROOT/logs/status.txt" "$PERSIST/logs/status.txt"
}
copy_log() {
    if [[ -f "$ROOT/logs/experiment.log" ]]; then
        cp "$ROOT/logs/experiment.log" "$PERSIST/logs/experiment.log.tmp" &&
        mv "$PERSIST/logs/experiment.log.tmp" "$PERSIST/logs/experiment.log"
    fi
}
trap 'ret=$?; status "FAILED exit=$ret line=$LINENO"; copy_log || true; exit "$ret"' ERR
phase() {
    status "$1"
    shift
    "$@"
    copy_log
}

echo "=== Isolated GRPO-Refusal Formal Run ==="
echo "ROOT=$ROOT"
echo "PERSIST=$PERSIST"
echo "FORMAL_RUN=$FORMAL_RUN"
df -h /mnt /root

phase CUDA_CHECK python scripts/check_env.py
phase DATA_CHECK python -m finance_llm.verify
phase SCORER_CHECK python -m finance_llm.scoring_audit
phase TRAIN_SFT python -m finance_llm.run train --config "$CFG" --run "$FORMAL_RUN" --route sft
phase TRAIN_CPT_SFT python -m finance_llm.run train --config "$CFG" --run "$FORMAL_RUN" --route cpt_sft
phase TRAIN_SFT_GRPO python -m finance_llm.run train --config "$CFG" --run "$FORMAL_RUN" --route sft_grpo
phase VALIDATE python -m finance_llm.run validate --config "$CFG" --run "$FORMAL_RUN"
phase TEST python -m finance_llm.run test --config "$CFG" --run "$FORMAL_RUN"
phase REPORT python -m finance_llm.run report --config "$CFG" --run "$FORMAL_RUN"
phase ORACLE python -m finance_llm.run oracle --config "$CFG" --run "$FORMAL_RUN"
status COMPLETED
copy_log
echo "[$(date -Is)] FORMAL RUN COMPLETE: $FORMAL_RUN"
