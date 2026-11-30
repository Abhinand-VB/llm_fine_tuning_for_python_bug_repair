#!/bin/bash
# Re-score HumanEval with --close-block. RUNS is a space-separated list of name:system:adapter
# ("-" for no adapter). Writes results/closed/eval_<name>_<set>.json; existing files are skipped.
#SBATCH --job-name=closed
#SBATCH --partition=nsfq
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
cd "$SLURM_SUBMIT_DIR"; command -v module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh
module load python3/3.12.12; source .venv/bin/activate
export MODEL_PATH=$HOME/models/Qwen2.5-Coder-0.5B-Instruct HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
OUT=${OUT_DIR:-results/closed}; mkdir -p "$OUT"; fail=0
for R in $RUNS; do
    IFS=: read -r NAME SYSTEM ADAPTER <<<"$R"
    A=""; [ "$ADAPTER" != "-" ] && A="--adapter $ADAPTER"
    for SET in humaneval humaneval-gen; do
        [ -f "$OUT/eval_${NAME}_${SET}.json" ] && continue
        echo "=== $NAME $SET $(date)"
        python src/evaluate.py --system "$SYSTEM" $A --eval-set "$SET" --batch-size 32 --workers 8 --close-block \
            ${LIMIT:+--limit $LIMIT} --out "$OUT/eval_${NAME}_${SET}.json" || { echo "RUN_FAILED $NAME $SET"; fail=1; }
    done
done
[ $fail = 0 ] && echo ALL_DONE || echo ALL_DONE_WITH_FAILURES
