#!/bin/bash
# New fine-tuning methods (configs/methods/*.json): train, then optionally evaluate.
#     CONFIG=configs/methods/dora.json sbatch slurm/methods_run.sbatch               # train + evaluate
#     CONFIG=... EVAL=0 sbatch ...     # train only (learning-rate search)
#     CONFIG=... TRAIN=0 sbatch ...    # evaluate an adapter that is already trained
#     CONFIG=... MAX_STEPS=20 LIMIT=32 sbatch ...   # smoke test, kept in results/methods/smoke
#SBATCH --job-name=meth
#SBATCH --partition=nsfq
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
command -v module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh
module load python3/3.12.12
source .venv/bin/activate
export MODEL_PATH="${MODEL_PATH:-$HOME/models/Qwen2.5-Coder-0.5B-Instruct}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

NAME=$(basename "$CONFIG" .json)
METHOD=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['method'])" "$CONFIG")
case "$METHOD" in full) SYSTEM=full ;; loftq) SYSTEM=qlora ;; *) SYSTEM=lora ;; esac
OUT_DIR=results/methods
ADAPTER=adapters/$NAME
LIMIT_ARG=""
if [ -n "$MAX_STEPS" ] || [ -n "$LIMIT" ]; then
    OUT_DIR=results/methods/smoke; ADAPTER=adapters/smoke_$NAME
    [ -n "$LIMIT" ] && LIMIT_ARG="--limit $LIMIT"
fi
mkdir -p "$OUT_DIR"

if [ "${TRAIN:-1}" = "1" ]; then
    echo "=== train $NAME ($METHOD) $(date)"
    python src/train.py --config "$CONFIG" --max-steps "${MAX_STEPS:--1}" --output-dir "$ADAPTER"
    mv "results/train_$NAME.json" "$OUT_DIR/train_$NAME.json"
fi
if [ "${EVAL:-1}" = "1" ]; then
    for SET in ${EVAL_SETS:-mbpp humaneval humaneval-gen}; do
        echo "=== eval $NAME ($SYSTEM) on $SET $(date)"
        python src/evaluate.py --system "$SYSTEM" --adapter "$ADAPTER" --eval-set "$SET" --batch-size 32 \
            --workers 8 $LIMIT_ARG --out "$OUT_DIR/eval_${NAME}_${SET}.json"
    done
fi
echo "Finished at $(date)"
