#!/bin/bash
# 3-epoch runs, repair only: train, then score the weights after epochs 1, 2 and 3.
#     CONFIG=configs/plan3/lora_s42.json sbatch slurm/plan3.sbatch
#     BASELINE=1 sbatch slurm/plan3.sbatch                      # the untrained model
# Smoke test: TRAIN_LIMIT=48 LIMIT=16 (results in results/plan3_smoke)
#SBATCH --job-name=plan3
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cs002
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
command -v module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh
module load python3/3.12.12
source .venv/bin/activate
export MODEL_PATH=$HOME/models/Qwen2.5-Coder-0.5B-Instruct HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

OUT=results/plan3; AD=adapters/plan3; LIM=""; TL=""
if [ -n "$LIMIT" ]; then OUT=results/plan3_smoke; AD=adapters/plan3_smoke; LIM="--limit $LIMIT"; TL="--train-limit $TRAIN_LIMIT"; fi
mkdir -p "$OUT" "$AD"
score() {   # name system adapter-args...
    local name=$1 system=$2; shift 2
    for SET in mbpp-val mbpp humaneval; do
        [ -f "$OUT/eval_${name}_${SET}.json" ] && continue
        echo "=== eval $name on $SET $(date)"
        python src/evaluate.py --system "$system" "$@" --eval-set "$SET" --batch-size 32 --workers 8 \
            --close-block $LIM --out "$OUT/eval_${name}_${SET}.json"
    done
}
if [ -n "$BASELINE" ]; then
    score baseline baseline
else
    NAME=$(basename "$CONFIG" .json)
    case "$NAME" in full_*) SYSTEM=full ;; qlora_*) SYSTEM=qlora ;; *) SYSTEM=lora ;; esac
    if [ ! -f "$OUT/train_$NAME.json" ]; then
        echo "=== train $NAME $(date)"
        python src/train.py --config "$CONFIG" --output-dir "$AD/$NAME" $TL
        mv "results/train_$NAME.json" "$OUT/train_$NAME.json"
    fi
    for E in 1 2 3; do score "${NAME}_ep$E" "$SYSTEM" --adapter "$AD/$NAME/epoch$E"; done
fi
echo "Finished at $(date)"
