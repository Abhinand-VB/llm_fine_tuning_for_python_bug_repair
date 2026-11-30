#!/bin/bash
# Overfitting fixes: 3 epochs, one setting changed per run, scored on validation only.
#     CONFIG=configs/fix/lora_lr05_s42.json sbatch slurm/fix.sbatch
#     BASELINE=1 sbatch slurm/fix.sbatch                      # the untrained model
# Smoke test: TRAIN_LIMIT=48 LIMIT=16 (results in results/fix_smoke)
#SBATCH --job-name=fix
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cs002,cs003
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

OUT=results/fix; AD=adapters/fix; LIM=""; TL=""
if [ -n "$LIMIT" ]; then OUT=results/fix_smoke; AD=adapters/fix_smoke; LIM="--limit $LIMIT"; TL="--train-limit $TRAIN_LIMIT"; fi
mkdir -p "$OUT" "$AD"
score() {   # name system adapter-args...
    local name=$1 system=$2; shift 2
    for SET in mbpp-val; do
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
