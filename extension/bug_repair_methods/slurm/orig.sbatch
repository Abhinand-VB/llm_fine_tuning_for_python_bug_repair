#!/bin/bash
# LoRA on the original MBPP solutions (no inserted bugs), scored on repairing inserted bugs.
#     CONFIG=configs/orig/lora_orig3_s42.json EPOCHS="1 2 3" sbatch slurm/orig.sbatch
#SBATCH --job-name=orig
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:a100:1
#SBATCH --exclude=cs002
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
export MODEL_PATH=$HOME/models/Qwen2.5-Coder-0.5B-Instruct HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -c "import torch; assert torch.cuda.is_available(), 'no working GPU'; torch.ones(1).cuda(); print(torch.cuda.get_device_name())"
NAME=$(basename "$CONFIG" .json); OUT=results/orig; AD=adapters/orig/$NAME
if [ ! -f "$OUT/train_$NAME.json" ]; then
    echo "=== train $NAME $(date)"
    python src/train.py --config "$CONFIG" --output-dir "$AD"
    mv "results/train_$NAME.json" "$OUT/train_$NAME.json"
fi
for E in $EPOCHS; do for SET in mbpp-val mbpp humaneval; do
    F="$OUT/eval_${NAME}_ep${E}_${SET}.json"
    [ -f "$F" ] && continue
    echo "=== eval epoch $E on $SET $(date)"
    python src/evaluate.py --system lora --adapter "$AD/epoch$E" --eval-set "$SET" --batch-size 32 --workers 8 --close-block --out "$F"
done; done
echo "Finished at $(date)"
