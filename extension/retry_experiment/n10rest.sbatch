#!/bin/bash
#SBATCH --job-name=retry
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
source ~/llm_fine_tuning_for_python_bug_repair/.venv/bin/activate
export MODEL_PATH=$HOME/models/Qwen2.5-Coder-0.5B-Instruct HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -c "import torch; assert torch.cuda.is_available(), 'no working GPU'; torch.ones(1).cuda()"
for R in $RUNS; do IFS=: read -r NAME SYS AD TEMP <<<"$R"; echo "=== $NAME"; python retry_eval.py --system "$SYS" --adapter "$AD" --seeds 0,1,2 --arms "1.0:orig:$TEMP:10" --out "results/n10_$NAME.json" || echo "RUN_FAILED $NAME"; done
echo "Finished at $(date)"
