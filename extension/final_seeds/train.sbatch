#!/bin/bash
#SBATCH --job-name=seedtrain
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
source ~/bug_repair_methods/.venv/bin/activate
export MODEL_PATH=$HOME/models/Qwen2.5-Coder-0.5B-Instruct HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -c "import torch; assert torch.cuda.is_available(); torch.ones(1).cuda()"
NAME=$(basename "$CONFIG" .json)
python src/train.py --config "$CONFIG" --output-dir "adapters/$NAME"
echo "Finished at $(date)"
