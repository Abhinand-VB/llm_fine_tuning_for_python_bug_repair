#!/bin/bash
#SBATCH --job-name=diag-raw
#SBATCH --partition=nsfq
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=logs/diag-raw-%j.out
cd "$SLURM_SUBMIT_DIR"; command -v module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh
module load python3/3.12.12; source .venv/bin/activate
export MODEL_PATH=$HOME/models/Qwen2.5-Coder-0.5B-Instruct HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python src/diag_raw.py && echo DIAG_DONE || echo DIAG_FAILED
