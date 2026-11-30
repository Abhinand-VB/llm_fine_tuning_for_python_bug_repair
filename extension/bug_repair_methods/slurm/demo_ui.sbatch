#!/bin/bash
#SBATCH -A coe
#SBATCH -p gpuqs
#SBATCH --gres=gpu:1
#SBATCH -t 03:00:00
#SBATCH -J demo_ui
#SBATCH -o logs/demo_ui_%j.out
cd $HOME/llm_fine_tuning_for_python_bug_repair
exec .venv/bin/python -u demo_app.py --host 0.0.0.0 --port 7860 --model $HOME/models/Qwen2.5-Coder-0.5B-Instruct
