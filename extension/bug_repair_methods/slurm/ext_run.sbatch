#!/bin/bash
# Extension experiments: one job = train one adapter from a configs/ext/*.json file (1 epoch),
# then score it on MBPP mutants, HumanEval mutants and HumanEval from scratch.
#
# Normally submitted through slurm/run_ext.sh, which sends one job per config. By hand, from the
# repo folder on the coe-hpc3 login node:
#     mkdir -p logs
#     CONFIG=configs/ext/lora_s43.json sbatch slurm/ext_run.sbatch
#     CONFIG=configs/ext/lora_s43.json MAX_STEPS=20 LIMIT=50 sbatch slurm/ext_run.sbatch   # smoke test
#
# Eval-only mode (no CONFIG): score an adapter that already exists. SYSTEM picks the base
# precision (lora = bf16, qlora = 4-bit NF4), ADAPTER the weights, NAME the output file names.
#     # cross-quantization: each adapter on the base precision it was not trained on
#     SYSTEM=qlora ADAPTER=adapters/lora  NAME=bf16adapter_nf4base EVAL_SETS="mbpp humaneval" sbatch slurm/ext_run.sbatch
#     SYSTEM=lora  ADAPTER=adapters/qlora NAME=nf4adapter_bf16base EVAL_SETS="mbpp humaneval" sbatch slurm/ext_run.sbatch
#     # the 1-epoch LoRA adapter on the two eval sets it has not been scored on
#     SYSTEM=lora ADAPTER=results/ablations/lora_1ep NAME=lora_1ep OUT_DIR=results/ablations \
#         EVAL_SETS="humaneval humaneval-gen" sbatch slurm/ext_run.sbatch
#
# Writes (OUT_DIR defaults to results/ext, so the check-in 4 files in results/ are never touched):
#     adapters/<name>/                       the trained adapter (git-ignored)
#     <OUT_DIR>/train_<name>.json            training metrics, moved from results/
#     <OUT_DIR>/eval_<name>_<eval-set>.json  one file per evaluation set
# A smoke test (MAX_STEPS or LIMIT set) writes to <OUT_DIR>/smoke/ and adapters/smoke_<name>/
# instead, so it cannot be mistaken for a finished run.

#SBATCH --job-name=qwen-ext
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:a100:1
# cs002's GPU 0 has uncorrectable ECC errors (seen 2026-12-03): jobs that land on it die at model
# load with "CUDA-capable device(s) is/are busy or unavailable". Drop this line once it is fixed.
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
nvidia-smi || echo "nvidia-smi not available"

command -v module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh
module load python3/3.12.12
source .venv/bin/activate

export MODEL_PATH="${MODEL_PATH:-$HOME/models/Qwen2.5-Coder-0.5B-Instruct}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

OUT_DIR="${OUT_DIR:-results/ext}"
EVAL_SETS="${EVAL_SETS:-mbpp humaneval humaneval-gen}"
BATCH_SIZE="${BATCH_SIZE:-32}"
MAX_STEPS="${MAX_STEPS:--1}"

SMOKE=0
if [ "$MAX_STEPS" != "-1" ] || [ -n "$LIMIT" ]; then
    SMOKE=1
    OUT_DIR="$OUT_DIR/smoke"
fi
LIMIT_ARG=""
if [ -n "$LIMIT" ]; then
    LIMIT_ARG="--limit $LIMIT"
fi
mkdir -p "$OUT_DIR"

if [ -n "$CONFIG" ]; then
    # Train mode: name and base precision come from the config file.
    NAME=$(python -c "import json, sys; print(json.load(open(sys.argv[1]))['name'])" "$CONFIG")
    SYSTEM=$(python -c "import json, sys; print('qlora' if json.load(open(sys.argv[1]))['load_in_4bit'] else 'lora')" "$CONFIG")
    case "$NAME" in
        baseline|lora|qlora)
            echo "Config name '$NAME' would overwrite the check-in 4 adapter and results; rename it." >&2
            exit 1 ;;
    esac
    if [ "$NAME" != "$(basename "$CONFIG" .json)" ]; then
        echo "Config name '$NAME' does not match its file name $CONFIG." >&2
        exit 1
    fi
    ADAPTER="adapters/$NAME"
    if [ "$SMOKE" = "1" ]; then
        ADAPTER="adapters/smoke_$NAME"
    fi

    echo "=== train $NAME ($SYSTEM base, max steps $MAX_STEPS) ($(date))"
    python src/train.py --config "$CONFIG" --max-steps "$MAX_STEPS" --output-dir "$ADAPTER"
    mv "results/train_$NAME.json" "$OUT_DIR/train_$NAME.json"
else
    # Eval-only mode: the adapter already exists.
    if [ -z "$SYSTEM" ] || [ -z "$ADAPTER" ] || [ -z "$NAME" ]; then
        echo "Set CONFIG to train, or SYSTEM + ADAPTER + NAME to evaluate an existing adapter." >&2
        exit 1
    fi
fi

# HumanEval option (b) mutants are built once from data/raw/HumanEval.jsonl.gz.
if [ ! -f data/processed/humaneval_mutants.jsonl ]; then
    python src/data.py
fi

for SET in $EVAL_SETS; do
    echo "=== $NAME ($SYSTEM base, adapter $ADAPTER) on $SET ($(date))"
    python src/evaluate.py --system "$SYSTEM" --adapter "$ADAPTER" --eval-set "$SET" \
        --batch-size "$BATCH_SIZE" --workers "${SLURM_CPUS_PER_TASK:-8}" $LIMIT_ARG \
        --out "$OUT_DIR/eval_${NAME}_${SET}.json"
done

echo "Finished at $(date)"
