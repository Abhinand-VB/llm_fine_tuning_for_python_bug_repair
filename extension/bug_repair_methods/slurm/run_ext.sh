#!/bin/bash
# Extension experiments on coe-hpc3: submit one train-then-evaluate job (slurm/ext_run.sbatch)
# per config in configs/ext/. The jobs are independent, so this submits them all and returns.
#
# Run from the repo folder on the coe-hpc3 login node:
#     bash slurm/run_ext.sh                                   # all 11 configs
#     bash slurm/run_ext.sh configs/ext/*_s4?.json            # only some of them
#     MAX_STEPS=20 LIMIT=50 bash slurm/run_ext.sh configs/ext/lora_s43.json   # smoke test first
#     DRY_RUN=1 bash slurm/run_ext.sh                         # print what would be submitted
#
# A config whose three result files already exist in results/ext/ is skipped; FORCE=1 reruns it.
# Follow with `squeue -u $USER` and `tail -f logs/ext-*.out`.
#
# configs/ext/ holds two groups, all at 1 epoch:
#     seeds             lora_s43, lora_s44, qlora_s42, qlora_s43, qlora_s44
#                       (LoRA seed 42 at 1 epoch is results/ablations/lora_1ep)
#     where to adapt    {lora,qlora}_attn_r16   attention only, rank 16 (2.16M trainable)
#                       {lora,qlora}_attn_r64   attention only, rank 64 (8.65M, matches all-layers)
#                       {lora,qlora}_mlp_r16    MLP only, rank 16 (6.64M)

set -eo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs results/ext

if [ $# -gt 0 ]; then
    CONFIGS=("$@")
else
    CONFIGS=(configs/ext/*.json)
fi

SMOKE=0
if [ "${MAX_STEPS:--1}" != "-1" ] || [ -n "$LIMIT" ]; then
    SMOKE=1
fi

submitted=0
skipped=0
for cfg in "${CONFIGS[@]}"; do
    if [ ! -f "$cfg" ]; then
        echo "no such config: $cfg" >&2
        exit 1
    fi
    name=$(basename "$cfg" .json)

    done_file="results/ext/eval_${name}_humaneval-gen.json"
    if [ "$SMOKE" = "0" ] && [ -z "$FORCE" ] && [ -f "$done_file" ]; then
        echo "skip   $name (found $done_file; FORCE=1 to rerun)"
        skipped=$((skipped + 1))
        continue
    fi

    if [ -n "$DRY_RUN" ]; then
        echo "would submit: CONFIG=$cfg sbatch --job-name=ext-$name slurm/ext_run.sbatch"
    else
        job=$(CONFIG="$cfg" sbatch --parsable --job-name="ext-$name" slurm/ext_run.sbatch)
        echo "submit $name -> job $job"
    fi
    submitted=$((submitted + 1))
done

echo "$submitted submitted, $skipped skipped. Results land in results/ext/ (smoke tests in results/ext/smoke/)."
