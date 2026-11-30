# LLM Fine-Tuning for Python Bug Repair

Can parameter-efficient fine-tuning teach a small code model to repair Python bugs using the output of
failing unit tests?

This project fine-tunes
[Qwen2.5-Coder-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct) to fix buggy Python
functions. The model sees the buggy code and the failing test output, and proposes a fix. If the fix
fails, it gets more attempts.

The work has two parts:

1. **First study** (repository root): a prompt-only baseline against LoRA and QLoRA, with a greedy
   three-round repair loop.
2. **Extension** (`extension/`): ten training methods, sampled retries in place of the greedy loop, a
   three-seed stability study, a check for fixes that only pass by luck, and an ensemble of adapters.

The full write-up is in [final_report/Bug_Repair_Final_Report.pdf](final_report/Bug_Repair_Final_Report.pdf).

## Main results

Repair rate is the share of failing programs that pass all tests after the fix. "With retries" allows up
to 10 sampled attempts after a failed first try.

| Model | MBPP test, first try | MBPP test, with retries | HumanEval, first try | HumanEval, with retries |
|---|---|---|---|---|
| Base model (no training) | 33.2% | 73.4% | 24.8% | 76.8% |
| Attention LoRA r16 (seed 42) | 67.5% | 89.8% | 70.6% | 92.7% |
| **IA3** (mean of 3 training seeds) | 67.3% | 88.5% ± 0.5 | 69.7% | 91.2% ± 0.6 |
| Ensemble (IA3 + attention LoRA + DoRA) | 67.3% | 90.6% | 69.7% | 93.3% |

MBPP test has 1,483 bugs; HumanEval has 395. The ensemble's first try is IA3's.

What we found:

- **Fine-tuning roughly doubles first-try repair**, from 33.2% to 67.3% on MBPP.
- **Greedy multi-round repair stalls.** In the first study, two extra greedy rounds lift LoRA only from
  67.4% to 68.1%, because the model often returns its previous answer again.
- **Sampled retries from the original bug work much better.** Each retry starts again from the original
  buggy program and samples at temperature 1.6. With 10 retries, repair rises to about 90%.
- **Nine of the ten training methods land between 88.9% and 91.7% on validation.** Prompt tuning is the
  exception at 81.8%; the untrained base model reaches 77.9%.
- **IA3 is our final model.** On validation it is the most accurate and the most stable across training
  seeds (91.6% ± 0.1), with 122,880 trained parameters and a 0.5 MB adapter. On the test sets it is close
  to attention LoRA but not ahead of it.
- **About one retry fix in ten is lucky.** It passes the given tests but disagrees with the reference
  solution on new inputs (9.8% of IA3's MBPP retry fixes).
- **More attempts help more than model diversity.** Pooling two sampling runs of IA3 alone repairs more
  validation bugs (94.0%) than the three-model ensemble (92.8%).

All choices in the final protocol (method, retry design, temperature, number of retries, final model) were
made on the 693 validation bugs.

## Repository layout

| Path | Contents |
|---|---|
| `src/`, `configs/`, `slurm/` | First-study pipeline: bug mutation, training, greedy repair loop, analysis |
| `results/` | First-study results ([summary](results/summary.md), [examples](results/examples.md), [error analysis](results/error_analysis.md), [follow-up analysis](results/followup_analysis.md)) |
| `results/ext/`, `configs/ext/` | QLoRA seed runs, the precision-swap test and extra LoRA variants |
| `extension/bug_repair_methods/` | Extended `src/` with IA3, DoRA, LoftQ, prompt tuning and full fine-tuning; configs, SLURM scripts, results and logs for the ten methods; the seed-42 IA3 adapter |
| `extension/retry_experiment/` | Sampled-retry evaluator (`retry_eval.py`, including the lucky-fix check), ensemble evaluator (`ensemble_eval.py`), all retry, ensemble and test results |
| `extension/final_seeds/` | Retraining of the four finalists with seeds 43 and 44; IA3 adapters for both seeds |
| `data/processed/` | The repair datasets (train, validation, MBPP test, HumanEval mutants) |
| `final_report/` | Report source, PDF, figures and the scripts that draw them |
| `demo_app.py`, [DEMO.md](DEMO.md) | Interactive Gradio demo |
| [docs/HPC_SETUP.md](docs/HPC_SETUP.md) | Environment setup on the SJSU HPC |

The three final IA3 adapters are in the repository. The adapters of the other methods (about 16 GB) are
not; retraining one from its configuration file takes 6 to 23 minutes on an H100.

## Datasets

| Dataset | Role |
|---|---|
| [MBPP](https://github.com/google-research/google-research/tree/master/mbpp) (Mostly Basic Python Problems) | Training, validation and test |
| [HumanEval](https://github.com/openai/human-eval) | Second, external test set |

### Bug-mutation pipeline

Correct solutions go through controlled mutations to produce paired *buggy → fixed* examples:

- **Operator errors**: e.g. `+` ↔ `-`, `<` ↔ `<=`, `and` ↔ `or`
- **Boundary errors**: off-by-one changes in ranges, indices and slices
- **Variable errors**: swapped or misused identifiers

Each mutant runs against the task's unit tests in a sandbox. Mutants that fail are kept, along with their
error output, to form training examples: `(buggy code, test failure) → fixed code`.

| Split | Tasks | Bugs |
|---|---|---|
| Train | 338 | 2,741 |
| Validation | 84 | 693 |
| MBPP test | 479 | 1,483 |
| HumanEval test | 156 | 395 |

## Methods

**Training methods compared** (all on the same frozen base model, except full fine-tuning):

| Method | Trained parameters | Validation repair with retries |
|---|---|---|
| LoRA, all layers, r16 | 8.80M | 90.4% |
| Attention LoRA, r16 | 2.16M | 91.2% |
| Attention LoRA, r64 | 8.65M | 91.4% |
| MLP LoRA, r16 | 6.64M | 89.6% |
| DoRA, r16 | 9.10M | 90.7% |
| **IA3 (3 epochs)** | **0.12M** | **91.7%** |
| QLoRA, r16 | 8.80M | 88.9% |
| LoftQ, r16 | 8.80M | 90.2% |
| Full fine-tuning | 494.0M | 89.9% |
| Prompt tuning | 0.02M | 81.8% |

Values are for training seed 42, one epoch unless noted.

**Repair protocol.** Round 1 is one greedy attempt. If it fails, the model gets up to 10 more attempts.
Each one starts from the original buggy program (not from the last failed fix) and is sampled at
temperature 1.6. The first attempt that passes the tests is returned.

**Lucky-fix check.** A fix that passes the task's tests is also run on new inputs and compared with the
reference solution. A fix that disagrees with the reference is counted as lucky.

### Tooling

- Hugging Face `transformers`, `peft`, `trl` (SFT training)
- `bitsandbytes` (4-bit quantization for QLoRA and LoftQ)
- A custom MBPP bug-mutation pipeline
- An execution sandbox for running generated code (timeouts and process isolation)
- SLURM batch jobs on the SJSU College of Engineering HPC

## Running the pipeline

The sandbox uses Unix-only modules, so run everything on Linux, macOS or WSL.

### First study

```bash
pip install -r requirements.txt
python src/mutate.py                 # MBPP mutants -> data/processed/{train,validation,test}.jsonl
python src/data.py                   # HumanEval mutants -> data/processed/humaneval_mutants.jsonl
python src/train.py --config configs/lora.json      # adapters/lora, results/train_lora.json
python src/train.py --config configs/qlora.json     # adapters/qlora, results/train_qlora.json
python src/evaluate.py --system baseline --eval-set mbpp   # also: lora / qlora; humaneval, humaneval-gen
python src/analyze.py                # results/summary.md, results/figures/, results/examples.md
```

On the SJSU HPC, `bash slurm/run_all.sh` submits the training and every evaluation as SLURM jobs
(see [docs/HPC_SETUP.md](docs/HPC_SETUP.md)).

### Extension

Use the `src/` inside `extension/bug_repair_methods` for these steps; the root `src/` lacks the newer
options. Copy or link `data/processed` into each extension folder that reads it.

```bash
# train one of the ten methods (from extension/bug_repair_methods)
python src/train.py --config configs/methods/dora.json --max-steps -1 --output-dir adapters/dora

# sampled retries with the final IA3 adapter (from extension/retry_experiment)
python retry_eval.py --system lora \
    --adapter ../bug_repair_methods/adapters/fix/ia3_lr05_s42/epoch3 \
    --eval-set mbpp-val --seeds 0,1,2 --arms "1.0:orig:1.6:10" \
    --out results/n10_ia3.json
```

An arm is written `rep_penalty:start:temperature:N`, where `start` is `orig` (the original bug), `last`
(the last failed fix) or `hist` (both). The exact commands for every experiment are in the `sbatch`
files, and the report's appendix lists them step by step along with the result file behind each table and
figure. Some scripts expect the three extension folders in the home folder (`~/bug_repair_methods`,
`~/retry_experiment`, `~/final_seeds`), as they were on the HPC.

`final_report/make_figs.py` redraws every figure in the report from the result files.

## Team

| Member | Responsibilities |
|---|---|
| **Neha Rao** (016403179) | Leads the evaluation harness and HumanEval benchmarking; produces comparison charts and final documentation |
| **Abhinand Vijayakumar Binsu** | Co-manages the MBPP data pipeline, assists with SLURM fine-tuning jobs, contributes to evaluation analysis |
| **Sai Bhavana Aluri** (020092033) | Leads model configuration and LoRA/QLoRA training via SLURM; supports dataset validation |

## References

1. San José State University, Computer Engineering. *College of Engineering HPC.*
2. Qwen. *Qwen2.5-Coder-0.5B-Instruct Model Card.* https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct
3. Google Research. *Mostly Basic Python Problems Dataset.* https://github.com/google-research/google-research/tree/master/mbpp
4. OpenAI. *HumanEval Evaluation Repository.* https://github.com/openai/human-eval

The report's reference list covers the training methods (LoRA, DoRA, IA3, QLoRA, LoftQ, prompt tuning) and
related work on program repair.
