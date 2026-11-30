"""LoRA / QLoRA fine-tuning of Qwen2.5-Coder-0.5B-Instruct for Python bug repair
(PROJECT_PLAN.md, Phase 4).

Supervised fine-tuning with trl's SFTTrainer and a peft LoRA adapter. The training examples are
the (problem, buggy code, test feedback) -> fixed code triples from the mutation pipeline
(data/processed/train.jsonl, validation.jsonl). The loss is computed only on the fixed-code
response, not on the prompt: we hand the trainer a prompt/completion dataset and let it mask the
prompt tokens.

Two setups share this script and differ only by config file:
    configs/lora.json    base model in bf16 (fp16 if the GPU has no bf16 support)
    configs/qlora.json   base model in 4-bit NF4 with double quantization (bitsandbytes)

Usage (a GPU node, normally through slurm/train_lora.sbatch or slurm/train_qlora.sbatch):
    python src/train.py --config configs/lora.json
    python src/train.py --config configs/qlora.json --max-steps 50   # short check-in 3 test run

Outputs:
    adapters/<name>/            the trained LoRA adapter (git-ignored)
    results/train_<name>.json   trainable params, peak GPU memory, wall-clock time, final loss

The prompt comes from src/prompts.py (zero-shot `build_messages`), the same function the
evaluation harness uses, so the training prompt and the inference prompt are identical.
"""

import argparse
import json
import os
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
sys.path.insert(0, str(ROOT / "src"))

from prompts import build_messages  # noqa: E402


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    # Allow the offline HPC to override the model path without editing the config.
    cfg["model_id"] = os.environ.get("MODEL_PATH", cfg["model_id"])
    return cfg


def build_dataset(tokenizer, split):
    """Read a JSONL split into a prompt/completion dataset.

    `prompt` is the templated chat prompt up to the assistant turn; `completion` is the fixed
    code in one block. SFTTrainer masks the prompt tokens so the loss falls on the fix only.
    """
    from datasets import Dataset

    rows = {"prompt": [], "completion": []}
    with open(DATA / f"{split}.jsonl", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            # Zero-shot: the adapter learns the task, so no few-shot example in the prompt.
            messages = build_messages(ex["problem"], ex["buggy_code"], ex["feedback"], few_shot=[])
            prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                                                   add_generation_prompt=True)
            rows["prompt"].append(prompt)
            rows["completion"].append(f"```python\n{ex['fixed_code'].strip()}\n```")
    return Dataset.from_dict(rows)


ORIGINAL_SYSTEM_PROMPT = (
    "You are an expert Python programmer. Write a Python function that solves the given problem and "
    "passes its tests. Return the complete solution inside one ```python code block, and nothing else."
)


def build_original_dataset(tokenizer, split):
    """The original MBPP data without inserted bugs: problem + tests -> reference solution.

    Uses the same tasks as the repair data (one row per task instead of one per inserted bug).
    """
    from datasets import Dataset

    rows, seen = {"prompt": [], "completion": []}, set()
    with open(DATA / f"{split}.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ex = json.loads(line)
            if ex["task_id"] in seen:
                continue
            seen.add(ex["task_id"])
            user = f"{ex['problem'].strip()}\n\nYour code should pass these tests:\n" + "\n".join(ex["tests"])
            messages = [{"role": "system", "content": ORIGINAL_SYSTEM_PROMPT},
                        {"role": "user", "content": user}]
            rows["prompt"].append(tokenizer.apply_chat_template(messages, tokenize=False,
                                                                add_generation_prompt=True))
            rows["completion"].append(f"```python\n{ex['fixed_code'].strip()}\n```")
    return Dataset.from_dict(rows)


def init_loftq(model, model_dir):
    """Initialise a 4-bit model's LoRA weights to cancel its quantization error (LoftQ).

    PEFT's helper ignores the LoRA scaling factor (alpha / r), so B is divided by it here. Returns
    the mean ratio of the weight error after / before the correction.
    """
    import torch
    from peft import replace_lora_weights_loftq
    from peft.tuners.lora import Linear4bit
    from safetensors import safe_open
    import bitsandbytes as bnb

    path = str(Path(model_dir) / "model.safetensors")
    replace_lora_weights_loftq(model, model_path=path)
    ratios = []
    with torch.no_grad(), safe_open(path, framework="pt", device="cpu") as f:
        for name, m in model.named_modules():
            if not isinstance(m, Linear4bit):
                continue
            a, b, scale = m.lora_A["default"].weight, m.lora_B["default"].weight, m.scaling["default"]
            b.data = b.data / scale
            w = f.get_tensor(name[len("base_model.model."):] + ".weight").to(a.device, torch.float32)
            err = w - bnb.functional.dequantize_4bit(m.weight.data, m.weight.quant_state).float()
            fixed = err - scale * (b.float() @ a.float())
            ratios.append((fixed.norm() / err.norm()).item())
    return sum(ratios) / len(ratios)


def main():
    ap = argparse.ArgumentParser(description="LoRA / QLoRA bug-repair fine-tuning (Phase 4).")
    ap.add_argument("--config", required=True, help="configs/lora.json or configs/qlora.json")
    ap.add_argument("--max-steps", type=int, default=-1,
                    help="cap training steps (for short HPC test runs); -1 = full epochs")
    ap.add_argument("--output-dir", default=None, help="adapter output dir (default adapters/<name>)")
    ap.add_argument("--train-limit", type=int, default=None, help="only the first N examples (smoke test)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    name = cfg["name"]
    out_dir = Path(args.output_dir) if args.output_dir else ROOT / "adapters" / name

    import torch
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              set_seed)
    from peft import (IA3Config, LoraConfig, PromptTuningConfig, PromptTuningInit, get_peft_model,
                      prepare_model_for_kbit_training)
    from trl import SFTConfig, SFTTrainer

    set_seed(cfg["seed"])
    # lora (default, also covers QLoRA) | dora | loftq | ia3 | prompt | full
    method = cfg.get("method", "lora")

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = {"device_map": {"": 0} if torch.cuda.is_available() else None}
    if cfg["load_in_4bit"]:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_use_double_quant=cfg.get("bnb_4bit_use_double_quant", True),
            bnb_4bit_compute_dtype=compute_dtype)
    else:
        # Full fine-tuning keeps fp32 weights (bf16 autocast in the trainer): at its small learning
        # rate most updates would round to zero in bf16.
        load_kwargs["dtype"] = torch.float32 if method == "full" else compute_dtype
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], **load_kwargs)
    if cfg["load_in_4bit"]:
        model = prepare_model_for_kbit_training(model)

    if method in ("lora", "dora", "loftq"):
        peft_config = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
                                 lora_dropout=cfg["lora_dropout"], use_dora=method == "dora",
                                 target_modules=cfg["target_modules"], task_type="CAUSAL_LM")
    elif method == "ia3":
        peft_config = IA3Config(target_modules=cfg["target_modules"],
                                feedforward_modules=cfg["feedforward_modules"], task_type="CAUSAL_LM")
    elif method == "prompt":
        peft_config = PromptTuningConfig(
            task_type="CAUSAL_LM", num_virtual_tokens=cfg["num_virtual_tokens"],
            prompt_tuning_init=PromptTuningInit.TEXT, prompt_tuning_init_text=cfg["init_text"],
            tokenizer_name_or_path=cfg["model_id"])
    elif method == "full":
        peft_config = None
    else:
        raise ValueError(f"unknown method {method!r}")

    loftq_error_ratio = None
    if method == "loftq":
        # The trainer cannot apply LoftQ itself, so build the PEFT model here.
        model = get_peft_model(model, peft_config)
        loftq_error_ratio = init_loftq(model, cfg["model_id"])
        print(f"[{name}] LoftQ init: weight error is {loftq_error_ratio:.3f}x plain 4-bit (below 1 is better)")
        peft_config = None

    build = build_original_dataset if cfg.get("data") == "original" else build_dataset
    train_ds = build(tokenizer, "train")
    eval_ds = build(tokenizer, "validation")
    if args.train_limit:
        train_ds = train_ds.select(range(args.train_limit))
        eval_ds = eval_ds.select(range(min(args.train_limit, len(eval_ds))))
    print(f"[{name}] train={len(train_ds)} val={len(eval_ds)} examples; "
          f"dtype={'bf16' if bf16 else 'fp16'}; 4bit={cfg['load_in_4bit']}")

    # transformers 5 dropped `warmup_ratio`; a float `warmup_steps` below 1 is a ratio there.
    import inspect
    if "warmup_ratio" in inspect.signature(SFTConfig.__init__).parameters:
        warmup = {"warmup_ratio": cfg["warmup_ratio"]}
    else:
        warmup = {"warmup_steps": cfg["warmup_ratio"]}

    sft = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=cfg["num_train_epochs"],
        max_steps=args.max_steps,
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg["lr_scheduler_type"],
        **warmup,
        max_length=cfg["max_seq_length"],
        bf16=bf16, fp16=not bf16,
        logging_steps=10,
        eval_strategy="epoch" if args.max_steps < 0 else "no",
        save_strategy="no",
        seed=cfg["seed"],
        report_to="none",
    )

    trainer = SFTTrainer(model=model, args=sft, train_dataset=train_ds,
                         eval_dataset=eval_ds, peft_config=peft_config)

    if cfg.get("save_each_epoch"):
        from transformers import TrainerCallback

        class SaveEachEpoch(TrainerCallback):
            """Keep the weights after every epoch in <out_dir>/epoch<N>, to score each one."""
            def on_epoch_end(self, targs, state, control, model=None, **kw):
                folder = out_dir / f"epoch{round(state.epoch)}"
                if method == "full":
                    weights = {k: (v.detach().to(compute_dtype) if v.is_floating_point() else v)
                               for k, v in model.state_dict().items()}
                    model.save_pretrained(folder, state_dict=weights)
                else:
                    model.save_pretrained(folder)

        trainer.add_callback(SaveEachEpoch())

    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in trainer.model.parameters())

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    train_result = trainer.train()
    minutes = round((time.time() - t0) / 60, 2)

    out_dir.mkdir(parents=True, exist_ok=True)
    if not cfg.get("save_each_epoch"):      # otherwise epoch<N> already holds the final weights
        if method == "full":
            trainer.model.to(compute_dtype)     # save (and later evaluate) in the same precision as LoRA
        trainer.save_model(str(out_dir))

    report = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "config": cfg,
        "max_steps": args.max_steps,
        "method": method,
        "loftq_error_ratio": loftq_error_ratio,
        "compute_dtype": "bf16" if bf16 else "fp16",
        "trainable_params": trainable,
        "total_params": total,
        "trainable_percent": round(100 * trainable / total, 3),
        "train_minutes": minutes,
        "final_train_loss": round(train_result.training_loss, 4),
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)
        if torch.cuda.is_available() else None,
        # Loss curves: every logged training step and the per-epoch validation loss.
        "log_history": trainer.state.log_history,
    }
    out_json = ROOT / "results" / f"train_{name}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))

    print(f"[{name}] done in {minutes} min; trainable {trainable:,} "
          f"({report['trainable_percent']}%); peak {report['peak_gpu_memory_gb']} GB")
    print(f"[{name}] adapter -> {out_dir}; metrics -> {out_json}")


if __name__ == "__main__":
    main()
