import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from evaluate import load_system
from prompts import render_prompt, extract_code
import torch
rows = [json.loads(l) for l in open(ROOT / "data/processed/humaneval_mutants.jsonl")][:60:6]
O = os.path.expanduser("~/llm_fine_tuning_for_python_bug_repair/adapters/")
for label, system, adapter in [("full_1e-5", "full", str(ROOT / "adapters/full_lr1e-5")), ("qlora_s42", "qlora", O + "qlora_s42"), ("lora_s43", "lora", O + "lora_s43")]:
    tok, model, _ = load_system(system, os.environ["MODEL_PATH"], adapter, "auto")
    for i, r in enumerate(rows):
        p = render_prompt(tok, r["problem"], r["buggy_code"], r["feedback"], few_shot=[])
        enc = tok(p, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=512, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        new = out[0, enc["input_ids"].shape[1]:]
        raw = tok.decode(new, skip_special_tokens=False)
        code = extract_code(tok.decode(new, skip_special_tokens=True))
        body = "return" in code.split('"""')[-1]
        print(f"=== {label} #{i} {r['task_id']} tokens={len(new)} fences={raw.count('```')} body_in_extract={body}", flush=True)
        if i in (0, 3) or not body: print(repr(raw[-330:]), flush=True)
    del model; torch.cuda.empty_cache()
