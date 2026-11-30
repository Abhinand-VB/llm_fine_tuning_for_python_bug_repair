"""Multi-adapter ensemble with the same try budget as the single-model N=10 runs.

Round 1: one greedy fix from the first adapter. Rounds 2 and 3: 10 sampled fixes per unsolved bug,
shared between the adapters, all from the original buggy code and feedback. The rest is retry_eval.py.
"""
import argparse, json, multiprocessing, os, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import retry_eval as R

H = Path.home()
ADAPTERS = {"ia3": H / "bug_repair_methods/adapters/fix/ia3_lr05_s42/epoch3",
            "attn": H / "llm_fine_tuning_for_python_bug_repair/adapters/lora_attn_r16",
            "dora": H / "bug_repair_methods/adapters/dora"}
_S = os.environ.get("ENS_SEED")
if _S:
    F = H / "final_seeds/adapters"
    ADAPTERS = {"ia3": F / f"ia3_lr05_s{_S}/epoch3", "attn": F / f"lora_attn_r16_s{_S}", "dora": F / f"dora_s{_S}"}
print("ADAPTERS", ADAPTERS, flush=True)
RP, TEMP = 1.0, 1.6
single = R.generate


def generate_mix(members, tok, prompts, bs, n, temp, rp):
    """members: list of (model, number of fixes). Joins every adapter's replies per prompt."""
    out = [[] for _ in prompts]
    for model, k in members:
        for o, reps in zip(out, single(model, tok, prompts, bs, k, temp, rp)):
            o.extend(reps)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mixes", required=True, help='e.g. "ia3=5,attn=5 ia3=4,attn=3,dora=3"')
    ap.add_argument("--eval-set", default="mbpp-val")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    R.generate = generate_mix
    exs = R.load_eval_set(a.eval_set, a.limit)
    N, results, models, first = len(exs), [], {}, {}
    mixes = [(m, [(k, int(v)) for k, v in (p.split("=") for p in m.split(","))]) for m in a.mixes.split()]
    for name in {k for _, mix in mixes for k, _ in mix}:
        tok, models[name], info = R.load_system("lora", os.environ["MODEL_PATH"], str(ADAPTERS[name]), "auto")
    print("ensemble", a.eval_set, N, info["device"], flush=True)
    P = [R.make_prompt(tok, e, e["buggy_code"], e["feedback"], []) for e in exs]
    with ThreadPoolExecutor(8) as pool:
        for spec, mix in mixes:
            lead = mix[0][0]
            if lead not in first:
                first[lead] = R.attempt(exs, P, [e["buggy_code"] for e in exs], [(models[lead], 1)],
                                        tok, pool, a.batch_size, 1, 0, RP)
            members = [(models[k], n) for k, n in mix]
            for seed in map(int, a.seeds.split(",")):
                t0 = time.time()
                torch.manual_seed(seed)
                cur = list(first[lead])
                solved = [1 if x[0] else None for x in cur]
                for r in (2, 3):
                    act = [i for i in range(N) if solved[i] is None]
                    if not act: break
                    new = R.attempt([exs[i] for i in act], [P[i] for i in act], [cur[i][1] for i in act],
                                    members, tok, pool, a.batch_size, None, TEMP, RP)
                    for i, x in zip(act, new):
                        cur[i] = x
                        if x[0]: solved[i] = r
                row = {"set": a.eval_set, "mix": spec, "seed": seed, "n": N,
                       "by_round": [round(sum(s is not None and s <= k for s in solved) / N, 4) for k in (1, 2, 3)]}
                if a.eval_set.startswith("mbpp"):
                    ok = list(pool.map(lambda i: R.strict_ok(exs[i], cur[i][1]) if solved[i] else None, range(N)))
                    row["strict_fail_retry"] = [sum((s or 0) > 1 and o is False for s, o in zip(solved, ok)),
                                                sum((s or 0) > 1 and o is not None for s, o in zip(solved, ok))]
                row["sec"] = round(time.time() - t0)
                print(json.dumps(row), flush=True)
                results.append({**row, "task_ids": [e["task_id"] for e in exs], "solved_round": solved,
                                "code": [x[1][:4000] for x in cur]})
                Path(a.out).write_text(json.dumps(results))


if __name__ == "__main__":
    if "forkserver" in multiprocessing.get_all_start_methods():
        multiprocessing.set_start_method("forkserver")
    main()
