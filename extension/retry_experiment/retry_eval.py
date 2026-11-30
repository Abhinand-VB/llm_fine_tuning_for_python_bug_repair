"""Does making retries different raise repair accuracy?

Round 1 is greedy, as in src/evaluate.py, and is shared by every arm with the same repetition
penalty. Arms differ only in how rounds 2..3 retry the programs that still fail:
    last   retry from the last failed attempt and its feedback (what evaluate.py does now)
    orig   retry from the original buggy code and feedback
    hist   original code and feedback, plus the failed attempt shown in the prompt
Temperature 0 means greedy. n is the number of candidates per retry round.

A fix counts if it passes the task's 3 tests (same rule as evaluate.py). For MBPP, accepted fixes
are also compared with the reference solution on new inputs ("strict"), to catch lucky fixes.
"""
import argparse, ast, json, multiprocessing, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from data import load_eval_set  # noqa: E402
from evaluate import check_all, load_system, same_code  # noqa: E402
from mutate import run  # noqa: E402
from prompts import build_messages, default_few_shot, extract_code  # noqa: E402

ROUNDS = 3
TAIL = "\n\nReturn the corrected function."


def generate(model, tok, prompts, bs, n, temp, rp):
    """Returns one list of n replies per prompt."""
    import torch
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]), reverse=True)
    out = [None] * len(prompts)
    if temp:
        kw = dict(do_sample=True, temperature=temp, top_p=0.95, top_k=0, num_return_sequences=n)
    else:
        n, kw = 1, dict(do_sample=False, temperature=None, top_p=None, top_k=None)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            g = model.generate(**enc, **kw, repetition_penalty=rp, max_new_tokens=512,
                               pad_token_id=tok.pad_token_id)
        txt = tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for j, i in enumerate(idx):
            out[i] = txt[j * n:(j + 1) * n]
    return out


def make_prompt(tok, ex, code, fb, few_shot, failed=None):
    msgs = build_messages(ex["problem"], code, fb, few_shot=few_shot)
    if failed:
        c, f = failed
        u = msgs[-1]["content"]
        assert u.endswith(TAIL)
        msgs[-1]["content"] = (u[:-len(TAIL)] + "\n\nThis earlier fix was also wrong:\n```python\n"
                               + c.strip() + "\n```\nIts test feedback:\n" + f.strip() + TAIL)
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def attempt(exs, prompts, prev, model, tok, pool, bs, n, temp, rp):
    """Generate and test candidates. Returns per example (passed, code, feedback)."""
    reps = generate(model, tok, prompts, bs, n, temp, rp)
    flat, owner = [], []
    for i, rs in enumerate(reps):
        seen = []
        for r in rs:
            c = extract_code(r) or prev[i]
            if c not in seen:
                seen.append(c); flat.append(c); owner.append(i)
    res = check_all([exs[i] for i in owner], flat, pool)
    by = [[] for _ in exs]
    for i, c, (ok, fb, _) in zip(owner, flat, res):
        by[i].append((ok, c, fb))
    out = []
    for i, cs in enumerate(by):
        good = [x for x in cs if x[0]]
        changed = [x for x in cs if not same_code(x[1], prev[i])]
        out.append((good or changed or cs)[0])
    return out


# ---------------------------------------------------------------- extra checks on new inputs

def variants(v):
    if isinstance(v, bool): return [not v]
    if isinstance(v, (int, float)): return [v + 1, v - 1, v + 2]
    if isinstance(v, (str, list, tuple)) and len(v) > 1: return [v[:-1], v[1:], v[::-1]]
    return []


def hidden_test(ex):
    """A test comparing the candidate with the reference on changed inputs, or None."""
    try:
        names = {n.name for n in ast.parse(ex["fixed_code"]).body if isinstance(n, ast.FunctionDef)}
    except SyntaxError:
        return None
    fn, cases = None, []
    for t in ex["tests"]:
        try:
            calls = [c for c in ast.walk(ast.parse(t)) if isinstance(c, ast.Call)
                     and isinstance(c.func, ast.Name) and c.func.id in names and not c.keywords]
            args = [ast.literal_eval(a) for a in calls[0].args]
        except Exception:
            continue
        fn = calls[0].func.id
        for k, a in enumerate(args):
            cases += [args[:k] + [v] + args[k + 1:] for v in variants(a)]
    if not cases:
        return None
    return ("import copy as _c\n_R = {}\nexec(" + repr(ex["fixed_code"]) + ", _R)\n"
            "for _a in " + repr(cases[:30]) + ":\n"
            "    try: _r = _R['" + fn + "'](*_c.deepcopy(_a))\n"
            "    except Exception: continue\n"
            "    assert " + fn + "(*_c.deepcopy(_a)) == _r\n")


def strict_ok(ex, code):
    t = hidden_test(ex)
    if t is None:
        return None
    ok, err = run(code, [t], "")
    if not ok and (err or "").startswith("TimeoutError"):
        return None             # may be the reference that hangs on the changed input
    return ok


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="lora")
    ap.add_argument("--adapter")
    ap.add_argument("--eval-set", default="mbpp-val")
    ap.add_argument("--arms", required=True, help="space-separated rp:from:temp:n")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    exs = load_eval_set(a.eval_set, a.limit)
    few = default_few_shot()[:1] if a.system == "baseline" else []
    tok, model, info = load_system(a.system, os.environ["MODEL_PATH"], a.adapter, "auto")
    print(a.system, a.eval_set, len(exs), info["device"], flush=True)
    results, first = [], {}
    with ThreadPoolExecutor(8) as pool:
        for spec in a.arms.split():
            rp, src, temp, n = spec.split(":")
            rp, temp, n = float(rp), float(temp), int(n)
            if rp not in first:
                P = [make_prompt(tok, e, e["buggy_code"], e["feedback"], few) for e in exs]
                first[rp] = attempt(exs, P, [e["buggy_code"] for e in exs], model, tok, pool,
                                    a.batch_size, 1, 0, rp)
            for seed in ([int(s) for s in a.seeds.split(",")] if temp else [0]):
                t0 = time.time()
                torch.manual_seed(seed)
                cur = list(first[rp])
                solved = [1 if x[0] else None for x in cur]
                for r in range(2, ROUNDS + 1):
                    act = [i for i in range(len(exs)) if solved[i] is None]
                    if not act: break
                    P = []
                    for i in act:
                        e, (_, c, fb) = exs[i], cur[i]
                        if src == "last": P.append(make_prompt(tok, e, c, fb, few))
                        elif src == "orig": P.append(make_prompt(tok, e, e["buggy_code"], e["feedback"], few))
                        else: P.append(make_prompt(tok, e, e["buggy_code"], e["feedback"], few, (c, fb)))
                    new = attempt([exs[i] for i in act], P, [cur[i][1] for i in act], model, tok,
                                  pool, a.batch_size, n, temp, rp)
                    for i, x in zip(act, new):
                        cur[i] = x
                        if x[0]: solved[i] = r
                N = len(exs)
                row = {"system": a.system, "set": a.eval_set, "arm": spec, "seed": seed, "n": N,
                       "by_round": [round(sum(s is not None and s <= k for s in solved) / N, 4)
                                    for k in (1, 2, 3)]}
                if a.eval_set.startswith("mbpp"):
                    ok = list(pool.map(lambda i: strict_ok(exs[i], cur[i][1]) if solved[i] else None,
                                       range(N)))
                    row["strict_fail_round1"] = [sum(s == 1 and o is False for s, o in zip(solved, ok)),
                                                 sum(s == 1 and o is not None for s, o in zip(solved, ok))]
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
