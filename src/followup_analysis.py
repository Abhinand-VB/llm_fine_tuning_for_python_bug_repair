"""Reproduce the follow-up numbers quoted in the final report.

Reads results/eval_*.json and exploration/mutation_stats.json and writes
results/followup_analysis.md. Run from the repo root:  python src/followup_analysis.py

Definitions (all stated again in the output):
  * "unchanged" = the returned program equals the input program after ast.unparse
    normalization (src/evaluate.py: same_code). The next round's prompt contains the
    returned text, not the normalized text.
  * line count = non-blank lines of the program LoRA returned in round 1 (a proxy for the
    buggy program's length; the injected edits are single-token).
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
out = []


def load(system, eval_set):
    return json.load(open(RES / f"eval_{system}_{eval_set}.json"))["per_task"]


def key(t):
    return (t["task_id"], t["bug_type"], t["mutation"])


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


L, Q, B = (load(s, "mbpp") for s in ("lora", "qlora", "baseline"))
Qd, Bd, Ld = ({key(t): t for t in P} for P in (Q, B, L))

# 1. repair rate by program length
out += ["# Follow-up analysis", "", "## Round-1 repair by program length (MBPP bug programs)", "",
        "Length = non-blank lines of LoRA's round-1 output (proxy).", "",
        "| Lines | n | Baseline | LoRA | QLoRA |", "|---|---|---|---|---|"]
for lo, hi, name in [(0, 3, "<=3"), (4, 6, "4-6"), (7, 10, "7-10"), (11, 10**6, ">10")]:
    sel = [t for t in L if lo <= len([x for x in t["rounds"][0]["code"].splitlines() if x.strip()]) <= hi]
    f = lambda P: pct(sum(1 for t in sel if (P[key(t)]["solved_round"] or 99) <= 3), len(sel))
    out.append(f"| {name} | {len(sel)} | {f(Bd)} | {f(Ld)} | {f(Qd)} |")
out.append("")
out.append("Note: the final pass rate (<= 3 rounds) is reported; rounds 2-3 add under 1 point for LoRA.")

# 2. discordant pairs
lo_only = [t for t in L if t["solved_round"] and not Qd[key(t)]["solved_round"]]
q_only = [t for t in Q if t["solved_round"] and not Ld[key(t)]["solved_round"]]
unch = sum(Qd[key(t)]["rounds"][0]["unchanged"] for t in lo_only)
out += ["", "## LoRA vs QLoRA discordant programs", "",
        f"LoRA-only fixes: {len(lo_only)} ({dict(Counter(t['bug_type'] for t in lo_only))})",
        f"QLoRA-only fixes: {len(q_only)} ({dict(Counter(t['bug_type'] for t in q_only))})",
        f"In the LoRA-only fixes QLoRA returned the code unchanged in round 1 for {unch} "
        f"and edited it (still failing) for {len(lo_only) - unch}."]

# 3. case studies
out += ["", "## Case studies: LoRA fixes in round 1, QLoRA does not", ""]
for tid in (472, 340, 14):
    for t in lo_only:
        if t["task_id"] == tid and t["level"] == 1 and t["rounds"][0]["passed"]:
            q = Qd[key(t)]
            out += [f"### MBPP task {tid} ({t['bug_type']}, {t['mutation']}; first error {t['initial_error_type']})", "",
                    "**LoRA (round 1, passes)**", "```python", t["rounds"][0]["code"], "```", "",
                    f"**QLoRA (round 1, fails; unchanged={q['rounds'][0]['unchanged']})**", "```python",
                    q["rounds"][0]["code"], "```", ""]
            break

# 4. decomposition of round-2 unchanged outputs
out += ["## Round-2 unchanged outputs: genuine no-ops versus copied failed edits", "",
        "| System | failing after R1 | R1 no-op | R1 edited | no-op repeated in R2 | edit copied in R2 | R2 unchanged total | R3 byte-identical to R2 |",
        "|---|---|---|---|---|---|---|---|"]
for name, P in (("baseline", B), ("lora", L), ("qlora", Q)):
    f1 = [t for t in P if t["solved_round"] is None or t["solved_round"] > 1]
    noop = [t for t in f1 if t["rounds"][0]["unchanged"]]
    edit = [t for t in f1 if not t["rounds"][0]["unchanged"]]
    u2 = lambda t: len(t["rounds"]) > 1 and t["rounds"][1]["unchanged"]
    same3 = sum(1 for t in f1 if u2(t) and len(t["rounds"]) > 2 and t["rounds"][2]["code"] == t["rounds"][1]["code"])
    out.append(f"| {name} | {len(f1)} | {len(noop)} | {len(edit)} | {sum(map(u2, noop))} | {sum(map(u2, edit))} "
               f"| {sum(map(u2, f1))} | {same3} |")
out.append("")
out.append("A round-1 no-op (or any output repeated byte-for-byte) reproduces its prompt, so it is a genuine greedy fixed point. "
           "An edited-but-failing program receives a new prompt in round 2; copying it back is the model's choice.")

# 5. the baseline's rescued no-op
out += ["", "## Baseline no-ops that changed later", ""]
for t in B:
    if t["rounds"][0]["unchanged"] and t["solved_round"] and t["solved_round"] > 1:
        out += [f"Task {t['task_id']} ({t['bug_type']}, {t['mutation']}): round 1 unchanged "
                f"({t['rounds'][0]['error_type']}), solved in round {t['solved_round']}.", "", "```python",
                t["rounds"][1]["code"], "```", ""]
n_noop = sum(1 for t in B if t["rounds"][0]["unchanged"])
n_changed = sum(1 for t in B if t["rounds"][0]["unchanged"] and len(t["rounds"]) > 1 and not t["rounds"][1]["unchanged"]
                and not t["rounds"][0]["passed"])
out.append(f"Baseline round-1 no-ops: {n_noop}; of these {n_changed} produced a different program in round 2.")

# 6. generate-then-repair denominators
out += ["", "## HumanEval generate-then-repair: unchanged first repairs (failed drafts only)", "",
        "| System | failed drafts | first repair unchanged | repaired |", "|---|---|---|---|"]
for s in ("baseline", "lora", "qlora"):
    P = load(s, "humaneval-gen")
    failed = [t for t in P if t["solved_round"] != 0]
    u = sum(1 for t in failed if len(t["rounds"]) > 1 and t["rounds"][1]["unchanged"])
    out.append(f"| {s} | {len(failed)} | {u} ({pct(u, len(failed))}) | {sum(1 for t in failed if t['solved_round'])} |")

# 7. dataset arithmetic
st = json.load(open(ROOT / "exploration" / "mutation_stats.json"))["splits"]["train"]
l1_run = sum(v["run"] for v in st["by_type"].values())
l1_fail = sum(v["failed_tests"] for v in st["by_type"].values())
l1_kept = sum(v["kept"] for v in st["by_type"].values())
l2 = st["level2"]
out += ["", "## Training-set arithmetic", "",
        f"Level 1: {l1_run} run, {l1_fail} fail a test, {l1_kept} kept (cap 3 per task and bug type).",
        f"Level 2: {l2['run']} run, {l2['failed_tests']} fail a test, {l2['kept']} kept (cap 3 per task).",
        f"Total: {l1_run + l2['run']} run, {l1_fail + l2['failed_tests']} fail, {l1_kept + l2['kept']} kept."]
(RES / "followup_analysis.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
