"""Run on the HPC: aggregate final test results into test_results.json (printed to stdout)."""
import json, os, statistics as st
H = os.path.expanduser("~")
R = H + "/retry_experiment/results/"

def rows(f, arm=None, mix=None):
    rs = json.load(open(R + f))
    return [r for r in rs if (arm is None or r.get("arm") == arm) and (mix is None or r.get("mix") == mix)]

out, detail = {}, {}
for s, short in (("mbpp", "mbpp"), ("humaneval", "he")):
    per_seed = [rows(f"final_ia3-{s}.json", arm="1.0:orig:1.6:10"),
                rows(f"final_ia3_s43-{s}.json", arm="1.0:orig:1.6:10"),
                rows(f"final_ia3_s44-{s}.json", arm="1.0:orig:1.6:10")]
    first = [100 * st.mean(r["by_round"][0] for r in rs) for rs in per_seed]
    retry = [100 * st.mean(r["by_round"][2] for r in rs) for rs in per_seed]
    out[f"IA{short}first"] = round(st.mean(first), 1)
    out[f"IA{short}"] = round(st.mean(retry), 1)
    out[f"IA{short}sd"] = round(st.stdev(retry), 1)
    detail[f"ia3_{s}_first"] = [round(x, 1) for x in first]
    detail[f"ia3_{s}_retry"] = [round(x, 1) for x in retry]
    if s == "mbpp":
        allr = [r for rs in per_seed for r in rs]
        out["IAmbpplucky"] = round(100 * sum(r["strict_fail_retry"][0] for r in allr) / sum(r["strict_fail_retry"][1] for r in allr), 1)
        detail["ia3_mbpp_lucky_round1"] = round(100 * sum(r["strict_fail_round1"][0] for r in allr) / sum(r["strict_fail_round1"][1] for r in allr), 1)
    e42 = rows("ens_mbpp3.json" if s == "mbpp" else "ens_he.json", mix="ia3=4,attn=3,dora=3")
    ens = [e42] + [rows(f"ens_s{k}-{s}.json") for k in (43, 44)]
    ev = [100 * st.mean(r["by_round"][2] for r in rs) for rs in ens]
    out[f"ENS{short}"] = round(st.mean(ev), 1)
    detail[f"ens_{s}"] = [round(x, 1) for x in ev]
    detail[f"ens_{s}_first"] = [round(100 * st.mean(r["by_round"][0] for r in rs), 1) for rs in ens]
gen = []
for k in (42, 43, 44):
    f = H + f"/bug_repair_methods/results/closed_final/eval_ia3f_s{k}_humaneval-gen.json"
    if os.path.exists(f):
        gen.append(100 * json.load(open(f))["metrics"]["pass_at_1"])
out["IAgen"] = round(st.mean(gen), 1) if gen else None
detail["ia3_gen"] = [round(g, 1) for g in gen]
print(json.dumps(out))
print(json.dumps(detail))
