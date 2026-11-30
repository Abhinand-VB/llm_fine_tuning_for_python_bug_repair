"""Headless verification of demo_app.py on the real models (run on a GPU node).

Imports the demo's OWN repair logic (gradio stubbed so no UI dependency is needed) and runs
every preset through baseline / lora / qlora, printing the round each system solved on. This
confirms the demo works end to end and that the slide examples reproduce on this hardware.
"""
import argparse
import multiprocessing
import os
import sys
import types
from pathlib import Path

ROOT = Path.home() / "llm_fine_tuning_for_python_bug_repair"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MODEL_PATH", str(Path.home() / "models" / "Qwen2.5-Coder-0.5B-Instruct"))

# Stub gradio so `import demo_app` works even if the package is absent (it is installed now).
sys.modules.setdefault("gradio", types.ModuleType("gradio"))

import demo_app  # noqa: E402


def main():
    demo_app._ARGS = argparse.Namespace(model=os.environ["MODEL_PATH"], dtype="auto")
    print(f"MODEL_PATH = {os.environ['MODEL_PATH']}", flush=True)
    results = {}
    for name, p in demo_app.PRESETS.items():
        tests = [ln for ln in p["tests"].splitlines() if ln.strip()]
        print(f"\n##### {name}", flush=True)
        row = {}
        for s in demo_app.SYSTEMS:
            r = demo_app.repair_one(s, p["problem"], p["code"], tests)
            sr = r["solved_round"]
            row[s] = sr
            rounds = [(x["round"], "pass" if x["passed"] else "fail") for x in r["rounds"]]
            verdict = "already passed" if sr == 0 else ("FIXED r%s" % sr if sr is not None else "NOT FIXED")
            print(f"  {s:9} {verdict:16} {r['seconds']:5.1f}s  rounds={rounds}", flush=True)
        results[name] = row

    print("\n===== SUMMARY (solved_round; None = not fixed) =====", flush=True)
    print("  base  | lora  | qlora   preset", flush=True)
    for name, row in results.items():
        print(f"  {row.get('baseline')!s:>5} | {row.get('lora')!s:>5} | {row.get('qlora')!s:>5}   {name}",
              flush=True)


if __name__ == "__main__":
    # Guard this: the sandbox's forkserver children re-import this file, so an unguarded
    # set_start_method here raises "context has already been set" in every worker.
    if "forkserver" in multiprocessing.get_all_start_methods():
        multiprocessing.set_start_method("forkserver")
    main()
