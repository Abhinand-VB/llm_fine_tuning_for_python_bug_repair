"""Interactive bug-repair demo (Gradio) for the slides / offline video.

Give it a buggy Python function and its unit tests, and it runs the same multi-round repair
protocol as src/evaluate.py -- generate a fix, run the tests in the sandbox, feed the failure
back, repeat for up to `rounds` rounds -- for each system you pick, side by side:

    baseline   untuned Qwen2.5-Coder-0.5B-Instruct (1-shot repair prompt)
    lora       base model + adapters/lora   (zero-shot, the format it was trained on)
    qlora      4-bit NF4 base + adapters/qlora (zero-shot)

It reuses the project's own pieces so the demo matches the evaluated numbers exactly:
    load_system / generate  (src/evaluate.py)   model loading + greedy batched generation
    render_prompt / extract_code (src/prompts.py) the repair prompt and code extractor
    run / format_feedback   (src/mutate.py)      the sandbox and the feedback formatter

Run it on a GPU node where the sandbox works (Linux/macOS/WSL; the HPC). See DEMO.md.

    python demo_app.py                      # loads baseline + lora + qlora, serves on :7860
    python demo_app.py --systems baseline lora
    MODEL_PATH=/path/to/local/qwen python demo_app.py   # offline HPC
"""

import argparse
import multiprocessing
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

# Project pieces -- the demo is only a thin wrapper around these.
from evaluate import generate, load_system          # noqa: E402
from mutate import format_feedback, run             # noqa: E402
from prompts import default_few_shot, extract_code, render_prompt  # noqa: E402

import gradio as gr                                  # noqa: E402

SYSTEMS = ("baseline", "lora", "qlora")
SYSTEM_LABEL = {
    "baseline": "Baseline (untuned, 1-shot)",
    "lora": "LoRA (fine-tuned, zero-shot)",
    "qlora": "QLoRA (4-bit, zero-shot)",
}
MODEL_ID_DEFAULT = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
MAX_NEW_TOKENS = 512
ROUNDS = 3   # default max repair rounds; the UI slider can lower it to 1 for quicker clicks

# A model/tokenizer per system, loaded on first use and then cached.
_LOADED = {}
_ARGS = None


# ------------------------------------------------------------------ preset buggy tasks
# Small, realistic single-bug functions (operator / boundary / variable errors -- the bug
# families the models were trained on) so a recording can click through known-good cases.
# Each is a problem statement, buggy code, and MBPP-style assert tests (one per line).

# These three are REAL cases from our MBPP test eval (results/eval_*_mbpp.json): the untuned
# baseline fails on each, while LoRA and QLoRA both repair it in round 1. They are the "why we
# need fine-tuning" examples -- see results/examples.md for the full baseline-vs-tuned outputs.
PRESETS = {
    "① Sort matrix — baseline leaves the bug (variable bug)": {
        "problem": "Write a function to sort a given matrix in ascending order according to the sum of its rows.",
        "code": (
            "def sort_matrix(M):\n"
            "    result = sorted(M, key=sum)\n"
            "    return M"
        ),
        "tests": (
            "assert sort_matrix([[1, 2, 3], [2, 4, 5], [1, 1, 1]]) == [[1, 1, 1], [1, 2, 3], [2, 4, 5]]\n"
            "assert sort_matrix([[1, 2, 3], [-2, 4, -5], [1, -1, 1]]) == [[-2, 4, -5], [1, -1, 1], [1, 2, 3]]\n"
            "assert sort_matrix([[5, 8, 9], [6, 4, 3], [2, 1, 4]]) == [[2, 1, 4], [6, 4, 3], [5, 8, 9]]"
        ),
    },
    "② Regex match — baseline leaves the bug (variable bug)": {
        "problem": "Write a function to find sequences of lowercase letters joined with an underscore.",
        "code": (
            "import re\n\n"
            "def text_lowercase_underscore(text):\n"
            "    patterns = '^[a-z]+_[a-z]+$'\n"
            "    if re.search(text, text):\n"
            "        return 'Found a match!'\n"
            "    else:\n"
            "        return 'Not matched!'"
        ),
        "tests": (
            'assert text_lowercase_underscore("aab_cbbbc") == "Found a match!"\n'
            'assert text_lowercase_underscore("aab_Abbbc") == "Not matched!"\n'
            'assert text_lowercase_underscore("Aaab_abbbc") == "Not matched!"'
        ),
    },
    "③ Most-common words — baseline fixes it wrong (variable bug)": {
        "problem": "Write a function to count the most common words in a dictionary.",
        "code": (
            "from collections import Counter\n\n"
            "def count_common(words):\n"
            "    word_counts = Counter(words)\n"
            "    top_four = word_counts.most_common(4)\n"
            "    return words"
        ),
        "tests": (
            "assert count_common(['red','green','black','pink','black','white','black','eyes','white','black','orange','pink','pink','red','red','white','orange','white','black','pink','green','green','pink','green','pink','white','orange','orange','red']) == [('pink', 6), ('black', 5), ('white', 5), ('red', 4)]\n"
            "assert count_common(['one', 'two', 'three', 'four', 'five', 'one', 'two', 'one', 'three', 'one']) == [('one', 4), ('two', 2), ('three', 2), ('four', 1)]\n"
            "assert count_common(['Facebook', 'Apple', 'Amazon', 'Netflix', 'Google', 'Apple', 'Netflix', 'Amazon']) == [('Apple', 2), ('Amazon', 2), ('Netflix', 2), ('Facebook', 1)]"
        ),
    },
    # The LoRA-vs-QLoRA niche: both tuned models attempt a real fix, but QLoRA (4-bit) drops the
    # /2 and overshoots -- LoRA=r1 correct, QLoRA never passes. (baseline leaves it unchanged.)
    "④ Prism volume — LoRA fixes it, QLoRA fixes it wrong (operator bug)": {
        "problem": "Write a python function to find the volume of a triangular prism.",
        "code": (
            "def find_Volume(l, b, h):\n"
            "    return (l * b + h) / 2"
        ),
        "tests": (
            "assert find_Volume(10, 8, 6) == 240\n"
            "assert find_Volume(3, 2, 2) == 6\n"
            "assert find_Volume(1, 2, 1) == 1"
        ),
    },
    # Multi-round presets: the fix needs test feedback from an earlier round (MBPP tasks 280, 42).
    # Two bugs: `or` makes the loop infinite (sandbox TimeoutError), and it returns the list
    # instead of `found`. In the eval LoRA fixed the loop in round 1 and the return in round 2.
    "⑤ Sequential search — two bugs, one fixed per round (needs feedback)": {
        "problem": "Write a function to search an element in the given array by using sequential search.",
        "code": (
            "def sequential_search(dlist, item):\n"
            "    pos = 0\n"
            "    found = False\n"
            "    while pos < len(dlist) or not found:\n"
            "        if dlist[pos] == item:\n"
            "            found = True\n"
            "        else:\n"
            "            pos = pos + 1\n"
            "    return (dlist, pos)"
        ),
        "tests": (
            "assert sequential_search([11, 23, 58, 31, 56, 77, 43, 12, 65, 19], 31) == (True, 3)\n"
            "assert sequential_search([12, 32, 45, 62, 35, 47, 44, 61], 61) == (True, 7)\n"
            "assert sequential_search([9, 10, 17, 19, 22, 39, 48, 56], 48) == (True, 6)"
        ),
    },
    # LoRA's first guess (== 2) is wrong; the failing test steers it to > 1 in round 2.
    "⑥ Sum of repeats — wrong first guess, fixed by feedback (boundary bug)": {
        "problem": "Write a python function to find the sum of repeated elements in a given array.",
        "code": (
            "def find_Sum(arr, n):\n"
            "    return sum([x for x in arr if arr.count(x) > 2])"
        ),
        "tests": (
            "assert find_Sum([1, 2, 3, 1, 1, 4, 5, 6], 8) == 3\n"
            "assert find_Sum([1, 2, 3, 1, 1], 5) == 3\n"
            "assert find_Sum([1, 1, 2], 3) == 2"
        ),
    },
}


def load_preset(name):
    p = PRESETS[name]
    return p["problem"], p["code"], p["tests"]


# ------------------------------------------------------------------ model access

def get_system(system):
    """Load (and cache) the tokenizer + model for one system."""
    if system not in _LOADED:
        model_id = os.environ.get("MODEL_PATH", _ARGS.model)
        tok, model, info = load_system(system, model_id, None, _ARGS.dtype)
        _LOADED[system] = (tok, model, info)
    return _LOADED[system]


# ------------------------------------------------------------------ repair loop (one task, one system)

def repair_one(system, problem, buggy_code, tests, rounds=ROUNDS):
    """Run the multi-round repair protocol for a single task on one system.

    Returns a dict: {rounds: [{round, code, passed, feedback}], solved_round, seconds}.
    Round 0 is the initial check of the user's buggy code (no generation).
    """
    tok, model, _ = get_system(system)
    few_shot = default_few_shot() if system == "baseline" else []

    history = []
    code = buggy_code
    t0 = time.time()

    # Round 0: does the buggy code already pass?
    passed, error = run(code, tests, "")
    if passed:
        history.append({"round": 0, "code": code, "passed": True, "feedback": ""})
        return {"rounds": history, "solved_round": 0, "seconds": time.time() - t0}
    feedback, _ = format_feedback(code, tests, error or "")
    history.append({"round": 0, "code": code, "passed": False, "feedback": feedback})

    solved_round = None
    for r in range(1, rounds + 1):
        prompt = render_prompt(tok, problem, code, feedback, few_shot=few_shot)
        reply = generate(model, tok, [prompt], batch_size=1, max_new_tokens=MAX_NEW_TOKENS)[0]
        new_code = extract_code(reply) or code
        passed, error = run(new_code, tests, "")
        feedback = "" if passed else format_feedback(new_code, tests, error or "")[0]
        history.append({"round": r, "code": new_code, "passed": passed, "feedback": feedback})
        code = new_code
        if passed:
            solved_round = r
            break

    return {"rounds": history, "solved_round": solved_round, "seconds": time.time() - t0}


# ------------------------------------------------------------------ rendering

def render_result(system, result, rounds):
    """Format one system's repair run as Markdown for its column."""
    lines = [f"### {SYSTEM_LABEL[system]}"]
    solved = result["solved_round"]
    if solved == 0:
        lines.append("> The code already passed its tests (nothing to repair).")
    elif solved is not None:
        lines.append(f"**✅ FIXED in round {solved}** · {result['seconds']:.1f}s")
    else:
        lines.append(f"**❌ NOT FIXED after {rounds} round(s)** · {result['seconds']:.1f}s")

    for step in result["rounds"]:
        r = step["round"]
        head = "Initial code" if r == 0 else f"Round {r}"
        badge = "✅ tests pass" if step["passed"] else "❌ tests fail"
        lines.append(f"\n**{head} — {badge}**")
        lines.append(f"```python\n{step['code'].strip()}\n```")
        if step["feedback"] and not step["passed"]:
            fb = step["feedback"].strip()
            lines.append(f"<sub>feedback → next round:</sub>\n```\n{fb}\n```")
    return "\n".join(lines)


def run_demo(selected, rounds, problem, buggy_code, tests_text):
    """Gradio callback: run the chosen systems and return one Markdown string per column."""
    rounds = int(rounds or ROUNDS)
    tests = [ln for ln in (tests_text or "").splitlines() if ln.strip()]
    outputs = {s: "" for s in SYSTEMS}

    if not (problem and problem.strip()):
        msg = "⚠️ Enter a problem description."
        return [msg if s in selected else "" for s in SYSTEMS]
    if not (buggy_code and buggy_code.strip()):
        msg = "⚠️ Enter the buggy code."
        return [msg if s in selected else "" for s in SYSTEMS]
    if not tests:
        msg = "⚠️ Enter at least one test (one assert per line)."
        return [msg if s in selected else "" for s in SYSTEMS]
    if not selected:
        return ["⚠️ Select at least one system above." if s == "baseline" else "" for s in SYSTEMS]

    for s in SYSTEMS:
        if s not in selected:
            continue
        try:
            result = repair_one(s, problem.strip(), buggy_code, tests, rounds=rounds)
            outputs[s] = render_result(s, result, rounds)
        except Exception:
            outputs[s] = f"### {SYSTEM_LABEL[s]}\n**Error:**\n```\n{traceback.format_exc()}\n```"
    return [outputs[s] for s in SYSTEMS]


# ------------------------------------------------------------------ UI

def build_ui(default_systems):
    with gr.Blocks(title="LLM Bug Repair Demo") as demo:
        gr.Markdown(
            "# 🐛→✅ LLM Fine-Tuning for Python Bug Repair\n"
            "Give the model buggy Python and its unit tests. Each system gets up to "
            "**Max rounds** attempts to fix it: generate a fix, run the tests in a sandbox, feed the "
            "failure back, repeat. Baseline is the untuned model; LoRA and QLoRA are fine-tuned on "
            "our MBPP bug-mutation data. *(CMPE 258 — Qwen2.5-Coder-0.5B-Instruct)*"
        )

        with gr.Row():
            with gr.Column(scale=1):
                preset = gr.Dropdown(
                    choices=list(PRESETS.keys()), label="Preset buggy task",
                    value=list(PRESETS.keys())[0],
                    info="Pick an example, or edit the fields below / paste your own.")
                systems = gr.CheckboxGroup(
                    choices=list(SYSTEMS), value=default_systems, label="Systems to compare")
                rounds = gr.Slider(
                    minimum=1, maximum=3, step=1, value=ROUNDS, label="Max rounds",
                    info="1 = single attempt (fastest). 3 = feed test failures back for up to 3 tries.")
                problem = gr.Textbox(label="Problem description", lines=2)
                buggy = gr.Code(label="Buggy code", language="python", lines=10)
                tests = gr.Textbox(
                    label="Unit tests (one assert per line)", lines=5,
                    info="Run in the sandbox; the failing assert becomes the feedback.")
                btn = gr.Button("Repair 🔧", variant="primary")

        with gr.Row():
            out_baseline = gr.Markdown(label="Baseline")
            out_lora = gr.Markdown(label="LoRA")
            out_qlora = gr.Markdown(label="QLoRA")

        # Load the first preset into the fields at startup.
        p0 = load_preset(list(PRESETS.keys())[0])
        problem.value, buggy.value, tests.value = p0

        preset.change(load_preset, inputs=preset, outputs=[problem, buggy, tests])
        btn.click(run_demo, inputs=[systems, rounds, problem, buggy, tests],
                  outputs=[out_baseline, out_lora, out_qlora])
    return demo


def main():
    global _ARGS
    ap = argparse.ArgumentParser(description="Interactive bug-repair demo (Gradio).")
    ap.add_argument("--systems", nargs="+", choices=SYSTEMS, default=list(SYSTEMS),
                    help="which systems to preload and show (default: all three)")
    ap.add_argument("--model", default=MODEL_ID_DEFAULT,
                    help="model id or local path (MODEL_PATH env var overrides it)")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--host", default="0.0.0.0", help="bind address (default 0.0.0.0)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    _ARGS = ap.parse_args()

    print(f"Preloading systems: {_ARGS.systems} (this can take a minute)...", flush=True)
    for s in _ARGS.systems:
        get_system(s)
        print(f"  loaded {s}", flush=True)

    demo = build_ui(_ARGS.systems)
    demo.launch(server_name=_ARGS.host, server_port=_ARGS.port, share=_ARGS.share)


if __name__ == "__main__":
    # The sandbox spawns processes from worker threads; forking a threaded CUDA process is unsafe,
    # so use forkserver where available (mirrors src/evaluate.py and src/mutate.py).
    if "forkserver" in multiprocessing.get_all_start_methods():
        multiprocessing.set_start_method("forkserver")
    main()
