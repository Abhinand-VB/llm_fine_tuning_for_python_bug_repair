# Interactive bug-repair demo

`demo_app.py` is a [Gradio](https://gradio.app) app for the slides / offline video. Paste a buggy
Python function and its unit tests, and it runs the project's **repair protocol** — generate a fix,
run the tests in the sandbox, feed the failure back, repeat — for the **baseline, LoRA and QLoRA**
systems **side by side**. A **Max rounds** slider (1–3, default 3, the same as the evaluation)
sets how many attempts each system gets. Use 1 for quick clicks, or 3 to show the feedback loop.

It reuses the exact same pieces as the evaluation harness (`load_system`/`generate` from
`src/evaluate.py`, `render_prompt`/`extract_code` from `src/prompts.py`, `run`/`format_feedback`
from `src/mutate.py`), so what you see on screen matches the evaluated numbers.

## Requirements

- **A GPU node on the HPC** (`coe-hpc3`). The sandbox uses Unix-only modules, and LoRA/QLoRA need a
  GPU — so this does **not** run on native Windows. Record from the HPC.
- The trained adapters must exist: `adapters/lora/` and `adapters/qlora/` (already there from
  check-in 4).
- `pip install -r requirements.txt` (adds `gradio`).

## Run it on the HPC

1. **Submit the server as a batch job** from the repo root on `coe-hpc3`. It runs detached, so it
   keeps going if your SSH connection drops, for up to 3 hours:

   ```bash
   sbatch slurm/demo_ui.sbatch
   ```

   It preloads all three systems (about a minute), then serves on port **7860**. The log is
   `logs/demo_ui_<jobid>.out`; the server is ready when it prints `Running on local URL`.
   Useful flags if you run `demo_app.py` by hand instead:

   ```bash
   python demo_app.py --systems baseline lora      # skip QLoRA
   python demo_app.py --port 7861                  # if 7860 is taken
   ```

2. **Find the GPU node** the job landed on (for example `g2`). Use `squeue`, not `hostname` on
   the node, which misreports itself as coe-hpc1:

   ```bash
   squeue -u $USER -o "%.8i %.10j %.8T %R"
   ```

3. **Tunnel from your Windows laptop** (VPN connected). The GPU nodes are reachable from
   coe-hpc1, so one hop is enough. Replace `g2` with your node:

   ```powershell
   ssh -L 7860:g2:7860 019107920@coe-hpc1.sjsu.edu -N
   ```

   The terminal stays silent while the tunnel is open. Then open **http://localhost:7860**.

4. **Stop the server** when you are done: `scancel <jobid>`.

## Recording the offline video

- Use the **preset dropdown**. All six are real cases from the MBPP test eval, re-checked live
  on an A100 at 3 rounds:

  | Preset | Baseline | LoRA | QLoRA | Shows |
  |---|---|---|---|---|
  | ① Sort matrix, ② Regex match, ③ Most-common words | ❌ | ✅ round 1 | ✅ round 1 | why fine-tuning is needed |
  | ④ Prism volume | ❌ | ✅ round 1 | ❌ | LoRA beats QLoRA |
  | ⑤ Sequential search | ❌ | ✅ round 2 | ✅ round 2 | two bugs, one fixed per round |
  | ⑥ Sum of repeats | ❌ | ✅ round 2 | ❌ | wrong first guess, fixed by feedback |

  ⑤ and ⑥ need Max rounds ≥ 2. ⑤ is the slowest preset (close to a minute with all three
  systems), because the sandbox waits for the infinite loop to time out. You can also paste your
  own buggy code and tests.
- Click **Repair 🔧**. Each column shows the initial code (failing), every repair round with a
  ✅/❌ test badge and the feedback that was fed back, and a FIXED/NOT-FIXED summary with timing.
- Good narrative: pick a case where **baseline fails but LoRA/QLoRA fix it**, to show the
  fine-tuning payoff and the LoRA-vs-QLoRA comparison.
- Record the browser window with OBS / Xbox Game Bar / your screen recorder of choice; no internet
  needed once the page is open, so it works for an offline submission.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `no LoRA adapter at adapters/lora` | Train it (`python src/train.py --config configs/lora.json`) or copy the check-in 4 adapters in. |
| Model downloads / no internet on node | Set `MODEL_PATH` to a local snapshot (same as the eval jobs). |
| Sandbox / `forkserver` errors on Windows | Expected — run on Linux/WSL/HPC, not native Windows. |
| Port already in use | `--port 7861` and tunnel that port. |
