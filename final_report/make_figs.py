"""Figures for the final report and slides. All numbers come from the result JSONs on the HPC
(retry_experiment/results, final_seeds, bug_repair_methods/results); see the report tables."""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.makedirs(OUT, exist_ok=True)
NUM = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "numbers.json")))

BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
GRAY, INK, INK2, GRID, AXIS = "#9c9c9c", "#191919", "#666666", "#e7e7e7", "#c2c2c2"

def style(scale=1.0):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8 * scale, "axes.titlesize": 8 * scale,
        "axes.labelsize": 8 * scale, "xtick.labelsize": 7.5 * scale, "ytick.labelsize": 7.5 * scale,
        "legend.fontsize": 7.5 * scale, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none"})

def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)

# 1. Accuracy against number of attempts (validation)
def fig_tries(w=3.4, h=2.3, scale=1.0, name="tries"):
    style(scale); fig, ax = plt.subplots(figsize=(w, h))
    T = NUM["tries"]
    series = [("IA3, sampled retries (N=10)", T["ia3_n10"], [1, 11, 21], BLUE, "o"),
              ("IA3, sampled retries (N=5)", T["ia3_n5"], [1, 6, 11], BLUE, "s"),
              ("Base model, sampled retries (N=10)", T["base_n10"], [1, 11, 21], GRAY, "o"),
              ("LoRA, greedy retries (first design)", T["lora_greedy"], [1, 2, 3], ORANGE, "D")]
    for lab, ys, xs, c, m in series:
        ls = "--" if "N=5" in lab else "-"
        ax.plot(xs, ys, ls, color=c, lw=2 * scale, marker=m, ms=4.5 * scale, label=lab,
                mec="white", mew=0.8)
    for lab, ys, xs, c, m in series:
        if "N=5" in lab:
            continue
        ax.annotate(f"{ys[-1]:.1f}", (xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=7.5 * scale, color=INK)
    ax.set_xlabel("Attempts allowed per bug (1 + 2N)")
    ax.set_ylabel("Bugs repaired (%)")
    ax.set_xticks([1, 3, 6, 11, 21]); ax.set_xlim(0, 24); ax.set_ylim(30, 100)
    ax.legend(loc="lower right", handlelength=2.2)
    save(fig, name)

# 2. Retry-design ablation (validation, LoRA 3-epoch, one sampling seed)
def fig_retry_design(w=3.4, h=2.35, scale=1.0, name="retry_design"):
    style(scale); fig, ax = plt.subplots(figsize=(w, h))
    rows = NUM["retry_design"]
    labels = [r[0] for r in rows][::-1]; vals = [r[1] for r in rows][::-1]
    cols = [BLUE if r[2] else GRAY for r in rows][::-1]
    ax.barh(labels, vals, color=cols, height=0.62)
    for i, v in enumerate(vals):
        ax.text(v + 0.3, i, f"{v:.1f}", va="center", fontsize=7.5 * scale, color=INK)
    ax.set_xlim(66, 84); ax.set_xlabel("Validation bugs repaired after 3 rounds (%)")
    ax.grid(axis="y", visible=False)
    save(fig, name)

# 3. Method comparison: first try vs with retries (validation, N=10)
def fig_methods(w=3.4, h=3.0, scale=1.0, name="methods"):
    style(scale); fig, ax = plt.subplots(figsize=(w, h))
    rows = sorted(NUM["methods"], key=lambda r: r[2])
    for i, (lab, first, retry, *_rest) in enumerate(rows):
        ax.plot([first, retry], [i, i], color=GRID, lw=2.2 * scale, zorder=1)
        ax.scatter(first, i, s=26 * scale, color=ORANGE, zorder=2, edgecolor="white", lw=0.6)
        ax.scatter(retry, i, s=26 * scale, color=BLUE, zorder=3, edgecolor="white", lw=0.6)
        ax.text(retry + 0.8, i, f"{retry:.1f}", va="center", fontsize=7 * scale, color=INK)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(30, 99); ax.set_xlabel("Validation bugs repaired (%)")
    ax.grid(axis="y", visible=False)
    ax.scatter([], [], color=ORANGE, s=26 * scale, label="First try (greedy)")
    ax.scatter([], [], color=BLUE, s=26 * scale, label="With retries (N=10)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.2)
    save(fig, name)

# 4. Training-seed spread for the four finalists
def fig_seeds(w=3.4, h=2.0, scale=1.0, name="seeds"):
    style(scale); fig, ax = plt.subplots(figsize=(w, h))
    S = NUM["seeds"]; names = list(S.keys())
    for i, n in enumerate(names):
        vals = S[n]["retry"]; m = sum(vals) / len(vals)
        c = BLUE if i == 0 else GRAY
        ax.scatter(vals, [i] * len(vals), s=22 * scale, color=c, alpha=0.9, zorder=3,
                   edgecolor="white", lw=0.6)
        ax.plot([m, m], [i - 0.28, i + 0.28], color=INK, lw=1.6 * scale, zorder=4)
        ax.text(92.25, i, f"{m:.1f} ± {S[n]['sd']:.1f}", va="center", fontsize=7 * scale, color=INK)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names); ax.invert_yaxis()
    ax.set_xlim(88.5, 93.6); ax.set_xticks([89, 90, 91, 92])
    ax.set_xlabel("Repaired with retries (%), one dot per seed")
    ax.grid(axis="y", visible=False)
    save(fig, name)

# 5. The journey on MBPP test
def fig_journey(w=3.4, h=2.2, scale=1.0, name="journey", key="journey_report"):
    style(scale); fig, ax = plt.subplots(figsize=(w, h))
    J = NUM[key]
    labels = [j[0] for j in J]; vals = [j[1] for j in J]
    cols = [GRAY, ORANGE, BLUE, BLUE, VIOLET][:len(J)]
    bars = ax.bar(range(len(J)), vals, color=cols, width=0.62)
    for i, v in enumerate(vals):
        ax.text(i, v + 1.2, f"{v:.1f}", ha="center", fontsize=7.5 * scale, color=INK)
    ax.set_xticks(range(len(J))); ax.set_xticklabels(labels)
    ax.set_ylim(0, 100); ax.set_ylabel("MBPP test bugs repaired (%)")
    ax.grid(axis="x", visible=False)
    save(fig, name)

# 6. Training loss curves, read from the HF Trainer log_history saved in each train_*.json
EXT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "extension")
LOSS_RUNS = [  # (label, colour, linestyle, files)
    ("IA3, 3 epochs (seeds 42-44)", BLUE, "-", ["bug_repair_methods/results/fix/train_ia3_lr05_s42.json",
                                                "final_seeds/results/train_ia3_lr05_s43.json",
                                                "final_seeds/results/train_ia3_lr05_s44.json"]),
    ("Attention LoRA r16 (seeds 43-44)", ORANGE, "-", ["final_seeds/results/train_lora_attn_r16_s43.json",
                                                      "final_seeds/results/train_lora_attn_r16_s44.json"]),
    ("DoRA r16 (seeds 43-44)", AQUA, "-", ["final_seeds/results/train_dora_s43.json",
                                           "final_seeds/results/train_dora_s44.json"]),
    ("Full fine-tuning", INK2, "--", ["bug_repair_methods/results/methods/train_full_lr5e-6.json"]),
    ("Prompt tuning", GRAY, ":", ["bug_repair_methods/results/methods/train_prompt_lr1e-2.json"]),
]

def fig_loss(w=3.4, h=2.2, scale=1.0, name="loss"):
    style(scale); fig, ax = plt.subplots(figsize=(w, h))
    for lab, c, ls, files in LOSS_RUNS:
        for k, f in enumerate(files):
            lh = json.load(open(os.path.join(EXT, f)))["log_history"]
            pts = [(r["epoch"], r["loss"]) for r in lh if "loss" in r and "epoch" in r]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, color=c, lw=1.2 * scale,
                    alpha=0.9 if k == 0 else 0.45, label=lab if k == 0 else None)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Training loss (answer tokens)")
    ax.set_xlim(0, 3.05); ax.set_ylim(0, None)
    ax.legend(loc="upper right", fontsize=6.5 * scale)
    save(fig, name)

if __name__ == "__main__":
    fig_tries(); fig_retry_design(); fig_methods(); fig_seeds(); fig_journey(); fig_loss()
    # wide versions for slides
    fig_tries(6.4, 3.6, 1.35, "slide_tries"); fig_retry_design(6.4, 3.6, 1.35, "slide_retry_design")
    fig_methods(6.0, 4.2, 1.3, "slide_methods"); fig_seeds(6.4, 2.8, 1.35, "slide_seeds")
    fig_journey(6.4, 3.6, 1.35, "slide_journey", key="journey")
    print("ok", sorted(os.listdir(OUT)))
