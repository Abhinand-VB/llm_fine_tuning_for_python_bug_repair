"""Detailed error, round-progression, and no-op analysis for `results/eval_*.json`.

Complements `src/analyze.py` by inspecting `per_task` round histories in `results/eval_*.json`:
- which `initial_error_type` and `bug_type` / `level` categories have the lowest repair rates
- how tasks transition across rounds (e.g., `AssertionError` -> `NameError`, `SyntaxError`,
  `TypeError`, `TimeoutError`, or passing)
- where models stall (`unchanged` code across rounds or same error repeating)
- sample unsolved tasks with their round-by-round error trajectories

Usage:
    python src/error_analysis.py
    python src/error_analysis.py results/eval_qlora_mbpp.json
    python src/error_analysis.py --out-md results/error_analysis.md --out-json results/error_analysis.json
    python src/error_analysis.py --no-md
"""

import argparse
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "results"


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def num(x, fmt="{:,}"):
    return "-" if x is None else fmt.format(x)


def clean_error_label(err):
    """Collapse multi-line traceback/code snippets (common with SyntaxError) to a clean label."""
    if not err:
        return "Failed (no error_type)"
    text = str(err).strip()
    if "\n" in text:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        for ln in reversed(lines):
            if "^" not in ln and not ln.startswith("File "):
                return ln
        return lines[-1]
    return text


def resolve_eval_files(inputs):
    """Resolve file paths, glob patterns, or directories into existing JSON paths."""
    if not inputs:
        if not RESULTS.exists():
            return []
        return sorted(RESULTS.glob("eval_*.json"))

    paths = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            paths.extend(sorted(p.glob("eval_*.json")))
        elif any(ch in raw for ch in "*?["):
            paths.extend(sorted(Path(m) for m in glob.glob(raw)))
        else:
            paths.append(p)

    unique = []
    seen = set()
    for p in paths:
        key = p.resolve()
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def round_state(step):
    """Normalize a round dict from `per_task[i]['rounds']` into a status label."""
    if step.get("passed"):
        return "PASSED"
    return clean_error_label(step.get("error_type"))


def analyze_per_task(per_task):
    """Summarize round progressions, unchanged outputs, and failure modes."""
    total = len(per_task)
    solved_by_round = Counter()
    unsolved = []

    unsolved_final_errors = Counter()
    unsolved_by_bug_type = Counter()
    unsolved_by_initial_error = Counter()
    unsolved_by_level = Counter()

    transitions = Counter()
    unchanged_counts = defaultdict(lambda: [0, 0])  # round_num -> [unchanged_n, total_n]
    trajectories = Counter()

    for row in per_task:
        solved_round = row.get("solved_round")
        rounds = row.get("rounds") or []
        bug_type = str(row.get("bug_type") or "unknown")
        init_err = clean_error_label(row.get("initial_error_type")) if row.get("initial_error_type") else "unknown"
        level = str(row.get("level") if row.get("level") is not None else "unknown")

        traj = tuple(round_state(r) for r in rounds)
        if traj:
            trajectories[traj] += 1

        if solved_round is not None:
            solved_by_round[str(solved_round)] += 1
        else:
            unsolved.append(row)
            unsolved_by_bug_type[bug_type] += 1
            unsolved_by_initial_error[init_err] += 1
            unsolved_by_level[level] += 1
            final_state = traj[-1] if traj else "NO_ROUNDS"
            unsolved_final_errors[final_state] += 1

        prev_state = None
        for idx, step in enumerate(rounds):
            r_num = step.get("round", idx + 1)
            if "unchanged" in step:
                unchanged_counts[r_num][1] += 1
                if step.get("unchanged"):
                    unchanged_counts[r_num][0] += 1

            curr_state = round_state(step)
            if prev_state is not None:
                transitions[(prev_state, curr_state)] += 1
            prev_state = curr_state

    unchanged_by_round = {
        str(r): round(u / n, 4) if n else None
        for r, (u, n) in sorted(unchanged_counts.items())
    }

    samples = []
    for row in unsolved[:8]:
        steps = [
            f"r{s.get('round', i + 1)}:{round_state(s)}" + ("(unchanged)" if s.get("unchanged") else "")
            for i, s in enumerate(row.get("rounds") or [])
        ]
        init_clean = (
            clean_error_label(row.get("initial_error_type"))
            if row.get("initial_error_type") else "-"
        )
        samples.append({
            "task_id": row.get("task_id"),
            "bug_type": row.get("bug_type"),
            "level": row.get("level"),
            "initial_error_type": init_clean,
            "mutation": row.get("mutation"),
            "trajectory": " -> ".join(steps),
        })

    return {
        "n_records": total,
        "n_solved": total - len(unsolved),
        "n_unsolved": len(unsolved),
        "solved_by_round": dict(
            sorted(solved_by_round.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 999)
        ),
        "unchanged_rate_by_round": unchanged_by_round,
        "unsolved_final_error_types": dict(unsolved_final_errors.most_common()),
        "unsolved_by_bug_type": dict(unsolved_by_bug_type.most_common()),
        "unsolved_by_initial_error_type": dict(unsolved_by_initial_error.most_common()),
        "unsolved_by_level": dict(sorted(unsolved_by_level.items())),
        "top_transitions": [
            {"from": src, "to": dst, "count": cnt}
            for (src, dst), cnt in transitions.most_common(12)
        ],
        "top_trajectories": [
            {"path": " -> ".join(path), "count": cnt}
            for path, cnt in trajectories.most_common(8)
        ],
        "sample_unsolved": samples,
    }


def lowest_repair_breakdown(metrics, section_key, limit=10):
    """Return sub-buckets sorted from lowest to highest `repair_rate`."""
    section = metrics.get(section_key)
    if not isinstance(section, dict):
        return []
    merged = {}
    for label, stats in section.items():
        if not isinstance(stats, dict) or "repair_rate" not in stats:
            continue
        clean_key = clean_error_label(label) if section_key == "by_initial_error_type" else label
        n_val = stats.get("n") or 0
        rate_val = stats.get("repair_rate") or 0.0
        if clean_key not in merged:
            merged[clean_key] = {"n": n_val, "weighted_sum": rate_val * n_val}
        else:
            merged[clean_key]["n"] += n_val
            merged[clean_key]["weighted_sum"] += rate_val * n_val

    items = []
    for key, agg in merged.items():
        n_tot = agg["n"]
        rr = round(agg["weighted_sum"] / n_tot, 4) if n_tot else None
        items.append({"key": key, "n": n_tot, "repair_rate": rr})

    items.sort(key=lambda x: (x["repair_rate"] if x["repair_rate"] is not None else 1.0, -(x["n"] or 0)))
    return items[:limit]


def analyze_file(path, payload):
    metrics = payload.get("metrics") or {}
    efficiency = payload.get("efficiency") or {}
    per_task = payload.get("per_task") or []

    return {
        "file": str(path),
        "system": payload.get("system"),
        "eval_set": payload.get("eval_set"),
        "model": payload.get("model"),
        "few_shot": payload.get("few_shot"),
        "rounds": payload.get("rounds"),
        "pass_rate": metrics.get("pass_rate"),
        "pass_at_1": metrics.get("pass_at_1"),
        "n_tasks": metrics.get("n_tasks"),
        "repair_rate_by_round": metrics.get("repair_rate_by_round"),
        "avg_repair_rounds_used": metrics.get("avg_repair_rounds_used"),
        "unchanged_rate_round1": metrics.get("unchanged_rate_round1"),
        "lowest_repair_by_bug_type": lowest_repair_breakdown(metrics, "by_bug_type"),
        "lowest_repair_by_initial_error": lowest_repair_breakdown(metrics, "by_initial_error_type"),
        "by_level": metrics.get("by_level"),
        "efficiency": efficiency,
        "per_task_analysis": analyze_per_task(per_task),
    }


def write_markdown(reports, out_md_path):
    """Write a Markdown summary of efficiency, error modes, transitions, and trajectories."""
    L = [
        "# Error Analysis",
        "",
        "Generated by `python src/error_analysis.py` from `results/eval_*.json`.",
        "",
        "## Overview across runs",
        "",
        "| System | Eval set | Tasks | Pass rate | Round 1 | Round 2 | Round 3 | Avg rounds | Unchanged (R1) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for rep in reports:
        rr = rep.get("repair_rate_by_round") or {}
        L.append(
            f"| {rep.get('system') or '-'} | {rep.get('eval_set') or '-'} | "
            f"{num(rep.get('n_tasks'))} | {pct(rep.get('pass_rate'))} | "
            f"{pct(rr.get('1'))} | {pct(rr.get('2'))} | {pct(rr.get('3'))} | "
            f"{num(rep.get('avg_repair_rounds_used'), '{:.2f}')} | "
            f"{pct(rep.get('unchanged_rate_round1'))} |"
        )
    L.append("")

    L += [
        "## Efficiency across runs",
        "",
        "| System | Eval set | Total time (min) | Gen time (min) | Sec / task | Peak GPU (GB) | Batch size |",
        "|---|---|---|---|---|---|---|",
    ]
    for rep in reports:
        eff = rep.get("efficiency") or {}
        L.append(
            f"| {rep.get('system') or '-'} | {rep.get('eval_set') or '-'} | "
            f"{num(eff.get('total_minutes'), '{:.2f}')} | "
            f"{num(eff.get('generation_minutes'), '{:.2f}')} | "
            f"{num(eff.get('seconds_per_task'), '{:.3f}')} | "
            f"{num(eff.get('peak_gpu_memory_gb'), '{:.2f}')} | "
            f"{num(eff.get('batch_size'))} |"
        )
    L.append("")

    for rep in reports:
        sys_name = rep.get("system") or "unknown"
        eval_set = rep.get("eval_set") or "unknown"
        pta = rep.get("per_task_analysis") or {}
        eff = rep.get("efficiency") or {}

        L += [
            f"## {sys_name} — {eval_set}",
            "",
            f"- **Source file:** `{rep['file']}`",
            f"- **Solved / Unsolved:** {pta.get('n_solved', 0)} solved, "
            f"{pta.get('n_unsolved', 0)} unsolved (out of {pta.get('n_records', 0)})",
            f"- **Solved by round:** `{pta.get('solved_by_round', {})}`",
            f"- **Unchanged code rate by round:** `{pta.get('unchanged_rate_by_round', {})}`",
            f"- **Efficiency:** total `{num(eff.get('total_minutes'), '{:.2f}')}` min, "
            f"gen `{num(eff.get('generation_minutes'), '{:.2f}')}` min, "
            f"`{num(eff.get('seconds_per_task'), '{:.3f}')}` s/task, "
            f"peak GPU `{num(eff.get('peak_gpu_memory_gb'), '{:.2f}')}` GB",
            "",
        ]

        by_bug = rep.get("lowest_repair_by_bug_type") or []
        if by_bug:
            L += [
                "### Repair rate by bug type (lowest first)",
                "",
                "| Bug type | n | Repair rate |",
                "|---|---|---|",
            ]
            for row in by_bug:
                L.append(f"| {row['key']} | {num(row['n'])} | {pct(row['repair_rate'])} |")
            L.append("")

        by_err = rep.get("lowest_repair_by_initial_error") or []
        if by_err:
            L += [
                "### Repair rate by initial error type (lowest first)",
                "",
                "| Initial error type | n | Repair rate |",
                "|---|---|---|",
            ]
            for row in by_err:
                L.append(f"| {row['key']} | {num(row['n'])} | {pct(row['repair_rate'])} |")
            L.append("")

        final_errs = pta.get("unsolved_final_error_types") or {}
        if final_errs:
            L += [
                "### Final error types on unsolved tasks",
                "",
                "| Final error type | Unsolved count |",
                "|---|---|",
            ]
            for err_type, cnt in final_errs.items():
                L.append(f"| {err_type} | {cnt} |")
            L.append("")

        transitions = pta.get("top_transitions") or []
        if transitions:
            L += [
                "### Top round-to-round error transitions",
                "",
                "| From | To | Count |",
                "|---|---|---|",
            ]
            for tr in transitions[:8]:
                L.append(f"| `{tr['from']}` | `{tr['to']}` | {tr['count']} |")
            L.append("")

        trajectories = pta.get("top_trajectories") or []
        if trajectories:
            L += [
                "### Most common round trajectories",
                "",
                "| Trajectory | Tasks |",
                "|---|---|",
            ]
            for tj in trajectories[:6]:
                L.append(f"| `{tj['path']}` | {tj['count']} |")
            L.append("")

        samples = pta.get("sample_unsolved") or []
        if samples:
            L += [
                "### Sample unsolved tasks",
                "",
                "| Task ID | Bug type | Level | Initial error | Mutation | Trajectory |",
                "|---|---|---|---|---|---|",
            ]
            for sm in samples[:5]:
                mut = str(sm.get("mutation") or "-").replace("|", "\\|")
                L.append(
                    f"| {sm.get('task_id')} | {sm.get('bug_type') or '-'} | "
                    f"{sm.get('level') if sm.get('level') is not None else '-'} | "
                    f"`{sm.get('initial_error_type') or '-'}` | `{mut}` | `{sm.get('trajectory')}` |"
                )
            L.append("")

    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    out_md_path.write_text("\n".join(L), encoding="utf-8")


def print_summary(reports):
    for rep in reports:
        print("=" * 72)
        print(f"File:     {rep['file']}")
        print(f"System:   {rep.get('system')} | Set: {rep.get('eval_set')} | few_shot={rep.get('few_shot')}")
        pass_at_1 = f" | pass@1={rep['pass_at_1']:.1%}" if rep.get("pass_at_1") is not None else ""
        pass_rate = f"{rep['pass_rate']:.1%}" if rep.get("pass_rate") is not None else "-"
        print(f"Pass Rate: {pass_rate}{pass_at_1} (n={rep.get('n_tasks')}) | "
              f"repair_rate_by_round={rep.get('repair_rate_by_round')}")

        print("\nLowest repair_rate by bug_type:")
        for row in rep.get("lowest_repair_by_bug_type", [])[:5]:
            rr = f"{100 * row['repair_rate']:.1f}%" if row["repair_rate"] is not None else "-"
            print(f"  {row['key']:<22} {rr:>6}  (n={row['n']})")

        print("\nLowest repair_rate by initial_error_type:")
        for row in rep.get("lowest_repair_by_initial_error", [])[:5]:
            rr = f"{100 * row['repair_rate']:.1f}%" if row["repair_rate"] is not None else "-"
            print(f"  {row['key']:<22} {rr:>6}  (n={row['n']})")

        pta = rep.get("per_task_analysis") or {}
        if pta.get("n_records"):
            print(f"\nPer-task log: {pta['n_solved']}/{pta['n_records']} solved, "
                  f"{pta['n_unsolved']} unsolved | solved_by_round={pta['solved_by_round']}")
            print(f"Unchanged rate by round: {pta['unchanged_rate_by_round']}")
            print(f"Unsolved final error types: {pta['unsolved_final_error_types']}")

            if pta.get("top_transitions"):
                print("\nTop round-to-round transitions:")
                for tr in pta["top_transitions"][:6]:
                    print(f"  {tr['from']} -> {tr['to']}: {tr['count']}")

            if pta.get("sample_unsolved"):
                print("\nSample unsolved trajectories:")
                for sm in pta["sample_unsolved"][:4]:
                    print(f"  task {sm['task_id']} [{sm['bug_type']}, L{sm['level']}, "
                          f"init={sm['initial_error_type']}]: {sm['trajectory']}")

    print("=" * 72)


def main():
    parser = argparse.ArgumentParser(description="Analyze errors in evaluation JSON files.")
    parser.add_argument(
        "eval_files",
        nargs="*",
        help="Evaluation JSON files, globs, or directories (default: results/eval_*.json).",
    )
    parser.add_argument(
        "--out-md",
        default=str(RESULTS / "error_analysis.md"),
        help="Output Markdown report path (default: results/error_analysis.md).",
    )
    parser.add_argument(
        "--no-md",
        action="store_true",
        help="Skip writing the Markdown report.",
    )
    parser.add_argument(
        "--out-json",
        default=None,
        help="Optional output path to write detailed JSON analysis.",
    )
    args = parser.parse_args()

    paths = resolve_eval_files(args.eval_files)
    if not paths:
        print("No eval_*.json files found.", file=sys.stderr)
        sys.exit(1)

    reports = []
    for p in paths:
        if not p.exists():
            print(f"Skipping missing file: {p}", file=sys.stderr)
            continue
        payload = json.loads(p.read_text(encoding="utf-8"))
        reports.append(analyze_file(p, payload))

    print_summary(reports)

    if not args.no_md and args.out_md:
        out_md_path = Path(args.out_md)
        write_markdown(reports, out_md_path)
        print(f"Wrote {out_md_path}")

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()