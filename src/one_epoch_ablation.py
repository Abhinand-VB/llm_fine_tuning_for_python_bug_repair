"""Create (and optionally run) a 1-epoch ablation config without touching main results."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"


def set_epochs_in_config(cfg):
    """Set epoch count to 1 across common config key names."""
    updated = dict(cfg)
    for key in ("num_train_epochs", "epochs", "num_epochs"):
        if key in updated:
            updated[key] = 1
    if not any(k in updated for k in ("num_train_epochs", "epochs", "num_epochs")):
        updated["num_train_epochs"] = 1
    return updated


def main():
    parser = argparse.ArgumentParser(description="Prepare or run a 1-epoch training ablation.")
    parser.add_argument(
        "--base-config",
        required=True,
        help="Path to existing config JSON (e.g., configs/lora.json or configs/qlora.json).",
    )
    parser.add_argument(
        "--out-config",
        default=None,
        help="Where to write the 1-epoch config (default: configs/ablations/<name>_1epoch.json).",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Actually run `python src/train.py --config <out_config>`.",
    )
    parser.add_argument(
        "--extra-train-args",
        nargs=argparse.REMAINDER,
        default=[],
        help="Optional extra flags passed straight to `src/train.py`.",
    )
    args = parser.parse_args()

    src_cfg_path = Path(args.base_config)
    if not src_cfg_path.exists():
        print(f"Config not found: {src_cfg_path}", file=sys.stderr)
        sys.exit(1)

    cfg = json.loads(src_cfg_path.read_text(encoding="utf-8"))
    cfg_1ep = set_epochs_in_config(cfg)

    default_out = ROOT / "configs" / "ablations" / f"{src_cfg_path.stem}_1epoch.json"
    out_cfg_path = Path(args.out_config) if args.out_config else default_out
    out_cfg_path.parent.mkdir(parents=True, exist_ok=True)
    out_cfg_path.write_text(json.dumps(cfg_1ep, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote 1-epoch config to {out_cfg_path}")

    if args.run:
        train_script = SRC / "train.py"
        cmd = [sys.executable, str(train_script), "--config", str(out_cfg_path)] + args.extra_train_args
        print("Running:", " ".join(cmd))
        res = subprocess.run(cmd, check=False)
        sys.exit(res.returncode)


if __name__ == "__main__":
    main()