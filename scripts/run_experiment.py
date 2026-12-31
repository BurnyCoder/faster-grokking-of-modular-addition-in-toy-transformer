"""CLI wrapper to run a single ExperimentConfig JSON file or quick preset.

Global context:
    Allows reproducible command-line invocation (`uv run python scripts/run_experiment.py --config ...`)
    for any individual run in `reports/runs.md` or custom reproduction by users cloning the repo.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fastgrok.config import ExperimentConfig
from fastgrok.pipeline import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one reproducible FastGrok experiment.")
    parser.add_argument("--config", type=str, required=True, help="Path to ExperimentConfig JSON file.")
    parser.add_argument("--dashboard-url", type=str, default=None, help="Optional live dashboard URL.")
    args = parser.parse_args()

    cfg = ExperimentConfig.from_dict(json.loads(Path(args.config).read_text(encoding="utf-8")))
    if args.dashboard_url:
        cfg.train.live_dashboard_url = args.dashboard_url

    summary = run_experiment(cfg)
    if summary.get("status") == "numerical_failure":
        raise SystemExit(
            f"[{cfg.run_id}] numerical_failure at step {summary['failed_step']} "
            f"({summary['reason']}). See {summary['failure_path']}"
        )
    stab = summary["stability"]
    print(
        f"[{summary['run_id']}] {summary['method_label']} | "
        f"T_sust99={stab['t_sustained_99']} T_first99={stab['t_first_99']} "
        f"W_sust99={stab['w_sustained_99']} collapses={stab['collapse_count_after_99']} "
        f"ms/step={summary['ms_per_step']:.3f}"
    )


if __name__ == "__main__":
    main()
