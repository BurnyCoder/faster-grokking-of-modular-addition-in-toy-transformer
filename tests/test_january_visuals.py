"""Verify that the explorer shows clocks and threshold decisions from raw histories."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_explorer_timing_thresholds_and_replay_weights():
    """Keep distinct clocks for the first qualifying observation and its follow-up."""
    bundle = (ROOT / "docs/archive.js").read_text(encoding="utf-8")
    runs, _ = json.JSONDecoder().raw_decode(bundle.removeprefix("window.RUNS="))
    for run in runs:
        raw = json.loads((ROOT / run["source"]).read_bytes())
        history = raw["eval_history"]
        if run["sustained"] is None:
            assert run["verifiedWall"] is None
        else:
            end = run["sustained"] + raw["config"]["train"]["stability_horizon"]
            verified = next(row for row in history if row["step"] == end)
            assert run["verifiedWall"] == verified["train_wall_s"] >= run["wall"]
        # The shortened curve export must preserve both scientific thresholds.
        for (_, test, train, *_), row in zip(run["curves"], history, strict=True):
            for value, key in ((test, "test_acc"), (train, "train_acc")):
                if value is not None:
                    assert math.isfinite(value)
                    for cutoff in (.95, .99):
                        assert (value >= cutoff) == (row[key] >= cutoff)
        if "diagnostics" in run:
            # Geometry precedes the update in the archived non-graph execution path.
            assert raw["effective_execution_mode"] == "gpu_resident"
            assert run["diagnostics"]["geometryStep"] == raw["mech_history"][-1]["step"] - 1
