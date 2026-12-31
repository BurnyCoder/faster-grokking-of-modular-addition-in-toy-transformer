"""Verify the displayed history, permutation order and the local class ranking."""

import itertools
import json
import math
import re
from pathlib import Path

import pytest
import torch

import fastgrok.dashboard_server as dashboard
from fastgrok.config import ExperimentConfig, TaskConfig
from test_dashboard_audit import checkpoint_client

ROOT = Path(__file__).resolve().parents[1]


def test_archive_curves_and_examples_match_raw_observations():
    """Check all plotted steps, including the gaps after numerical failure."""
    bundle = (ROOT / "docs/archive.js").read_text(encoding="utf-8")
    runs, _ = json.JSONDecoder().raw_decode(bundle.removeprefix("window.RUNS="))
    permutations = list(itertools.permutations(range(5)))
    keys = ("test_acc", "train_acc", "test_loss_fp64", "train_loss_fp64")
    for run in runs:
        raw = json.loads((ROOT / run["source"]).read_bytes())
        # A start is only known to qualify after follow-up. Check the actual
        # observation the explorer labels as the verification step.
        if run["sustained"] is not None:
            end = run["sustained"] + run["horizon"]
            window = [e for e in raw["eval_history"] if run["sustained"] <= e["step"] <= end]
            assert window[0]["step"] == run["sustained"] and window[-1]["step"] == end
            assert min(e["test_acc"] for e in window) >= .99
            assert run["wall"] == window[0]["train_wall_s"]
        failed = False
        for point, entry in zip(run["curves"], raw["eval_history"], strict=True):
            scores = [entry[k] for k in keys]
            failed |= not all(map(math.isfinite, scores))
            assert point[0] == entry["step"]
            assert point[1:] == ([None] * 4 if failed else [float(f"{v:.7g}") for v in scores])
        for shown, sample in zip(run["examples"], raw["sample_predictions"], strict=True):
            prompt, target, prediction = shown
            assert target == sample["ground_truth"]
            assert prediction == (None if failed else sample["prediction"])
            if run["task"] == "s5_power":
                a, b = map(int, re.findall(r"\d+", prompt))
                assert permutations[target] == tuple(permutations[b][j] for j in permutations[a])
            else:
                assert prompt == sample["prompt"].rsplit(" = ", 1)[0]
        if "diagnostics" in run:
            replay = run["diagnostics"]
            assert replay["mech"] == raw["mech_history"][-1]
            assert replay["spectrum"] == raw["final_fourier"]["embed_spectrum"]
            assert replay["scores"] == [x["top3"][0]["prob"] for x in raw["sample_predictions"]]


@pytest.mark.parametrize("difference", [1e-20, float("nan")])
def test_query_ranks_logits_and_rejects_nonfinite_outputs(tmp_path, monkeypatch, difference):
    """Tiny real differences can vanish after softmax, even in float64."""
    monkeypatch.setenv("FASTGROK_DEVICE", "cpu")
    cfg = ExperimentConfig(task=TaskConfig(name="mod_add_nanda", modulus=5))
    client = checkpoint_client(tmp_path, cfg, 6, 5, 3)
    scores = torch.tensor([[0.0, difference, -1.0, -2.0, -3.0]], device="cpu")
    monkeypatch.setattr(dashboard, "predict_logits", lambda *_: scores)
    monkeypatch.setattr(dashboard, "sample_predictions", lambda *args, **kwargs: [])
    response = client.post("/api/infer", json={"checkpoint_path": "example.pt", "a": 2, "b": 4})
    result = response.json()
    if math.isnan(difference):
        assert response.status_code == 422 and not result["ok"]
        assert "nonfinite" in result["error"].lower() and "prediction" not in result
    else:
        assert result["prediction"] == result["top5"][0]["class"] == 1
