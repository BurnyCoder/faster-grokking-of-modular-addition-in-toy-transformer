"""Boundary cases for independent reconstruction of recorded evidence."""
import json
import re
from pathlib import Path

import pytest
from scripts.january import contrast, window
from scripts.january_scores import inputs, ROOT, OUT


def test_closed_window_and_budget():
    # A dip exactly at the boundary invalidates the first window.
    history = [(0, .1), (10, .99), (20, 1.), (30, .98), (40, 1.), (60, .99)]
    assert window(history, .99, 40, 20) == (10, 40, 60)
    assert window(history, .99, 39, 20) == (10, None, None)
    assert window(history[:-1], .99, 40, 20) == (10, None, None)
    assert window(history, .99, 9, 20) == (None, None, None)


def test_missing_seconds_cannot_be_filled_with_a_step_budget():
    with pytest.raises(ValueError, match="complete measurements"):
        contrast([dict(seed=101, budget=10000, through=None)], [], "through")


def test_bracketing_evaluation_isnt_inside_the_window():
    # Once the horizon is covered, a later drop is reported separately.
    assert window([(10, 1.), (20, .99), (50, .4)], .99, 10, 25) == (10, 10, 50)


def test_archived_examples_repeat_the_held_out_order_and_exact_answers():
    """Derive operands, splits and labels separately, including the random control."""
    cache = {}
    for path in ROOT.glob("results/stage*/*.json"):
        raw = json.loads(path.read_bytes())
        task = raw["config"]["task"]
        key = json.dumps(task, sort_keys=True)
        if key not in cache:
            x, y, train, test = inputs(task)
            assert set(train.tolist()).isdisjoint(test.tolist())
            assert len(set(train.tolist() + test.tolist())) == len(x)
            cache[key] = x[test], y[test]
        x, y = cache[key]
        for i, sample in enumerate(raw["sample_predictions"]):
            operands = [int(n) for n in re.findall(r"\d+", sample["prompt"])[:2]]
            assert operands == x[i, [0, -2]].tolist(), path
            assert sample["ground_truth"] == int(y[i]), path
            assert sample["correct"] == (sample["prediction"] == int(y[i])), path


def test_frozen_sample_coverage_and_precision():
    """Prevent reporting a checkpoint result under the wrong identity or split."""
    manifest = json.loads((OUT / "selection.json").read_bytes())
    scores = json.loads((OUT / "scores.json").read_bytes())["runs"]
    for item, score in zip(manifest, scores, strict=True):
        assert score["id"] == Path(item["source"]).stem == Path(item["checkpoint"]).stem
        raw = json.loads((ROOT / item["source"]).read_bytes())
        assert raw["config"]["task"] == item["split"]
        assert raw["steps_executed"] == score["step"]
        assert len(raw["sample_predictions"]) == score["examples"] and not score["disagreements"]
        if item["split"]["name"].startswith("mod_add"):
            assert abs(score["share"] - raw["final_fourier"]["family_power_share"]) <= 1e-5
            assert 0 <= score["inconsistent"] <= score["pairs"] - score["both_correct"]
        for split in ("train", "test"):
            saved = score[split]
            assert saved["correct"] / saved["n"] == raw["eval_history"][-1][split + "_acc"]
