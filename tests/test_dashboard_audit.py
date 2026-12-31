"""Independent CPU fixtures pin the local query contract and class scores."""

import json

import pytest
import torch
from fastapi.testclient import TestClient

from fastgrok.config import ExperimentConfig, ModelConfig, TaskConfig
from fastgrok.dashboard_server import create_app
from fastgrok.models import build_model


def checkpoint_client(tmp_path, cfg, vocab, classes, length):
    """Build weights with a known final vector and conflicting dot/distance rankings."""
    cfg.model = ModelConfig(name="nanda_1l", d_model=4, num_heads=1, d_mlp=8)
    model = build_model(cfg.model, vocab, classes, length, torch.device("cpu"))
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.pos_embed.weight[-1, 0] = 1
        model.unembed.weight[0, 0] = 1
        model.unembed.weight[1, 0] = 10
    torch.save(model.state_dict(), tmp_path / "example.pt")
    (tmp_path / "example.meta.json").write_text(json.dumps({"config": cfg.to_dict()}), encoding="utf-8")
    return TestClient(create_app(tmp_path))


def test_division_preserves_denominator(tmp_path, monkeypatch):
    """For nonzero b use the inverse of b itself, with no silent wraparound."""
    monkeypatch.setenv("FASTGROK_DEVICE", "cpu")
    cfg = ExperimentConfig(task=TaskConfig(name="mod_div_power", modulus=5))
    client = checkpoint_client(tmp_path, cfg, 7, 7, 4)
    for b in range(1, 5):
        result = client.post("/api/infer", json={"checkpoint_path": "example.pt", "a": 3, "b": b})
        assert result.status_code == 200
        assert result.json()["ground_truth"] == (3 * pow(b, -1, 5)) % 5
    for b in (0, 5, 1.5, None):
        result = client.post("/api/infer", json={"checkpoint_path": "example.pt", "a": 3, "b": b})
        assert result.status_code == 422


@pytest.mark.parametrize("loss,expected", [("harmonic", 0), ("stablemax", 1)])
def test_inference_uses_checkpoint_loss(tmp_path, monkeypatch, loss, expected):
    """Query and batch samples must use the training loss's class decision rule."""
    monkeypatch.setenv("FASTGROK_DEVICE", "cpu")
    cfg = ExperimentConfig(task=TaskConfig(name="mod_add_nanda", modulus=5))
    cfg.loss.name = loss
    client = checkpoint_client(tmp_path, cfg, 6, 5, 3)
    response = client.post("/api/infer", json={"checkpoint_path": "example.pt", "a": 2, "b": 4})
    assert response.status_code == 200
    output = response.json()
    assert output["ground_truth"] == 1
    assert output["prediction"] == output["top5"][0]["class"] == expected
    assert all(sample["prediction"] == expected for sample in output["batch_samples"])
    if loss == "stablemax":
        assert output["top5"][0]["prob"] == pytest.approx(11 / (11 + 2 + 3))

