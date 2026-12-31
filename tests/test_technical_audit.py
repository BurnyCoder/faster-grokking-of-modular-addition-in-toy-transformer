"""Independent checks for data conventions, measurement and training state on CPU."""

import itertools
import math

import pytest
import torch

from fastgrok.config import LossConfig, TaskConfig, configure_determinism_and_precision
from fastgrok.data import build_dataset
from fastgrok.losses import prediction_probabilities
from fastgrok.metrics import compute_fourier_diagnostics, compute_stability_metrics
from fastgrok.models import PowerBlock
from fastgrok.optimizers import GoMuonOptimizer, polar_factor
from fastgrok.trainer import _training_accuracy


CPU = torch.device("cpu")


def test_cpu_override_skips_cuda_discovery(monkeypatch):
    """CPU audit must override CUDA requests embedded in archived configurations."""
    monkeypatch.setenv("FASTGROK_DEVICE", "cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("CUDA probe"))
    assert configure_determinism_and_precision(101, "cuda") == CPU


def test_permutations_use_right_after_left_and_display_that_order():
    """Use direct function composition on tuples, independent of array indexing."""
    ds = build_dataset(TaskConfig(name="s5_power"), CPU)
    perms = list(itertools.permutations(range(5)))
    for (a, _, b, _), y in zip(ds.all_inputs.tolist(), ds.all_targets.tolist()):
        assert perms[y] == tuple(perms[b][i] for i in perms[a])
    assert "perm[2] ∘ perm[1]" in ds.format_example(ds.all_inputs[122], int(ds.all_targets[122]))


def test_stablemax_probabilities_match_training_link():
    """Prieto et al., https://arxiv.org/pdf/2501.04697, Eqs. 5–6."""
    logits = torch.tensor([[-1.0, 0.0, 1.0]])
    expected = torch.tensor([[1.0, 2.0, 4.0]], dtype=torch.float64) / 7
    torch.testing.assert_close(prediction_probabilities(logits, LossConfig(name="stablemax")), expected)
    torch.testing.assert_close(prediction_probabilities(logits), logits.double().softmax(-1))


def test_nonmonotone_fourier_prefix_uses_first_success():
    """One mode decodes perfectly. Adding an opposing mode changes the argmax."""
    class ToySpectrum(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.token_embed = torch.nn.Embedding(8, 2)

        def forward(self, x):
            phase = (x[:, :2].sum(-1, keepdim=True) - torch.arange(7)).double() * (2 * math.pi / 7)
            return phase.cos() - 0.8 * (2 * phase).cos()

    ds = build_dataset(TaskConfig(modulus=7), CPU)
    diag = compute_fourier_diagnostics(ToySpectrum(), ds, prefix_ks=(1, 2, 3))
    assert diag["prefixes"]["k1"]["restricted_test_acc"] == 1
    assert diag["prefixes"]["k3"]["restricted_test_acc"] == 0
    assert diag["k_95"] == 1


@pytest.mark.parametrize("bad", [{"test_acc": math.nan}, {"train_acc": 1.1}, {"step": 0}, {"train_wall_s": -1}])
def test_invalid_observation_cannot_verify_stability(bad):
    """A missing measurement must never satisfy a numerical threshold."""
    first = dict(step=0, train_wall_s=0, train_acc=1, test_acc=1)
    last = dict(first, step=1, train_wall_s=1)
    last.update(bad)
    with pytest.raises(ValueError):
        compute_stability_metrics([first, last], 1, 1)


def test_training_trigger_measures_complete_split_without_mutating_mode():
    """A small last batch must contribute its actual number of correct predictions."""
    class AlwaysZero(torch.nn.Module):
        def forward(self, x):
            assert not self.training and not torch.is_grad_enabled()
            return torch.zeros(len(x), 11)

    ds = build_dataset(TaskConfig(modulus=11, batch_size=3), CPU)
    model = AlwaysZero()
    assert _training_accuracy(model, ds, LossConfig(), chunk_size=5) == ds.train_targets.tolist().count(0) / len(ds.train_targets)
    assert model.training


def test_go_muon_identity_geometry_first_step():
    """Che Eqs. 30–35 reduce to a scaled polar update under identity geometry."""
    module = torch.nn.Linear(2, 3, bias=False)
    opt = GoMuonOptimizer([module], polar_method="svd", lr=0.1, weight_decay=0)
    w0 = module.weight.detach().clone()
    module.weight.grad = torch.tensor([[3., 0.], [0., 4.], [0., 0.]])
    opt.step()
    expected = w0 - 0.1 * math.sqrt(3 / 2) * torch.eye(3, 2)
    torch.testing.assert_close(module.weight, expected)
    opt.remove_hooks()


def test_polar_factor_preserves_nonzero_tiny_svd_input():
    """Float32 squares may underflow before the original float64 normalization."""
    small = torch.eye(2) * 1e-25
    torch.testing.assert_close(polar_factor(small, method="svd"), torch.eye(2))


def test_grokfast_block_matches_reference_and_preserves_old_default():
    """Compare with https://github.com/ironjr/grokfast/blob/main/main.py#L16-L40."""
    torch.random.default_generator.manual_seed(101)
    ref = torch.nn.MultiheadAttention(8, 2)
    mlp = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 8))
    torch.random.default_generator.manual_seed(101)
    block = PowerBlock(8, 2, 16, power_architecture="grokfast")
    x = torch.randn(4, 3, 8)
    h = torch.nn.functional.layer_norm(x, (8,))
    attn, _ = ref(h, h, h, attn_mask=torch.ones(4, 4, dtype=torch.bool).triu(1), need_weights=False)
    residual = h + attn
    expected = residual + mlp(torch.nn.functional.layer_norm(residual, (8,)))
    got, _ = block(x.transpose(0, 1))
    torch.testing.assert_close(got.transpose(0, 1), expected, atol=1e-6, rtol=1e-5)
    # A zero branch isolates the historically unnormalized residual.
    old = PowerBlock(8, 2, 16)
    with torch.no_grad():
        for param in old.parameters():
            param.zero_()
    torch.testing.assert_close(old(x)[0], x)


def test_embedding_scale_excludes_unembedding_but_reloads_legacy_manifests():
    """Hampton et al. Table 2 modifies the input tables, not classifier initialization."""
    from fastgrok.config import ExperimentConfig, ModelConfig
    from fastgrok.models import build_model

    def initialize(cfg):
        torch.random.default_generator.manual_seed(101)
        return build_model(cfg, 8, 7, 3, CPU)

    control = initialize(ModelConfig())
    cfg = ModelConfig(init_embed_scale=1 / 16)
    scaled = initialize(cfg)
    assert torch.equal(scaled.token_embed.weight * 16, control.token_embed.weight)
    assert torch.equal(scaled.pos_embed.weight * 16, control.pos_embed.weight)
    assert torch.equal(scaled.unembed.weight, control.unembed.weight)
    old_manifest = ExperimentConfig(model=cfg).to_dict()
    del old_manifest["model"]["scale_readout_with_embeddings"]
    legacy = initialize(ExperimentConfig.from_dict(old_manifest).model)
    assert torch.equal(legacy.unembed.weight * 16, control.unembed.weight)


def test_minibatch_resume_restores_permutation_cursor_and_rng(tmp_path):
    """Split mid-epoch and across a shuffle. R2G also consumes the global RNG."""
    from fastgrok.config import ExperimentConfig, ModelConfig, OptimizerConfig, TrainConfig
    from fastgrok.pipeline import run_experiment

    def run(name, budget, resume=None):
        return run_experiment(ExperimentConfig(
            run_id=name, stage="synthetic", task=TaskConfig(modulus=7, batch_size=4),
            model=ModelConfig(d_model=8, num_heads=2, d_mlp=16),
            optimizer=OptimizerConfig(name="adamw", lr=0.001), loss=LossConfig(name="r2g"),
            train=TrainConfig(
                device="cpu", search_budget=budget, stability_horizon=1,
                save_checkpoint=True, resume_from=resume, mech_eval_every=0,
                results_dir=str(tmp_path / "outputs"), checkpoint_dir=str(tmp_path / "weights"),
                log_dir=str(tmp_path / "logs"),
            ),
        ))

    whole = run("whole", 8)
    part = run("part", 2)
    resumed = run("resumed", 8, part["checkpoint_path"])
    w = torch.load(whole["checkpoint_path"], map_location="cpu", weights_only=True)
    w_resume = torch.load(resumed["checkpoint_path"], map_location="cpu", weights_only=True)
    torch.testing.assert_close(w, w_resume, rtol=0, atol=0)
    assert resumed["ms_per_step"] == pytest.approx(1000 * resumed["total_train_wall_s"] / 9)
