"""Hand-computed edge cases for the independent, model-free reanalysis."""
from scripts.audit_archive import reconstruct


def history(values):
    return [dict(step=i, train_acc=1., test_acc=x, train_wall_s=i/10) for i, x in enumerate(values)]


def test_inclusive_endpoint_and_deadline():
    x = history([.8, .99, 1, .98, 1, 1, 1])
    assert reconstruct(x, 4, 2)["t_sustained_99"] == 4
    assert reconstruct(x, 3, 2)["t_sustained_99"] is None
    assert reconstruct(x[:-1], 4, 2)["t_sustained_99"] is None


def test_episodes_do_not_count_every_evaluation():
    result = reconstruct(history([.99, .90, .91, .95, .92]), 2, 2)
    assert result["collapse_count_after_99"] == 3
    assert result["collapse_episodes_after_99"] == 2
    assert result["horizon_collapse_count"] == 2
    assert result["rmst_99"] == 2
    assert result["t_first_99"] == 0
    assert result["dnf_te"]


def test_transient_success_and_no_training_success():
    x = history([1, 1, .4, .4])
    x = [dict(row, train_acc=.5) for row in x]
    result = reconstruct(x, 1, 1)
    assert result["t_sustained_99"] == 0
    assert result["dnf_tr"] and not result["dnf_te"]
    assert result["collapsed"] and result["horizon_collapse_count"] == 0
