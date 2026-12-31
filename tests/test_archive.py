"""Hand-computed edge cases for the independent, model-free reanalysis."""
from scripts.audit_archive import reconstruct, failure_step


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


def test_finite_accuracy_cannot_rescue_invalid_loss():
    rows = [dict(v,train_loss_fp64=0.,test_loss_fp64=0.) for v in history([.2,.3])]
    assert failure_step(rows) is None
    rows[-1]["test_loss_fp64"] = float("nan")
    assert failure_step(rows) == 1

def test_log_alignment_uses_recorded_precision():
    from scripts.audit_archive import check_log
    log = ('a | Config: {"seed":101}\n'
           'a | step=2 (ep=1.0) | wall=0.124s | train_acc=1.0000 test_acc=0.9533 | tr_loss=1\n'
           'a | Sample: measured\n')
    record = dict(config={"seed":101}, sample_predictions=[dict(formatted="measured")],
                  eval_history=[dict(step=2,train_wall_s=.12397,train_acc=1.,test_acc=.95329)])
    assert check_log(log,record)==(1,1,[])
    assert "log_measurement" in check_log(log.replace("0.9533","0.9534"),record)[2]
    assert "log_examples" in check_log(log.replace("measured","edited"),record)[2]
