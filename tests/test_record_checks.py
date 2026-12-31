"""Edge cases for reconstruction from integer decisions and historical clocks."""
import pytest

from scripts.record_checks import crossing, check_example


def test_window_includes_boundary_but_can_be_confirmed_at_a_later_observation():
    # The failure at step 6 spoils both earlier windows. A qualifying start on
    # the deadline can have its first verification sample after the right edge.
    steps = [0, 3, 5, 6, 8, 10, 12]
    counts = [0, 99, 99, 98, 99, 100, 91]
    assert crossing(steps, counts, 100, 99, 8, 3) == (3, 8, 12)
    assert crossing(steps, counts, 100, 99, 7, 3) == (3, None, None)
    assert crossing(steps, counts, 100, 99, 2, 3) == (None, None, None)
    assert crossing(steps[:-1], counts[:-1], 100, 99, 8, 3) == (3, None, None)


def test_nonfinite_endpoint_never_counts_as_a_valid_prediction():
    sample = dict(prompt="1 + 2 (mod 5) = 3", ground_truth=3, prediction=3, correct=True,
                  top3=[dict(prob=.9, **{"class": 3}), dict(prob=.08, **{"class": 4}),
                        dict(prob=.01, **{"class": 2})])
    assert check_example(sample, (1, 2), 3, False)
    with pytest.raises(ValueError):
        check_example(sample, (2, 1), 3, False)
    sample["top3"][0]["prob"] = float("nan")
    assert not check_example(sample, (1, 2), 3, True)
    with pytest.raises(ValueError):
        check_example(sample, (1, 2), 3, False)


def test_card_describes_clock_and_actual_mask_scaling():
    from scripts.upload_hf import build_model_card
    import json
    from pathlib import Path
    path = next(Path("results/stage3").glob("S3-01_candB_cmuon*wd0.50_noclip_s101.json"))
    card = build_model_card(json.loads(path.read_bytes()), "example")
    assert "Unscaled C-Muon" not in card
    assert "mask rescaled" in card
    assert "through verification" in card
    assert "Wall-Clock to Sustained" not in card


def test_late_crossing_is_explained_on_the_checkpoint_card():
    import json
    from pathlib import Path
    from scripts.upload_hf import build_model_card

    path = next(Path("results/stage2").glob("S2-02_lion_rowclip*wd0.1_s101.json"))
    card = build_model_card(json.loads(path.read_bytes()), "example")
    assert "outside budget at 12,350" in card
    assert "No qualifying interval" in card
    assert "`None`" not in card
