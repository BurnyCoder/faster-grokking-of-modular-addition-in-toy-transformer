"""Prevent selective reporting and drift across the static publication."""
from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def reject_nonfinite(value):
    raise ValueError(f"Invalid number in publication data: {value}")


def test_all_historical_runs_visible_and_strict():
    rows = json.loads(read("docs/data/audit.json"), parse_constant=reject_nonfinite)["runs"]
    compact = json.loads(read("docs/data/runs_summary.json"), parse_constant=reject_nonfinite)
    script = read("docs/archive.js").removeprefix("window.RUNS=")
    shown, _ = json.JSONDecoder(parse_constant=reject_nonfinite).raw_decode(script)
    expected = {p.stem for p in (ROOT / "results").glob("stage[1-4]/*.json")}
    assert {r["id"] for r in rows} == {r["id"] for r in shown} == {r["run_id"] for r in compact} == expected
    assert len(rows) == len(shown) == len(compact) == len(expected)
    by_id = {r["id"]: r for r in shown}
    for row in rows:
        displayed = by_id[row["id"]]
        for field in ("task", "seed", "horizon", "sustained", "numerical_failure_step", "final"):
            assert displayed[field] == row[field]
        if row["numerical_failure_step"] is not None:
            assert row["final"] is None and row["sustained"] is None


def test_readme_retains_figures_and_model_links():
    readme = read("README.md")
    for figure in ("stage1_pilot_diagnostics", "stage2_baselines_comparison",
                   "stage3_selection_gate", "stage4_generalization_controls"):
        assert f"(assets/{figure}.png)" in readme
    for model in json.loads(read("reports/generated/hub.json")):
        assert f"https://huggingface.co/{model['repo']}" in readme
        assert model["card_matches"]
    for path in re.findall(r"\]\((assets/[^)]+)\)", readme):
        assert (ROOT / path).is_file()


def test_readme_distinguishes_updates_from_verification_before_figures():
    """Pin the two complete screens and keep the incomplete comparison separate."""
    intro = read("README.md").split("![", 1)[0]
    assert "| Our recipe A | Our recipe B | Muon (prior baseline) |" in intro
    for row in (
        "1,440 (21% more) | **450 (62% fewer)** | 1,190",
        "160 (75% fewer)** | 260 (60% fewer) | 650",
        "328.00 | 174.54 | **163.23**",
        "476.44 | 246.26 | **211.36**",
    ):
        assert row in intro
    assert "incomplete" in intro.lower() and "confirmation" in intro.lower()


def test_readme_marks_metric_directions_without_ranking_settings_or_diagnostics():
    """Keep the key above the results and check each column when tables regenerate."""
    readme = read("README.md")
    intro = readme.split("<!-- AUTO:ADDITION_SUMMARY:START -->")[0].lower()
    assert "↓ lower is better" in intro and "↑ higher is better" in intro
    for tag, lower in {
        "ADDITION_SUMMARY": {"Median (↓ lower is better)"},
        "TLDR_VERDICT": {"Steps to target by seed", "Median steps", "Median seconds", "Runs with collapse"},
        "STAGE4_POWER50_TABLE": {"Sustained steps", "Restricted mean", "Median seconds¹", "DNF", "Runs with collapse"},
        "STAGE3_3SEED_TABLE": {"Rank", "Steps by seed", "Median steps", "Mean steps", "Median seconds", "Seeds with collapse"},
        "STAGE1_SAMPLES": set(),
        "PUBLIC_MODELS": {"Steps to sustained accuracy"},
    }.items():
        block = readme.split(f"<!-- AUTO:{tag}:START -->")[1].split("<!-- AUTO:")[0]
        header = next(line for line in block.splitlines() if line.startswith("|"))
        assert {cell.strip().removesuffix(" ↓") for cell in header.split("|") if "↓" in cell} == lower
        assert "↑" not in header


def test_readme_credits_each_generated_method():
    """A row copied out of a long table should still identify whose work it shows."""
    readme = read("README.md")
    for tag in ("TLDR_VERDICT", "STAGE3_3SEED_TABLE", "STAGE4_POWER50_TABLE", "PUBLIC_MODELS"):
        block = readme.split(f"<!-- AUTO:{tag}:START -->")[1].split("<!-- AUTO:")[0]
        rows = [line for line in block.splitlines() if line.startswith("|")][2:]
        assert rows
        for row in rows:
            assert "prior" in row.lower(), row
            if "AngularMuown" in row or "CandA" in row or "C-Muon" in row:
                assert "Our " in row, row
            if "C-Muon" in row:
                assert "Our variant" in row and "Liang" in row, row
            # Some prior Muon settings originally ran under candidate-pool IDs.
            if "Precision control" in row:
                assert "Our control" in row and "Jordan" in row, row
            elif re.search(r"(?<!-)\bMuon\b|AdamW|SOAP|Lion", row):
                assert "Prior baseline" in row and "Our recipe" not in row, row
    samples = readme.split("<!-- AUTO:STAGE1_SAMPLES:START -->")[1].strip().splitlines()[0]
    assert all(term in samples for term in ("Our recipe B", "Our recipe A", "Prior baseline", "Our control"))


def test_endpoint_coverage_and_prefix_decisions():
    report = read("reports/generated/endpoints.md")
    endpoints = json.loads(read("results/audit/endpoints.json"))["checkpoints"]
    scores = json.loads(read("results/audit/fourier.json"))
    assert all(c["id"] in report for c in endpoints)
    assert {r["id"] for r in scores} == {c["id"] for c in endpoints if "reverse_seen" in c}
    for row in scores:
        for vocabulary in ("numeric_classes", "all_classes"):
            prefix = row[vocabulary]
            passed = [c >= .95 * row["n"] for c in prefix["correct"]]
            assert prefix["first"] == (passed.index(True) + 1 if any(passed) else None)
            assert prefix["falls_after_pass"] == any(a and not b for a,b in zip(passed, passed[1:]))


def test_generated_cards_match_published_text_and_pinned_revisions():
    """Detect card drift in a fresh checkout without a network or local weights."""
    from hashlib import sha256
    from scripts.upload_hf import build_model_card

    sources = {r["id"]: r["source"] for r in json.loads(read("docs/data/audit.json"))["runs"]}
    report = read("reports/generated/endpoints.md")
    for model in json.loads(read("reports/generated/hub.json")):
        raw = json.loads(read(sources[model["id"]]))
        card = build_model_card(raw, model["repo"])
        assert sha256(card.encode("utf-8")).hexdigest() == model["card_sha256"]
        assert model["revision"] in report
