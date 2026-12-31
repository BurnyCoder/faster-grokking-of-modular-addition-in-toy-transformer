"""Rebuild publication visuals from the independent audit and original raw histories.

Run from the checkout with 'uv run python scripts/publication_visuals.py'.
This entry point never imports the training package. The browser uses software
rendering and reads the local files, so the public site works without a server.
"""

import argparse
import json
import math
import os
import re
from pathlib import Path

from playwright.sync_api import sync_playwright

from audit_tables import CONTRASTS
from visual_figures import draw_publication

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
ART = ROOT / "assets" / "publication"
DISPLAY = {
    "angular_muown": "AngularMuown variant", "go_muon": "Go-MUON variant",
    "muon": "Muon", "c_muon": "C-Muon", "adamw": "AdamW", "lion": "Lion",
    "soap": "SOAP", "normuon": "NorMuon", "lean5": "Lean5",
    "grokfast_ema": "Grokfast + AdamW", "egd_rsvd": "EGD-RSVD",
    "gradnorm_adamw": "GradNorm + AdamW", "muon_hyperball": "MuonHyperball",
    "random_ortho": "Random orthogonal", "orthograd_sgd": "OrthoGrad + SGD",
    "orthograd_adamw": "OrthoGrad + AdamW",
}


def example(s):
    """Keep the target out of the prompt. S5 labels are b[a], meaning b after a."""
    prompt = s["prompt"].rsplit(" = ", 1)[0]
    if "perm[" in prompt:
        # Preserve the input order while making composition unambiguous.
        first, second = re.findall(r"perm\[(\d+)\]", prompt)
        prompt = f"perm[{first}] then perm[{second}]"
    assert s["correct"] == (s["prediction"] == s["ground_truth"])
    return [prompt, s["ground_truth"], s["prediction"]]


def compact(row, raw):
    """Pair audited endpoints with original, unthinned evaluation series.

    Only display values are rounded. Full precision and configuration metadata
    remain in the linked raw JSON. Null loss entries break a line in the chart.
    """
    cfg = raw["config"]
    opt, task, tr = cfg["optimizer"], cfg["task"], cfg["train"]
    assert row["id"] == raw["run_id"] and row["steps"] == raw["eval_history"][-1]["step"]
    assert row["optimizer"] == opt["name"] and row["seed"] == tr["seed"]
    assert row["task"] == task["name"] and row["fraction"] == task["train_fraction"]
    assert row["search"] == tr["search_budget"] and row["horizon"] == tr["stability_horizon"]
    assert math.isclose(row["final"], raw["eval_history"][-1]["test_acc"], abs_tol=1e-6)
    if row["sustained"] is not None:
        assert row["sustained"] <= row["search"]
        assert row["steps"] >= row["sustained"] + row["horizon"]
    # Keep the independent audit's group fingerprint across all publications.
    rounded = lambda v: float(f"{v:.7g}") if math.isfinite(v) else None
    curves = [
        [e["step"], rounded(e["test_acc"]), rounded(e["train_acc"]),
         rounded(e["test_loss_fp64"]), rounded(e["train_loss_fp64"])]
        for e in raw["eval_history"]
    ]
    return dict(row, name=DISPLAY.get(row["optimizer"], row["optimizer"]),
                lr=opt["lr"], wd=opt["weight_decay"], clip=opt["row_clip_max_norm"],
                split=task["split_seed"], loss=cfg["loss"]["name"], model=cfg["model"],
                parameters=raw["num_parameters"], examples=list(map(example, raw["sample_predictions"])),
                curves=curves)


def build_archive():
    """Export a local script so opening index.html directly also works offline."""
    audit = json.loads((DOCS / "data/audit.json").read_text(encoding="utf-8"))
    rows = []
    for row in audit["runs"]:
        raw = json.loads((ROOT / row["source"]).read_bytes())
        rec = compact(row, raw)
        assert not row["discrepancies"], row["id"]
        for _, a, b, muon in CONTRASTS:
            for index, key in enumerate((b, muon, a)):
                if rec["group"].startswith(key):
                    rec["contrast"] = index
        rows.append(rec)
    assert rows and len({r["id"] for r in rows}) == len(rows)
    assert {r["id"] for r in rows} == {p.stem for p in (ROOT / "results").glob("stage*/*.json")}
    # Fixed showcase taken from the one-layer screening comparisons. Retain all
    # available seeds and the failed AdamW runs, regardless of the ordering.
    _, a, b, muon = CONTRASTS[0]
    focus = [sorted([r for r in rows if r["group"].startswith(key)],
                    key=lambda r: r["seed"]) for key in (b, muon, a, "745cca")]
    assert all(len(group) == 3 for group in focus)
    assert len({(r["task"], r["fraction"], r["search"], r["horizon"], r["batch"])
                for group in focus for r in group}) == 1
    assert all([r["seed"] for r in group] == [r["seed"] for r in focus[0]] for group in focus)
    for i, group in enumerate(focus):
        for r in group:
            r["focus"] = i
    # Replay only the final diagnostics and samples from their actual time points.
    replay = focus[0][0]
    raw = json.loads((ROOT / replay["source"]).read_bytes())
    replay["diagnostics"] = dict(
        wall=raw["total_train_wall_s"], hardware=raw["hardware"],
        mech=raw["mech_history"][-1], spectrum=raw["final_fourier"]["embed_spectrum"],
        scores=[x["top3"][0]["prob"] for x in raw["sample_predictions"]],
    )
    js = json.dumps(rows, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    (DOCS / "archive.js").write_text("window.RUNS=" + js + ";\n", encoding="utf-8", newline="\n")
    return rows, focus


def screenshots(n_runs):
    """Exercise the rendered explorer and archive replay on desktop and mobile.

    https://playwright.dev/python/docs/screenshots
    https://playwright.dev/python/docs/browsers#google-chrome--microsoft-edge
    """
    with sync_playwright() as pw:
        executable = next((p for p in (
            Path(os.getenv("PROGRAMFILES", "")) / "Google/Chrome/Application/chrome.exe",
            Path(os.getenv("PROGRAMFILES(X86)", "")) / "Microsoft/Edge/Application/msedge.exe",
        ) if p.is_file()), None)
        browser = pw.chromium.launch(executable_path=executable, headless=True,
                                     args=["--disable-gpu", "--disable-webgl", "--disable-gpu-compositing"])
        page = browser.new_page(viewport={"width": 1500, "height": 1160}, offline=True)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto((DOCS / "index.html").as_uri())
        page.wait_for_selector("#chart polyline")
        assert page.evaluate("RUNS.length") == n_runs
        page.screenshot(path=ART / "explorer.png")
        present = []
        for option in page.locator("#regime option").all():
            page.select_option("#regime", option.get_attribute("value"))
            for track in page.locator("#track option").all():
                page.select_option("#track", track.get_attribute("value"))
                for seed in page.locator("#seed option").all():
                    page.select_option("#seed", seed.get_attribute("value"))
                    assert page.locator("#chart polyline").count() > 0
                    assert page.locator("#examples tbody tr").count() > 0
                    present.extend(page.locator("#records input").evaluate_all("els=>els.map(e=>e.value)"))
        assert len(set(present)) == len(present) == n_runs
        page.select_option("#metric", "3")
        page.locator("#play").click()
        page.locator("#play").click()
        page.set_viewport_size({"width": 390, "height": 844})
        page.reload()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.set_viewport_size({"width": 1500, "height": 1010})
        page.goto((ROOT / "ui/live_dashboard.html").as_uri() + "?replay")
        page.wait_for_selector("#sampleBody tr")
        assert page.locator("#accPlot polyline").count() == 2
        page.screenshot(path=ART / "dashboard.png")
        browser.close()
        assert not errors, errors


def main():
    """One reproducible publication build, with separate browser checks for CI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-browser", action="store_true", help="Keep existing browser captures.")
    args = parser.parse_args()
    ART.mkdir(exist_ok=True, parents=True)
    rows, focus = build_archive()
    draw_publication(ART, rows, focus)
    if not args.skip_browser:
        screenshots(len(rows))


if __name__ == "__main__":
    main()
