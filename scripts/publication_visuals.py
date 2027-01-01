"""Rebuild publication visuals from the independent audit and original raw histories.

Use the CPU environment in docs/reproduction.md from the checkout root.
This entry point never runs a model. The browser uses software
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
    "soap": "SOAP", "normuon": "AdaptiveMuon (NorMuon run ID)", "lean5": "Unit-scale Muon (Lean5 run ID)",
    "grokfast_ema": "Grokfast + AdamW", "egd_rsvd": "EGD-RSVD + AdamW",
    "gradnorm_adamw": "Global gradient normalization + AdamW", "muon_hyperball": "MuonHyperball",
    "random_ortho": "Random orthogonal", "orthograd_sgd": "OrthoGrad + SGD",
    "orthograd_adamw": "OrthoGrad + AdamW",
}


def example(s, failed):
    """Keep the target out of the prompt. S5 labels are b[a], meaning b after a."""
    prompt = s["prompt"].rsplit(" = ", 1)[0]
    if "perm[" in prompt:
        # Historical "a o b" printed input order. Current "b ∘ a" prints function order.
        first, second = re.findall(r"perm\[(\d+)\]", prompt)
        if " ∘ " in prompt:
            first, second = second, first
        prompt = f"perm[{first}] then perm[{second}]"
    assert s["correct"] == (s["prediction"] == s["ground_truth"])
    invalid = failed or any(not math.isfinite(rank["prob"]) for rank in s["top3"])
    return [prompt, s["ground_truth"], None if invalid else s["prediction"]]


def display_name(cfg):
    """Distinguish settings that share the same optimizer name and learning rate."""
    opt, loss = cfg["optimizer"], cfg["loss"]
    parts = [DISPLAY.get(opt["name"], opt["name"])]
    if opt["name"] == "go_muon" and opt["polar_method"] == "svd":
        parts.append("SVD")
    if opt["name"] == "grokfast_ema":
        parts.append(f"α {opt['grokfast_alpha']:g}, λ {opt['grokfast_lamb']:g}")
    if opt["use_orthograd_interface"]:
        parts.append("OrthoGrad")
    if loss["name"] == "harmonic":
        parts.append(f"harmonic n={loss['harmonic_exponent']:g}")
    elif loss["name"] != "log1p_ce":
        parts.append(loss["name"].replace("_", " "))
    if "_centered_" in cfg["run_id"]:
        parts.append("centered diagnostic")
    if cfg["model"]["spherical_residuals"]:
        parts.append("spherical residuals")
    return " · ".join(parts)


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
    if row["final"] is not None:
        assert math.isclose(row["final"], raw["eval_history"][-1]["test_acc"], abs_tol=1e-6)
    verified_wall = None
    if row["sustained"] is not None:
        assert row["sustained"] <= row["search"]
        # The explorer shows a verification step. Require an actual observation there.
        end = row["sustained"] + row["horizon"]
        verified_wall = next(e["train_wall_s"] for e in raw["eval_history"] if e["step"] == end)
        assert verified_wall >= row["wall"], row["id"]
    # Keep the independent audit's group fingerprint across all publications.
    # Argmax still returns an integer when logits contain NaN. Retain the raw
    # run and its DNF but end all curves before the first nonfinite evaluation.
    curves, failed_at = [], None
    for e in raw["eval_history"]:
        scores = [e[k] for k in ("test_acc", "train_acc", "test_loss_fp64", "train_loss_fp64")]
        if failed_at is None and not all(map(math.isfinite, scores)):
            failed_at = e["step"]
        curve = [None] * 4 if failed_at is not None else [float(f"{v:.7g}") for v in scores]
        curves.append([e["step"], *curve])
    assert row["numerical_failure_step"] == failed_at, row["id"]
    if failed_at is not None:
        assert row["sustained"] is None
    return dict(row, name=display_name(cfg), failedAt=failed_at, verifiedWall=verified_wall,
                final=None if failed_at is not None else row["final"],
                lr=opt["lr"], wd=opt["weight_decay"], clip=opt["row_clip_max_norm"],
                split=task["split_seed"], loss=cfg["loss"]["name"], model=cfg["model"],
                parameters=raw["num_parameters"],
                examples=[example(s, failed_at is not None) for s in raw["sample_predictions"]],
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
    assert len({tuple(r[k] for k in ("task", "fraction", "batch", "track", "seed", "search",
                                     "horizon", "name", "lr", "wd", "clip")) for r in rows}) == len(rows)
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
    assert raw["mech_history"][-1]["step"] == replay["steps"], "Replay needs separate diagnostic labels"
    # In the archived trainer's non-graph path, the raw gradient and weights
    # precede comp_opt.step(). The spectrum uses the updated weights.
    # https://github.com/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer/blob/6e787db2fc44dc035f4628dce78a4bab738daaf8/src/fastgrok/trainer.py#L464-L475
    assert raw["effective_execution_mode"] == "gpu_resident"
    replay["diagnostics"] = dict(
        wall=raw["total_train_wall_s"], hardware=raw["hardware"],
        geometryStep=replay["steps"] - 1,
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
        # A near miss must not be rounded up into a qualifying accuracy.
        assert page.evaluate("accuracy(.9899803)") == "98.9980%"
        assert page.evaluate("accuracy(.94998)") == "94.9980%"
        assert page.evaluate("accuracy(.99)") == "99.00%"
        # Compare with the middle verification counter, independent of seed order.
        assert page.evaluate("""() => {
            const counters = RUNS.filter(r=>r.focus===0).map(r=>r.verifiedWall).sort((a,b)=>a-b);
            return $("lead").textContent.includes(counters[1].toFixed(2));
        }""")
        page.screenshot(path=ART / "explorer.png")
        # A nonfinite run is a recorded failure, never an apparent chance-level plateau.
        page.select_option("#outcome", "invalid")
        failed = page.locator("#records input")
        assert failed.count() == 1
        page.select_option("#outcome", "")
        # The table re-renders after selection. A checked-only locator cannot
        # assert a subsequent unchecked state because it now refers to a new row.
        page.locator("#records input:checked").first.click()
        assert page.locator("#records input:checked").count() == 3
        page.select_option("#outcome", "invalid")
        failed.click()
        assert failed.is_checked()
        assert "Numerical failure" in page.locator("#chartnote").inner_text()
        assert "DNF" in page.locator("#records").inner_text()
        assert page.evaluate("selected.at(-1).examples.every(e=>e[2]===null)")
        assert page.evaluate("selected.at(-1).curves.every(t=>t[0]<selected.at(-1).failedAt || t.slice(1).every(v=>v===null))")
        page.locator("#reset").click()
        # A recorded zero is valid, but is outside the domain of a logarithmic axis.
        page.evaluate("""() => {
            selected = [RUNS.find(r => r.curves.some(t => t[4] === 0))];
            $("metric").value = "4";
            early = false;
            update();
        }""")
        assert "first recorded zero loss" in page.locator("#chartnote").inner_text()
        assert not re.search("NaN|Infinity", page.locator("#chart").inner_html())
        page.locator("#reset").click()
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
        assert page.locator("#sampleBody").inner_text().count(">99.99%") > 0
        assert page.evaluate('format(RUNS.find(r=>r.diagnostics).diagnostics.geometryStep)') in page.locator("#mechNote").inner_text()
        page.screenshot(path=ART / "dashboard.png", full_page=True)
        # Exercise the live event handler offline without starting training or inference.
        page.add_init_script("window.EventSource = class { constructor() { window.streamFixture = this; } }")
        page.goto((ROOT / "ui/live_dashboard.html").as_uri())
        def send(ev):
            page.evaluate("ev=>streamFixture.onmessage({data:JSON.stringify(ev)})", ev)
        event = dict(type="eval", run_id="fixture", method="test",
                     metrics=dict(step=0, test_acc=.1, train_acc=.2, test_loss_fp64=2, train_loss_fp64=1))
        send(event)
        assert page.locator("#accPlot circle").count() == 2
        send(dict(event, metrics=dict(event["metrics"], test_acc=.9899803, train_acc=.94998,
                                      train_stablemax_nll_fp64=.8, test_stablemax_nll_fp64=1.2)))
        assert page.locator("#kTestAcc").inner_text() == "98.9980%"
        assert page.locator("#kTrainAcc").inner_text() == "94.9980%"
        assert "1.200e+0" in page.locator("#stablemaxNote").inner_text()
        send(dict(type="numerical_failure", run_id="fixture", step=3, reason="Nonfinite training loss"))
        assert "Nonfinite training loss" in page.locator("#failure").inner_text()
        assert page.locator("#kStep").inner_text() == "0"
        send(dict(event, run_id="next"))
        assert page.locator("#failure").is_hidden()
        assert page.locator("#stablemaxNote").is_hidden()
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
