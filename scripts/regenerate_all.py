"""Rebuild all publications from independent archive checks and versioned results."""

from __future__ import annotations

import argparse
import subprocess
import sys
import json
from audit_tables import Tables, caption
from audit_archive import main as reconstruct, failure_step
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
ASSETS_DIR = PROJECT_ROOT / "assets"
GENERATED_DIR = PROJECT_ROOT / "reports" / "generated"
DOCS_DATA_DIR = PROJECT_ROOT / "docs" / "data"


def load_all_results() -> list[dict[str, Any]]:
    """Load all official stage JSON summaries sorted by stage and run_id."""
    records: list[dict[str, Any]] = []
    if not RESULTS_DIR.exists():
        return records
    for path in sorted(RESULTS_DIR.glob("stage*/*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        data["_source_path"] = path.relative_to(PROJECT_ROOT).as_posix()
        data["method_label"] = caption(data["method_label"])
        data["numerical_failure_step"] = failure_step(data["eval_history"])
        if data["numerical_failure_step"] is not None:
            data["method_label"] += f" (numerical failure at update {data['numerical_failure_step']})"
            data["final_fourier"] = {"applicable":False, "reason":"nonfinite logits"}
            data["final_geometry"] = None
            data["sample_predictions"] = []
            data["stability"].update(final_test_acc=None, final_train_acc=None)
        for sample in data["sample_predictions"]:
            if data["config"]["task"]["name"].startswith("s5"):
                import re
                sample["prompt"] = re.sub(r"perm\[(\d+)\] o perm\[(\d+)\]", r"perm[\2] ∘ perm[\1]",sample["prompt"])
                sample["formatted"] = sample["prompt"] + f" | prediction {sample['prediction']}"
        records.append(data)
    return records


def _fmt_int(v: Any) -> str:
    return "DNF" if v is None else f"{int(v):,}"


def _fmt_sec(v: Any) -> str:
    return "DNF" if v is None else f"{float(v):.2f}s"


def _fmt_pct(v: Any) -> str:
    return "—" if v is None else f"{100.0 * float(v):.2f}%"


def build_runs_markdown_table(records: list[dict[str, Any]]) -> str:
    """Build a factual Markdown comparison table strictly from raw JSON records."""
    header = [
        "| Run ID | Stage | Track | Task | Method | Seed | T_tr99 | T_s95 | T_f99 | T_s99 | W_s95 / W_s99 | Collapse episodes | Min Post-99 | Final Test | ms/step |",
        "| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    rows = []
    for r in records:
        s = r["stability"]
        cfg = r["config"]
        task_str = f"{cfg['task']['name']} (p={cfg['task']['modulus']}, {int(round(100*cfg['task']['train_fraction']))}%)"
        w_str = f"{_fmt_sec(s['w_sustained_95'])} / {_fmt_sec(s['w_sustained_99'])}"
        rows.append(
            f"| `{r['run_id']}` | `{r['stage']}` | `{r['track']}` | {task_str} | {r['method_label']} | "
            f"`{cfg['train']['seed']}` | {_fmt_int(s['t_train_99'])} | {_fmt_int(s['t_sustained_95'])} | "
            f"{_fmt_int(s['t_first_99'])} | {_fmt_int(s['t_sustained_99'])} | {w_str} | "
            f"{_collapse_episodes(r)} | {_fmt_pct(s['post_cross_min_test_acc'])} | "
            f"{_fmt_pct(s['final_test_acc'])} | {r['ms_per_step']:.2f} |"
        )
    return "\n".join(header + rows)


def build_sample_outputs_markdown(record: dict[str, Any], limit: int = 6) -> str:
    """Render concrete held-out model inputs, predictions, and ground truth from JSON."""
    lines = [
        "| Input Prompt | Model Prediction | Ground Truth | Top-1 Prob | Match |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for row in record.get("sample_predictions", [])[:limit]:
        prob = row["top3"][0]["prob"] if row.get("top3") else 0.0
        lines.append(
            f"| `{row['prompt'].split(' = ')[0]}` | `{row['prediction']}` | `{row['ground_truth']}` | `{prob:.4f}` | {'OK' if row['correct'] else 'MISS'} |"
        )
    return "\n".join(lines)


def plot_stage1_diagnostics(records: list[dict[str, Any]]) -> None:
    """Generate transparent, non-occluded Stage 1 learning curve + mechanistic trajectory plot."""
    s1 = next((r for r in records if r["stage"] == "stage1"), None)
    if s1 is None:
        return
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    hist = s1["eval_history"]
    mech = s1.get("mech_history", [])
    s = s1["stability"]
    steps = [h["step"] for h in hist]
    tr_acc = [100.0 * h["train_acc"] for h in hist]
    te_acc = [100.0 * h["test_acc"] for h in hist]
    tr_loss = [max(h["train_loss_fp64"], 1e-18) for h in hist]
    te_loss = [max(h["test_loss_fp64"], 1e-18) for h in hist]

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.6), dpi=160)

    # Panel A: Full 0-102% accuracy curve + zoomed inset revealing exact 98.6%-99.8% ripples (Review #3 M4).
    ax = axes[0]
    ax.plot(steps, tr_acc, color="#2563eb", lw=1.7, label="Train Acc (%)")
    ax.plot(steps, te_acc, color="#10b981", lw=1.9, label="Held-Out Test Acc (%)")
    ax.axhline(99.0, color="#dc2626", ls="--", lw=1.0, alpha=0.75, label="99% Threshold")
    ax.axhline(95.0, color="#f59e0b", ls=":", lw=1.0, alpha=0.85, label="95% Threshold")
    if s["t_sustained_95"] is not None:
        ax.axvline(s["t_sustained_95"], color="#f59e0b", ls="-.", lw=0.9, alpha=0.7)
    if s["t_first_99"] is not None:
        ax.axvline(s["t_first_99"], color="#dc2626", ls="-.", lw=0.9, alpha=0.7)
    ax.axvline(s1["config"]["train"]["search_budget"], color="#64748b", ls=":", lw=1.0, alpha=0.7)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("A. Stage 1 Pilot Accuracy (Exploratory, seed=101)")
    ax.legend(fontsize=7.4, loc="upper left", bbox_to_anchor=(0.17, 0.87), framealpha=0.92)
    ax.grid(alpha=0.25)

    # Zoomed inset showing exact post-crossing 98.2-100.1% band transparently.
    ax_in = ax.inset_axes([0.30, 0.10, 0.66, 0.36])
    ax_in.plot(steps, te_acc, color="#10b981", lw=1.3)
    ax_in.axhline(99.0, color="#dc2626", ls="--", lw=0.9, alpha=0.8)
    ax_in.set_xlim(1400, 10000)
    ax_in.set_ylim(98.2, 100.1)
    ax_in.set_title("Zoom (98.2–100.1%): held-out accuracy", fontsize=7.2)
    ax_in.tick_params(labelsize=6.8)
    ax_in.grid(alpha=0.25)

    # Panel B: Float64 exact losses (log scale)
    ax = axes[1]
    ax.semilogy(steps, tr_loss, color="#2563eb", lw=1.8, label="Train Loss (fp64)")
    ax.semilogy(steps, te_loss, color="#10b981", lw=2.0, label="Test Loss (fp64)")
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("Cross-Entropy Loss (log scale)")
    ax.set_title("B. Loss evaluated on logits cast to float64")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel C: Learned Mechanistic Fourier Circuit Emergence (mech_history — fixes random-init conflation!)
    ax = axes[2]
    if mech:
        m_steps = [m["step"] for m in mech]
        fam_share = [100.0 * m["family_power_share"] for m in mech]
        k5_acc = [100.0 * m["prefixes"]["k5"]["restricted_test_acc"] for m in mech]
        k10_acc = [100.0 * m["prefixes"]["k10"]["restricted_test_acc"] for m in mech]
        k20_acc = [100.0 * m["prefixes"]["k20"]["restricted_test_acc"] for m in mech]
        ax.plot(m_steps, fam_share, color="#7c3aed", lw=2.2, label="(k,k) Addition Power Share (%)")
        ax.plot(m_steps, k20_acc, color="#059669", lw=1.9, label="Top-20 Restricted Test Acc (%)")
        ax.plot(m_steps, k10_acc, color="#0284c7", lw=1.6, ls="--", label="Top-10 Restricted Test Acc (%)")
        ax.plot(m_steps, k5_acc, color="#ea580c", lw=1.5, ls=":", label="Top-5 Restricted Test Acc (%)")
        ax.set_ylim(0, 106)
        ax.set_title(f"C. Fourier diagnostics (N_eff={s1['final_fourier']['family_n_eff']:.1f})")
        ax.legend(fontsize=7.4, loc="center right")
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("Percentage (%)")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "stage1_pilot_diagnostics.png", bbox_inches="tight")
    plt.close(fig)


def _collapse_episodes(record: dict[str, Any]) -> int:
    """Count distinct contiguous post-crossing <95% test-accuracy collapse episodes (Review #4 M6)."""
    s = record["stability"]
    if "collapse_episodes_after_99" in s:
        return int(s["collapse_episodes_after_99"])
    f99 = s.get("t_first_99")
    if f99 is None:
        return 0
    eps, in_ep = 0, False
    for h in record["eval_history"]:
        if h["step"] < f99:
            continue
        if h["test_acc"] < 0.95 and not in_ep:
            eps += 1
            in_ep = True
        elif h["test_acc"] >= 0.95:
            in_ep = False
    return eps


def build_side_by_side_samples_markdown(records: list[dict[str, Any]], limit: int = 5) -> str:
    """Compare concrete held-out predictions across Locked Cand B, Runner-Up C-Muon, SOAP, and Random-Label control."""
    by_id = {r["run_id"]: r for r in records}
    cand_b = by_id.get("S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip_s101") or by_id.get(
        "S3-01_candB_cmuon_pe5_lr0.06_wd0.50_noclip_s101"
    )
    cand_a = by_id.get("S3-01_candA_go_muon_pe5_lr0.04_wd0.25_clip4_s101") or by_id.get(
        "S1-01_candA_go_muon_pe5_rowclip_s101"
    )
    base = by_id.get("S3-00_base_soap_lr3e-3_wd3.0_s101") or by_id.get("S2-02_muon_pe5_lr0.04_wd0.2_alr4e-3_s101")
    ctrl = by_id.get("S2-01_ctrl_random_label_candA_s101")
    if not (cand_b and cand_a and base and ctrl):
        return build_sample_outputs_markdown(cand_a or records[0], limit=limit)
    lines = [
        "| Operands | Addition target | B · AngularMuown | A · Go-MUON + clip | SOAP | Random-label prediction vs its target |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for i in range(min(limit, len(cand_b["sample_predictions"]))):
        b_row = cand_b["sample_predictions"][i]
        a_row = cand_a["sample_predictions"][i]
        s_row = base["sample_predictions"][i]
        r_row = ctrl["sample_predictions"][i]
        lines.append(
            f"| `{b_row['prompt'].split(' = ')[0]}` | `{b_row['ground_truth']}` | "
            f"`{b_row['prediction']}` (`{b_row['top3'][0]['prob']:.3f}`, {'OK' if b_row['correct'] else 'MISS'}) | "
            f"`{a_row['prediction']}` (`{a_row['top3'][0]['prob']:.3f}`, {'OK' if a_row['correct'] else 'MISS'}) | "
            f"`{s_row['prediction']}` (`{s_row['top3'][0]['prob']:.3f}`, {'OK' if s_row['correct'] else 'MISS'}) | "
            f"`{r_row['prediction']}` vs `{r_row['ground_truth']}` (`{r_row['top3'][0]['prob']:.3f}`, {'OK' if r_row['correct'] else 'MISS'}) |"
        )
    return "\n".join(lines)


def plot_stage2_comparison(records: list[dict[str, Any]]) -> None:
    """Generate clean 3-panel Stage 2 figure fixing Review #4 C1 (unmixed Pareto) & M4 (zero collisions)."""
    s12 = [r for r in records if r["stage"] in ("stage1", "stage2")]
    if len(s12) < 5:
        return
    by_id = {r["run_id"]: r for r in s12}
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.1), dpi=160)

    # Panel A: Full 0-15,000 trajectories with paired Go-MUON SVD log1p & end-of-run markers (Review #4 M4).
    ax = axes[0]
    curve_specs = [
        ("S1-01_candA_go_muon_pe5_rowclip_s101", "Cand A: Go-MUON PE5 + RowClip", "#7c3aed", "-", 2.0),
        ("S2-02_go_muon_svd_noclip_lr0.08_wd0.25_log1p_s101", "Go-MUON SVD + log1p-CE", "#9333ea", ":", 1.6),
        ("S2-02_go_muon_svd_noclip_lr0.08_wd0.25_stockce_s101", "Go-MUON SVD + stock CE", "#c026d3", "--", 1.5),
        ("S2-02_muon_pe5_lr0.04_wd0.2_alr4e-3_s101", "Muon PE5 + log1p-CE", "#059669", "-", 2.0),
        ("S2-02_muon_pe5_lr0.04_wd0.2_alr4e-3_stockce_s101", "Muon PE5 + stock CE (12 ep.)", "#dc2626", ":", 1.4),
        ("S2-02_adamw_rowclip_c4.0_lr3e-3_wd3.0_s101", "AdamW + RowClip c=4.0", "#2563eb", "-", 1.8),
        ("S2-02_adamw_lr3e-3_wd3.0_s101", "Goldilocks AdamW (wd=3)", "#0284c7", "--", 1.5),
        ("S2-02_soap_lr3e-3_wd0.5_s101", "SOAP (lr=3e-3, wd=0.5)", "#d97706", "-.", 1.5),
        ("S2-01_ctrl_random_label_candA_s101", "Random-Label Control", "#64748b", ":", 1.4),
    ]
    for rid, lbl, col, ls, lw in curve_specs:
        if rid not in by_id:
            continue
        hist = by_id[rid]["eval_history"]
        xs = [h["step"] for h in hist]
        ys = [100.0 * h["test_acc"] for h in hist]
        ax.plot(xs, ys, color=col, ls=ls, lw=lw, label=lbl)
        ax.scatter(xs[-1], ys[-1], color=col, s=22, zorder=5)
    ax.axhline(99.0, color="#111827", ls="--", lw=0.8, alpha=0.5)
    ax.set_xlim(0, 15400)
    ax.set_ylim(0, 103)
    ax.set_xlabel("Optimization Step (dot = run termination)")
    ax.set_ylabel("Held-Out Test Accuracy (%)")
    ax.set_title("A. Stage 1–2 Held-Out Trajectories (Nanda 1L, s101)")
    ax.legend(fontsize=6.5, loc="lower right", framealpha=0.94)
    ax.grid(alpha=0.25)

    # Panel B: STRICTLY Verified T_sustained_99 vs W_sustained_99 ONLY (Review #4 C1: zero threshold mixing!).
    ax = axes[1]
    verified99 = [r for r in s12 if r["stability"]["t_sustained_99"] is not None]
    # Data-coordinate label positions + leader lines guarantee zero collisions at any DPI.
    labels_b = {
        "S2-02_go_muon_svd_noclip_lr0.08_wd0.25_stockce_s101": ("Go-MUON SVD+stock", (220, 102)),
        "S2-02_muon_pe5_lr0.04_wd0.2_alr4e-3_fp64ce_s101": ("Muon PE5+fp64", (420, 16)),
        "S2-02_muon_pe5_lr0.04_wd0.2_alr4e-3_s101": ("Muon PE5+log1p", (1520, 122)),
        "S2-02_adamw_rowclip_c4.0_lr3e-3_wd3.0_s101": ("AdamW+RowClip", (2050, 5)),
        "S2-02_lean5_lr0.04_wd0.2_alr4e-3_s101": ("Lean5", (3450, 112)),
        "S2-02_adamw_lr3e-3_wd3.0_s101": ("AdamW (wd=3)", (3650, 28)),
        "S2-02_soap_lr3e-3_wd0.5_s101": ("SOAP", (4650, 358)),
        "S2-02_gradnorm_adamw_lr3e-3_wd3.0_s101": ("GradNorm", (4950, 96)),
        "S2-02_muon_ns5_lr0.02_wd0.1_alr1e-3_s101": ("Muon NS5 (Janati)", (4650, 192)),
    }
    for r in verified99:
        s = r["stability"]
        x_step = s["t_sustained_99"]
        y_wall = s["w_sustained_99"]
        is_stock = r["config"]["loss"]["name"] == "stock_ce"
        col = "#c026d3" if is_stock else "#059669"
        mk = "D" if is_stock else "o"
        ax.scatter(x_step, y_wall, s=72, marker=mk, color=col, edgecolors="#111827", linewidths=0.8, zorder=4)
        lbl, (tx, ty) = labels_b.get(r["run_id"], (r["run_id"][:14], (x_step + 150, y_wall + 12)))
        ax.annotate(
            lbl,
            (x_step, y_wall),
            xytext=(tx, ty),
            textcoords="data",
            fontsize=6.9,
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.65, shrinkA=1, shrinkB=4),
        )
    ax.scatter([], [], marker="o", color="#059669", edgecolors="#111827", label="Verified T_sustained_99 (log1p/fp64-CE)")
    ax.scatter([], [], marker="D", color="#c026d3", edgecolors="#111827", label="Verified T_s99 (stock CE)")
    # Transparent callout for T_s99=DNF fast-95% Go-MUON runs (never mixed on the T_s99 axes!).
    dnf_lines = ["T_s99=DNF (T_s95 only):"]
    for rid, tag in [
        ("S2-02_go_muon_svd_noclip_lr0.08_wd0.25_log1p_s101", "Go-MUON SVD+log1p"),
        ("S2-02_go_muon_pe5_noclip_lr0.08_wd0.25_s101", "Go-MUON PE5 noclip"),
        ("S1-01_candA_go_muon_pe5_rowclip_s101", "Cand A (PE5+Clip)"),
    ]:
        if rid in by_id:
            st = by_id[rid]["stability"]
            dnf_lines.append(f"  {tag}: s95={st['t_sustained_95']} ({st['w_sustained_95']:.1f}s)")
    ax.text(
        0.03,
        0.56,
        "\n".join(dnf_lines),
        transform=ax.transAxes,
        fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.95),
    )
    ax.set_xlim(0, 7200)
    ax.set_ylim(0, 395)
    ax.set_xlabel("Verified T_sustained_99 (Steps)")
    ax.set_ylabel("GPU Wall-Clock W_sustained_99 (s, RTX 5070)")
    ax.set_title("B. Qualifying runs, steps and recorded time")
    ax.legend(fontsize=6.8, loc="upper left", framealpha=0.94)
    ax.grid(alpha=0.25)

    # Panel C: Universal Circuit Dichotomy with unique non-overlapping data-coordinate labels & leader lines.
    ax = axes[2]
    mech_runs = [r for r in s12 if r["stability"]["final_test_acc"] >= 0.90 and r.get("final_fourier", {}).get("applicable")]
    labels_c = {
        "S2-02_adamw_lr3e-3_wd3.0_s101": ("AdamW (wd3)", (11.5, 103.5)),
        "S2-02_adamw_rowclip_c4.0_lr3e-3_wd3.0_s101": ("AdamW+Clip (wd3)", (11.5, 98.5)),
        "S2-02_adamw_rowclip_c4.0_lr3e-3_wd1.0_s101": ("AdamW+Clip (wd1)", (11.5, 93.5)),
        "S2-02_soap_lr3e-3_wd0.5_s101": ("SOAP", (11.5, 88.5)),
        "S2-02_gradnorm_adamw_lr3e-3_wd3.0_s101": ("GradNorm", (11.5, 83.5)),
        "S2-02_adamw_lr3e-3_wd5.0_s101": ("AdamW (wd5)", (11.5, 78.5)),
        "S2-02_lion_rowclip_c2.0_lr1e-3_wd0.0_s101": ("Lion+Clip (c2)", (11.5, 73.5)),
        "S2-02_lion_rowclip_c4.0_lr1e-3_wd0.1_s101": ("Lion+Clip (c4)", (11.5, 68.5)),
        "S2-02_lion_noclip_lr3e-4_wd1.0_s101": ("Lion (noclip)", (11.5, 63.5)),
        "S2-02_muon_pe5_lr0.04_wd0.2_alr4e-3_stockce_s101": ("Muon+stock CE", (23.0, 69.5)),
        "S2-02_muon_ns5_lr0.02_wd0.1_alr1e-3_s101": ("Muon NS5", (44.0, 74.0)),
        "S2-02_muon_pe5_lr0.04_wd0.2_alr4e-3_s101": ("Muon+log1p", (31.5, 58.0)),
        "S2-02_muon_pe5_lr0.04_wd0.2_alr4e-3_fp64ce_s101": ("Muon+fp64", (31.5, 51.5)),
        "S2-02_lean5_lr0.04_wd0.2_alr4e-3_s101": ("Lean5", (38.0, 44.5)),
        "S1-01_candA_go_muon_pe5_rowclip_s101": ("Cand A (Clip)", (36.0, 39.0)),
        "S2-02_go_muon_pe5_noclip_lr0.08_wd0.25_s101": ("Go-MUON PE5", (36.0, 33.5)),
        "S2-02_go_muon_svd_noclip_lr0.08_wd0.25_log1p_s101": ("Go-MUON SVD", (36.0, 28.0)),
        "S2-02_go_muon_svd_noclip_lr0.08_wd0.25_stockce_s101": ("Go-MUON+stock CE", (36.5, 13.5)),
    }
    for r in mech_runs:
        f = r["final_fourier"]
        neff = f["family_n_eff"]
        fam = 100.0 * f["family_power_share"]
        opt_name = r["config"]["optimizer"]["name"]
        is_spec = opt_name in ("muon", "lean5", "go_muon", "normuon", "angular_muown", "c_muon")
        is_stock = r["config"]["loss"]["name"] == "stock_ce"
        col = "#7c3aed" if is_spec else "#2563eb"
        if is_stock:
            ax.scatter(neff, fam, s=82, facecolors="none", edgecolors="#dc2626", linewidths=1.8, marker="o", zorder=5)
        else:
            ax.scatter(neff, fam, s=68, color=col, edgecolors="#111827", linewidths=0.7, zorder=4)
        lbl, (tx, ty) = labels_c.get(r["run_id"], (opt_name, (neff + 2.0, fam + 2.0)))
        ax.annotate(
            lbl,
            (neff, fam),
            xytext=(tx, ty),
            textcoords="data",
            fontsize=6.4,
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.6, shrinkA=1, shrinkB=4),
        )
    ax.scatter([], [], color="#2563eb", edgecolors="#111827", label="AdamW / Lion / SOAP / GradNorm (Sparse)")
    ax.scatter([], [], color="#7c3aed", edgecolors="#111827", label="Muon / Lean5 / Go-MUON (log1p/fp64, Dense)")
    ax.scatter([], [], facecolors="none", edgecolors="#dc2626", linewidths=1.8, label="Stock fp32 CE control")
    ax.set_xlim(0, 62)
    ax.set_ylim(0, 108)
    ax.set_xlabel("Effective Fourier Mode Count N_eff (out of 56 pairs)")
    ax.set_ylabel("Uncentered (k,k) Power Share (%)")
    ax.set_title("C. Final uncentered Fourier diagnostics")
    ax.legend(fontsize=6.6, loc="lower left", framealpha=0.94)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "stage2_baselines_comparison.png", bbox_inches="tight")
    plt.close(fig)


# Exact 3-seed {101, 102, 103} selection-gate groups (strictly disjoint from confirmation seeds {0..19}).
STAGE3_3SEED_GROUPS: list[tuple[str, str, list[str]]] = [
    (
        "Locked Cand B: AngularMuown (PE5, lr=0.10, wd=0.50, no-clip)",
        "Candidate B",
        [
            "S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip_s101",
            "S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip_s102",
            "S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip_s103",
        ],
    ),
    (
        "CandB-Pool: AngularMuown (PE5, lr=0.10, wd=0.35, no-clip)",
        "CandB Pool",
        [
            "S3-04_candB_angmuown_pe5_lr0.10_wd0.35_noclip_s101",
            "S3-05_candB_angmuown_pe5_lr0.10_wd0.35_noclip_s102",
            "S3-05_candB_angmuown_pe5_lr0.10_wd0.35_noclip_s103",
        ],
    ),
    (
        "CandB-Pool #2: Unscaled C-Muon (PE5, lr=0.06, wd=0.50, no-clip)",
        "CandB Pool",
        [
            "S3-01_candB_cmuon_pe5_lr0.06_wd0.50_noclip_s101",
            "S3-03_candB_cmuon_pe5_lr0.06_wd0.50_noclip_s102",
            "S3-03_candB_cmuon_pe5_lr0.06_wd0.50_noclip_s103",
        ],
    ),
    (
        "CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.50, no-clip)",
        "CandB Pool",
        [
            "S3-04_candB_angmuown_pe5_lr0.06_wd0.50_noclip_s101",
            "S3-04_candB_angmuown_pe5_lr0.06_wd0.50_noclip_s102",
            "S3-04_candB_angmuown_pe5_lr0.06_wd0.50_noclip_s103",
        ],
    ),
    (
        "CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.25, no-clip)",
        "CandB Pool",
        [
            "S3-01_candB_angmuown_pe5_lr0.06_wd0.25_noclip_s101",
            "S3-03_candB_angmuown_pe5_lr0.06_wd0.25_noclip_s102",
            "S3-03_candB_angmuown_pe5_lr0.06_wd0.25_noclip_s103",
        ],
    ),
    (
        "CandB-Pool: Unscaled C-Muon (PE5, lr=0.06, wd=0.25, no-clip)",
        "CandB Pool",
        [
            "S3-01_candB_cmuon_pe5_lr0.06_wd0.25_noclip_s101",
            "S3-03_candB_cmuon_pe5_lr0.06_wd0.25_noclip_s102",
            "S3-03_candB_cmuon_pe5_lr0.06_wd0.25_noclip_s103",
        ],
    ),
    (
        "CandB-Pool: Unscaled C-Muon (PE5, lr=0.06, wd=0.25) + RowClip c=4",
        "CandB Pool",
        [
            "S3-01_candB_cmuon_pe5_lr0.06_wd0.25_clip4_s101",
            "S3-03_candB_cmuon_pe5_lr0.06_wd0.25_clip4_s102",
            "S3-03_candB_cmuon_pe5_lr0.06_wd0.25_clip4_s103",
        ],
    ),
    (
        "CandB-Pool: Unscaled C-Muon (PE5, lr=0.06, wd=0.50) + RowClip c=4",
        "CandB Pool",
        [
            "S3-01_candB_cmuon_pe5_lr0.06_wd0.50_clip4_s101",
            "S3-04_candB_cmuon_pe5_lr0.06_wd0.50_clip4_s102",
            "S3-04_candB_cmuon_pe5_lr0.06_wd0.50_clip4_s103",
        ],
    ),
    (
        "Selected baseline: Muon (PE5, lr=0.10, wd=0.50, no-clip)",
        "Baseline",
        [
            "S3-04_ctrl_muon_pe5_lr0.10_wd0.50_noclip_s101",
            "S3-05_base_muon_pe5_lr0.10_wd0.50_noclip_s102",
            "S3-05_base_muon_pe5_lr0.10_wd0.50_noclip_s103",
        ],
    ),
    (
        "Baseline: SOAP (lr=3e-3, wd=3.0, aux_wd=3.0)",
        "Baseline",
        [
            "S3-00_base_soap_lr3e-3_wd3.0_s101",
            "S3-03_base_soap_lr3e-3_wd3.0_s102",
            "S3-03_base_soap_lr3e-3_wd3.0_s103",
        ],
    ),
    (
        "Locked Cand A: Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip c=4",
        "Candidate A",
        [
            "S3-01_candA_go_muon_pe5_lr0.04_wd0.25_clip4_s101",
            "S3-03_candA_go_muon_pe5_lr0.04_wd0.25_clip4_s102",
            "S3-03_candA_go_muon_pe5_lr0.04_wd0.25_clip4_s103",
        ],
    ),
    (
        "Baseline: Muon (PE5, lr=0.06, wd=0.50, no-clip)",
        "Baseline",
        [
            "S3-01_candB_muon_pe5_lr0.06_wd0.50_noclip_s101",
            "S3-04_base_muon_pe5_lr0.06_wd0.50_noclip_s102",
            "S3-04_base_muon_pe5_lr0.06_wd0.50_noclip_s103",
        ],
    ),
    (
        "Baseline: Muon (PE5, lr=0.06, wd=0.25, no-clip)",
        "Baseline",
        [
            "S3-01_candB_muon_pe5_lr0.06_wd0.25_noclip_s101",
            "S3-03_candB_muon_pe5_lr0.06_wd0.25_noclip_s102",
            "S3-03_candB_muon_pe5_lr0.06_wd0.25_noclip_s103",
        ],
    ),
    (
        "CandA Alt: Go-MUON (PE5, K=4, lr=0.04, wd=0.20, no-clip)",
        "CandA Alt",
        [
            "S3-01_candA_go_muon_pe5_lr0.04_wd0.20_noclip_s101",
            "S3-03_candA_go_muon_pe5_lr0.04_wd0.20_noclip_s102",
            "S3-03_candA_go_muon_pe5_lr0.04_wd0.20_noclip_s103",
        ],
    ),
    (
        "Parity Ctrl: Muon (PE5, lr=0.04, wd=0.2) + log1p-CE",
        "Control",
        [
            "S2-02_muon_pe5_lr0.04_wd0.2_alr4e-3_s101",
            "S3-03_muon_pe5_lr0.04_wd0.2_log1p_s102",
            "S3-03_muon_pe5_lr0.04_wd0.2_log1p_s103",
        ],
    ),
    (
        "Parity Ctrl: Muon (PE5, lr=0.04, wd=0.2) + exact fp64-CE",
        "Control",
        [
            "S2-02_muon_pe5_lr0.04_wd0.2_alr4e-3_fp64ce_s101",
            "S3-03_muon_pe5_lr0.04_wd0.2_fp64ce_s102",
            "S3-03_muon_pe5_lr0.04_wd0.2_fp64ce_s103",
        ],
    ),
    (
        "Baseline: AdamW + RowClip (c=4.0, lr=3e-3, wd=2.0)",
        "Baseline",
        [
            "S3-04_base_adamw_rowclip_c4_lr3e-3_wd2.0_s101",
            "S3-04_base_adamw_rowclip_c4_lr3e-3_wd2.0_s102",
            "S3-04_base_adamw_rowclip_c4_lr3e-3_wd2.0_s103",
        ],
    ),
    (
        "Baseline: AdamW (lr=3e-3, wd=2.0)",
        "Baseline",
        [
            "S3-04_base_adamw_lr3e-3_wd2.0_s101",
            "S3-04_base_adamw_lr3e-3_wd2.0_s102",
            "S3-04_base_adamw_lr3e-3_wd2.0_s103",
        ],
    ),
    (
        "Baseline: AdamW + RowClip (c=4.0, lr=3e-3, wd=3.0)",
        "Baseline",
        [
            "S2-02_adamw_rowclip_c4.0_lr3e-3_wd3.0_s101",
            "S3-03_adamw_rowclip_c4.0_lr3e-3_wd3.0_s102",
            "S3-03_adamw_rowclip_c4.0_lr3e-3_wd3.0_s103",
        ],
    ),
    (
        "Baseline: AdamW (lr=3e-3, wd=3.0)",
        "Baseline",
        [
            "S2-02_adamw_lr3e-3_wd3.0_s101",
            "S3-03_adamw_lr3e-3_wd3.0_s102",
            "S3-03_adamw_lr3e-3_wd3.0_s103",
        ],
    ),
]


def _stage3_group_stats(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute exact 3-seed {101, 102, 103} selection-gate statistics strictly from raw JSON."""
    by_id = {r["run_id"]: r for r in records}
    out: list[dict[str, Any]] = []
    for label, role, rids in STAGE3_3SEED_GROUPS:
        runs = [by_id[rid] for rid in rids if rid in by_id]
        if len(runs) != 3:
            continue
        t99s = [r["stability"]["t_sustained_99"] for r in runs]
        w99s = [r["stability"]["w_sustained_99"] for r in runs]
        cols = [r["stability"]["collapse_count_after_99"] for r in runs]
        # Preregistered §5 ranking: DNF ranked as search_budget + 1 = 10,001
        t99_rank = [t if t is not None else 10_001 for t in t99s]
        med_t = float(np.median(t99_rank))
        med_t_str = f"{int(round(med_t)):,}" if med_t <= 10_000 else "DNF"
        finite_t = [t for t in t99s if t is not None]
        mean_t_str = f"{np.mean(finite_t):,.1f}" if len(finite_t) == 3 else "DNF"
        w99_rank = [w if w is not None else 1e9 for w in w99s]
        med_w = float(np.median(w99_rank))
        med_w_str = f"{med_w:.2f} s" if med_w < 1e8 else "DNF"
        col_seeds = sum(1 for c in cols if c > 0)
        neffs = [r["final_fourier"]["family_n_eff"] for r in runs]
        cfams = [100.0 * r["final_fourier"].get("centered_family_power_share", r["final_fourier"]["family_power_share"]) for r in runs]
        out.append(
            {
                "label": label,
                "role": role,
                "runs": runs,
                "t99s": t99s,
                "w99s": w99s,
                "cols": cols,
                "col_seeds": col_seeds,
                "med_t": med_t,
                "med_t_str": med_t_str,
                "mean_t_str": mean_t_str,
                "med_w": med_w,
                "med_w_str": med_w_str,
                "med_neff": float(np.median(neffs)),
                "med_cfam": float(np.median(cfams)),
            }
        )
    # Deterministic preregistration §5 sort: median T_s99 -> collapsed seeds -> mean T_s99 -> median W_s99.
    out.sort(key=lambda d: (d["med_t"], d["col_seeds"], float(np.mean([t if t is not None else 10_001 for t in d["t99s"]])), d["med_w"]))
    return out


def _stage3_origin_badge(label: str, role: str) -> str:
    """Return explicit Ours vs Prior-Work provenance badge for every Stage 3 group."""
    if role == "Candidate B":
        return "**Ours** (`Cand B`: AngularMuown+PE5+log1p)"
    if role == "Candidate A":
        return "**Ours** (`Cand A`: Go-MUON+PE5+Clip+log1p)"
    if role == "CandA Alt":
        return "**Ours** (`Cand A` no-clip alt: Go-MUON+PE5)"
    if role == "CandB Pool":
        if "C-Muon" in label:
            return "**Ours** (`Cand B` pool: Unscaled C-Muon+PE5)"
        return "**Ours** (`Cand B` pool: AngularMuown+PE5)"
    if role == "Control":
        return "Control (Prior: Muon parity)"
    if "SOAP" in label:
        return "Prior (`Vyas 2024`)"
    if "Muon" in label:
        return "Prior (`Jordan 2024 / Janati 2026`)"
    if "AdamW + RowClip" in label:
        return "Prior (`AdamW + Volchkov & Rivlin 2026`)"
    if "AdamW" in label:
        return "Prior (`Loshchilov 2019 / Nanda 2023`)"
    return f"Prior (`{role}`)"


def build_stage3_3seed_table(records: list[dict[str, Any]]) -> str:
    """Build auto-generated 3-seed {101, 102, 103} deterministic selection-gate Markdown table."""
    stats = _stage3_group_stats(records)
    if not stats:
        return ""
    lines = [
        "| Rank | Origin | Method (`log1p`-CE unless noted; Nanda 1L `p=113` 30%, `10k+5k`) | `s101 / s102 / s103` `T_s99` | Median `T_s99` | Mean `T_s99` | Median `W_s99` | Collapsed Seeds | Median `N_eff` / `cfam` |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rank, d in enumerate(stats, 1):
        per_seed = " / ".join(f"{t:,}" if t is not None else "DNF" for t in d["t99s"])
        origin = _stage3_origin_badge(d["label"], d["role"])
        lines.append(
            f"| {rank} | {origin} | {d['label']} | `{per_seed}` | **{d['med_t_str']}** | {d['mean_t_str']} | **{d['med_w_str']}** | `{d['col_seeds']}/3` | `{d['med_neff']:.1f}` / `{d['med_cfam']:.1f}%` |"
        )
    return "\n".join(lines)


def plot_stage3_selection_gate(records: list[dict[str, Any]]) -> None:
    """Generate clean 3-panel Stage 3 publication figure resolving all Review #5 M1 graph-crime checks."""
    stats = _stage3_group_stats(records)
    by_id = {r["run_id"]: r for r in records}
    diag_st = by_id.get("S3-00_diag_go_muon_svd_stockce_centered_s101")
    diag_lg = by_id.get("S3-04_diag_go_muon_svd_log1p_centered_s101")
    if len(stats) < 10 or diag_st is None:
        return
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18.6, 5.6), dpi=160)

    # Panel A: Dynamically sorted from _stage3_group_stats() (zero hardcoded ordering mismatch; Review #5 M1).
    ax = axes[0]
    short_map = {
        "Locked Cand B: AngularMuown (PE5, lr=0.10, wd=0.50, no-clip)": ("Locked Cand B: AngularMuown (0.10/0.50)", "#059669"),
        "CandB-Pool: AngularMuown (PE5, lr=0.10, wd=0.35, no-clip)": ("AngularMuown (lr=0.10, wd=0.35)", "#0d9488"),
        "CandB-Pool #2: Unscaled C-Muon (PE5, lr=0.06, wd=0.50, no-clip)": ("CandB #2: C-Muon (lr=0.06, wd=0.50)", "#10b981"),
        "CandB-Pool: AngularMuown (PE5, lr=0.06, wd=0.50, no-clip)": ("AngularMuown (lr=0.06, wd=0.50)", "#14b8a6"),
        "CandB-Pool: Unscaled C-Muon (PE5, lr=0.06, wd=0.50) + RowClip c=4": ("C-Muon (wd=0.50) + RowClip c=4", "#34d399"),
        "Selected baseline: Muon (PE5, lr=0.10, wd=0.50, no-clip)": ("Selected Muon (0.10/0.50)", "#2563eb"),
        "Baseline: SOAP (lr=3e-3, wd=3.0, aux_wd=3.0)": ("Baseline: SOAP (lr=3e-3, wd=3.0)", "#d97706"),
        "Locked Cand A: Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip c=4": ("Locked Cand A: Go-MUON+Clip", "#7c3aed"),
        "Baseline: Muon (PE5, lr=0.06, wd=0.50, no-clip)": ("Baseline: Muon (lr=0.06, wd=0.50)", "#60a5fa"),
        "Parity Ctrl: Muon (PE5, lr=0.04, wd=0.2) + exact fp64-CE": ("Parity: Muon + exact fp64-CE", "#94a3b8"),
        "Parity Ctrl: Muon (PE5, lr=0.04, wd=0.2) + log1p-CE": ("Parity: Muon + log1p-CE", "#64748b"),
        "Baseline: AdamW + RowClip (c=4.0, lr=3e-3, wd=2.0)": ("Baseline: AdamW+Clip (wd=2.0)", "#f97316"),
    }
    panel_a_groups = [d for d in stats if d["label"] in short_map]
    seed_markers = [("o", "s101"), ("^", "s102"), ("s", "s103")]
    y_pos = np.arange(len(panel_a_groups))[::-1]
    for y, d in zip(y_pos, panel_a_groups):
        sname, col = short_map[d["label"]]
        ax.barh(y, d["med_t"], height=0.60, color=col, alpha=0.84, edgecolor="#111827", linewidth=0.7)
        for s_idx, tval in enumerate(d["t99s"]):
            if tval is not None:
                ax.scatter(tval, y + (s_idx - 1) * 0.14, s=24, marker=seed_markers[s_idx][0], color="#111827", zorder=5)
        ax.text(max(d["t99s"]) + 75, y, f"med {int(d['med_t']):,} ({d['med_w']:.1f}s)", va="center", fontsize=6.6)
    for mk, slbl in seed_markers:
        ax.scatter([], [], s=24, marker=mk, color="#111827", label=slbl)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([short_map[d["label"]][0] for d in panel_a_groups], fontsize=7.0)
    ax.set_xlim(0, 5050)
    ax.set_xlabel("Verified T_sustained_99 (Steps; selected groups)")
    ax.set_title("A. 3-Seed Selection Gate (Nanda 1L, Dynamically Sorted)")
    ax.legend(title="Seed", fontsize=6.5, title_fontsize=6.6, loc="upper right", framealpha=0.95)
    ax.grid(axis="x", alpha=0.25)

    # Panel B: 3-Seed Medians + All Individual Seed Points, Y-axis STRICTLY 0..109% (Review #5 M1).
    ax = axes[1]
    panel_b_specs = [
        ("Baseline: AdamW + RowClip (c=4.0, lr=3e-3, wd=2.0)", "AdamW+Clip (wd=2.0)", "#f97316", "v", (16, 103)),
        ("Locked Cand B: AngularMuown (PE5, lr=0.10, wd=0.50, no-clip)", "Cand B: AngularMuown", "#059669", "^", (16, 95)),
        ("CandB-Pool #2: Unscaled C-Muon (PE5, lr=0.06, wd=0.50, no-clip)", "C-Muon (wd=0.50)", "#10b981", "s", (16, 87)),
        ("Baseline: SOAP (lr=3e-3, wd=3.0, aux_wd=3.0)", "SOAP (wd=3.0)", "#d97706", "o", (16, 79)),
        ("Baseline: Muon (PE5, lr=0.06, wd=0.25, no-clip)", "Muon (lr=0.06, wd=0.25)", "#2563eb", "o", (24, 68)),
        ("Locked Cand A: Go-MUON (PE5, K=4, lr=0.04, wd=0.25) + RowClip c=4", "Cand A: Go-MUON+Clip", "#7c3aed", "D", (22, 54)),
        ("Selected baseline: Muon (PE5, lr=0.10, wd=0.50, no-clip)", "Muon (lr=0.10, wd=0.50)", "#3b82f6", "o", (22, 24)),
    ]
    stat_by_lbl = {d["label"]: d for d in stats}
    for full_lbl, short_lbl, col, mk, (tx, ty) in panel_b_specs:
        d = stat_by_lbl.get(full_lbl)
        if not d:
            continue
        # Plot individual 3-seed points lightly + bold 3-seed median marker
        for r_s in d["runs"]:
            ne_s = r_s["final_fourier"]["family_n_eff"]
            cf_s = 100.0 * r_s["final_fourier"].get("centered_family_power_share", r_s["final_fourier"]["family_power_share"])
            ax.scatter(ne_s, cf_s, s=22, marker=mk, color=col, alpha=0.35, zorder=3)
        ax.scatter(d["med_neff"], d["med_cfam"], s=82, marker=mk, color=col, edgecolors="#111827", linewidths=0.85, zorder=5)
        ax.annotate(
            short_lbl,
            (d["med_neff"], d["med_cfam"]),
            xytext=(tx, ty),
            textcoords="data",
            fontsize=6.6,
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.6, shrinkA=1, shrinkB=4),
        )
    # Also show single-seed stock_ce centered control for direct contrast
    f_st = diag_st["final_fourier"]
    ax.scatter(f_st["family_n_eff"], 100.0 * f_st["centered_family_power_share"], s=74, marker="X", color="#dc2626", edgecolors="#111827", zorder=5)
    ax.annotate(
        "Go-MUON+stock CE (centered)",
        (f_st["family_n_eff"], 100.0 * f_st["centered_family_power_share"]),
        xytext=(15, 38),
        textcoords="data",
        fontsize=6.5,
        arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.6, shrinkA=1, shrinkB=4),
    )
    ax.set_xlim(0, 62)
    ax.set_ylim(0, 109)
    ax.set_xlabel("Effective Fourier Mode Count N_eff (out of 56; faint = seeds)")
    ax.set_ylabel("Class-Centered (k,k) Power Share (%)")
    ax.set_title("B. Final Fourier concentration on selected runs")
    ax.grid(alpha=0.25)

    # Panel C: Exact Hyperparameter-Paired Go-MUON SVD (lr=0.08, wd=0.25, no-clip) stock CE vs log1p-CE (0..10k)!
    ax = axes[2]
    mh_st = diag_st["mech_history"]
    xs_st = [m["step"] for m in mh_st]
    ax.plot(xs_st, [100.0 * m["common_mode_power_share"] for m in mh_st], color="#dc2626", lw=2.2, label="Common-Mode Drift (Go-MUON SVD + stock CE)")
    ax.plot(xs_st, [100.0 * m["centered_family_power_share"] for m in mh_st], color="#2563eb", lw=1.9, ls="--", label="Class-Centered (k,k) Share (stock CE)")
    ax.plot(xs_st, [100.0 * m["family_power_share"] for m in mh_st], color="#ea580c", lw=1.8, ls=":", label="Naive Uncentered (k,k) Share (stock CE)")
    if diag_lg is not None:
        mh_lg = diag_lg["mech_history"]
        xs_lg = [m["step"] for m in mh_lg]
        ys_lg = [100.0 * m.get("common_mode_power_share", 0.0) for m in mh_lg]
        lg_fin = 100.0 * diag_lg["final_fourier"].get("common_mode_power_share", 0.0)
        ax.plot(xs_lg, ys_lg, color="#7c3aed", lw=2.2, label=f"Paired Go-MUON SVD + log1p-CE ({lg_fin:.2f}%)")
        ax.scatter(xs_lg[-1], ys_lg[-1], color="#7c3aed", s=24, zorder=5)
    cand_b_s101 = by_id.get("S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip_s101")
    if cand_b_s101:
        mh_cb = cand_b_s101["mech_history"]
        xs_cb = [m["step"] for m in mh_cb]
        ys_cb = [100.0 * m.get("common_mode_power_share", 0.0) for m in mh_cb]
        cb_fin = 100.0 * cand_b_s101["final_fourier"].get("common_mode_power_share", 0.0)
        ax.plot(xs_cb, ys_cb, color="#059669", lw=1.8, ls="-.", label=f"Locked Cand B + log1p-CE ({cb_fin:.3f}%)")
        ax.scatter(xs_cb[-1], ys_cb[-1], color="#059669", s=24, zorder=5)
    ax.set_xlim(0, 10300)
    ax.set_ylim(-3, 104)
    ax.set_xlabel("Optimization Step (dot = last diagnostic)")
    ax.set_ylabel("Share of Non-DC Logit Power (%)")
    ax.set_title("C. Class-independent power on seed 101")
    ax.legend(fontsize=6.2, loc=(0.20, 0.56), framealpha=0.95)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "stage3_selection_gate.png", bbox_inches="tight")
    plt.close(fig)


def plot_stage4_generalization_controls(records: list[dict[str, Any]]) -> None:
    """Generate clean 3-panel Stage 4 figure: Track 1A cross-task generalization, Pareto frontier, & Track 2 audits."""
    s4 = [r for r in records if r["stage"] == "stage4"]
    if len(s4) < 80:
        return
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    def _med_stats(pool: list[dict[str, Any]], opt: str, lr: float | None = None, wd: float | None = None, clip: Any = "ANY", sph: bool = False):
        grp = [
            r
            for r in pool
            if r["config"]["optimizer"]["name"] == opt
            and bool(r["config"]["model"].get("spherical_residuals", False)) == sph
            and (lr is None or abs(float(r["config"]["optimizer"]["lr"]) - lr) < 1e-9)
            and (wd is None or abs(float(r["config"]["optimizer"]["weight_decay"]) - wd) < 1e-9)
            and (clip == "ANY" or r["config"]["optimizer"]["row_clip_max_norm"] == clip)
        ]
        by_seed = {int(r["config"]["train"]["seed"]): r for r in grp}
        if len(by_seed) != len(grp) or set(by_seed) != {101,102,103}:
            raise ValueError(f"Ambiguous Stage 4 group {opt}: {list(by_seed)}")
        gs = [by_seed[s] for s in sorted(by_seed)]
        if not gs:
            return None, None, [], 0
        sb = max(int(r["config"]["train"]["search_budget"]) for r in gs)
        ts = [r["stability"]["t_sustained_99"] for r in gs]
        ws = [r["stability"]["w_sustained_99"] for r in gs]
        dnf_n = sum(1 for v in ts if v is None)
        med_t = None if dnf_n * 2 >= len(gs) else float(np.median([int(v) if v is not None else sb + 1 for v in ts]))
        med_w = None if dnf_n * 2 >= len(gs) else float(np.median([float(v) if v is not None else 1e9 for v in ws]))
        return med_t, med_w, ts, sb

    p50 = [r for r in s4 if r["track"] == "1A" and r["config"]["task"]["name"] == "mod_add_power" and abs(float(r["config"]["task"]["train_fraction"]) - 0.50) < 1e-6 and r["config"]["task"]["batch_size"] == 512 and abs(float(r["config"]["optimizer"]["aux_lr"]) - 1e-3) < 1e-9]
    p50_all = [r for r in s4 if r["track"] == "1A" and r["config"]["task"]["name"] == "mod_add_power" and abs(float(r["config"]["task"]["train_fraction"]) - 0.50) < 1e-6 and r["config"]["task"]["batch_size"] == 512]
    md = [r for r in s4 if r["config"]["task"]["name"] == "mod_div_power"]
    s5 = [r for r in s4 if r["config"]["task"]["name"] == "s5_power" and not r["config"]["model"].get("spherical_residuals", False)]
    t2a = [r for r in s4 if r["track"] == "2" and r["config"]["task"]["name"] == "mod_add_power"]
    t2b = [r for r in s4 if r["track"] == "2" and r["config"]["task"]["name"] == "mod_add_nanda"]

    fig, axes = plt.subplots(1, 3, figsize=(18.8, 5.7), dpi=160)

    # --- Panel A: Cross-Task Generalization (3-Seed Median T_s99, Log Scale) ---
    ax = axes[0]
    tasks = [
        ("Power 2L Add p=97\n(50% BS=512)", p50, p50_all, 6000),
        ("Mod-Div p=97\n(Non-Comm, H5)", md, md, 10000),
        ("Non-Abelian S_5\n(50% BS=960, H5)", s5, s5, 15000),
    ]
    methods_a = [
        ("Cand A [Ours]: Go-MUON+PE5+Clip", "#7c3aed", "go_muon", 0.04, 0.25, 1.75),
        ("Cand B [Ours]: AngularMuown+PE5", "#059669", "angular_muown", 0.06, 0.10, None),
        ("Cand B #2 [Ours]: C-Muon+PE5", "#14b8a6", "c_muon", 0.03, 0.25, None),
        ("Muon PE5 [Prior]", "#2563eb", "muon", 0.03, 0.10, None),
        ("Lion+RowClip [Prior]", "#f59e0b", "lion", 1e-3, 0.1, "ANY"),
    ]
    x = np.arange(len(tasks))
    width = 0.155
    for m_idx, (mlbl, col, opt, lr, wd, clip) in enumerate(methods_a):
        offset = (m_idx - 2) * width
        for t_idx, (_, pool_s, pool_l, sb) in enumerate(tasks):
            pool = pool_l if opt == "lion" else pool_s
            mt, _, ts, _ = _med_stats(pool, opt, lr=lr, wd=wd, clip=clip)
            val = mt if mt is not None else sb
            hatch = "///" if mt is None else None
            alpha = 0.45 if mt is None else 0.88
            ax.bar(
                x[t_idx] + offset,
                val,
                width=width * 0.92,
                color=col,
                alpha=alpha,
                edgecolor="#111827",
                linewidth=0.7,
                hatch=hatch,
                label=mlbl if t_idx == 0 else None,
            )
            lbl_txt = f"{int(round(mt)):,}" if mt is not None else "DNF"
            ax.text(
                x[t_idx] + offset,
                val * 1.10,
                lbl_txt,
                ha="center",
                va="bottom",
                fontsize=5.8,
                rotation=90,
                color="#111827",
                fontweight="bold" if m_idx < 2 else "normal",
            )
    ax.set_yscale("log")
    ax.set_ylim(80, 45000)
    ax.set_xticks(x)
    ax.set_xticklabels([t[0] for t in tasks], fontsize=7.6)
    ax.set_ylabel("3-Seed Median Sustained Step T_s99 (log scale)")
    ax.set_title("A. Three-seed screens (hatched = median DNF)")
    ax.legend(fontsize=6.4, loc="upper left", framealpha=0.94)
    ax.grid(axis="y", which="both", alpha=0.22)

    # --- Panel B: Step vs Wall-Clock Pareto Frontier across Stage 4 3-Seed Tasks ---
    ax = axes[1]
    task_markers = [
        ("Power 2L Add (50%)", p50, p50_all, "o"),
        ("Mod-Div p=97", md, md, "s"),
        ("Non-Abelian S_5", s5, s5, "^"),
    ]
    pareto_methods = [
        ("Cand A [Ours]", "#7c3aed", "go_muon", 0.04, 0.25, 1.75),
        ("Cand B [Ours]", "#059669", "angular_muown", 0.06, 0.10, None),
        ("Muon PE5 [Prior]", "#2563eb", "muon", 0.03, 0.10, None),
        ("Lion+Clip [Prior]", "#f59e0b", "lion", 1e-3, 0.1, "ANY"),
    ]
    for mlbl, col, opt, lr, wd, clip in pareto_methods:
        pts_t, pts_w = [], []
        for tname, pool_s, pool_l, mk in task_markers:
            pool = pool_l if opt == "lion" else pool_s
            mt, mw, _, _ = _med_stats(pool, opt, lr=lr, wd=wd, clip=clip)
            if mt is not None and mw is not None:
                pts_t.append(mt)
                pts_w.append(mw)
                ax.scatter(mt, mw, s=82, marker=mk, color=col, edgecolors="#111827", linewidths=0.8, zorder=5)
        if len(pts_t) >= 2:
            ax.scatter([], [], color=col, label=mlbl)
    for tname, _, _, mk in task_markers:
        ax.scatter([], [], s=55, marker=mk, color="#475569", edgecolors="#111827", label=f"Task: {tname}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(110, 16000)
    ax.set_ylim(7, 450)
    ax.set_xlabel("3-Seed Median Sustained Step T_s99 (log)")
    ax.set_ylabel("3-Seed Median GPU Wall-Clock W_s99 (s, log)")
    ax.set_title("B. Qualifying medians by task (log axes)")
    ax.legend(fontsize=6.2, loc="upper left", ncol=2, framealpha=0.94)
    ax.grid(which="both", alpha=0.22)

    # --- Panel C: Track 2 Matched-Init Audits (Track 2A Sphere & Track 2B 1/16+NormReadout) ---
    ax = axes[2]
    t2_entries = [
        ("2B: Muon PE5 [Prior]", "#2563eb", _med_stats(t2b, "muon", lr=0.10, wd=0.50)),
        ("2B: C-Muon PE5 [Ours]", "#14b8a6", _med_stats(t2b, "c_muon", lr=0.06, wd=0.50)),
        ("2B: AdamW wd=0 [Prior]", "#f97316", _med_stats(t2b, "adamw", lr=1e-3, wd=0.0)),
        ("2B: AngularMuown wd=0.5 [Ours]", "#dc2626", _med_stats(t2b, "angular_muown", lr=0.10, wd=0.50)),
        ("2A: Cand A Go-MUON+Clip [Ours]", "#7c3aed", _med_stats(t2a, "go_muon", lr=0.04, wd=0.25, clip=1.75)),
        ("2A: Cand B AngularMuown [Ours]", "#059669", _med_stats(t2a, "angular_muown", lr=0.06, wd=0.10)),
        ("2A: Muon PE5 [Prior]", "#3b82f6", _med_stats(t2a, "muon", lr=0.03, wd=0.10)),
        ("2A: Clip2Grok variant [Prior]", "#f59e0b", _med_stats(t2a, "lion", lr=1e-3, wd=0.0, clip=1.75)),
    ]
    y_pos = np.arange(len(t2_entries))[::-1]
    for y, (lbl, col, (mt, mw, ts, sb)) in zip(y_pos, t2_entries):
        is_dnf = mt is None
        bar_val = sb if is_dnf else mt
        ax.barh(
            y,
            bar_val,
            height=0.60,
            color=col,
            alpha=0.40 if is_dnf else 0.86,
            edgecolor="#111827",
            linewidth=0.7,
            hatch="///" if is_dnf else None,
        )
        txt = f"DNF ({sum(t is None for t in ts)}/{len(ts)})" if is_dnf else f"{int(round(mt)):,} ({mw:.1f}s)"
        ax.text(bar_val * 1.07, y, txt, va="center", fontsize=6.4, fontweight="bold" if "[Ours]" in lbl and not is_dnf else "normal")
    ax.axhline(3.5, color="#475569", ls="--", lw=0.9, alpha=0.7)
    ax.set_xscale("log")
    ax.set_xlim(35, 22000)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([e[0] for e in t2_entries], fontsize=6.8)
    ax.set_xlabel("3-Seed Median T_s99 (log; 2B=3 matrices scaled, 2A=Power Sphere 1.75)")
    ax.set_title("C. Separate initialization experiments")
    ax.grid(axis="x", which="both", alpha=0.22)

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "stage4_generalization_controls.png", bbox_inches="tight")
    plt.close(fig)


def inject_block(md_path: Path, tag: str, content: str) -> None:
    """Replace content between `<!-- AUTO:{tag}:START -->` and `<!-- AUTO:{tag}:END -->`."""
    if not md_path.exists():
        return
    import time

    text = md_path.read_text(encoding="utf-8")
    start_marker = f"<!-- AUTO:{tag}:START -->"
    end_marker = f"<!-- AUTO:{tag}:END -->"
    if start_marker in text and end_marker in text:
        before = text.split(start_marker, 1)[0]
        after = text.split(end_marker, 1)[1]
        new_text = f"{before}{start_marker}\n{content}\n{end_marker}{after}"
        if new_text == text:
            return
        for attempt in range(5):
            try:
                md_path.write_text(new_text, encoding="utf-8")
                return
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(0.15)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-only", action="store_true", help="Skip the browser and manuscript build")
    parser.add_argument("--skip-browser", action="store_true", help="Reuse saved screenshots")
    args = parser.parse_args()
    reconstruct()
    tables = Tables()
    records = load_all_results()
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DATA_DIR.mkdir(parents=True, exist_ok=True)

    tables.write(records)
    table_md = build_runs_markdown_table(records)
    (GENERATED_DIR / "all_runs_table.md").write_text(table_md + "\n", encoding="utf-8")

    # Export compact JSON summary for future GitHub Pages interactive UI.
    compact = [
        {
            "run_id": r["run_id"],
            "numerical_failure_step": r["numerical_failure_step"],
            "stage": r["stage"],
            "track": r["track"],
            "method_label": r["method_label"],
            "task": r["config"]["task"],
            "model": r["config"]["model"],
            "loss": r["config"]["loss"],
            "seed": r["config"]["train"]["seed"],
            "stability": r["stability"],
            "ms_per_step": r["ms_per_step"],
            "flops_to_sustained_99": r["flops_to_sustained_99"],
            "final_geometry": r["final_geometry"],
            "final_fourier": {k: v for k, v in r["final_fourier"].items() if k != "embed_spectrum"},
            "sample_predictions": r["sample_predictions"][:6],
        }
        for r in records
    ]
    (DOCS_DATA_DIR / "runs_summary.json").write_text(json.dumps(compact, indent=2, allow_nan=False), encoding="utf-8")

    plot_stage1_diagnostics(records)
    plot_stage2_comparison(records)
    plot_stage3_selection_gate(records)
    plot_stage4_generalization_controls(records)

    # Inject auto-generated tables into reports/experiments/experiments.md, stage2, stage3, and README.md.
    inject_block(PROJECT_ROOT / "reports" / "experiments" / "experiments.md", "ALL_RUNS_TABLE", table_md)
    s3_3seed_table = build_stage3_3seed_table(records)
    s3_summary = "The table below shows selected screening groups. The ranking is exploratory. Some groups pool settings across stages. For all configurations, including those without a full seed triplet, see the configuration table."
    if s3_3seed_table:
        (GENERATED_DIR / "stage3_3seed_table.md").write_text(s3_3seed_table + "\n", encoding="utf-8")
        inject_block(PROJECT_ROOT / "README.md", "STAGE3_3SEED_TABLE", s3_3seed_table)
        inject_block(PROJECT_ROOT / "README.md", "STAGE3_SUMMARY", s3_summary)
        inject_block(PROJECT_ROOT / "reports" / "experiments" / "stage3" / "experiment.md", "STAGE3_3SEED_TABLE", s3_3seed_table)
        inject_block(PROJECT_ROOT / "reports" / "experiments" / "stage3" / "experiment.md", "STAGE3_SUMMARY", s3_summary)
    s3_records = [r for r in records if r["stage"] == "stage3"]
    if s3_records:
        s3_table = build_runs_markdown_table(s3_records)
        inject_block(PROJECT_ROOT / "reports" / "experiments" / "stage3" / "experiment.md", "STAGE3_TABLE", s3_table)
    s4_progress = "These are results for the local pre-LayerNorm architecture. The initial evaluation split guided selection. The shorter follow-up and absence of independent confirmation limit all comparisons."
    s4_power50_table = tables.grouped([r for r in records if r["track"]=="1A" and r["config"]["task"]["name"]=="mod_add_power" and r["config"]["task"]["train_fraction"]==.5])
    tldr_verdict = tables.overview() + "\n\n" + tables.headline()
    if tldr_verdict:
        inject_block(PROJECT_ROOT / "README.md", "TLDR_VERDICT", tldr_verdict)
    if s4_power50_table:
        (GENERATED_DIR / "stage4_power50_table.md").write_text(s4_power50_table + "\n", encoding="utf-8")
        inject_block(PROJECT_ROOT / "README.md", "STAGE4_PROGRESS", s4_progress)
        inject_block(PROJECT_ROOT / "README.md", "STAGE4_POWER50_TABLE", s4_power50_table)
        inject_block(PROJECT_ROOT / "reports" / "experiments" / "stage4" / "experiment.md", "STAGE4_PROGRESS", s4_progress)
        inject_block(PROJECT_ROOT / "reports" / "experiments" / "stage4" / "experiment.md", "STAGE4_POWER50_TABLE", s4_power50_table)
    s4_all = [r for r in records if r["stage"] == "stage4"]
    if s4_all:
        s4_p30_tbl = tables.grouped(
            [r for r in s4_all if r["track"] == "1A" and r["config"]["task"]["name"] == "mod_add_power" and abs(float(r["config"]["task"]["train_fraction"]) - 0.30) < 1e-6],
        )
        s4_md_tbl = tables.grouped(
            [r for r in s4_all if r["config"]["task"]["name"] == "mod_div_power"],
        )
        s4_s5_tbl = tables.grouped(
            [r for r in s4_all if r["config"]["task"]["name"] == "s5_power"],
        )
        s4_t2_tbl = tables.grouped(
            [r for r in s4_all if r["track"] == "2" and r["config"]["task"]["name"] != "s5_power"],
        )
        for fname, tag, tbl in [
            ("stage4_power30_table.md", "STAGE4_POWER30_TABLE", s4_p30_tbl),
            ("stage4_moddiv_table.md", "STAGE4_MODDIV_TABLE", s4_md_tbl),
            ("stage4_s5_table.md", "STAGE4_S5_TABLE", s4_s5_tbl),
            ("stage4_track2_table.md", "STAGE4_TRACK2_TABLE", s4_t2_tbl),
        ]:
            if tbl:
                (GENERATED_DIR / fname).write_text(tbl + "\n", encoding="utf-8")
                inject_block(PROJECT_ROOT / "reports" / "experiments" / "stage4" / "experiment.md", tag, tbl)
    s2_records = [r for r in records if r["stage"] == "stage2"]
    if s2_records:
        s2_table = build_runs_markdown_table(s2_records)
        s2_summary = f"Across {len(s2_records)} screening runs, {sum(r['stability']['t_sustained_99'] is not None for r in s2_records)} met their own sustained threshold. These runs differ in budget, objective and task. See the table for each outcome."
        inject_block(PROJECT_ROOT / "reports" / "experiments" / "stage2" / "experiment.md", "STAGE2_TABLE", s2_table)
        inject_block(PROJECT_ROOT / "reports" / "experiments" / "stage2" / "experiment.md", "STAGE2_SUMMARY", s2_summary)
    if records:
        s1 = next((r for r in records if r["stage"] == "stage1"), records[0])
        sample_md = build_sample_outputs_markdown(s1, limit=6)
        side_md = build_side_by_side_samples_markdown(records, limit=5)
        s1_summary_md = f"The pilot first reached 99% at {s1['stability']['t_first_99']} updates. The sustained result was {_fmt_int(s1['stability']['t_sustained_99'])}. Its training accuracy reached 99% at {s1['stability']['t_train_99']} updates."
        inject_block(PROJECT_ROOT / "reports" / "experiments" / "stage1" / "experiment.md", "STAGE1_SAMPLES", sample_md)
        inject_block(PROJECT_ROOT / "reports" / "experiments" / "stage1" / "experiment.md", "STAGE1_SUMMARY", s1_summary_md)
        inject_block(PROJECT_ROOT / "README.md", "STAGE1_SAMPLES", side_md)

    if not args.tables_only:
        for script, extra in [("publication_visuals", ["--skip-browser"] if args.skip_browser else []), ("build_paper", [])]:
            subprocess.run([sys.executable, f"scripts/{script}.py", *extra], cwd=PROJECT_ROOT, check=True)
    print(f"Regenerated tables, JSON, and figures from {len(records)} official result files.")


if __name__ == "__main__":
    main()
