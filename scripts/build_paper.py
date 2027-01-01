"""Rebuild the illustrated screening paper and its Markdown abstract from the audit.

The paper reports a fixed historical experiment. Exact run identifiers select the
illustrations, while all runs contribute to the inventory. Missing evidence is an
error, never a request to silently choose another seed. No model is imported.
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape

from matplotlib import get_data_path
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"
REPO = "https://github.com/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer"
INDEX = ROOT / "docs/data/audit.json"
TITLE = "How quickly do toy transformers learn modular addition?"
AUTHOR = 'Libor “Burny” Burian'
INK, TEAL, BLUE, ORANGE, GRAY = "#16283A", "#007267", "#22599C", "#AB4E16", "#43566B"
L, W, H = 54, 504, 792

# Anchor each configuration to one unambiguous archive ID, including baselines.
# The audit groups runs by model, optimizer, loss, task, track, budget and mode.
ANCHORS = {
    "A": "S3-01_candA_go_muon_pe5_lr0.04_wd0.25_clip4",
    "B": "S3-05_candB_angmuown_pe5_lr0.10_wd0.50_noclip",
    "M": "S3-04_ctrl_muon_pe5_lr0.10_wd0.50_noclip",
    "C": "S3-01_candB_cmuon_pe5_lr0.06_wd0.50_noclip",
    "S": "S3-00_base_soap_lr3e-3_wd3.0",
    "W": "S3-04_base_adamw_lr3e-3_wd2.0",
    "WC": "S3-04_base_adamw_rowclip_c4_lr3e-3_wd2.0",
    "AP": "S4-01A_candA_go_muon_pe5_lr0.04_wd0.25_alr1e-3_clip1.75",
    "BP": "S4-01A_candB_angmuown_pe5_lr0.06_wd0.10_alr1e-3_noclip",
    "MP": "S4-01A_base_muon_pe5_lr0.03_wd0.10_alr1e-3_noclip",
    "GP": "S4-01A_base_go_muon_pe5_lr0.04_wd0.25_alr1e-3_noclip",
    "LP": "S4-01A_base_lion_rowclip_c1.75_lr1e-3_wd0.1",
    "A30": "S4-01B2_p97_30_bs512_candA_go_muon_pe5_clip1.75",
    "B30": "S4-01B2_p97_30_bs512_candB_angmuown_pe5_lr0.06_wd0.10",
    "M30": "S4-01B2_p97_30_bs512_base_muon_pe5_lr0.03_wd0.10",
    "W30": "S4-01B2_p97_30_bs512_base_adamw_lr1e-3_wd1.0",
    "T": "S4-03_track2B_hampton_muon_pe5_lr0.10_wd0.50",
    "BT": "S4-03_track2B_hampton_angmuown_pe5_lr0.10_wd0.50",
    "R": "S2-01_ctrl_random_label_candA",
    "O": "S4-03_ctrl_random_ortho_lr0.10_wd0.50",
    "SP": "S4-02_s5_ctrl_spherical_adamw_lr1e-3_wd0",
    "OF": "S3-00_base_orthograd_sgd_lr0.1_mom0.9",
}
for suffix, task in (("D", "moddiv"), ("F", "s5")):
    for label, method in (("A", "candA_go_muon_pe5_clip1.75"),
                          ("B", "candB_angmuown_pe5_lr0.06_wd0.10"),
                          ("M", "base_muon_pe5_lr0.03_wd0.10"),
                          ("W", "base_adamw_lr1e-3_wd1.0")):
        ANCHORS[label + suffix] = f"S4-02_{task}_{method}"


class Study:
    """Bind paper panels to complete configuration groups in the audit index."""

    def __init__(self):
        doc = json.loads(INDEX.read_text(encoding="utf-8"))
        self.rev = doc["revision"]
        self.summary = doc["summary"]
        self.rows = {r["id"]: r for r in doc["runs"]}
        self.seeds = sorted({r["seed"] for r in self.rows.values()})
        self.seed_text = ", ".join(map(str, self.seeds))
        if self.seeds != [101, 102, 103] or self.summary["discrepancies"]:
            raise ValueError("The study population or audit verdict changed. Review the manuscript.")
        groups = {g["group"]: g for g in doc["groups"]}
        self.groups, self.cells = {}, {}
        for label, prefix in ANCHORS.items():
            ident = f"{prefix}_s{self.seeds[0]}"
            group = groups[self.rows[ident]["group"]]
            if group["repeated"]:
                raise ValueError(f"Repeated seed under {ident}")
            self.groups[label] = group
            self.cells[label] = sorted(
                (self.rows[i] for i in group["ids"]), key=lambda r: r["seed"]
            )
        self.first = sum(r["first"] is not None for r in self.rows.values())
        self.retained = sum(r["sustained"] is not None for r in self.rows.values())
        self.later = sum(r["sustained"] is not None and r["first"] != r["sustained"]
                         for r in self.rows.values())
        self.horizon = self.cells["B"][0]["horizon"]
        self.endpoint_data = json.loads((ROOT / "results/audit/endpoints.json").read_bytes())
        self.checks = json.loads((OUT / "generated/record-checks.json").read_bytes())["runs"]
        if self.checks.keys() != self.rows.keys():
            raise ValueError("Record verification does not cover this archive")
        self.fourier_check = self.check_prefixes()
        # A nonfinite loss invalidates later predictions even if argmax still returns a class.
        bad = self.cells["OF"][0]
        history = self.raw("OF")["eval_history"]
        keys = ("train_loss_fp64", "test_loss_fp64")
        self.failure = next(t["step"] for t in history if any(not math.isfinite(t[k]) for k in keys))
        if bad["sustained"] is not None or not all(
            math.isnan(t[k]) for t in history if t["step"] >= self.failure for k in keys
        ):
            raise ValueError("Check the archived numerical failure")
        lr = self.raw("OF")["config"]["optimizer"]["lr"]
        self.failure_message = (f"OrthoGrad + SGD (rate {lr:g}, seed {bad['seed']}) recorded NaN "
                                f"on both losses from step {self.failure:,}. This numerical failure "
                                "invalidates its final predictions.")

    def check_prefixes(self):
        """Recompute first passes and reversals from the independent CPU count sequences."""
        results = json.loads((ROOT / "results/audit/fourier.json").read_bytes())
        expected = {
            r["id"]: r["test"]["n"] for r in self.endpoint_data["checkpoints"]
            if self.rows[r["id"]]["task"].startswith("mod_add")
        }
        if len(results) != len(expected) or {r["id"]: r["n"] for r in results} != expected:
            raise ValueError("Check coverage and denominators of the Fourier recomputation")
        falls = {}
        for r in results:
            for key in ("numeric_classes", "all_classes"):
                counts = r[key]["correct"]
                if len(counts) != self.rows[r["id"]]["modulus"] // 2:
                    raise ValueError(f"Incomplete Fourier prefixes for {r['id']}")
                passed = [100 * value >= 95 * r["n"] for value in counts]
                first = next((i + 1 for i, hit in enumerate(passed) if hit), None)
                if first != r["archived"] or first != r[key]["first"]:
                    raise ValueError(f"Fourier threshold disagreement for {r['id']} ({key})")
                for i in range(1, len(passed)):
                    if passed[i - 1] and not passed[i]:
                        falls.setdefault(r["id"], (i, counts[i - 1] / r["n"], counts[i] / r["n"]))
        if set(falls) != {"S2-02_grokfast_ema_lr3e-3_wd3.0_s101"}:
            raise ValueError("Revisit the example of nonmonotone Fourier accuracy")
        i, before, after = next(iter(falls.values()))
        hits = sum(r["archived"] is not None for r in results)
        return (f"All {len(results)} saved addition checkpoints agreed with the archive on whether "
                f"any prefix reached 95% and, in the {hits} that did, the first such length (K95). "
                f"In {len(falls)} case (Grokfast), accuracy fell from "
                f"{before:.2%} at {i} pairs to {after:.2%} at {i + 1}. "
                "The pass criterion is therefore nonmonotone, so binary search can miss the first "
                "pass. Intermediate training states remain unchecked.")

    @lru_cache(maxsize=None)
    def raw(self, label, i=0):
        """Read the actual archived trajectory, configuration and saved examples."""
        row = self.cells[label][i]
        raw = json.loads((ROOT / row["source"]).read_bytes())
        if row["id"] != raw["run_id"]:
            raise ValueError(row["source"])
        return raw

    def med(self, label):
        return self.groups[label]["median"]

    def time(self, label):
        return self.groups[label]["median_wall"]

    def verified_time(self, label):
        """Return a median only when every seed has a verification observation."""
        times = [self.checks[r["id"]]["verified_seconds"] for r in self.cells[label]]
        return median(times) if None not in times else None

    def clock_comparison(self):
        """A separate, retrospective comparison on the same recorded training clocks."""
        return (f"On one layer, median training seconds to the start favored AngularMuown "
                f"({self.time('B'):.2f} versus {self.time('M'):.2f} for Muon). "
                f"Through verification the order reversed ({self.verified_time('B'):.2f} versus "
                f"{self.verified_time('M'):.2f}). Both counters exclude separate evaluation and diagnostic work.")

    def count(self, label):
        g = self.groups[label]
        return f"{len(g['ids']) - g['failures']}/{len(g['ids'])}"

    def sentence(self):
        return (f"Across screening seeds {self.seed_text}, the one-layer AngularMuown variant "
                f"reached sustained 99% held-out accuracy in a median of {self.med('B'):,} updates, "
                f"versus {self.med('M'):,} for Muon and {self.med('A'):,} for the clipped Go-MUON variant. "
                f"In the two-layer model trained on half the table, clipped Go-MUON took fewer updates "
                f"than AngularMuown ({self.med('AP'):,} versus {self.med('BP'):,}) but more recorded "
                f"training seconds to onset ({self.time('AP'):.2f} versus {self.time('BP'):.2f}).")


def link(url, label):
    """Provide durable links within PDF paragraphs as well as a readable label."""
    return f'<a color="{BLUE}" href="{escape(url)}"><u>{escape(label)}</u></a>'


def fonts():
    """Use embedded, cross-platform fonts bundled with the plotting dependency."""
    path = Path(get_data_path()) / "fonts/ttf"
    for alias, stem in [("Body", "DejaVuSerif"), ("Sans", "DejaVuSans")]:
        for suffix, style in (("", ""), ("B", "-Bold")):
            pdfmetrics.registerFont(TTFont(alias + suffix, str(path / (stem + style + ".ttf"))))
        pdfmetrics.registerFontFamily(alias, normal=alias, bold=alias + "B")


class Paper:
    """A fixed-size letter page with flowing paragraphs and strict overflow checks.

    ReportLab layout primitives follow https://docs.reportlab.com/reportlab/userguide/.
    """

    def __init__(self, path, date):
        self.c = Canvas(str(path), pagesize=(2*L+W, H), invariant=1, pageCompression=1)
        self.c.setTitle(TITLE)
        self.c.setAuthor(AUTHOR)
        self.date = date
        self.n = 0

    def rule(self, y, color="#C8D6DE", width=.55):
        self.c.setLineWidth(width)
        self.c.setStrokeColor(colors.HexColor(color))
        self.c.line(L, y, L + W, y)

    def label(self, x, y, s, font="Sans", size=8, color=GRAY, right=False):
        self.c.setFillColor(colors.HexColor(color))
        self.c.setFont(font, size)
        draw = self.c.drawRightString if right else self.c.drawString
        draw(x, y, str(s))

    def page(self, heading):
        if self.n:
            self.finish()
        self.n += 1
        self.c.bookmarkPage(str(self.n))
        self.c.addOutlineEntry(heading, str(self.n))
        self.label(L, H-34, "HYPERCURIOUS LAB     /     MACHINE LEARNING", "SansB", 8, TEAL)
        self.label(L+W, H-34, "MODULAR ARITHMETIC     /     SCREENING STUDY", right=True)
        self.rule(H-43, INK, 1.15)
        self.y = H-58
        self.p(heading, 18 if self.n > 1 else 21, "SansB", INK, 10, 1.14)

    def finish(self):
        if self.y < 42:
            raise ValueError(f"Page {self.n} overflow by {42-self.y:.0f} pt")
        print(f"Page {self.n}: {self.y - 42:.0f} pt remaining")
        self.rule(40)
        self.label(L, 25, f"{AUTHOR}    /    {self.date}", size=7.8)
        self.label(L+W, 25, f"{self.n:02d}", "SansB", 9, INK, right=True)
        self.c.showPage()

    def p(self, text, size=10, face="Body", color=INK, gap=7, leading=1.35):
        style = ParagraphStyle("main", fontName=face, fontSize=size, leading=size*leading,
                               textColor=colors.HexColor(color))
        item = Paragraph(text, style)
        _, height = item.wrap(W, H)
        self.y -= height
        item.drawOn(self.c, L, self.y)
        self.y -= gap

    def h(self, text):
        self.y -= 4
        self.p(text, 12.2, "SansB", TEAL, 4)

    def cap(self, text):
        self.p(text, 8.6, "Sans", GRAY, 9)

    def eq(self, text):
        self.p(text, 10.1, "Sans", BLUE, 6)

    def figure(self, name):
        image = ImageReader(str(ROOT / "assets/publication" / name))
        w, h = image.getSize()
        height = W*h/w
        self.y -= height
        self.c.drawImage(image, L, self.y, width=W, height=height, mask="auto")
        self.y -= 6

    def table(self, headers, rows, widths, *, size=8, row_h=16, left=1):
        """Use a single scale for all digits in a column and refuse clipped cells."""
        if sum(widths) != W:
            raise ValueError(f"Table columns total {sum(widths)}")
        for i, row in enumerate([headers, *rows]):
            self.y -= row_h
            self.c.setFillColor(colors.HexColor(INK if not i else "#EDF3F5" if i%2 else "#FFFFFF"))
            self.c.rect(L, self.y, W, row_h, fill=1, stroke=0)
            x = L
            for j, (field, span) in enumerate(zip(row, widths, strict=True)):
                bold = not i or j == 0
                face = "SansB" if bold else "Sans"
                color = "#FFFFFF" if not i else TEAL if j == 0 else INK
                if pdfmetrics.stringWidth(str(field), face, size) > span-7:
                    raise ValueError(f"Wide column {field!r} in page {self.n}")
                right = j >= left
                self.label(x+(span-5 if right else 5), self.y+(row_h-size)/2+1.3,
                           field, face, size, color, right)
                x += span
        self.rule(self.y)
        self.y -= 6

    def curves(self, series, limit):
        """Draw raw evaluation points connected in time, directly on the PDF canvas."""
        x0, width, height, y0 = L + 34, W - 42, 105, self.y - 130
        c = self.c
        for frac in [0, .25, .5, .75, 1]:
            y = y0 + frac*height
            self.label(x0-6, y-2, f"{frac:.0%}", size=7.5, right=True)
            c.setStrokeColor(colors.HexColor("#CCD9DF"))
            c.setLineWidth(.48)
            c.line(x0, y, x0+width, y)
            self.label(x0+frac*width-6, y0-12, f"{frac*limit:,.0f}", size=7.5)
        for i, (name, data, color, field) in enumerate(series):
            x = x0 + i*width/len(series)
            self.label(x, self.y-10, name, "SansB", 8, color)
            c.setLineWidth(1.5)
            c.setStrokeColor(colors.HexColor(color))
            if field == "train_acc":
                c.setDash(4, 2)
            line = c.beginPath()
            for item in data:
                if item["step"] > limit:
                    break
                x = x0 + width*item["step"]/limit
                y = y0 + height*item[field]
                (line.lineTo if item["step"] else line.moveTo)(x,y)
            c.drawPath(line)
            c.setDash()
        self.label(L+W/2-24, y0-25, "Update step", size=8)
        self.y = y0-33



def overview(p, d):
    """Describe the research question and show a time course before aggregating."""
    s = d.summary
    p.page(TITLE)
    p.p(f"<b>{AUTHOR}</b>     ·     Hypercurious Lab     ·     burian.lib@gmail.com", 10, "Sans")
    p.p(f"{p.date}     /     Research report     /     Exploratory results", 9, "Sans", GRAY)
    p.rule(p.y)
    p.h("Abstract")
    p.p(f"We reconstructed {s['evaluations']:,} evaluations from {s['runs']} archived training "
        "histories to ask whether changing the optimizer accelerates generalization. "
        + d.sentence() + f" We required every recorded evaluation for {d.horizon:,} further "
        "updates to meet the accuracy threshold in these comparisons. On one layer, Muon had "
        "the lower median training time through verification despite its later onset relative "
        "to AngularMuown (Appendix B). The same seeds informed "
        "selection and evaluation. The results describe these experiments and leave the "
        "registered claims of superiority, causal mechanisms and robustness unresolved.")
    p.h("1   The distinction between fitting and generalizing")
    p.p("A model can memorize examples in a modular addition table long before it predicts missing "
        "entries. Power et al. [1] called such delayed generalization grokking. Faster threshold "
        "crossing can also occur because a model learns the rule early. To distinguish these "
        "possibilities we report when training accuracy rises, when held-out accuracy follows "
        "and whether the improvement lasts.")
    b, m = d.cells["B"][0], d.cells["M"][0]
    p.curves([("Angular · train", d.raw("B")["eval_history"], "#5E706C", "train_acc"),
              ("Angular · held out", d.raw("B")["eval_history"], TEAL, "test_acc"),
              ("Muon · held out", d.raw("M")["eval_history"], BLUE, "test_acc")], 1800)
    p.cap(f"<b>Figure 1.</b> Accuracy at recorded evaluations for the lowest screening seed "
          f"({b['seed']}). One-layer addition, full batch. Lines join observations for clarity. "
          f"The AngularMuown variant reached 99% training accuracy at step {b['train']} and "
          f"sustained held-out accuracy from step {b['sustained']}. Muon reached the respective "
          f"thresholds at {m['train']} and {m['sustained']:,}. The plot zooms in on onset. "
          "The follow-up extends beyond the displayed range. Source [D], Table 3.")
    p.p("Our contribution is a comparison of combinations of existing updates, losses and "
        "constraints in a shared training program. We separate observed screening advantages "
        "from confirmatory evidence. A faster curve alone cannot identify the cause of the gap.")
    p.cap(link("https://burnycoder.github.io/faster-grokking-of-modular-addition-in-toy-transformer/",
               "Interactive curves and predictions") + "     /     " +
          link(f"{REPO}/blob/main/assets/publication/comparison.gif", "Animated comparison") +
          "     /     " + link(f"{REPO}/blob/main/reports/generated/configurations.md",
                               "All configurations"))


def methods(p, d):
    """Report the exact archived model families, including differences from source code."""
    p.page("2   Tasks and model variants")
    p.p("Each operand token denotes a table element. A causal decoder reads a sequence "
        "ending at the equals sign and predicts one class from that final hidden state. The answer "
        "is never part of the input. All eligible ordered pairs are enumerated, then shuffled with "
        "a dedicated generator. The first floor(f × N) pairs enter training for fraction f and "
        "table size N. The remaining pairs form the repeatedly inspected validation set [D, I].")
    p.figure("architecture.png")
    p.cap("<b>Figure 2.</b> Architecture comparison. The two families differ in prompt, "
          "depth, normalization and nonlinearity. Comparisons across them change several factors at once.")
    rows = []
    for key, name in (("B", "Add · one layer"), ("AP", "Add · two layers"), ("A30", "Add · two layers"),
                      ("AD", "Division"), ("AF", "Composition")):
        r = d.cells[key][0]
        n = r["modulus"]
        count = n * (n - int(key == "AD"))
        train = int(count*r["fraction"])
        rows.append([name, n, f"{r['fraction']:.0%}", f"{train:,}", f"{count-train:,}",
                     r["batch"] or "full", f"{d.raw(key)['num_parameters']:,}"])
    p.table(["Table 1 · Task", "Order", "Train %", "Train", "Held out", "Batch", "Weights"],
            rows, [126,49,63,59,64,58,85], size=8.4)
    p.cap("Order gives the modulus or number of permutations. Division computes a · b⁻¹ for nonzero b. "
          "Composition applies the left input first. Parameter counts are archived model totals.")
    p.p("The one-layer model follows the bias-free Janati variant [3]. Nanda et al. [2] list "
        "MLP biases in Appendix A but omit them from the equations. Our two-layer model adds attention to the original "
        "residual stream. The released Grokfast block [4] instead adds it to the normalized input. "
        "The original OpenAI block [13] normalizes after addition. Equal depth or parameter count "
        "cannot establish direct replication. The two-layer head includes special-token competitors.")
    p.p("For addition, a reversed pair may appear in training. The test measures completion of "
        "missing ordered entries in a known table. Division tests order sensitivity. Permutation "
        "composition is a noncommutative group operation.")


def updates(p, d):
    """Describe archived update equations without inferring an exact source replication."""
    p.page("3   Optimizers and numerical precision")
    p.p("We compare two recipes against local baselines. All three primary spectral methods "
        "act on hidden matrices, including a combined query, key and value projection. AdamW "
        "updates the remaining parameters. The shorthand PE5 denotes five polynomial iterations "
        "of Polar Express [5] applied to a normalized matrix. It approximates the polar map "
        "P(M) = UVᵀ for a full-rank matrix with thin decomposition M = UΣVᵀ. A finite polynomial and an "
        "exact decomposition can act differently, especially on nearly singular inputs.")
    p.h("3.1   Candidate A · curvature and clipping")
    p.p("Following the matched mapping of Che [6], use regularized second moments of inputs "
        "and output gradients. Let R and L be their inverse fourth roots, respectively, and M "
        "the momentum lookahead. For an m by n weight matrix the local update uses")
    p.eq("D = L · PE5(L M R) · R,       U = √(min(m,n)) · D / ‖D‖<sub>F</sub>.")
    p.p("The code guards small norms. It scales U by √(max(1,m/n)), applies decoupled weight "
        "decay and clips eligible decoder rows after the optimizer step. With radius c, a row "
        "w becomes w · min(1,c/‖w‖) for nonzero w. Input moments are refreshed periodically. "
        "The backward statistic is trace-normalized before smoothing. This changes the relative "
        "influence of earlier gradients. This adaptation combines a curvature rule with "
        "approximation and a norm constraint. Its outcome cannot be credited to one component.")
    p.h("3.2   Candidate B · learning row directions and lengths")
    p.p("For each nonzero row w = g u, g is its norm and u its unit direction. The local "
        "AngularMuown variant [7] splits the row gradient v into the following terms.")
    p.eq("Radial derivative = v · u,       directional gradient = g [v − (v · u) u].")
    p.p("The optimizer takes momentum on the directional gradient, applies PE5 to the lookahead, "
        "steps with an angular schedule, and renormalizes each row. A separate adaptive radial "
        "step uses the fixed auxiliary rate without warmup and a positive floor. No second tangent "
        "projection follows PE5. This implementation need not satisfy the assumptions of the "
        "idealized convergence result in [7]. A matching nominal weight decay is insufficient "
        "for matching radial shrinkage to plain Muon.")
    cfg = d.raw("B")["config"]["optimizer"]
    p.p(f"For the one-layer B comparison the angular multiplier is one through update "
        f"{cfg['angular_warmup']}, then (1 + {cfg['angular_c']} · (t − {cfg['angular_warmup']}))"
        f"<super>−{cfg['angular_p']:g}</super> at update t. It multiplies the current learning rate "
        "and the same aspect factor as in A.")
    p.h("3.3   The loss and its precision")
    p.p("For class scores z and answer y, the selected recipes use a cancellation-resistant "
        "expression for cross-entropy [8]. It follows by factoring exp(z<sub>y</sub>) out of the denominator.")
    p.eq("L(z,y) = softplus(logsumexp over j ≠ y of (zⱼ − zᵧ)).")
    p.p("Ordinary floating-point subtraction can erase a tiny target gradient. Rewriting the loss "
        "reduces this risk but does not guarantee exact arithmetic or prevent all accuracy drops. "
        "The control comparing higher-precision loss evaluation also leaves model operations "
        "in their original precision. StableMax [9], harmonic loss and representation penalties "
        "change the objective and belong in separate comparisons.")
    p.cap("Implementation [I]. Exact per-run values are in each result's config block [D]. Appendix A "
          "summarizes the principal contrasts. PE5 is also used in the Muon baseline shown in Table 3.")


def endpoint(p, d):
    """Separate the time of an event from its later verification and censoring."""
    p.page("4   Evaluation and stopping rules")
    p.p("Let E denote recorded evaluation steps, q(t) held-out accuracy, B the search budget "
        "and H the follow-up in updates. The first crossing F is the earliest t in E with t ≤ B "
        "and q(t) ≥ 0.99. We independently reconstruct a second event using the closed interval")
    p.eq("T = min { t in E  |  t ≤ B,  max E ≥ t + H,  q(s) ≥ 0.99 for all s in E ∩ [t,t + H] }.")
    p.p("If this set is empty, the run did not meet the criterion within budget (DNF). "
        "The accepted crossing is dated at T even though it takes at least H further updates "
        "to verify it. This criterion applies only to recorded observations. An excursion "
        "below 95% after F starts a collapse episode. Returning to 95% ends the episode.")
    p.figure("experiment.png")
    p.cap("<b>Figure 3.</b> Evaluation workflow. The archive contains development runs. "
          "The registered confirmation and the longer follow-up remain future tests [P, D].")
    r = d.cells["AP"][1]
    bottom = min((v["test_acc"],v["step"]) for v in d.raw("AP",1)["eval_history"] if v["step"]>=r["first"])
    p.h("4.1   A broken window without a collapse")
    p.p(f"For the two-layer addition model trained on half the pairs, A first crossed at "
        f"step {r['first']} on seed {r['seed']}. It fell to {bottom[0]:.2%} at step {bottom[1]}. "
        f"This interrupted retention without crossing the collapse threshold. The accepted "
        f"window ran from {r['sustained']} to {r['steps']:,}. Ranking by first crossing alone "
        "would hide this difference.")
    p.h("4.2   Deviations from registration")
    p.p(f"The registration specifies full-budget execution, a training accuracy trigger, and "
        "longer confirmation windows [P]. Archived training could stop at the end of the first "
        f"verified window ({d.summary['early']} early stops). It evaluated every ten updates "
        "through step 2,000 and every fifty thereafter, with additional checks in some runs. "
        "The full-batch trigger could detect a drop one update late, and minibatches lacked "
        "the requested full-training-set trigger [I]. Absence of observed collapse cannot prove "
        "absence of transient failures. Historical records cannot recover missing evaluations.")



def results(p,d):
    """Retain missed events, incomplete seed groups and all three exposure schedules."""
    s = d.summary
    p.page("5   What the archived runs show")
    p.p(f"The archive contains {s['runs']} summaries and {s['evaluations']:,} evaluation records "
        f"from {len(d.seeds)} distinct seed labels. Independent reconstruction agreed with the "
        f"reported stability fields [D]. Of {d.first} runs that reached 99% at least once by "
        f"their search deadline, {d.first-d.retained} never verified a qualifying window and "
        f"{d.later} qualified only after the first crossing. The {s['collapsed']} runs with "
        "an observed collapse overlap these categories. This inventory mixes tasks, controls, "
        "budgets and adaptively selected settings. It is not a population success estimate.")
    rows = []
    for stage, count in s["stages"].items():
        runs = [r for r in d.rows.values() if r["stage"]==stage]
        rows.append([stage.replace("stage","Stage "),count,sum(r["first"] is not None for r in runs),
                     sum(r["sustained"] is not None for r in runs),
                     sum(r["sustained"] is None for r in runs),
                     sum(bool(r["collapse"]) for r in runs)])
    p.table(["Table 2 · Stage","Runs","First","Sustained","DNF","Collapse"],rows,[120,65,66,100,60,93],size=8.5)
    p.cap("Each cell counts runs, not evaluations. A failure to reach 99% by the search deadline and "
          "a later failure to retain it both count as DNF. Totals include all saved configurations.")
    p.p(d.failure_message + " " + link(f"{REPO}/blob/{d.rev}/" + d.cells["OF"][0]["source"],
        "Counted as DNF") + ".", 9.4)
    p.h("5.1   Selected comparisons with every available seed")
    labels = [("1L · 30%", [("A","A · Go + clip"),("B","B · Angular"),("M","Muon"),("S","SOAP"),
                            ("W","AdamW"),("WC","AdamW + clip"),("C","Cautious Muon")]),
              ("2L · 50%", [("AP","A · Go + clip"),("BP","B · Angular"),("MP","Muon"),
                            ("GP","Go · no clip"),("LP","Lion + clip")]),
              ("2L · 30%", [("A30","A · Go + clip"),("B30","B · Angular"),("M30","Muon"),("W30","AdamW")])]
    p.table(["Table 3", "Model update", *map(str,d.seeds), "Median T", "Seconds", "Hits"],
            [comparison(d,task,key,label) for task,choices in labels for key,label in choices],
            [62,108,49,49,49,66,70,51],size=8.1,row_h=15.1,left=2)
    p.cap(f"Task labels give depth and train fraction. 1L is full batch, 2L uses batches of "
          f"{d.cells['AP'][0]['batch']}. Seed columns give T in updates. DNF denotes no accepted window, "
          "a dash means the run is absent or the median is unavailable. The median ranks failures "
          "last and is withheld if at most half succeeded. Seconds are median archived training "
          "time up to T, shown only when every observed seed succeeded. Hits are successes / available runs.")
    p.p(f"The selected one-layer B variant used {1-d.med('B')/d.med('M'):.1%} fewer median updates "
        f"than Muon. A took {d.med('A')/d.med('M')-1:.1%} more. On two layers with half the table, "
        "A led in median updates, while B led in recorded seconds among the displayed complete "
        "comparisons. The smaller training split has incomplete coverage. These are screening "
        "contrasts and cannot establish general superiority.")


def comparison(d,task,key,label):
    """Keep missing seeds distinct from an observed failure or an unavailable median."""
    group = d.groups[key]
    vals = {r["seed"]:"DNF" if r["sustained"] is None else f"{r['sustained']:,}" for r in d.cells[key]}
    step, wall = group["median"], group["median_wall"]
    return [task,label,*[vals.get(seed,"-") for seed in d.seeds],
            "-" if step is None else f"{step:,.0f}", "-" if wall is None else f"{wall:.2f}", d.count(key)]


def controls(p,d):
    p.page("6   Generalization and negative controls")
    p.p("The division and permutation models were each trained afresh on their own task. "
        "The transfer question concerns the optimizer recipe across tasks. The experiment "
        "does not measure whether a trained addition model solves a new operation without training.")
    ordered = [("Division",k+"D",label) for k,label in [("A","A · Go + clip"),("B","B · Angular"),
                                                       ("M","Muon"),("W","AdamW")]]
    ordered += [("S5",k+"F",label) for k,label in [("A","A · Go + clip"),("B","B · Angular"),
                                                   ("M","Muon"),("W","AdamW")]]
    ordered += [("S5","SP","Sphere + AdamW"),("Scaled","T","Muon"),("Scaled","BT","B · Angular")]
    p.table(["Table 4","Model update",*map(str,d.seeds),"Median T","Seconds","Hits"],
            [comparison(d,*args) for args in ordered],[62,108,49,49,49,66,70,51],size=8.1,left=2)
    p.cap(f"Same units and censoring conventions as Table 3. The division and permutation "
          f"search budgets were {d.cells['AD'][0]['search']:,} and {d.cells['AF'][0]['search']:,} updates. "
          "Scaled rows use smaller token, position and readout weights and a normalized readout.")
    p.p(f"A and B reached the retention criterion on both tasks for all observed seeds. "
        f"AdamW succeeded in {d.count('WD')} division runs and {d.count('WF')} permutation runs. "
        "A ratio against an unreached baseline median is unavailable. A wider search for AdamW and "
        "a common confirmatory horizon are needed before attributing the difference to the optimizer. "
        f"The spherical permutation control succeeded in {d.count('SP')} runs, contradicting "
        "an unqualified assertion that this variant always fails.")
    p.h("6.1   Geometry changes can reverse the ordering")
    t, b = d.cells["T"][0], d.cells["BT"]
    scale = d.raw("T")["config"]["model"]["init_embed_scale"]
    p.p(f"Unlike [10], a name match scaled the readout as well as both embedding tables "
        f"by {scale:g}. Normalizing a row cancels this factor in the output but changes the "
        f"derivative. On the first seed Muon reached 99% training accuracy at step {t['train']} "
        f"and sustained it on held-out data from step {t['sustained']}. AngularMuown reached "
        f"{min(r['final'] for r in b):.0%} final accuracy on each seed but retained 99% in {d.count('BT')} runs.")
    p.curves([("Angular · scaled",d.raw("BT")["eval_history"],ORANGE,"test_acc"),
              ("Muon · scaled",d.raw("T")["eval_history"],BLUE,"test_acc")], 5000)
    p.cap(f"<b>Figure 4.</b> Held-out accuracy on seed {t['seed']}, shown through the first "
          "screening horizon. Both models have high terminal accuracy. Repeated losses of "
          "accuracy make that endpoint misleading for the AngularMuown variant [D].")


def examples(p,d):
    p.page("7   Predictions and possible mechanisms")
    p.p("The following examples use the first stored held-out prediction on the lowest seed. "
        "For one-layer addition the settings share the same first input. We include the "
        "random-label stress test separately because its target comes from a different rule.")
    ex_rows=[]
    for key,label in [("B","B · Angular"),("M","Muon"),("A","A · Go + clip"),("W","AdamW"),
                      ("WC","AdamW + clip"),("O","Random direction"),("R","Random labels")]:
        r = d.cells[key][0]
        ex = d.raw(key)["sample_predictions"][0]
        prompt = ex["prompt"].split(" = ")[0].replace(" ?rand?",",")
        ex_rows.append([label,prompt,ex["ground_truth"],ex["prediction"],f"{r['final']:.2%}",
                        "DNF" if r["sustained"] is None else f"{r['sustained']:,}"])
    p.table(["Table 5 · Update","Input","Truth","Output","Final acc.","T"],
            ex_rows,[127,128,53,60,76,60],size=8.1,left=2)
    p.cap(f"Saved terminal predictions, seed {d.seeds[0]}. The random-label row shows the operand IDs and "
          "label range. Final accuracy uses the entire held-out split. One correct example is weak "
          "evidence of performance and does not establish retention.")
    r, o = d.cells["R"][0], d.cells["O"][0]
    p.p(f"The random-label control fit its training set to at least 99% by step {r['train']} "
        f"and finished at {r['final']:.2%} held-out accuracy. The reference expectation for "
        f"independent uniform labels is {1/r['modulus']:.2%}. This single control can expose gross "
        "contamination but cannot rule out every shortcut. The random-direction control finished "
        f"at {o['final']:.2%} held-out accuracy and never reached 99% training accuracy. Its "
        "failure does not isolate a mechanism of generalization.")
    p.h("7.1   Fourier structure describes the score table")
    p.p("We transform the grid of model scores over the two operands. For addition, a function "
        "of their sum has Fourier support on the diagonal (k,k). The raw diagonal share divides "
        "nonconstant diagonal power by all nonconstant power. For pair powers normalized within "
        "the family to sum to one, the effective number of modes is 1 / Σ q². A uniform spread "
        "over many frequencies gives a larger count than concentration on a few.")
    rows=[]
    for key,label in [("A","A · Go + clip"),("B","B · Angular"),("M","Muon"),("S","SOAP")]:
        vals = [d.raw(key,i)["final_fourier"] for i in range(len(d.cells[key]))]
        rows.append([label,f"{median(v['family_power_share'] for v in vals):.1%}",
                     f"{median(v['family_n_eff'] for v in vals):.1f}",
                     f"{median(r['steps'] for r in d.cells[key]):,.0f}"])
    p.table(["Table 6 · One layer","Diagonal share","Effective modes","Final step"],rows,[163,115,125,101],size=8.4)
    p.cap("Medians across the same runs as Table 3. The endpoints have different training durations. "
          "Scores are uncentered. Adding a common score to all classes can change this statistic "
          "while leaving the model predictions unchanged.")
    p.p("Keeping the diagonal and constant term averages scores across pairs with the same "
        "answer [3]. This mixes training and held-out scores. A memorizer can then appear to use "
        "a sum rule. Identifying a mechanism requires time-matched interventions [2].")
    p.p("In a " + link(f"{REPO}/blob/main/reports/audit-protocol.md", "post hoc check") +
        ", we summed scores by answer and ranked conjugate frequency pairs by power. We "
        + link(f"{REPO}/blob/main/scripts/check_fourier.py", "tested every prefix") +
        " with the constant term, using numeric classes and the full vocabulary. Both gave the same "
        + link(f"{REPO}/blob/main/results/audit/fourier.json", "first passing lengths") + ". "
        + d.fourier_check, 9.5)



def inference(p,d):
    p.page("8   Uncertainty and registered hypotheses")
    p.h("8.1   Why this is a screen")
    n = len(d.seeds)
    diffs = []
    for seed, b, m in zip(d.seeds, d.cells["B"], d.cells["M"], strict=True):
        if not (seed == m["seed"] == b["seed"] and b["sustained"] < m["sustained"]):
            raise ValueError(f"Revisit the example of all positive differences at seed {seed}")
        diffs.append(m["sustained"] - b["sustained"])
    p.p(f"The one-layer B variant reached the criterion earlier than Muon by "
        f"{' / '.join(f'{v:,}' for v in diffs)} steps in ascending seed order. The seed "
        "changes both initialization and split. Each seed contributes one paired contrast. "
        f"The {d.summary['evaluations']:,} evaluation records are repeated measurements on "
        "training trajectories. Treating them as independent observations would lead to "
        "unjustifiably narrow intervals.")
    p.p(f"Under a hypothetical fixed comparison with independent, equiprobable signs and no ties, "
        f"all {n} differences pointing the same way gives a two-sided exact sign probability of "
        f"2 / 2<super>{n}</super> = {2/2**n:.2f}. With independent trials at a fixed win probability, "
        f"the two-sided exact 95% interval for that probability is [{.025**(1/n):.3f}, 1]. "
        f"Similarly, zero failures in {n} independent trials would give a one-sided 95% exact "
        f"upper failure bound of 1 − 0.05<super>1/{n}</super> = {1-.05**(1/n):.1%} [11]. "
        "These calculations illustrate the uncertainty. See the "
        + link(f"{REPO}/blob/main/reports/generated/paired.md", "paired results") +
        " for every benchmark. Selection on the same splits prevents confirmatory inference.")
    p.h("8.2   Decisions against the registered criteria [P]")
    for name, verdict, reason in [
        ("H1 · Fewer updates", "Unconfirmed",
         "The selected recipes differ by benchmark. The registered comparison requires 20 new "
         "paired seeds, at least a 20% reduction, a collapse limit and Holm correction across "
         "six contrasts. The screens cannot supply that test."),
        ("H2 · Collapse prevention", "Unresolved",
         "The matched loss and clipping comparisons and long follow-up are incomplete. "
         "Preserve the planned test and add a paired analysis of discordant seeds. "
         "Report non-crossers separately from runs at risk of collapse."),
        ("H3a and H3b · Timing", "Untested as specified",
         "Intervals in the histories measure time to onset in the archived loop. There is "
         "no matched steady-state study isolating the decomposition change or compiled "
         "loop. The first interval can include startup costs and host synchronization."),
        ("H4 · Mechanism", "Descriptive evidence",
         "Endpoint spectra differ. The measurements do not establish earlier circuit formation, "
         "causal readout use or the full conjunction of gradient and spectral predictions."),
        ("H5 · Broader tasks", "Inconclusive",
         "The observed horizons fall short of the registered test. The winning primary recipe "
         "and tuned comparator have yet to be confirmed. A zero-success interpretation of the "
         "spherical control is incompatible with Table 4."),
        ("H6 · Component necessity", "Incomplete",
         "Some clipping contrasts exist. The planned matched removal tests are incomplete. "
         "A recipe selected without clipping cannot establish that clipping is always helpful."),
    ]:
        p.p(f"<b>{name}. {verdict}.</b> {reason}",9.7)
    p.cap("The primary signed-rank procedure concerns paired differences under symmetry. A ratio "
          "of marginal medians is a separate effect criterion. An arbitrary penalty for a missed "
          "crossing changes the outcome scale. Publish restricted means and failure counts alongside "
          "any registered penalty analysis. See the " +
          link(f"{REPO}/blob/main/reports/standardized-methods-review.md","methods guide") + ".")
    p.h("8.3   Does reversing a training example explain the results?")
    scored = {r["id"]: r for r in d.endpoint_data["checkpoints"]}
    one = d.cells["B"][0]
    pair = [d.cells[k][1] for k in ("AP", "BP")]
    seen = scored[one["id"]]["reverse_seen"]
    unseen = scored[one["id"]]["reverse_unseen"]
    held = scored[pair[0]["id"]]["reverse_unseen"]
    if pair[0]["seed"] != pair[1]["seed"] or held != scored[pair[1]["id"]]["reverse_unseen"]:
        raise ValueError("Check the matched two-layer reversal comparison")
    p.p(f"On seed {one['seed']} the one-layer B checkpoint classified "
        f"{seen['correct']:,}/{seen['n']:,} held-out sums correctly with a reversed training partner "
        f"and {unseen['correct']:,}/{unseen['n']:,} without. With half the table and two layers, "
        f"A and B each scored {held['correct']:,}/{held['n']:,} without such a partner on seed "
        f"{pair[0]['seed']}. Simple reversal alone cannot account for these final predictions. "
        "This check leaves open how the models learned the operation and when they first "
        "succeeded on those subsets (Appendix A).", 9.7)


def appendix(p,d):
    p.page("Appendix A   Configuration and verification")
    p.p("The rows below identify the optimizer settings for the central comparisons. LR denotes "
        "the peak hidden-matrix learning rate and WD its configured decay. Auxiliary values apply "
        "to AdamW on the remaining parameters. The angular method uses the auxiliary learning rate "
        "for its adaptive radial step. Differences in that step are part of the treatment.")
    rows=[]
    for label,key in [("One · A","A"),("One · B","B"),("One · Muon","M"),("Two · A","AP"),
                      ("Two · B","BP"),("Two · Muon","MP")]:
        cfg = d.raw(key)["config"]["optimizer"]
        rows.append([label, *[f"{cfg[k]:g}" for k in ("lr","weight_decay","aux_lr","aux_weight_decay",
                                                         "momentum")], cfg["row_clip_max_norm"] or "off"])
    p.table(["Table 7","LR","WD","Aux LR","Aux WD","Momentum","Clip"],rows,[108,53,52,66,72,97,56],size=8.5)
    p.cap("One and Two indicate depth. Two refers to the half-table comparison. Clip gives the "
          "post-update row radius. Configuration entries describe settings, not measured shrinkage.")
    p.h("A.1   Selection and source coverage")
    s = d.summary
    p.p(f"The {s['runs']} archived summaries include " + ", ".join(f"{n} runs on seed {k}" for k,n in s["seeds"].items())
        + ". The uneven counts reflect a staged search. Settings advanced selectively and the "
        "registered grid was amended during development. Treat this as adaptive tuning. The "
        "observed coverage cannot establish equal search effort. Earlier log files without a "
        "matching final summary are listed separately in the audit index [D].")
    p.p(f"The histories sum to {s['train_hours']:.2f} recorded training hours. This excludes "
        "unarchived attempts and does not measure total project cost. The CPU reconstruction reads "
        "the logged evaluations and finds the next score below the threshold after each potential "
        "onset. It verifies the follow-up, ordering, cadence and reported fields independently "
        "of the training metric. This checks internal consistency, not an exact replay of training.")
    a = d.endpoint_data
    scored = {r["id"]: r for r in a["checkpoints"]}
    mismatch = sum(any(r[k]["difference"] for k in ("train","test")) for r in scored.values())
    overlap = sum(s["ordered_overlap"] for s in a["splits"].values())
    sample_errors = sum(len(r["example_mismatches"]) for r in scored.values())
    p.h("A.2   Archived CPU checks")
    usable = sum(r["usable"] for r in d.checks.values())
    p.p(f"The stored evaluation checked {len(a['splits'])} splits and {a['examples']:,} "
        f"saved example labels, finding {overlap} overlapping ordered pairs. "
        + link(f"{REPO}/blob/main/reports/generated/verification.md", "Usable ranked scores")
        + f" were available for {usable:,} examples. Of {len(scored)} "
        f"available checkpoints, {mismatch} disagreed with the archived correct count on either "
        f"split. Recomputed example predictions differed in {sample_errors} cases. The subset is "
        "limited to saved models. Agreement of the counts cannot establish agreement on every "
        "individual prediction. See the " + link(f"{REPO}/blob/main/results/audit/endpoints.json",
        "checkpoint measurements") + ". Missing intermediate states cannot be checked this way.")
    p.h("Reproduction")
    p.p("Use the " + link(f"{REPO}/blob/main/docs/reproduction.md","environment and verification guide")
        + ". Run the archive reconstruction before regenerating the publications. The paper "
        "builder uses the audit index and raw per-run examples. Every seed group is anchored "
        "to an explicit configuration in the " + link(f"{REPO}/blob/main/scripts/build_paper.py","editable manuscript")
        + ". Rebuilding the figures and paper requires no inference. "
        "To test the Grokfast block, select power_architecture = grokfast in the "
        + link(f"{REPO}/blob/main/src/fastgrok/config.py", "model configuration")
        + ", match the remaining training choices and retrain every paired method. For the "
        "embedding-only intervention, set scale_readout_with_embeddings = false explicitly.")


def verification(p, d):
    """Keep the original onset definition and report observed verification separately."""
    p.page("Appendix B   How long until we know?")
    p.p("The registered endpoint dates success at the beginning of a qualifying interval. "
        "A researcher watching training can verify success only after the follow-up. We therefore "
        "read the training counter at the first observation covering that interval. This is a "
        "retrospective sensitivity analysis of the same selected comparisons [D].")
    p.h("B.1   Two clocks on the same trajectory")
    rows = []
    for k, task in (("B", "One layer"), ("M", "One layer"), ("BP", "Two layers"), ("MP", "Two layers")):
        for r in d.cells[k]:
            v = d.checks[r["id"]]
            rows.append([task, "AngularMuown" if k.startswith("B") else "Muon", r["seed"],
                         f"{r['sustained']:,}", f"{v['verified']:,}", f"{r['wall']:.2f}",
                         f"{v['verified_seconds']:.2f}"])
    p.table(["Table 8", "Update rule", "Seed", "Start", "Verified", "Start (s)", "Verified (s)"],
            rows, [78, 99, 46, 60, 67, 68, 86], size=8.2, row_h=14, left=2)
    p.cap("Addition with the one-layer full batch or two-layer half-table setting from Table 3. "
          "Start and Verified give update indices. A shorter wait to onset need not offset a more "
          "expensive update during follow-up. See " +
          link(f"{REPO}/blob/main/reports/generated/verification.md", "all comparisons and source links") + ".")
    p.p(d.clock_comparison() + " The observed order can vary by seed. The counters do not "
        "establish a difference in total runtime under controlled hardware conditions.")
    p.h("B.2   What a final checkpoint can establish")
    missed = [r for r in d.checks.values() if r["sustained"] is None]
    late = sum(r["first_any"] is not None and r["first"] is None for r in missed)
    p.p(f"Of {len(missed)} runs without a qualifying interval, {sum(r['terminal_pass'] for r in missed)} "
        f"finished at or above 99% held-out accuracy. In {late}, the first observed crossing "
        "came after the search deadline. A final accuracy cannot recover the onset or establish retention.")
    controls = json.loads((ROOT / "results/2026-12-31/harmonic.json").read_bytes())["controls"]
    parts = []
    for c in controls:
        test = c["test"]
        if any(c[split][key] for split in ("train", "test")
               for key in ("historical_formula_cpu_vs_reference", "direct_vs_reference")):
            raise ValueError("Review disagreement in Harmonic decisions")
        parts.append(f"{test['reference_correct']:,}/{test['n']:,}")
    p.p("We selectively rechecked the " +
        link(f"{REPO}/blob/main/results/2026-12-31/harmonic.json", "saved Harmonic controls") +
        ". Squared distances computed by expanding norms can lose precision near a class vector. "
        "For positive powers the nearest vector wins in exact arithmetic " +
        link("https://arxiv.org/pdf/2502.01628#page=3", "(Baek et al., Eq. 2)") +
        ". On CPU both distance implementations agreed with direct float64 differences for every pair. "
        f"Held-out correct counts were {' and '.join(parts)} in order of increasing exponent. "
        "This leaves training sensitivity unresolved.")
    p.cap("For a fresh test, match the residual paths, initialization, clipping set and monitoring across all arms. "
          "Use new run IDs and preserve the original comparison. See the " +
          link(f"{REPO}/blob/main/reports/reviews/record-verification.md", "retraining handoff") + ".")


def bibliography(p,d):
    p.page("9   Related work and conclusions")
    p.p("The benchmark follows the operation-table experiments of Power et al. [1]. Nanda et al. "
        "[2] investigated the Fourier mechanism of specific trained networks. Janati et al. [3] "
        "showed that some accuracy losses can occur at the readout even when information remains "
        "decodable. Their stability tests and the projection caveat motivate separate checks here.")
    p.p("The local study applies elements of spectral optimization [5, 6], angular updates [7], "
        "row clipping [12] and numerical stabilization [8, 9] to a common training harness. "
        "Direct comparisons with reported external records would mix architectures, data "
        "fractions, cadences and endpoints. Our novelty claim is limited to investigating these "
        "specific combinations and failure cases in the documented harness.")
    p.h("Conclusion")
    p.p("The angular update is a promising choice for the one-layer benchmark. Curvature plus "
        "clipping needs fewer median updates on the two-layer half-table screen, but the "
        "ordering reverses for recorded seconds. The next discriminating test is a locked, "
        "equally budgeted comparison on independent splits, with longer matched follow-up. "
        "The available evidence cannot establish a state-of-the-art record.")
    p.h("References and original evidence")
    arxiv = "https://arxiv.org/pdf/"
    refs = [
        ("1","Power et al. (2022). Grokking. Generalization beyond overfitting on small algorithmic datasets.", "2201.02177"),
        ("2","Nanda et al. (2023). Progress measures for grokking via mechanistic interpretability.", "2301.05217"),
        ("3","Janati et al. (2026). Post-grokking collapse at the representation–readout interface in Muon-trained transformers.", "2608.07436"),
        ("4","Lee et al. (2024). Grokfast. Implementation of the decoder block.", "https://github.com/ironjr/grokfast/blob/93b2248e351d4bb9e4dda8ac32a6999b8970404b/main.py#L16-L40"),
        ("5","Amsel et al. (2026). The Polar Express. Optimal matrix sign methods and their application to the Muon algorithm.", "2505.16932"),
        ("6","Che (2026). Second-order Muon done right. A principled marriage of spectral geometry and curvature.", "2608.09763"),
        ("7","Hübler et al. (2026). Muown implicitly performs angular step-size decay.", "2606.23637"),
        ("8","Barron et al. (2026). A fix for softmax and cross-entropy.", "2610.31642"),
        ("9","Prieto et al. (2025). Grokking at the edge of numerical stability.", "2501.04697"),
        ("10","Hampton et al. (2026). Dissecting geometric constraints in grokking. Interaction-dependent acceleration in modular arithmetic.", "2611.03156"),
        ("11","SciPy. Exact binomial proportions and confidence limits.", "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html"),
        ("12","Volchkov and Rivlin. Clip to Grok. Weight norm clipping for accelerated generalization.", "https://github.com/NiftyliuS/cliptogrok/blob/ae365513f6c4795dc1c8adf2815314b48e5d6832/cliptogrok.pdf"),
        ("13","OpenAI. Transformer block in the original grok repository.", "https://github.com/openai/grok/blob/3d64b1d8c1d595dd8ebdb7771998823f1b14c7b3/grok/transformer.py#L201-L236"),
        ("P","Original registration and amendments, including hypotheses H1 to H6.",f"{REPO}/blob/{d.rev}/reports/preregistration.md"),
        ("D",f"Reconstructed run index with raw paths and hashes. Archive revision {d.rev[:10]}.",f"{REPO}/blob/main/docs/data/audit.json"),
        ("I","Archived implementation of the data, model, loss, optimizer, trainer and diagnostics.",f"{REPO}/tree/{d.rev}/src/fastgrok"),
    ]
    for key, title, source in refs:
        p.p(f"<b>[{key}]</b>   " + link(source if source.startswith("http") else arxiv+source,title),
            8.5, "Sans", INK, 3.8)
    p.p("See the " + link(f"{REPO}/blob/main/reports/standardized-methods-review.md","methods guide")
        + " for signed-rank tests, paired binary outcomes and multiplicity, and the "
        + link(f"{REPO}/blob/main/reports/literature-review.md","literature review") + " for further sources.",
        8.4,"Sans",GRAY,6)
    p.rule(p.y)
    p.y -= 7


def independent(p, d):
    """Report the frozen sample and retrospective sensitivity in the manuscript."""
    from january_tables import differences, load, summary
    rows, scores = load()
    coverage, counts, example, cadence = summary(rows, scores)
    p.page("Appendix C   Which conclusions survive a recheck?")
    p.p(coverage + " " + cadence, size=9.4)
    p.h("C.1   Omitting a matched seed")
    p.p("Each cell gives the recipe median minus the Muon median. Negative favors the recipe. "
        "Omitting a seed leaves two observations per arm, whose median is their mean.", size=9.4)
    p.table(["Table 9", "Recipe", "Quantity", "All", "Omit 101", "Omit 102", "Omit 103"],
            list(differences(rows)), [86,49,86,65,72,73,73], size=8.3, row_h=14, left=3)
    p.cap("One layer uses the 30% split and two layers use the 50% split in Table 3. Start and "
          "verification are cumulative training seconds. The configurations were selected using the "
          "same seeds. The omissions assess sensitivity conditional on that selection.")
    p.p("B retains its advantage in updates and training time to onset in every omission. "
        "Muon retains its lower training time through verification. For A, one-layer updates and "
        "two-layer time to onset can change direction. These data cannot establish end-to-end speed.", size=9.4)
    p.h("C.2   Checking the saved models independently")
    p.p(counts + " We rebuilt the forward pass in double precision with explicit masked attention. "
        "For addition, after subtracting the mean over inputs from each numeric score, averaging "
        "scores at fixed modular sum projects onto the diagonal Fourier subspace. The ratio of "
        "projected to original squared norm checks the spectral calculation independently.", size=9.4)
    p.p(example + " These checks concern terminal states.", size=9.4)
    p.cap("See the " + link(f"{REPO}/blob/main/reports/january-protocol.md", "selection protocol") +
          ", " + link(f"{REPO}/blob/main/reports/generated/january.md", "evidence and individual runs") +
          " and " + link(f"{REPO}/blob/main/reports/reviews/2027-01-01-independent.md", "independent review") +
          ". The nearby one-layer Muon control has different decay from the selected baseline. "
          "Historical StableMax curves use reference softmax loss, distinct from StableMax log loss.")


def main():
    """Publish only after a complete, readable PDF has been generated."""
    fonts()
    d = Study()
    # Fix the release date to the study snapshot. SOURCE_DATE_EPOCH can override it.
    date = datetime.fromtimestamp(int(os.environ.get("SOURCE_DATE_EPOCH","1798761600")),timezone.utc)
    target = OUT / "paper.pdf"
    temp = target.with_suffix(".pdf.tmp")
    paper = Paper(temp, date.strftime("%d %B %Y"))
    pages = (overview, methods, updates, endpoint, results, controls, examples, inference, bibliography, appendix, verification, independent)
    for section in pages:
        section(paper,d)
    paper.rule(paper.y)
    paper.y -= 7
    paper.p("<b>AI disclosure.</b> Codex wrote this codebase and paper to the exact specification "
            "provided by a human. Human cleanup and rewriting are in progress.",8.4,"Sans",GRAY)
    paper.finish()
    paper.c.save()
    doc = PdfReader(str(temp))
    if len(doc.pages)!=len(pages) or "AI disclosure" not in doc.pages[-1].extract_text():
        raise ValueError("Incomplete manuscript")
    temp.replace(target)
    s = d.summary
    (OUT / "summary.md").write_text(
        f"# {TITLE}\n\n"
        f"{d.sentence()}\n\n"
        f"{d.clock_comparison()} See [verification times and late crossings](generated/verification.md).\n\n"
        f"A sustained crossing requires every recorded evaluation for the next {d.horizon:,} "
        "updates to stay at or above 99% in these comparisons. A first crossing can disappear. "
        f"Of {s['runs']} archived summaries across all tasks and budgets, {d.first} reached 99% "
        f"by the deadline and {d.retained} met their configured retention rule. "
        f"{s['collapsed']} runs had an observed drop below 95% after a first 99% crossing. "
        f"{d.failure_message} [Failed run](../{d.cells['OF'][0]['source']}).\n\n"
        f"The [archived CPU check](../results/audit/endpoints.json) covered "
        f"{len(d.endpoint_data['splits'])} splits and {len(d.endpoint_data['checkpoints'])} saved "
        "checkpoints. See [the checkpoint ledger](generated/endpoints.md) and [paper §8.3](paper.pdf#page=8) for accuracy on inputs whose reversal was also held out and the "
        "[paired comparisons](generated/paired.md) for seed-level uncertainty. "
        "The [historical selective check](reviews/method-fidelity.md) addressed final Harmonic decisions. "
        "The [monitoring check](generated/monitoring.md) distinguishes valid observations from logged rows.\n\n"
        "A [post hoc Fourier check](../results/audit/fourier.json) added frequency pairs in order "
        "of decreasing power, testing projected accuracy after each addition with numeric classes "
        f"and the full vocabulary. {d.fourier_check}\n\n"
        "The same seeds informed selection and evaluation. Historical monitoring could miss brief "
        "failures and the two-layer model differs from the original Power and Grokfast implementations. "
        "The registered confirmation, causal and systems claims remain unresolved.\n\n"
        "The [independent CPU review](reviews/2027-01-01-independent.md) reconstructed the histories and "
        "tested the sensitivity of the addition rankings to each seed. See [the evidence](generated/january.md) "
        "for agreement on selected final predictions and a high-power, low-accuracy counterexample.\n\n"
        "Read the [paper](paper.pdf), [registered criteria](preregistration.md), "
        "[reconstructed run index](../docs/data/audit.json), [technical review](reviews/technical-audit.md) "
        "and [reproduction guide](../docs/reproduction.md).\n", encoding="utf-8")


if __name__ == "__main__":
    main()
