"""CPU raster artwork for the paper and public gallery.

The poster and animation use the same fixed screening configurations as the
explorer. Pillow's drawing primitives and DejaVu from Matplotlib make every
label editable. See https://pillow.readthedocs.io/en/stable/reference/ImageDraw.html
and https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html#gif .
"""

from functools import lru_cache
from statistics import median

import matplotlib as mpl
from PIL import Image, ImageDraw, ImageFont

INK, SUB, PAPER, LINE = "#14233e", "#475978", "#f7f8fb", "#d1dae9"
TEAL, BLUE, ORANGE, PURPLE = "#047962", "#3451bf", "#b4411e", "#7850aa"
COLORS = (TEAL, BLUE, ORANGE, PURPLE)
LABELS = ("B · Angular variant", "Muon", "A · Go-MUON + clip", "AdamW")
WHITE = "#ffffff"


@lru_cache(maxsize=64)
def font(size, face):
    """Use bundled open fonts, independent of OS font lookup."""
    family = {"b": "Sans-Bold", "r": "Sans", "s": "Serif", "m": "SansMono"}[face]
    return ImageFont.truetype(f"{mpl.get_data_path()}/fonts/ttf/DejaVu{family}.ttf", size)


class Canvas:
    """Small set of aligned, bounded marks shared by the publication layouts."""

    def __init__(self, width, height, background=WHITE):
        self.image = Image.new("RGB", (width, height), background)
        self.d = ImageDraw.Draw(self.image)

    def label(self, x, y, text, size, face="r", color=INK, align="l", limit=None):
        """Measure before rendering to avoid labels clipping at narrow boundaries."""
        txt = str(text)
        while limit and self.d.textlength(txt, font=font(size, face)) > limit:
            size -= 1
        face_font = font(size, face)
        bounds = self.d.textbbox((x, y), txt, font=face_font, anchor=align + "m")
        assert bounds[0] >= 0 and bounds[2] <= self.image.width and bounds[3] <= self.image.height, (txt, bounds)
        self.d.text((x, y), txt, font=face_font, fill=color, anchor=align + "m")

    def box(self, x, y, width, height, color=PAPER, radius=18):
        self.d.rounded_rectangle((x, y, x + width, y + height), radius, fill=color)

    def line(self, a, b, color=LINE, weight=3):
        self.d.line([a, b], fill=color, width=weight)

    def dot(self, x, y, radius, color):
        self.d.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)

    def arrow(self, x1, x2, y):
        self.line((x1, y), (x2, y), SUB, 5)
        self.d.polygon([(x2, y), (x2 - 20, y - 12), (x2 - 20, y + 12)], fill=SUB)

    def save(self, path):
        self.image.save(path, dpi=(160, 160))


def configuration(r):
    """Expose the main selected settings without assigning any causal effect."""
    clip = f"clip {r['clip']:g}" if r["clip"] else "no clip"
    return f"lr {r['lr']:g}   /   wd {r['wd']:g}   /   {clip}"


def draw_architecture(art, rows, ref):
    """Show the two archived Track 1A forward paths in src/fastgrok/models.py."""
    power = next(r for r in rows if r["task"] == "mod_add_power" and r["track"] == "1A")
    c = Canvas(2400, 1300)
    c.label(68, 80, "How the transformers predict a sum", 74, "s")
    c.label(70, 169, "Track 1A    /    Modular addition    /    The prompt ends before the answer.", 39, "r", SUB)
    for i, (r, color, tag, prompt, activation) in enumerate((
        (ref, TEAL, "Nanda-style", "[ a, b, = ]", "ReLU"),
        (power, BLUE, "Local Power variant", "[ a, +, b, = ]", "GELU"),
    )):
        m = r["model"]
        y = 257 + 435 * i
        c.box(65, y, 2270, 375)
        c.label(110, y+57, f"{tag}    /    modulus {r['modulus']}    /    {r['parameters']:,} trainable parameters", 42, "b", color)
        parts = [
            ("Prompt", prompt, f"{3 + i} tokens"),
            ("Embeddings", "Token + position", f"width {m['d_model']}"),
            ("Causal attention", f"{m['num_heads']} heads", "residual addition"),
            ("Feedforward", f"{activation} · width {m['d_mlp']}", "residual addition"),
            ("Readout", "At the = token", f"{r['modulus'] + i*2} scores"),
        ]
        for j, (head, mid, foot) in enumerate(parts):
            x = 107 + 449*j
            c.box(x, y+110, 387, 180, WHITE)
            c.label(x+193, y+148, head, 34, "b", INK, "m")
            c.label(x+193, y+204, mid, 34, "r", color, "m")
            c.label(x+193, y+256, foot, 32, "r", SUB, "m")
            if j < len(parts)-1:
                c.arrow(x+396, x+439, y+200)
        note = ("No layer normalization. Linear maps omit biases." if not i else
                "Unnormalized skip path. Normalize before each sublayer and before readout. Two extra token scores.")
        c.label(110, y+334, f"Attention → feedforward, repeated {m['num_layers']}×.  {note}", 34, "r", SUB, limit=2170)
    c.label(70, 1170, "Training compares the scores with (a + b) mod p. Evaluation takes the class with the highest score.", 39, "b", limit=2260)
    c.label(70, 1241, "Sources    /    src/fastgrok/{data,models}.py    ·    results/stage3, stage4    ·    Power et al. (2022)    ·    Nanda et al. (2023)", 32, "r", SUB)
    c.save(art / "architecture.png")


def draw_experiment(art, groups):
    """Explain the actual measurement window with a non-truncated example."""
    r = groups[0][0]
    c = Canvas(2400, 1060)
    c.label(64, 77, "When does held-out accuracy stay high?", 72, "s")
    c.label(68, 166, f"One-layer addition screen    /    seed {r['seed']}    /    {LABELS[0]}    /    {configuration(r)}", 39, "r", SUB)
    train = int(r["modulus"]**2 * r["fraction"])
    blocks = [
        ("Split ordered pairs", f"{train:,} for training", f"{r['modulus']**2 - train:,} held out"),
        ("Fit on training pairs", "Full batch · log1p CE", "Update model weights"),
        ("Evaluate both sets", "Check accuracy at", "recorded steps only"),
        ("Score the run", f"Search up to {r['search']:,} steps", f"Verify for {r['horizon']:,} more"),
    ]
    for j, (head, line1, line2) in enumerate(blocks):
        x = 65 + 580*j
        c.box(x, 236, 524, 225, PAPER)
        c.label(x+262, 284, head, 39, "b", INK, "m", 485)
        c.label(x+262, 355, line1, 38, "r", BLUE, "m")
        c.label(x+262, 409, line2, 36, "r", SUB, "m")
        if j < 3:
            c.arrow(x+530, x+570, 349)
    start, end = r["sustained"], r["sustained"] + r["horizon"]
    assert start is not None and end <= r["steps"]
    left, right, y = 92, 2284, 724
    scale = lambda t: left + (right-left)*t/end
    c.label(69, 548, "Recorded example", 44, "b")
    c.label(2331, 548, "Horizontal distance is proportional to optimizer steps", 35, "r", SUB, "r")
    c.line((left,y), (right,y), LINE, 17)
    c.line((scale(start), y), (right,y), TEAL, 17)
    for step, color in [(0, SUB), (r["train"], BLUE), (start, TEAL), (end, TEAL)]:
        c.dot(scale(step), y, 19, WHITE)
        c.dot(scale(step), y, 14, color)
    c.label(left, y+60, "0", 37, "b", SUB)
    c.line((scale(r["train"]), y-28), (scale(r["train"]), y-76), BLUE)
    c.label(scale(r["train"]), y-101, f"Train ≥99% at {r['train']:,}", 37, "b", BLUE)
    c.line((scale(start), y+29), (scale(start), y+80), TEAL)
    c.label(scale(start), y+115, f"Held out ≥99% at {start:,}", 38, "b", TEAL)
    c.label(right, y+60, f"Verified at {end:,}", 37, "b", TEAL, "r")
    c.label(1427, y-70, f"At least 99% at each evaluation for {r['horizon']:,} steps", 38, "b", TEAL, "m")
    c.label(69, 938, "A later dip inside the window disqualifies that crossing. A run can finish above 99% and still miss the criterion.", 35, "r", INK, limit=2260)
    c.label(69, 1007, f"Source    /    results/{r['stage']}/{r['id']}.json    ·    eval_history", 31, "m", SUB)
    c.save(art / "experiment.png")


def time_label(r):
    """Keep failures in the comparison without inventing event times."""
    return f"{r['sustained']:,}" if r["sustained"] is not None else "DNF"


def summary(group):
    events = [r["sustained"] for r in group if r["sustained"] is not None]
    return f"{median(events):,.0f}" if len(events) == len(group) else "—"


def results_table(c, groups, x, y, width):
    """Use all seed values as the uncertainty display, with no error-bar inference."""
    headings = ["Selected configuration", "Median"] + [f"Seed {r['seed']}" for r in groups[0]]
    size = int(width * .019)
    xs = [x, x+.50*width, x+.67*width, x+.82*width, x+.97*width]
    for j, name in enumerate(headings):
        c.label(xs[j], y, name, size, "b", SUB, "r" if j else "l")
    for i, group in enumerate(groups):
        top = y+size*(2+3.45*i)
        c.line((x, top-size), (x+width, top-size))
        c.dot(x+size*.22, top, size*.22, COLORS[i])
        c.label(x+size*.9, top, LABELS[i], size, "b", COLORS[i])
        c.label(x+size*.9, top+size*1.35, configuration(group[0]), int(.79*size), "r", SUB)
        values = [summary(group)] + [time_label(r) for r in group]
        for j, val in enumerate(values, 1):
            c.label(xs[j], top+.45*size, val, int(size*1.14), "b" if j == 1 else "m",
                    INK if val != "DNF" else ORANGE, "r")


def draw_social(art, groups):
    """Share the selected example and all its screening seeds, including misses."""
    r = groups[0][0]
    c = Canvas(2000, 1125)
    c.box(0, 0, 2000, 255, INK, 0)
    c.label(75, 58, f"HYPERCURIOUS LAB     /     MODULAR ADDITION     /     MOD {r['modulus']}     /     {r['fraction']:.0%} TRAIN", 31, "b", "#80e6d2")
    c.label(68, 142, "Which settings took fewer updates?", 78, "s", WHITE)
    c.label(75, 215, f"One-layer transformer   ·   First step with ≥99% held-out accuracy at every check for {r['horizon']:,} more steps", 36, "r", WHITE, limit=1850)
    results_table(c, groups, 75, 322, 1840)
    c.box(64, 856, 1869, 185, PAPER)
    c.label(100, 905, "Screening only. The same seeds guided tuning, so a fresh comparison is still needed.", 39, "b", INK, limit=1785)
    c.label(100, 974, f"DNF = no qualifying start by {r['search']:,} steps. Median shown only when every seed qualifies.", 33, "r", SUB)
    c.label(75, 1082, "Source    /    results/stage2 + stage3     ·     lr = learning rate     ·     wd = weight decay     ·     clip = row norm limit", 29, "r", SUB)
    c.save(art / "social.png")


def plot_curves(c, groups, x, y, w, h, end, until, scale=1):
    """Connect only observed points and stop each trace when its run stops."""
    for p in (0, 25, 50, 75, 100):
        yt = y+h*(1-p/100)
        c.line((x, yt), (x+w, yt), LINE, 2*scale)
        c.label(x-18*scale, yt, f"{p}%", 19*scale, "r", SUB, "r")
    for i in range(6):
        xt = x+w*i/5
        c.label(xt, y+h+30*scale, f"{round(end*i/5):,}", 19*scale, "r", SUB, "m")
    for i, group in reversed(list(enumerate(groups))):
        points = [(x+w*step/end, y+h*(1-test)) for step, test, *_ in group[0]["curves"] if step <= until]
        if len(points) > 1:
            c.d.line(points, fill=COLORS[i], width=4*scale, joint="curve")
        if points:
            c.dot(*points[-1], 5*scale, COLORS[i])


def draw_animation(art, groups):
    """Full recorded trajectories, labeled separately from the sustained endpoints."""
    ref = groups[0][0]
    end = max(r[0]["steps"] for r in groups)
    frames = []
    for frame in range(61):
        c = Canvas(1200, 650)
        until = round(frame*end/60)
        c.label(44, 44, f"Held-out accuracy  /  seed {ref['seed']}", 38, "s")
        c.label(1155, 44, f"STEP  {until:,}", 25, "b", TEAL, "r")
        c.label(46, 90, f"Addition mod {ref['modulus']}   ·   one layer   ·   {ref['fraction']:.0%} training   ·   full batch   ·   screening", 21, "r", SUB)
        plot_curves(c, groups, 101, 151, 777, 354, end, until)
        for i, group in enumerate(groups):
            c.dot(929, 179+89*i, 6, COLORS[i])
            c.label(946, 180+89*i, LABELS[i], 20, "b", COLORS[i], limit=240)
            c.label(946, 211+89*i, f"Sustained   {time_label(group[0])}", 18, "r", SUB)
        c.label(490, 570, "Optimizer step", 20, "b", SUB, "m")
        c.label(46, 617, f"Lines end at the last check. Labels show starts with ≥99% at every check for {ref['horizon']:,} more steps.", 20, "r", SUB, limit=1110)
        frames.append(c.image.quantize(colors=128))
    frames[0].save(art / "comparison.gif", save_all=True, append_images=frames[1:],
                   duration=[100] * (len(frames)-1) + [2300], loop=0, disposal=2)


def draw_poster(art, rows, groups):
    """Print layout with a methods diagram, trajectories, tabular results and limitations."""
    r = groups[0][0]
    c = Canvas(3200, 4000)
    c.box(0, 0, 3200, 610, INK, 0)
    c.label(138, 106, "HYPERCURIOUS LAB     /     MACHINE LEARNING     /     SCREENING RESULTS", 46, "b", "#87e8d2")
    c.label(128, 268, "Faster grokking in toy transformers?", 142, "s", WHITE, limit=2940)
    c.label(138, 410, "Measuring how soon a small model generalizes beyond the addition pairs it trained on", 62, "r", WHITE, limit=2920)
    c.label(138, 536, "Libor “Burny” Burian     ·     Hypercurious Lab     ·     burian.lib@gmail.com", 47, "r", "#c5d6ef")
    c.label(135, 724, "01    /    Task and measurement", 65, "b", BLUE)
    eq, target, prediction = r["examples"][0]
    for i, (head, lines) in enumerate([
        ("Predict a remainder", [f"{eq} = {target}", f"Seed {r['seed']}, final B prediction = {prediction}", "A held-out example from the archive."]),
        ("Fit the same network", [f"{r['fraction']:.0%} of ordered pairs for training.", f"{r['model']['num_heads']} attention heads, width {r['model']['d_model']}.", "One causal layer with a ReLU MLP."]),
        ("Check stability", [f"Search for {r['search']:,} training steps.", f"Require ≥99% for {r['horizon']:,} more", "at each recorded evaluation."]),
    ]):
        x = 137+i*987
        c.box(x, 805, 946, 370, PAPER, 30)
        c.label(x+45, 878, head, 55, "b", INK, limit=858)
        for j, line in enumerate(lines):
            c.label(x+45, 975+j*71, line, 47, "r", SUB, limit=858)
    c.label(135, 1314, "02    /    Updates on these screening seeds", 65, "b", BLUE)
    c.label(135, 1410, "Start of sustained 99% held-out accuracy. Lower values mean fewer training updates.", 53, "r", SUB)
    results_table(c, groups, 140, 1532, 2910)
    c.label(140, 2373, f"DNF means the step budget expired without a qualifying start. Medians require all {len(groups[0])} events here.", 48, "r", SUB)
    c.label(140, 2449, "lr = learning rate     ·     wd = weight decay     ·     clip = row norm limit     ·     A and B are local optimizer variants.", 43, "r", SUB)
    c.label(135, 2601, "03    /    A closer look at one seed", 65, "b", BLUE)
    c.label(140, 2697, f"Held-out accuracy, seed {r['seed']}   ·   line colors follow the table", 44, "r", SUB)
    plot_curves(c, groups, 290, 2820, 1435, 536, max(g[0]["steps"] for g in groups), max(g[0]["steps"] for g in groups), 2)
    c.label(990, 3493, "Optimizer step   ·   each line ends with its run", 42, "r", SUB, "m")
    c.box(1874, 2691, 1189, 864, "#e5f6f1", 30)
    c.label(1930, 2788, "What this establishes", 63, "b", TEAL)
    for i, txt in enumerate([
        "The median qualifying start for B",
        f"was step {summary(groups[0])} versus {summary(groups[1])} for Muon.",
        "These settings share a step budget.",
        "",
        "The same seeds informed selection.",
        "Each seed changed initialization",
        "and the train/test split. Independent",
        "confirmation remains pending.",
        "",
        "Earlier high accuracy alone cannot",
        "identify the learned mechanism.",
    ]):
        c.label(1930, 2892+59*i, txt, 48, "r", INK, limit=1080)
    c.box(0, 3664, 3200, 336, INK, 0)
    c.label(140, 3745, "Evidence and reproducibility", 53, "b", WHITE)
    c.label(140, 3833, "Power et al. (2022), arXiv:2201.02177    ·    Nanda et al. (2023), arXiv:2301.05217    ·    results/stage2 and stage3", 44, "r", "#ccd9f3", limit=2910)
    c.label(140, 3920, "github.com/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer", 45, "m", "#87e8d2")
    c.save(art / "poster.png")
    # 32 × 40 inches at 100 dpi. Fix PDF dates so identical input has identical metadata.
    c.image.save(art / "poster.pdf", resolution=100, quality=98, subsampling=0,
                 creationDate=None, modDate=None, title="Faster grokking in toy transformers?")


def draw_publication(art, rows, focus):
    """Build the public gallery without hardware acceleration or network requests."""
    draw_architecture(art, rows, focus[0][0])
    draw_experiment(art, focus)
    draw_social(art, focus)
    draw_poster(art, rows, focus)
    draw_animation(art, focus)
