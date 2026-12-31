"""Use the same method names in articles, tables and checkpoint descriptions."""


def caption(name: str) -> str:
    """Translate historical shorthand without overwriting the archived run label."""
    for old, new in (
        ("Unscaled C-Muon", "C-Muon (mask rescaled, decay unscaled)"),
        ("CandB-RunnerUp", "Candidate B alternative"),
        ("GradNorm + AdamW", "Global gradient normalization + AdamW"),
        ("Lean5 (unit scale,", "Unit-scale Muon (Lean5 run ID,"),
        ("NorMuon (PE5", "AdaptiveMuon (NorMuon run ID, PE5"),
        ("Power2L", "Local two-layer model"),
        ("exact fp64-CE", "CE on float64-cast logits"),
        ("verbatim cliptogrok", "Clip to Grok adaptation"),
        ("Hampton", "three-matrix"),
        ("Fastest Single Baseline", "Selected baseline"),
    ):
        name = name.replace(old, new)
    return name


def rounded_score(value: float, places: int = 4) -> str:
    """Distinguish rounded endpoints from recorded zeros and ones."""
    shown = f"{value:.{places}f}"
    if 0 < value < 1 and float(shown) == 1:
        return f">{1 - 10**-places:.{places}f}"
    if 0 < value < 1 and float(shown) == 0:
        return f"<{10**-places:.{places}f}"
    return shown
