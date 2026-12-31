"""Algebraic datasets split by ordered pair on the requested device.

Global context:
    Generates canonical modular-addition datasets matching Nanda et al. (2023,
    arXiv:2301.05217; `Na00s/muon-grokking/data.py`) and Power et al. (2022,
    arXiv:2201.02177; `NiftyliuS/cliptogrok/datasets.py`), plus mandatory
    non-commutative controls (S5 permutation composition, modular division mod 97)
    and a random-label negative control. An addition pair and its reversal
    can fall in different partitions. This is not a split by unordered pair.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from fastgrok.config import TaskConfig


@dataclass
class DatasetBundle:
    """Container holding train/test tensors and task metadata."""

    train_inputs: torch.Tensor  # (N_train, seq_len) int64
    train_targets: torch.Tensor  # (N_train,) int64
    test_inputs: torch.Tensor  # (N_test, seq_len) int64
    test_targets: torch.Tensor  # (N_test,) int64
    all_inputs: torch.Tensor  # (N_total, seq_len) int64 (for 2D DFT logit grid)
    all_targets: torch.Tensor  # (N_total,) int64
    train_mask: torch.Tensor  # (N_total,) bool mask on canonical (a, b) grid
    vocab_size: int
    num_classes: int
    seq_len: int
    modulus: int
    task_name: str
    op_symbol: str

    def format_example(self, inp: torch.Tensor, target: int, pred: Optional[int] = None) -> str:
        """Render a human-readable equation string for live dashboards and reports."""
        toks = inp.detach().cpu().tolist()
        a, b = (toks[0], toks[1]) if len(toks) == 3 else (toks[0], toks[2])
        if self.task_name.startswith("s5"):
            base = f"perm[{b}] ∘ perm[{a}] (S5) = perm[{target}]"
        else:
            base = f"{a} {self.op_symbol} {b} (mod {self.modulus}) = {target}"
        if pred is not None:
            mark = "OK" if pred == target else "MISS"
            return f"{base} | pred={pred} [{mark}]"
        return base


def _build_s5_tables() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct all 120 x 120 = 14,400 S5 permutation composition pairs b ∘ a = b[a].

    Local explanation:
        Enumerates all 5! = 120 permutations in lexicographic order and maps each
        ordered pair (a, b) to the index of their composition b[a] (non-abelian).
    Global context:
        Matches `NiftyliuS/cliptogrok/datasets.py::permutation_s5_data` and
        Power et al. (2022, arXiv:2201.02177) / Yildirim (2026, arXiv:2603.05228 Table 4).
    """
    perms = [np.array(p, dtype=np.int64) for p in itertools.permutations(range(5))]
    perm_to_idx = {tuple(p.tolist()): idx for idx, p in enumerate(perms)}
    n = len(perms)
    a_list = np.repeat(np.arange(n, dtype=np.int64), n)
    b_list = np.tile(np.arange(n, dtype=np.int64), n)
    c_list = np.empty(n * n, dtype=np.int64)
    for i, pa in enumerate(perms):
        row_offset = i * n
        for j, pb in enumerate(perms):
            # Apply a first, then b. The order matters for this non-abelian group.
            c_list[row_offset + j] = perm_to_idx[tuple(pb[pa].tolist())]
    return (
        torch.from_numpy(a_list),
        torch.from_numpy(b_list),
        torch.from_numpy(c_list),
    )


def build_dataset(cfg: TaskConfig, device: torch.device) -> DatasetBundle:
    """Build disjoint train/test algebraic dataset tensors on `device`.

    Local explanation:
        Generates the complete ordered operand grid, builds the exact token layout
        (`nanda`: `[a, b, =]` or `power`: `[a, op, b, =]`), shuffles indices with an
        isolated CPU `torch.Generator(seed=cfg.split_seed)` so splits depend ONLY on
        `split_seed`, verifies zero train/test overlap, and transfers to `device`.
    Global context:
        Separating `split_seed` from optimizer randomness guarantees paired confirmation
        seeds `{0..19}` evaluate every optimizer on the exact same train/test partition.
    """
    p = cfg.modulus
    if cfg.name in ("mod_add_nanda", "mod_sub_nanda", "random_label_nanda"):
        vals = torch.arange(p, dtype=torch.long)
        a, b = torch.meshgrid(vals, vals, indexing="ij")
        a, b = a.reshape(-1), b.reshape(-1)
        eq_tok = torch.full_like(a, p)
        all_inputs = torch.stack([a, b, eq_tok], dim=1)  # (p^2, 3)
        if cfg.name == "mod_sub_nanda":
            all_targets = (a - b) % p
            op_symbol = "-"
        elif cfg.name == "random_label_nanda":
            # Independent uniform draws with replacement provide a negative control.
            lbl_gen = torch.Generator().manual_seed(cfg.split_seed + 999_983)
            all_targets = torch.randint(0, p, size=(len(a),), generator=lbl_gen, dtype=torch.long)
            op_symbol = "?rand?"
        else:
            all_targets = (a + b) % p
            op_symbol = "+"
        vocab_size = p + 1
        num_classes = p
        seq_len = 3
        modulus = p

    elif cfg.name in ("mod_add_power", "mod_div_power"):
        if cfg.name == "mod_add_power":
            x = torch.arange(p, dtype=torch.long)
            y = torch.arange(p, dtype=torch.long)
            a, b = torch.meshgrid(x, y, indexing="ij")
            a, b = a.reshape(-1), b.reshape(-1)
            all_targets = (a + b) % p
            op_symbol = "+"
        else:
            # Modular division (a * b^{-1}) mod p for 0 <= a < p, 1 <= b < p (requires prime p).
            if p < 2 or any(p % d == 0 for d in range(2, int(p**0.5) + 1)):
                raise ValueError(f"mod_div_power requires prime modulus p, got {p}")
            x = torch.arange(p, dtype=torch.long)
            y = torch.arange(1, p, dtype=torch.long)
            a, b = torch.meshgrid(x, y, indexing="ij")
            a, b = a.reshape(-1), b.reshape(-1)
            inv_table = torch.tensor([0] + [pow(i, -1, p) for i in range(1, p)], dtype=torch.long)
            all_targets = (a * inv_table[b]) % p
            op_symbol = "/"
        eq_tok = torch.full_like(a, p)
        op_tok = torch.full_like(a, p + 1)
        # 4-token prompt [a, op, b, =] predicting target c at the final token position.
        all_inputs = torch.stack([a, op_tok, b, eq_tok], dim=1)
        vocab_size = p + 2
        num_classes = vocab_size if cfg.power_exact_vocab_logits else p
        seq_len = 4
        modulus = p

    elif cfg.name in ("s5_power", "s5_nanda"):
        a, b, all_targets = _build_s5_tables()
        modulus = 120
        op_symbol = "o"
        if cfg.name == "s5_power":
            eq_tok = torch.full_like(a, 120)
            op_tok = torch.full_like(a, 121)
            all_inputs = torch.stack([a, op_tok, b, eq_tok], dim=1)
            vocab_size = 122
            num_classes = vocab_size if cfg.power_exact_vocab_logits else 120
            seq_len = 4
        else:
            eq_tok = torch.full_like(a, 120)
            all_inputs = torch.stack([a, b, eq_tok], dim=1)
            vocab_size = 121
            num_classes = 120
            seq_len = 3
    else:
        raise ValueError(f"Unknown task name: {cfg.name}")

    # Deterministically split into strictly disjoint train and test subsets.
    n_total = len(all_inputs)
    n_train = int(cfg.train_fraction * n_total)
    if not (0 < n_train < n_total):
        raise ValueError(f"Invalid train_fraction={cfg.train_fraction} for n_total={n_total}")

    gen = torch.Generator().manual_seed(cfg.split_seed)
    perm = torch.randperm(n_total, generator=gen)
    train_idx = perm[:n_train]
    test_idx = perm[n_train:]

    # Explicit anti-leakage assertion on disjoint split indices.
    train_mask = torch.zeros(n_total, dtype=torch.bool)
    train_mask[train_idx] = True
    assert not bool(train_mask[test_idx].any()), "Train/test data leakage detected!"

    return DatasetBundle(
        train_inputs=all_inputs[train_idx].to(device=device, non_blocking=True),
        train_targets=all_targets[train_idx].to(device=device, non_blocking=True),
        test_inputs=all_inputs[test_idx].to(device=device, non_blocking=True),
        test_targets=all_targets[test_idx].to(device=device, non_blocking=True),
        all_inputs=all_inputs.to(device=device, non_blocking=True),
        all_targets=all_targets.to(device=device, non_blocking=True),
        train_mask=train_mask.to(device=device, non_blocking=True),
        vocab_size=vocab_size,
        num_classes=num_classes,
        seq_len=seq_len,
        modulus=modulus,
        task_name=cfg.name,
        op_symbol=op_symbol,
    )
