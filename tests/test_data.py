"""Unit tests for algebraic datasets, disjoint splits, and negative controls."""

import torch

from fastgrok.config import TaskConfig
from fastgrok.data import build_dataset


def test_nanda_mod_add_split_disjoint_and_exact_counts():
    cfg = TaskConfig(name="mod_add_nanda", modulus=113, train_fraction=0.30, split_seed=101)
    ds = build_dataset(cfg, device=torch.device("cpu"))
    assert len(ds.train_inputs) == 3830
    assert len(ds.test_inputs) == 8939
    assert ds.vocab_size == 114
    assert ds.num_classes == 113
    assert ds.seq_len == 3

    # Verify exact modular addition labels and zero pair overlap.
    tr_pairs = set(map(tuple, ds.train_inputs[:, :2].tolist()))
    te_pairs = set(map(tuple, ds.test_inputs[:, :2].tolist()))
    assert len(tr_pairs & te_pairs) == 0
    assert len(tr_pairs) + len(te_pairs) == 113 * 113
    assert torch.equal((ds.all_inputs[:, 0] + ds.all_inputs[:, 1]) % 113, ds.all_targets)


def test_power_mod_add_and_mod_div_exact_arithmetic():
    cfg_add = TaskConfig(name="mod_add_power", modulus=97, train_fraction=0.50, split_seed=101)
    ds_add = build_dataset(cfg_add, device=torch.device("cpu"))
    assert len(ds_add.train_inputs) == 4704
    assert len(ds_add.test_inputs) == 4705
    assert ds_add.vocab_size == 99
    assert ds_add.seq_len == 4

    cfg_div = TaskConfig(name="mod_div_power", modulus=97, train_fraction=0.50, split_seed=101)
    ds_div = build_dataset(cfg_div, device=torch.device("cpu"))
    assert len(ds_div.all_inputs) == 97 * 96
    # Verify (b * (a / b)) mod 97 == a mod 97 for every example.
    a = ds_div.all_inputs[:, 0]
    b = ds_div.all_inputs[:, 2]
    assert torch.equal((b * ds_div.all_targets) % 97, a % 97)


def test_s5_non_commutativity_and_disjoint_split():
    cfg = TaskConfig(name="s5_power", train_fraction=0.50, split_seed=101)
    ds = build_dataset(cfg, device=torch.device("cpu"))
    assert len(ds.all_inputs) == 120 * 120
    assert len(ds.train_inputs) == 7200
    assert len(ds.test_inputs) == 7200
    # Verify S5 composition table is genuinely non-commutative: exists (a, b) with a o b != b o a.
    table = ds.all_targets.view(120, 120)
    assert not torch.equal(table, table.T)


def test_random_label_control_differs_from_true_addition():
    ds_true = build_dataset(TaskConfig(name="mod_add_nanda", modulus=23, split_seed=101), torch.device("cpu"))
    ds_rand = build_dataset(TaskConfig(name="random_label_nanda", modulus=23, split_seed=101), torch.device("cpu"))
    # Identical split indices but independent random labels.
    assert torch.equal(ds_true.train_inputs, ds_rand.train_inputs)
    acc_match = float((ds_true.test_targets == ds_rand.test_targets).float().mean().item())
    assert acc_match < 0.25
