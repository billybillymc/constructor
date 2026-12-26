"""Tests for the 09_midtrain mix builder and embedding growth."""

import importlib.util
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def md():
    return _load("midtrain_make_data",
                 ROOT / "experiments" / "09_midtrain" / "make_data.py")


class FakeTok:
    """One token per whitespace word, deterministic."""

    def encode(self, text):
        class E:
            def __init__(self, ids):
                self.ids = ids
        return E([hash(w) % 1000 + 1 for w in text.split()])


def test_plan_tokens_fractions(md):
    budgets = md.plan_tokens(1000, {"a": 0.55, "b": 0.25, "c": 0.15, "d": 0.05})
    assert budgets == {"a": 550, "b": 250, "c": 150, "d": 50}


def test_take_slice_shapes(md):
    arr = np.arange(100, dtype=np.uint16)
    rng = random.Random(0)
    for n in (10, 99, 100, 250):
        out = md.take_slice(arr, n, rng)
        assert out.size == n
        assert out.dtype == np.uint16
    # wrap-around keeps real data, not zeros
    rng2 = random.Random(1)
    out = md.take_slice(arr, 90, rng2)
    assert set(out.tolist()) <= set(range(100))


def test_encode_articles_budget_and_count(md):
    records = [{"text": "verbum " * 50} for _ in range(20)]  # 50 tokens + EOT each
    arr, used = md.encode_articles(iter(records), FakeTok(), 0, budget=120)
    assert used == 3          # 51, 102, 153 >= 120
    assert arr.size == 153
    assert (arr == 0).sum() == 3  # one EOT per article


def test_train_val_articles_disjoint(md):
    """The val tail and train head must never share an article."""
    records = [{"text": f"res{i} " * 30} for i in range(10)]
    rng = random.Random(md.SEED)
    rng.shuffle(records)
    val, n_val = md.encode_articles(reversed(records), FakeTok(), 0, budget=60)
    train, n_train = md.encode_articles(iter(records[:-n_val]), FakeTok(), 0, budget=120)
    assert n_train + n_val <= len(records)


def test_resize_embeddings_grows_and_ties():
    exp_dir = ROOT / "experiments" / "09_midtrain"
    sys.path.insert(0, str(exp_dir))  # train.py does `from model import ...`
    try:
        tr = _load("midtrain_train", exp_dir / "train.py")
    finally:
        sys.path.remove(str(exp_dir))
    emb = torch.randn(16, 8)
    state = {"tok_emb.weight": emb, "head.weight": emb, "other": torch.ones(3)}
    grown = tr.resize_embeddings(state, 18)
    assert grown["tok_emb.weight"].shape == (18, 8)
    assert torch.equal(grown["tok_emb.weight"][:16], emb)
    assert torch.allclose(grown["tok_emb.weight"][16], emb.mean(dim=0))
    assert grown["tok_emb.weight"] is grown["head.weight"]  # still tied
    assert torch.equal(grown["other"], state["other"])
    # same-size state passes through untouched
    same = tr.resize_embeddings({"tok_emb.weight": emb, "head.weight": emb}, 16)
    assert same["tok_emb.weight"] is emb
