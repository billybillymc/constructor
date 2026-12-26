"""Tests for loquor's sampling (nucleus, repetition penalty, best-of)."""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from loquor.__main__ import (apply_repetition_penalty, chat_complete,
                             filter_top_k, filter_top_p, sample_ids)


def test_filter_top_k():
    logits = torch.tensor([1.0, 3.0, 2.0, 0.0])
    out = filter_top_k(logits.clone(), 2)
    assert out[1] == 3.0 and out[2] == 2.0
    assert out[0] == -float("inf") and out[3] == -float("inf")
    assert torch.equal(filter_top_k(logits.clone(), None), logits)
    assert torch.equal(filter_top_k(logits.clone(), 10), logits)


def test_filter_top_p_keeps_nucleus():
    # probs ~ [0.643, 0.237, 0.087, 0.032] after softmax
    logits = torch.tensor([4.0, 3.0, 2.0, 1.0])
    out = filter_top_p(logits.clone(), 0.8)
    # 0.643 < 0.8, 0.643+0.237=0.88 >= 0.8 -> keep the first two, drop the rest
    assert out[0] == 4.0 and out[1] == 3.0
    assert out[2] == -float("inf") and out[3] == -float("inf")


def test_filter_top_p_always_keeps_one():
    logits = torch.tensor([5.0, 0.0, 0.0])
    out = filter_top_p(logits.clone(), 0.01)
    assert out[0] == 5.0
    assert (out[1:] == -float("inf")).all()


def test_filter_top_p_off_is_identity():
    logits = torch.tensor([1.0, 2.0, 3.0])
    assert torch.equal(filter_top_p(logits.clone(), 1.0), logits)


def test_repetition_penalty_direction():
    logits = torch.tensor([2.0, -2.0, 1.0])
    out = apply_repetition_penalty(logits.clone(), {0, 1}, 2.0)
    assert out[0] == pytest.approx(1.0)    # positive: divided
    assert out[1] == pytest.approx(-4.0)   # negative: multiplied (further penalized)
    assert out[2] == pytest.approx(1.0)    # unseen: untouched
    assert torch.equal(apply_repetition_penalty(logits.clone(), {0}, 1.0), logits)


class PeakModel:
    """Fake GPT: always puts nearly all mass on `peak`."""

    def __init__(self, peak: int, vocab: int = 8, block_size: int = 64):
        self.cfg = SimpleNamespace(block_size=block_size, vocab_size=vocab)
        self.peak = peak
        self.vocab = vocab

    def __call__(self, idx):
        T = idx.size(1)
        logits = torch.full((1, T, self.vocab), -10.0)
        logits[..., self.peak] = 10.0
        return logits, None


def test_sample_ids_stops_at_stop_id():
    model = PeakModel(peak=0)
    generated, mean_lp = sample_ids(model, [1, 2, 3], "cpu", tokens=20,
                                    temperature=1.0, top_k=None, stop_id=0)
    assert generated == [0]
    assert mean_lp == pytest.approx(0.0, abs=0.01)  # near-certain token


def test_sample_ids_respects_token_budget():
    model = PeakModel(peak=3)
    generated, _ = sample_ids(model, [1], "cpu", tokens=5,
                              temperature=1.0, top_k=None, stop_id=0)
    assert len(generated) == 5
    assert all(t == 3 for t in generated)


class FakeTokenizer:
    eot_id = 0
    eot_token = "<|endoftext|>"

    def encode(self, text):
        return [1, 2]

    def decode(self, ids):
        return " ".join(str(i) for i in ids)


def test_chat_complete_best_of_returns_an_answer():
    model = PeakModel(peak=3)
    tok = FakeTokenizer()
    torch.manual_seed(0)
    answer = chat_complete(model, tok, [], "salve", "cpu", tokens=4,
                           temperature=1.0, top_k=None, best_of=3)
    assert answer == "3 3 3 3"
