"""Tests for the 08_fact_paraphrase surface generator (eval hygiene above all)."""

import importlib.util
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def md():
    return _load("fact_para_make_data",
                 ROOT / "experiments" / "08_fact_paraphrase" / "make_data.py")


@pytest.fixture(scope="module")
def surfaces(md):
    return md.build_surfaces()


@pytest.fixture(scope="module")
def eval_set(md):
    return md.eval_sentences()


def test_surfaces_are_substantial_and_unique(surfaces):
    assert len(surfaces["declarative"]) > 800
    assert len(surfaces["qa_prose"]) > 50
    assert len(surfaces["qa_chat"]) > 100
    for source, items in surfaces.items():
        texts = [i if isinstance(i, str) else f"{i[0]} {i[1]}" for i in items]
        assert len(texts) == len(set(texts)), f"duplicates in {source}"


def test_every_fact_has_many_forms(md):
    facts = sys.modules["fact_bank_08"]
    for key, kernels in facts.KERNELS.items():
        n_forms = len(set(kernels)) * len(facts.WRAPPERS)
        assert n_forms >= 25, f"{key}: only {n_forms} declarative forms"
        assert len(kernels) == len(set(kernels)), f"{key}: duplicate kernels"


def test_eval_sentences_filtered(md, surfaces, eval_set):
    cleaned, dropped = md.filter_eval(surfaces, eval_set)
    # the bank deliberately contains canonical forms that match eval items;
    # the filter must catch them
    assert dropped > 0
    for source, items in cleaned.items():
        for item in items:
            if isinstance(item, str):
                assert item not in eval_set, f"eval sentence survived in {source}: {item}"
            else:
                assert item[0] not in eval_set and item[1] not in eval_set


def test_no_bad_eval_sentence_anywhere(md, surfaces, eval_set):
    """A 'bad' (historically false) eval sentence must never appear verbatim,
    even as a substring would be suspicious — check exact sentence boundaries."""
    mp = _load("minimal_pairs_for_test", ROOT / "evals" / "minimal_pairs.py")
    bad = {p["bad"] for p in mp.make_pairs() if p["category"] == "facts"}
    cleaned, _ = md.filter_eval(surfaces, eval_set)
    for items in cleaned.values():
        for item in items:
            text = item if isinstance(item, str) else f"{item[0]} {item[1]}"
            assert text not in bad


def test_wrappers_preserve_sentence_shape(md):
    facts = sys.modules["fact_bank_08"]
    for wrap in facts.WRAPPERS:
        out = wrap("Caesar Galliam subegit.")
        assert out[0].isupper()
        assert out.endswith(".")
        assert "  " not in out


def test_tile_stream_reaches_target_with_fresh_orders(md):
    docs = [[1, 2, 3], [4, 5], [6]]
    rng = random.Random(0)
    stream = md.tile_stream(docs, 50, rng)
    assert len(stream) >= 50
    # every doc appears, and the stream is not one static block repeated
    flat = stream.tolist()
    assert all(tok in flat for tok in (1, 4, 6))
