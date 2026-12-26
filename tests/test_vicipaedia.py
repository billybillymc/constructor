"""Tests for the Vicipaedia Cirrus-dump extraction (filtering above all)."""

import json

import pytest

from latin_lm.config import Config, VicipaediaConfig
from latin_lm.vicipaedia import iter_docs, keep_doc, resolve_dump_urls, to_record


def doc(**overrides):
    base = {
        "page_id": 42,
        "title": "Caesar",
        "namespace": 0,
        "text": "Gaius Iulius Caesar imperator Romanus fuit. " * 20,
        "category": ["Latinitas +1 (bona)", "Romani"],
    }
    base.update(overrides)
    return base


@pytest.fixture
def vp():
    return VicipaediaConfig(min_text_chars=300)


def test_iter_docs_skips_action_lines():
    lines = [
        json.dumps({"index": {"_id": 1}}),
        json.dumps(doc()),
        "",
        "not json at all",
        json.dumps({"index": {"_id": 2}}),
        json.dumps(doc(page_id=2)),
    ]
    docs = list(iter_docs(lines))
    assert [d["page_id"] for d in docs] == [42, 2]


def test_keep_doc_accepts_normal_article(vp):
    assert keep_doc(doc(), vp)


def test_keep_doc_filters(vp):
    assert not keep_doc(doc(namespace=4), vp)
    assert not keep_doc(doc(text="brevis."), vp)
    assert not keep_doc(doc(title=""), vp)
    assert not keep_doc(doc(title="Roma (discretiva)"), vp)
    assert not keep_doc(doc(category=["Latinitas -4 (corrigenda)"]), vp)
    # dubious / ungraded / positively graded all stay
    assert keep_doc(doc(category=["Latinitas dubia (dubsig)"]), vp)
    assert keep_doc(doc(category=["Latinitas ?? (nondum censa)"]), vp)
    assert keep_doc(doc(category=[]), vp)
    # negative-grade filter is switchable
    vp.exclude_latinitas_negative = False
    assert keep_doc(doc(category=["Latinitas -4 (corrigenda)"]), vp)


def test_to_record_schema_and_normalization():
    cfg = Config()
    d = doc(text="Rōma antīqua urbs est. " * 30)
    r = to_record(d, cfg)
    assert r["work_id"] == "vicipaedia/42"
    assert r["author"] == "Vicipaedia"
    assert r["register"] == "vicipaedia"
    assert r["text"].startswith("Caesar\n\n")      # title prepended
    assert "ō" not in r["text"] and "ī" not in r["text"]  # macrons stripped
    assert r["n_chars"] == len(r["text"])
    assert r["n_words"] == len(r["text"].split())
    assert set(r) >= {"work_id", "author", "title", "register", "text",
                      "n_chars", "n_words"}


def test_resolve_dump_urls_picks_newest_with_shards():
    class FakeResponse:
        def __init__(self, status_code, text=""):
            self.status_code, self.text = status_code, text

        def raise_for_status(self):
            assert self.status_code == 200

    pages = {
        "https://dumps.example/x/": FakeResponse(
            200, 'href="20260101/" href="20260108/" href="junk/"'),
        # newest date has no lawiki_content dir -> fall back to the previous
        "https://dumps.example/x/20260108/index_name%3Dlawiki_content/":
            FakeResponse(404),
        "https://dumps.example/x/20260101/index_name%3Dlawiki_content/":
            FakeResponse(200, 'href="_SUCCESS" href="lawiki_content-20260101-00000.json.bz2"'),
    }

    class FakeSession:
        def get(self, url, timeout=0):
            return pages[url]

    cfg = VicipaediaConfig(index_url="https://dumps.example/x")
    urls = resolve_dump_urls(cfg, FakeSession())
    assert urls == ["https://dumps.example/x/20260101/index_name%3Dlawiki_content/"
                    "lawiki_content-20260101-00000.json.bz2"]


def test_resolve_dump_urls_honors_explicit_url():
    cfg = VicipaediaConfig(dump_url="https://dumps.example/direct.json.bz2")
    assert resolve_dump_urls(cfg, session=None) == ["https://dumps.example/direct.json.bz2"]
