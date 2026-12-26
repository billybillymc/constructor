"""Tests for the chat-quality eval (suite hygiene and scoring logic)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ce():
    path = ROOT / "evals" / "chat_eval.py"
    spec = importlib.util.spec_from_file_location("chat_eval_mod", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def items(ce):
    return ce.load_prompts(ROOT / "evals" / "chat_prompts.jsonl")


def test_suite_is_valid_and_unique(items):
    assert len(items) >= 50
    ids = [i["id"] for i in items]
    assert len(ids) == len(set(ids))
    for item in items:
        assert item["prompt"].strip()
        assert item["category"]
        for key in ("expect_any", "reject_any"):
            if key in item:
                assert isinstance(item[key], list) and all(
                    isinstance(s, str) and s for s in item[key])


def test_suite_held_out_from_training_data(items):
    """No eval prompt may appear verbatim as a training question."""
    train_qs = set()
    for path in sorted((ROOT / "experiments" / "04_chat_sft").glob("seed_dialogues*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                for turn in json.loads(line)["turns"]:
                    train_qs.add(turn[0].strip().lower())
    clashes = [i["id"] for i in items if i["prompt"].strip().lower() in train_qs]
    assert not clashes, f"eval prompts duplicated in training data: {clashes}"


def test_keyword_score_logic(ce):
    item = {"expect_any": ["caesar"], "reject_any": ["tullius"]}
    assert ce.keyword_score(item, "Caesar imperator fuit.")["pass"] is True
    assert ce.keyword_score(item, "Nescio quis fuerit.")["pass"] is False
    hit = ce.keyword_score(item, "Marcus Tullius Cicero, non Caesar.")
    assert hit["pass"] is False and hit["reject_hit"] is True
    # judge-only item: no expectation, pass is None but rejects still tracked
    only = ce.keyword_score({}, "quidquid")
    assert only["pass"] is None and only["reject_hit"] is False


def test_aggregate_keyword(ce):
    rows = [
        {"category": "a", "keyword": {"pass": True, "expect_hit": True, "reject_hit": False}},
        {"category": "a", "keyword": {"pass": False, "expect_hit": False, "reject_hit": True}},
        {"category": "b", "keyword": {"pass": None, "expect_hit": None, "reject_hit": False}},
    ]
    agg = ce.aggregate_keyword(rows)
    assert agg["n_scored"] == 2
    assert agg["overall"] == 0.5
    assert agg["reject_hits"] == 1
    assert agg["by_category"] == {"a": 0.5}


def test_parse_judge_reply(ce):
    good = '{"latinitas": 2, "veritas": 1, "pertinentia": 0}'
    assert ce.parse_judge_reply(good) == {"latinitas": 2, "veritas": 1, "pertinentia": 0}
    fenced = "```json\n" + good + "\n```"
    assert ce.parse_judge_reply(fenced) is not None
    prose = "Here is my grading: " + good + " as requested."
    assert ce.parse_judge_reply(prose) is not None
    assert ce.parse_judge_reply("no json here") is None
    assert ce.parse_judge_reply('{"latinitas": 5, "veritas": 1, "pertinentia": 0}') is None
    assert ce.parse_judge_reply('{"latinitas": 2}') is None


def test_aggregate_judge(ce):
    rows = [{"judge": {"latinitas": 2, "veritas": 1, "pertinentia": 2}},
            {"judge": None},
            {"judge": {"latinitas": 1, "veritas": 0, "pertinentia": 1}}]
    agg = ce.aggregate_judge(rows)
    assert agg["n_graded"] == 2
    assert agg["latinitas"] == 1.5
    assert ce.aggregate_judge([{"judge": None}]) is None
