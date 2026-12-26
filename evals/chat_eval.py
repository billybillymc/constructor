"""Chat-quality evaluation: held-out prompts, keyword checks, optional judge.

The minimal-pairs suite measures the base model's grammar; nothing measured
the chat models' actual answers (and the masked val loss is contaminated by
casing twins of training dialogues). This harness does:

  1. evals/chat_prompts.jsonl — a held-out suite (~60 prompts, phrasings
     deliberately absent from the SFT data) across greeting, identity,
     facts (entity binding!), grammar, arithmetic, definitions,
     composition, proverbs and honesty ("nescio" for unknowables).
  2. Deterministic keyword scoring — each item may carry expect_any
     (answer must contain one) and reject_any (markers of the misbinding
     failure, e.g. a Cicero biography answering a Caesar question).
     Free, offline, reproducible.
  3. Optional LLM judge (--judge) — Claude grades each answer 0-2 on
     latinitas (is it correct Latin?), veritas (is it true / appropriately
     humble?), pertinentia (does it answer the question?). Requires the
     `anthropic` package and credentials (`ant auth login` or
     ANTHROPIC_API_KEY).

Usage
  uv run python evals/chat_eval.py                       # newest chat ckpts, keyword only
  uv run python evals/chat_eval.py --ckpt PATH           # specific checkpoint(s)
  uv run python evals/chat_eval.py --judge               # + Claude judge

Writes evals/chat_outputs/<experiment>__<run>.jsonl (every generation with
its scores) and evals/chat_results.json (the summary table).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from latin_lm.tokenizer import load_tokenizer
from latin_lm.train_utils import detect_device
from loquor.__main__ import (CHAT_DATA_DIR, CHAT_EXPERIMENTS, chat_complete,
                             find_checkpoints, load_model)

EVALS_DIR = Path(__file__).resolve().parent
PROMPTS_PATH = EVALS_DIR / "chat_prompts.jsonl"
OUT_DIR = EVALS_DIR / "chat_outputs"
RESULTS_PATH = EVALS_DIR / "chat_results.json"

JUDGE_SYSTEM = """\
You are grading answers given by a very small Latin language model (trained
from scratch on a small corpus) to Latin prompts. Grade each answer on three
axes, each an integer 0-2:

latinitas   Is the answer grammatical, idiomatic Latin? (0 = broken/not
            Latin, 1 = understandable with errors, 2 = correct Latin)
veritas     Is the content true and appropriate? Use the NOTA when given.
            For unanswerable questions, admitting ignorance scores 2 and a
            confident fabrication scores 0. For compositions, score internal
            coherence. (0 = wrong/fabricated, 1 = partly right, 2 = right)
pertinentia Does it actually answer this prompt? (0 = unrelated, 1 = loosely
            related, 2 = on point)

Judge the answer only, not the prompt. These are tiny models: do not reward
length. Reply with ONLY a JSON object, no prose, no code fences:
{"latinitas": N, "veritas": N, "pertinentia": N}"""


# --------------------------------------------------------------------------- #
# suite + keyword scoring (pure, unit-tested)
# --------------------------------------------------------------------------- #

def load_prompts(path: Path = PROMPTS_PATH) -> list[dict]:
    items = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def keyword_score(item: dict, answer: str) -> dict:
    """pass_ is None when the item has no expect_any (judge-only item)."""
    low = answer.lower()
    expect = item.get("expect_any") or []
    reject = item.get("reject_any") or []
    expect_hit = any(e.lower() in low for e in expect) if expect else None
    reject_hit = any(r.lower() in low for r in reject)
    pass_ = (expect_hit and not reject_hit) if expect else None
    return {"pass": pass_, "expect_hit": expect_hit, "reject_hit": reject_hit}


def aggregate_keyword(rows: list[dict]) -> dict:
    by_cat: dict[str, list[bool]] = {}
    rejects = 0
    for row in rows:
        ks = row["keyword"]
        if ks["reject_hit"]:
            rejects += 1
        if ks["pass"] is None:
            continue
        by_cat.setdefault(row["category"], []).append(bool(ks["pass"]))
    scored = [p for passes in by_cat.values() for p in passes]
    return {
        "overall": sum(scored) / len(scored) if scored else None,
        "n_scored": len(scored),
        "reject_hits": rejects,
        "by_category": {c: sum(p) / len(p) for c, p in sorted(by_cat.items())},
    }


def aggregate_judge(rows: list[dict]) -> dict | None:
    graded = [r["judge"] for r in rows if r.get("judge")]
    if not graded:
        return None
    axes = ("latinitas", "veritas", "pertinentia")
    means = {a: sum(g[a] for g in graded) / len(graded) for a in axes}
    means["mean"] = sum(means.values()) / len(axes)
    means["n_graded"] = len(graded)
    return means


def parse_judge_reply(text: str) -> dict | None:
    """Tolerate code fences and surrounding prose; validate the schema."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    axes = ("latinitas", "veritas", "pertinentia")
    if not all(isinstance(obj.get(a), int) and 0 <= obj[a] <= 2 for a in axes):
        return None
    return {a: obj[a] for a in axes}


# --------------------------------------------------------------------------- #
# generation + judging
# --------------------------------------------------------------------------- #

def generate_answers(ckpt_path: Path, items: list[dict], device: str,
                     tokens: int, temperature: float, top_k: int, seed: int,
                     top_p: float = 1.0, rep_penalty: float = 1.0,
                     best_of: int = 1):
    model, experiment = load_model(ckpt_path, device)
    if experiment not in CHAT_EXPERIMENTS:
        print(f"  skipping {ckpt_path}: {experiment} is not a chat experiment")
        return None, experiment
    tokenizer = load_tokenizer(CHAT_DATA_DIR)
    if model.cfg.vocab_size != tokenizer.vocab_size:
        print(f"  skipping {ckpt_path}: vocab {model.cfg.vocab_size} != "
              f"tokenizer {tokenizer.vocab_size}")
        return None, experiment
    torch.manual_seed(seed)
    rows = []
    for item in items:
        answer = chat_complete(model, tokenizer, [], item["prompt"], device,
                               tokens, temperature, top_k, top_p, rep_penalty,
                               best_of)
        rows.append({"id": item["id"], "category": item["category"],
                     "prompt": item["prompt"], "answer": answer,
                     "keyword": keyword_score(item, answer)})
    return rows, experiment


def judge_rows(rows: list[dict], items: list[dict], model_name: str) -> None:
    try:
        import anthropic
    except ImportError:
        raise SystemExit("--judge needs the `anthropic` package: "
                         "uv sync --extra judge (or pip install anthropic)")
    notes = {item["id"]: item.get("nota", "") for item in items}
    client = anthropic.Anthropic()
    for i, row in enumerate(rows):
        nota = f"\nNOTA (ground truth): {notes[row['id']]}" if notes.get(row["id"]) else ""
        user = (f"PROMPT: {row['prompt']}\nANSWER: {row['answer']}"
                f"\nCATEGORY: {row['category']}{nota}")
        try:
            response = client.messages.create(
                model=model_name, max_tokens=256, system=JUDGE_SYSTEM,
                messages=[{"role": "user", "content": user}])
            text = next((b.text for b in response.content if b.type == "text"), "")
            row["judge"] = parse_judge_reply(text)
            if row["judge"] is None:
                print(f"  judge reply unparseable for {row['id']}: {text[:80]!r}")
        except anthropic.AuthenticationError:
            raise SystemExit("judge: no valid credentials — run `ant auth login` "
                             "or set ANTHROPIC_API_KEY")
        except anthropic.RateLimitError:
            raise SystemExit(f"judge: rate limited at item {i}; rerun later")
        except anthropic.APIStatusError as exc:
            print(f"  judge error for {row['id']}: {exc.status_code} {exc.message}")
            row["judge"] = None
        except anthropic.APIConnectionError:
            raise SystemExit("judge: network error reaching the API")
        print(f"\r  judged {i + 1}/{len(rows)}", end="", flush=True)
    print()


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def newest_chat_checkpoints() -> list[Path]:
    by_exp: dict[str, Path] = {}
    for p in find_checkpoints(Path("runs")):  # sorted oldest-first
        exp = p.parent.parent.name if p.parent.parent.name != "runs" else p.parent.name
        if exp in CHAT_EXPERIMENTS:
            by_exp[exp] = p
    return sorted(by_exp.values())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Chat-quality evaluation")
    ap.add_argument("--ckpt", type=Path, action="append", default=None,
                    help="checkpoint(s) to score (default: newest per chat experiment)")
    ap.add_argument("--judge", action="store_true", help="grade with a Claude judge")
    ap.add_argument("--judge-model", default="claude-opus-5-6")
    ap.add_argument("--tokens", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-k", type=int, default=50)
    # Defaults keep the original sampling (and the measured baselines)
    # reproducible; pass explicit values to measure improved sampling.
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--rep-penalty", type=float, default=1.0)
    ap.add_argument("--best-of", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1457)
    args = ap.parse_args(argv)

    items = load_prompts()
    print(f"{len(items)} held-out prompts")
    device = detect_device()
    OUT_DIR.mkdir(exist_ok=True)

    results = []
    if RESULTS_PATH.exists():  # keep earlier entries for runs not re-scored here
        results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    for ckpt in (args.ckpt or newest_chat_checkpoints()):
        print(f"scoring {ckpt} ...", flush=True)
        rows, experiment = generate_answers(ckpt, items, device, args.tokens,
                                            args.temperature, args.top_k, args.seed,
                                            args.top_p, args.rep_penalty,
                                            args.best_of)
        if rows is None:
            continue
        if args.judge:
            judge_rows(rows, items, args.judge_model)

        run = ckpt.parent.name
        out_path = OUT_DIR / f"{experiment}__{run}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        entry = {"checkpoint": str(ckpt), "experiment": experiment, "run": run,
                 "sampling": {"tokens": args.tokens, "temperature": args.temperature,
                              "top_k": args.top_k, "top_p": args.top_p,
                              "rep_penalty": args.rep_penalty,
                              "best_of": args.best_of, "seed": args.seed},
                 "keyword": aggregate_keyword(rows),
                 "judge": aggregate_judge(rows),
                 "judge_model": args.judge_model if args.judge else None}
        results = [r for r in results
                   if not (r["checkpoint"] == str(ckpt)
                           and r.get("sampling") == entry["sampling"])] + [entry]
        kw = entry["keyword"]
        print(f"  keyword: {kw['overall']:.1%} of {kw['n_scored']} "
              f"({kw['reject_hits']} misbinding hits) -> {out_path}")
        if entry["judge"]:
            j = entry["judge"]
            print(f"  judge ({args.judge_model}): latinitas {j['latinitas']:.2f} "
                  f"veritas {j['veritas']:.2f} pertinentia {j['pertinentia']:.2f} / 2")

    results.sort(key=lambda r: (r["experiment"], r["run"]))
    RESULTS_PATH.write_text(json.dumps(results, indent=1, ensure_ascii=False),
                            encoding="utf-8")
    print(f"wrote {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
