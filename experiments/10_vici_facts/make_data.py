"""Build the midtraining mix for 10_vici_facts.

Experiment 09's recipe, with one change: alongside the hand-written fact
bank, 25% of the mix is the auto-extracted Vicipaedia fact bank (5,000
entities x ~7 paraphrase/QA surfaces each; see extract_facts.py). The goal
is to bind the long tail of entities the way 08/09 bound the ~31
hand-curated facts.

  45%  Vicipaedia articles (chat tokenizer, vocab 16002)
  20%  original-corpus replay
  25%  auto-extracted Vicipaedia facts (statements + wrappers + QA)
   5%  08's hand-written fact-paraphrase stream
   5%  chat dialogues

Same held-out Vicipaedia val slice as 09; val.bin is NOT comparable to
01-08.

    uv run python experiments/10_vici_facts/extract_facts.py   # first
    uv run python experiments/10_vici_facts/make_data.py

Output: data/processed/midtrain10/
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEED = 1457
TARGET_TOKENS = 52_000_000
FRACTIONS = {"vicipaedia": 0.45, "corpus": 0.20, "facts_auto": 0.25,
             "facts_hand": 0.05, "chat": 0.05}
VICI_VAL_TOKENS = 1_500_000

# reuse 09's loader + helpers and 08's encoder/tiler
import importlib.util
import sys


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_auto_facts(path: Path, eval_sents: set[str]) -> dict[str, list]:
    """The extracted bank as encode_docs-ready surfaces, minus any surface
    that verbatim-matches a minimal-pairs eval sentence."""
    plain: list[str] = []
    qa: list[tuple[str, str]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            plain.extend(s for s in r["surfaces"] if s not in eval_sents)
            qa.extend((q, a) for q, a in r["qa"] if a not in eval_sents)
    return {"auto": plain, "qa_chat": qa}


def main() -> int:
    processed = ROOT / "data" / "processed"
    chat = processed / "chat"
    out = processed / "midtrain10"
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    mid09 = _load_module("midtrain09_for_10",
                         ROOT / "experiments" / "09_midtrain" / "make_data.py")
    fact_mod = _load_module("fact_para_for_10",
                            ROOT / "experiments" / "08_fact_paraphrase" / "make_data.py")

    tok = Tokenizer.from_file(str(chat / "bpe_tokenizer.json"))
    chat_meta = json.loads((chat / "chat_meta.json").read_text(encoding="utf-8"))
    eot = chat_meta["eot_id"]
    uid, aid = chat_meta["user_id"], chat_meta["assistant_id"]
    budgets = mid09.plan_tokens(TARGET_TOKENS, FRACTIONS)

    print("encoding Vicipaedia ...", flush=True)
    vici_records = []
    with (ROOT / "data" / "corpus" / "vicipaedia.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                vici_records.append(json.loads(line))
    rng.shuffle(vici_records)
    vici_val, n_val = mid09.encode_articles(reversed(vici_records), tok, eot,
                                            VICI_VAL_TOKENS)
    vici_train, n_train = mid09.encode_articles(iter(vici_records[:-n_val]), tok,
                                                eot, budgets["vicipaedia"])
    print(f"  vicipaedia: {vici_train.size:,} train + {vici_val.size:,} val "
          f"({n_train} + {n_val} articles)")

    corpus_train = np.fromfile(processed / "train.bin", dtype=np.uint16)
    corpus_part = mid09.take_slice(corpus_train, budgets["corpus"], rng)

    eval_sents = set(fact_mod.eval_sentences())
    auto_surfaces = load_auto_facts(processed / "vici_facts" / "facts.jsonl",
                                    eval_sents)
    auto_docs = fact_mod.encode_docs(auto_surfaces, tok, uid, aid, eot)
    auto_part = fact_mod.tile_stream(auto_docs, budgets["facts_auto"],
                                     random.Random(SEED + 2))
    per_pass = sum(len(d) for d in auto_docs)
    print(f"  auto facts: {len(auto_surfaces['auto'])} statements + "
          f"{len(auto_surfaces['qa_chat'])} QA; {per_pass:,} tokens/pass, "
          f"~{budgets['facts_auto'] / per_pass:.1f} passes")

    hand_surfaces, _ = fact_mod.filter_eval(fact_mod.build_surfaces(),
                                            fact_mod.eval_sentences())
    hand_docs = fact_mod.encode_docs(hand_surfaces, tok, uid, aid, eot)
    hand_part = fact_mod.tile_stream(hand_docs, budgets["facts_hand"],
                                     random.Random(SEED + 1))

    chat_train = np.fromfile(chat / "train.bin", dtype=np.uint16)
    chat_part = mid09.take_slice(chat_train, budgets["chat"], rng)

    train = np.concatenate([vici_train, corpus_part, auto_part, hand_part,
                            chat_part])
    train.tofile(out / "train.bin")

    corpus_val = np.fromfile(processed / "val.bin", dtype=np.uint16)
    val = np.concatenate([corpus_val, vici_val])
    val.tofile(out / "val.bin")
    shutil.copy(processed / "test.bin", out / "test.bin")
    for name in ("bpe_tokenizer.json", "tokenizer_meta.json"):
        shutil.copy(chat / name, out / name)

    base_meta = json.loads((processed / "encode_meta.json").read_text(encoding="utf-8"))
    meta = dict(base_meta)
    meta["vocab_size"] = chat_meta["vocab_size"]
    meta["splits"] = {
        "train": {"path": "train.bin", "dtype": "uint16", "n_tokens": int(train.size)},
        "val": {"path": "val.bin", "dtype": "uint16", "n_tokens": int(val.size)},
        "test": dict(base_meta["splits"]["test"]),
    }
    comp = {"vicipaedia": int(vici_train.size), "corpus": int(corpus_part.size),
            "facts_auto": int(auto_part.size), "facts_hand": int(hand_part.size),
            "chat": int(chat_part.size)}
    meta["midtrain"] = {
        "composition_tokens": comp,
        "composition_fracs": {k: v / train.size for k, v in comp.items()},
        "val": {"corpus": int(corpus_val.size), "vicipaedia": int(vici_val.size)},
        "note": "val mixes corpus and Vicipaedia; NOT comparable to 01-08 val",
    }
    (out / "encode_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    print(f"train: {train.size:,} tokens " +
          json.dumps({k: f"{v / train.size:.1%}" for k, v in comp.items()}))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
