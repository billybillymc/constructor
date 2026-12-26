"""Build the midtraining mix for 09_midtrain.

Modern pipelines put a *midtraining* (annealing) phase between pretraining
and SFT: a few thousand steps at low LR on a high-quality, knowledge-dense
mix. This builds that mix, sized to one epoch of the run (~50M tokens):

  55%  Vicipaedia articles (data/corpus/vicipaedia.jsonl), encoded with the
       ORIGINAL chat tokenizer — the 06 checkpoint speaks that vocabulary,
       so the data/processed_vici tokenizer cannot be used here
  25%  original-corpus replay (guards the literary register against
       catastrophic forgetting)
  15%  the 08 fact-paraphrase stream (same generator, fresh tiling)
   5%  chat dialogues (format exposure before SFT)

A slice of Vicipaedia (~1.5M tokens of whole articles) is held out of train
and becomes part of val, so best-by-val tracks the midtrain objective.
val.bin here is therefore NOT comparable to the pure-corpus val of 01-08;
the minimal-pairs suite is the cross-experiment measure.

Output (data/processed/midtrain/):
  train.bin, val.bin    uint16 token streams (vocab 16002)
  tokenizer files       copied from data/processed/chat
  test.bin              copied from the corpus (kept for the final report)
  encode_meta.json      composition actually achieved

    uv run python experiments/09_midtrain/make_data.py
"""

from __future__ import annotations

import importlib.util
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEED = 1457
TARGET_TOKENS = 52_000_000          # ~1 epoch of 3,000 steps x 16,384 tokens
FRACTIONS = {"vicipaedia": 0.55, "corpus": 0.25, "facts": 0.15, "chat": 0.05}
VICI_VAL_TOKENS = 1_500_000         # whole articles held out of train


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- #
# component builders (pure helpers are unit-tested)
# --------------------------------------------------------------------------- #

def take_slice(arr: np.ndarray, n: int, rng: random.Random) -> np.ndarray:
    """A length-n slice at a random offset, wrapping around. For n >= len,
    whole copies plus a remainder slice."""
    if n >= arr.size:
        reps = n // arr.size
        rem = n - reps * arr.size
        return np.concatenate([arr] * reps + [arr[:rem]]).astype(arr.dtype)
    start = rng.randrange(arr.size)
    if start + n <= arr.size:
        return arr[start:start + n].copy()
    head = arr[start:]
    return np.concatenate([head, arr[:n - head.size]])


def encode_articles(records, tok: Tokenizer, eot: int, budget: int) -> tuple[np.ndarray, int]:
    """Whole articles, EOT-separated, until the budget is reached.
    Returns the stream and how many records were consumed."""
    ids: list[int] = []
    used = 0
    for r in records:
        ids.extend(tok.encode(r["text"]).ids)
        ids.append(eot)
        used += 1
        if len(ids) >= budget:
            break
    return np.array(ids, dtype=np.uint16), used


def plan_tokens(target: int, fractions: dict[str, float]) -> dict[str, int]:
    return {k: int(target * f) for k, f in fractions.items()}


def main() -> int:
    processed = ROOT / "data" / "processed"
    chat = processed / "chat"
    out = processed / "midtrain"
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    tok = Tokenizer.from_file(str(chat / "bpe_tokenizer.json"))
    chat_meta = json.loads((chat / "chat_meta.json").read_text(encoding="utf-8"))
    eot = chat_meta["eot_id"]
    budgets = plan_tokens(TARGET_TOKENS, FRACTIONS)

    # Vicipaedia: shuffle whole articles; the tail of the shuffle is val.
    print("encoding Vicipaedia with the original chat tokenizer ...", flush=True)
    vici_records = []
    with (ROOT / "data" / "corpus" / "vicipaedia.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                vici_records.append(json.loads(line))
    rng.shuffle(vici_records)
    # val from the tail of the shuffle first, then train from the rest, so
    # the two are disjoint by construction
    vici_val, n_val = encode_articles(reversed(vici_records), tok, eot, VICI_VAL_TOKENS)
    vici_train, n_train = encode_articles(iter(vici_records[:-n_val]), tok, eot,
                                          budgets["vicipaedia"])
    if n_train >= len(vici_records) - n_val:
        print("  note: vicipaedia exhausted before reaching its budget")
    print(f"  vicipaedia: {vici_train.size:,} train + {vici_val.size:,} val tokens "
          f"({n_train} + {n_val} articles)")

    corpus_train = np.fromfile(processed / "train.bin", dtype=np.uint16)
    corpus_part = take_slice(corpus_train, budgets["corpus"], rng)

    fact_mod = _load_module("fact_para_for_09",
                            ROOT / "experiments" / "08_fact_paraphrase" / "make_data.py")
    surfaces, _ = fact_mod.filter_eval(fact_mod.build_surfaces(), fact_mod.eval_sentences())
    fact_docs = fact_mod.encode_docs(surfaces, tok, chat_meta["user_id"],
                                     chat_meta["assistant_id"], eot)
    fact_part = fact_mod.tile_stream(fact_docs, budgets["facts"], random.Random(SEED + 1))

    chat_train = np.fromfile(chat / "train.bin", dtype=np.uint16)
    chat_part = take_slice(chat_train, budgets["chat"], rng)

    train = np.concatenate([vici_train, corpus_part, fact_part, chat_part])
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
    comp = {k: int(v) for k, v in
            {"vicipaedia": vici_train.size, "corpus": corpus_part.size,
             "facts": fact_part.size, "chat": chat_part.size}.items()}
    meta["midtrain"] = {
        "composition_tokens": comp,
        "composition_fracs": {k: v / train.size for k, v in comp.items()},
        "val": {"corpus": int(corpus_val.size), "vicipaedia": int(vici_val.size)},
        "note": "val mixes corpus and Vicipaedia; NOT comparable to 01-08 val",
    }
    (out / "encode_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    print(f"train: {train.size:,} tokens " +
          json.dumps({k: f"{v / train.size:.1%}" for k, v in comp.items()}))
    print(f"val: {val.size:,} tokens (corpus {corpus_val.size:,} + vici {vici_val.size:,})")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
