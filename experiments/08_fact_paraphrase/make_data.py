"""Build the paraphrase-diverse fact-mix pretraining data for 08_fact_paraphrase.

05_fact_mix repeated the SAME dialogue strings 15x and facts did not bind
(facts category: 62.5%, vs 66.7% for plain 03_muon). The literature on
knowledge acquisition (Allen-Zhu & Li, "Physics of Language Models" part 3)
says that is the expected outcome: models bind a fact when they see it in
MANY DIFFERENT surface forms, and fail when one memorized string repeats.

So the extra stream here is a hand-written fact bank (facts.py) rendered as
~1,500 distinct surfaces — word-order variants, verb variants, quod-clause
wrappers, Q/A pairs (prose and chat-formatted), biography passages, and
explicit contrast sentences — shuffled and tiled to the same ~5% token share
05 used. One fact, dozens of forms; never the eval's own sentences, which
are filtered out exactly (good AND bad sides).

Output (data/processed/fact_paraphrase/):
  train.bin             corpus train + fact-paraphrase stream (uint16)
  val.bin, test.bin     copied from the corpus — perplexities stay comparable
  tokenizer files       copied from data/processed/chat (vocab 16002)
  encode_meta.json      adjusted vocab/counts + diversity stats

    uv run python experiments/08_fact_paraphrase/make_data.py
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
FACT_FRACTION = 0.05  # of the final mixed stream, matching 05's ~5%
USER, ASSISTANT = "<|user|>", "<|assistant|>"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


facts = _load_module("fact_bank_08", HERE / "facts.py")


# --------------------------------------------------------------------------- #
# surface generation
# --------------------------------------------------------------------------- #

def build_surfaces() -> dict[str, list]:
    """Render the fact bank into unique surface strings, by source.

    Returns {"declarative": [str], "qa_prose": [str], "qa_chat": [(q, a)],
             "biography": [str], "contrast": [str]}.
    """
    declarative: list[str] = []
    for kernels in facts.KERNELS.values():
        for kernel in kernels:
            for wrap in facts.WRAPPERS:
                declarative.append(wrap(kernel))

    qa_prose: list[str] = []
    qa_chat: list[tuple[str, str]] = []
    for pairs in facts.QA.values():
        for q, a in pairs:
            qa_prose.append(f"{q} {a}")
            qa_chat.append((q, a))
            qa_chat.append((q.lower().rstrip("?.!"), a))  # casing/punct variant

    out = {
        "declarative": _dedupe(declarative),
        "qa_prose": _dedupe(qa_prose),
        "qa_chat": list(dict.fromkeys(qa_chat)),
        "biography": _dedupe(list(facts.BIOGRAPHIES)),
        "contrast": _dedupe(list(facts.CONTRASTS)),
    }
    return out


def _dedupe(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def eval_sentences() -> set[str]:
    """Every sentence (good and bad) of the minimal-pairs eval, verbatim."""
    mp = _load_module("minimal_pairs_for_08", ROOT / "evals" / "minimal_pairs.py")
    out: set[str] = set()
    for pair in mp.make_pairs():
        out.add(pair["good"])
        out.add(pair["bad"])
    return out


def filter_eval(surfaces: dict[str, list], excluded: set[str]) -> tuple[dict[str, list], int]:
    """Drop any surface that exactly matches an eval sentence."""
    dropped = 0
    cleaned: dict[str, list] = {}
    for source, items in surfaces.items():
        kept = []
        for item in items:
            text = item if isinstance(item, str) else f"{item[0]} {item[1]}"
            if text in excluded or (isinstance(item, str) and item in excluded):
                dropped += 1
                continue
            # Q/A items: exclude if either half is an eval sentence
            if not isinstance(item, str) and (item[0] in excluded or item[1] in excluded):
                dropped += 1
                continue
            kept.append(item)
        cleaned[source] = kept
    return cleaned, dropped


# --------------------------------------------------------------------------- #
# encoding + mixing
# --------------------------------------------------------------------------- #

def encode_docs(surfaces: dict[str, list], tok: Tokenizer,
                uid: int, aid: int, eot: int) -> list[list[int]]:
    """Each surface becomes one document: its tokens plus the EOT separator.
    Chat Q/A pairs use the SFT turn format, special tokens included."""
    docs: list[list[int]] = []
    for source, items in surfaces.items():
        for item in items:
            if source == "qa_chat":
                q, a = item
                ids = [uid] + tok.encode(q).ids + [aid] + tok.encode(a).ids + [eot]
            else:
                ids = tok.encode(item).ids + [eot]
            docs.append(ids)
    return docs


def tile_stream(docs: list[list[int]], target_tokens: int, rng: random.Random) -> np.ndarray:
    """Shuffle-and-repeat whole documents until the stream reaches the target.
    Every pass uses a fresh order, so identical surfaces are never adjacent."""
    stream: list[int] = []
    while len(stream) < target_tokens:
        order = list(range(len(docs)))
        rng.shuffle(order)
        for i in order:
            stream.extend(docs[i])
            if len(stream) >= target_tokens:
                break
    return np.array(stream, dtype=np.uint16)


def main() -> int:
    corpus = ROOT / "data" / "processed"
    chat = corpus / "chat"
    out = corpus / "fact_paraphrase"
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    surfaces = build_surfaces()
    excluded = eval_sentences()
    surfaces, dropped = filter_eval(surfaces, excluded)
    counts = {k: len(v) for k, v in surfaces.items()}
    n_unique = sum(counts.values())
    print(f"unique surfaces: {json.dumps(counts)} | total {n_unique} "
          f"({dropped} dropped as verbatim eval sentences)")

    tok = Tokenizer.from_file(str(chat / "bpe_tokenizer.json"))
    chat_meta = json.loads((chat / "chat_meta.json").read_text(encoding="utf-8"))
    uid, aid, eot = chat_meta["user_id"], chat_meta["assistant_id"], chat_meta["eot_id"]

    docs = encode_docs(surfaces, tok, uid, aid, eot)
    unique_tokens = sum(len(d) for d in docs)

    corpus_train = np.fromfile(corpus / "train.bin", dtype=np.uint16)
    target = int(corpus_train.size * FACT_FRACTION / (1.0 - FACT_FRACTION))
    fact_stream = tile_stream(docs, target, rng)
    mixed = np.concatenate([corpus_train, fact_stream])
    mixed.tofile(out / "train.bin")

    for name in ("val.bin", "test.bin"):
        shutil.copy(corpus / name, out / name)
    for name in ("bpe_tokenizer.json", "tokenizer_meta.json"):
        shutil.copy(chat / name, out / name)

    base_meta = json.loads((corpus / "encode_meta.json").read_text(encoding="utf-8"))
    meta = dict(base_meta)
    meta["vocab_size"] = chat_meta["vocab_size"]
    meta["splits"] = dict(base_meta["splits"])
    meta["splits"]["train"] = {"path": "train.bin", "dtype": "uint16",
                               "n_tokens": int(mixed.size)}
    meta["fact_paraphrase"] = {
        "unique_surfaces": counts,
        "unique_surface_tokens": unique_tokens,
        "fact_stream_tokens": int(fact_stream.size),
        "repeats_per_surface": round(fact_stream.size / unique_tokens, 1),
        "fact_fraction": fact_stream.size / mixed.size,
        "eval_sentences_dropped": dropped,
    }
    (out / "encode_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    print(f"train: {corpus_train.size:,} corpus + {fact_stream.size:,} fact tokens "
          f"= {mixed.size:,} ({meta['fact_paraphrase']['fact_fraction']:.1%} facts, "
          f"~{meta['fact_paraphrase']['repeats_per_surface']}x per unique surface)")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
