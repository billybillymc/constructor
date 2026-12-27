# latin-lm

Language models trained from scratch on Latin, as a series of **experiments
comparing training techniques** on a shared corpus and data pipeline. Built
as a testbed for linguistic experiments (minimal-pairs suites, tokenizer
comparisons, hidden-state probing): the tokenizer is swappable, splits are
by whole work, and every run saves its exact config.

## Layout

```
src/latin_lm/             shared pipeline: scrape, clean, normalize, split,
                          tokenize, encode + shared training utilities
experiments/
  01_gpt2_baseline/       GPT-2-style arch, AdamW + cosine (the reference)
  02_modern_arch/         RoPE + RMSNorm + SwiGLU + QK-norm, AdamW
  03_muon/                same arch as 02, Muon optimizer
  04_chat_sft/            chat SFT of the 03 checkpoint on a built Latin
                          dialogue dataset (masked loss, chat template)
  05_fact_mix/            03's exact recipe with the chat/fact data mixed
                          into pretraining (~5%) — when does knowledge enter?
  06_scaled/              03's recipe at ~110M params and 2x steps
  07_chat_sft_scaled/     04's exact SFT recipe on the 06 base — does a
                          stronger base make a better chat model?
evals/minimal_pairs.py    BLiMP-style minimal-pairs suite: grammar categories
                          generated from paradigms + entity-binding facts;
                          scores every checkpoint, writes evals/results.json
src/loquor/               CLI to prompt any trained checkpoint; speaks the
                          chat template to chat checkpoints (--fewshot wraps
                          base models in a Q/A transcript)
configs/default.toml      data-pipeline config (corpus, normalization,
                          splits, tokenizer)
data/                     HTML cache, corpus JSONL, encoded binaries
runs/<experiment>/<run>/  logs, samples, checkpoints, config snapshot
```

Each experiment directory is self-contained — its own `model.py`,
`train.py`, `config.toml`, and a README saying what technique it isolates
and why. Experiments 02 and 03 share a byte-identical `model.py`, so their
result difference is attributable to the optimizer alone.

**The story of the project** — how it went from a GPT-2 baseline that
confuses Caesar with Hannibal to a chat model, one controlled experiment at
a time — is told in [docs/journey.html](docs/journey.html) (open it in a
browser).

## Setup

```sh
uv sync   # PyTorch installs with CUDA 12.6 wheels on Windows
```

## Pipeline

### 1. Corpus: `uv run scrape`

Politely scrapes The Latin Library (robots.txt check, 1 request/second,
descriptive user agent, on-disk HTML cache — reruns never refetch). With
`discover = true` (default) it crawls every author on the site's five
register indexes (classical, christian, medieval, neo-Latin, misc) and
labels each work's register. Cleaning and normalization are unit-tested
modules; normalization (NFC, macrons stripped, case kept, u/v and i/j as
the source) is configurable per `[normalize]`.

Output: `data/corpus/works.jsonl` (one record per work) and
`data/corpus/stats.txt`.

### 1b. Vicipaedia (optional): `uv run vicipaedia --config configs/vicipaedia.toml`

Downloads the Wikimedia Cirrus dump of Latin Wikipedia (pre-extracted plain
text, no wikitext parsing), filters it (min length, disambiguation pages,
articles Vicipaedia itself grades as bad Latin), normalizes it with the same
`[normalize]` config, and writes `data/corpus/vicipaedia.jsonl` — ~100k
articles of entity-dense factual prose, the register the scraped literary
corpus lacks. `prepare --config configs/vicipaedia.toml` then builds the
expanded dataset into `data/processed_vici/` (~54M train tokens vs 15.6M),
leaving `data/processed/` untouched so experiments 01-08 stay comparable.

### 2. Data: `uv run prepare`

Splits by whole work (~90/5/5, seeded; giant works forced into train),
writes the split manifest, trains the BPE tokenizer (16k vocab, training
split only; or `kind = "char"`), and encodes each split to memory-mappable
token binaries under `data/processed/`.

### 3. Train: `uv run train <experiment>`

```sh
uv run train --list
uv run train 01_gpt2_baseline --overfit   # sanity: overfit one batch
uv run train 02_modern_arch --smoke       # 200-step end-to-end test
uv run train 03_muon                      # real run
uv run train 03 --resume runs/03_muon/<run>/ckpt_last.pt

# chat SFT (04) builds its own dataset first:
uv run python experiments/04_chat_sft/make_dataset.py
uv run train 04_chat_sft --run-name sft_v1
```

Every experiment logs step/train-loss/val-loss/lr to CSV, saves generated
samples and checkpoints (`ckpt_last` + best-by-val `ckpt_best`) each eval
interval, and finishes with val/test perplexity, a loss curve PNG, and
sample generations. Perplexities are comparable *between experiments* when
they share the same prepared data (tokenizer + splits).

### 4. Prompt: `uv run python -m loquor "Gallia est omnis"`

Loads the newest `ckpt_best.pt` (or `--ckpt ...`); each checkpoint records
its experiment, and the matching `model.py` is used to rebuild it. Options:
`--tokens --temperature --top-k --seed --list`.

## Tests

```sh
uv run pytest
```

## Adding an experiment

Copy the closest experiment directory, change one thing, write its README.
`uv run train <name>` picks it up automatically; keep `model.py` exposing
`GPT` and `ModelConfig` so loquor can load its checkpoints.
