# 08_fact_paraphrase — facts bind through paraphrase diversity, not repetition

**Technique under study:** paraphrase-diverse fact injection during
pretraining.

05_fact_mix mixed the chat dialogues into pretraining as verbatim strings
repeated 15x, and facts did not bind (facts: 62.5%, below plain 03_muon's
66.7%). That matches the knowledge-acquisition literature (Allen-Zhu & Li,
*Physics of Language Models* part 3.1): a model binds a fact to its entity
when it sees the fact in **many different surface forms**; repeating one
memorized string teaches the string, not the fact. The symptom downstream is
exactly what the chat models (04/07) show — "Quis fuit Caesar?" retrieves
*some* famous-Roman biography (Cicero's, Vergilius'), because "quis fuit X"
learned a genre, not a binding.

So this run keeps 05's design — **byte-identical model.py/train.py to
03/05, same hyperparameters, same ~5% extra-token share** — and changes only
what fills that share: a hand-written fact bank (`facts.py`) rendered as
~1,500 distinct surfaces covering every fact the minimal-pairs suite tests,
plus the distractor entities its "bad" sentences use:

| rendering | what it is |
|---|---|
| declarative kernels x wrappers | word-order and verb variants x quod-clause/`ut legimus` frames |
| Q/A pairs | the retrieval direction, as prose and as chat-formatted turns |
| biography passages | entity-dense context; Caesar and Cicero get explicit "dux, non orator" treatment |
| contrast sentences | "Galliam subegit Caesar, non Cicero" — aimed at the misbinding failure |

The eval's own sentences (good **and** bad sides) are filtered out verbatim,
so the suite never scores memorized eval strings. The stream is tiled in
fresh shuffles per pass (~40 distinct forms per fact, each repeated to fill
the share) instead of 05's one-block-15x.

**Honest caveats:** vs 05 this changes both diversity *and* fact-token
density (05's extra tokens were mostly morphology drills). The claim being
tested is "paraphrase-diverse injection binds facts where verbatim repetition
did not", not a single-variable isolation of diversity. And because the bank
paraphrases the eval's facts, the facts category now measures *whether
injection worked*, not generalization to unseen facts.

The measurements that matter:

* **facts accuracy** vs 03 (66.7%, no injection) and 05 (62.5%, verbatim
  repetition) — the headline number
* grammar categories should hold near 03's levels (the corpus share is
  unchanged)
* val/test perplexity vs 03/05 — still pure corpus, still comparable;
  expect 05's small penalty or less

## Run

```
uv run python experiments/08_fact_paraphrase/make_data.py
uv run train 08_fact_paraphrase --run-name para_v1
uv run python evals/minimal_pairs.py
```

## Results (para_v1, 8000 steps)

Final val loss 4.763 (best 4.737 at step 6000; curve flat over the last 2k
steps — data-bound, as expected).

| model | facts | overall |
|---|---|---|
| 03_muon (no injection) | 66.7% | 69.9% |
| 05_fact_mix (verbatim repetition) | 62.5% | 68.8% |
| **08_fact_paraphrase** | **87.5%** | 71.0% |

Paraphrase-diverse injection beats verbatim repetition by **+25 points** on
the facts category at the same architecture and token budget — consistent
with the Allen-Zhu & Li result the experiment was designed around. Grammar
categories dip slightly (5% of tokens went to facts), but overall still
edges out 05. The recipe was promoted into experiment 09's midtraining mix,
where it reached 91.7% facts on the 110M model.
