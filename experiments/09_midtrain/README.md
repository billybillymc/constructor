# 09_midtrain — knowledge enters late in pretraining

**Technique under study:** midtraining (annealing): a short continued-
pretraining phase on a knowledge-dense mix, between pretraining and SFT.
This is where current pipelines inject knowledge, and it gives the
"when does knowledge enter?" question from 05 a third answer to test:

| | knowledge enters... | result |
|---|---|---|
| 04/07 SFT | after pretraining, 400 low-LR steps | format transplants, facts don't bind |
| 05_fact_mix | throughout pretraining, verbatim repeats | facts don't bind (62.5%) |
| 08_fact_paraphrase | throughout pretraining, paraphrase-diverse | (running) |
| **09_midtrain** | **late, dense, low-LR, paraphrase-diverse** | ? |

Start from 06_scaled's best checkpoint (110M, the strongest base) and
continue for 3,000 steps at ~1/5 pretraining LR over one epoch of a ~52M-token
mix built by `make_data.py`:

| share | source | why |
|---|---|---|
| 55% | Vicipaedia (~100k articles, strategy-2 ingestion) | entity-dense factual prose, the register the corpus lacks |
| 25% | original-corpus replay | guards the literary register against forgetting |
| 15% | 08's fact-paraphrase stream | the targeted fact bank, paraphrase-diverse |
| 5% | chat dialogues | format exposure ahead of SFT |

Vicipaedia is encoded with the **original chat tokenizer** (vocab 16002):
the 06 checkpoint speaks that vocabulary, so `data/processed_vici`'s own
tokenizer cannot be used. The embedding grows 16000 → 16002 at init
(mean-initialized rows, the SFT mechanism).

**Val caveat:** val.bin mixes corpus val with held-out Vicipaedia articles
so best-by-val tracks the midtrain objective — it is NOT comparable to the
pure-corpus val of 01–08. test.bin stays pure corpus for the final report
(expect some perplexity penalty there; the measures that matter are the
minimal-pairs facts category and chat behavior after SFT).

## Run

```
uv run python experiments/09_midtrain/make_data.py
uv run train 09_midtrain --run-name mid_v1
uv run python evals/minimal_pairs.py --ckpt runs/09_midtrain/mid_v1/ckpt_last.pt

# then SFT on top (07's recipe, pointed at the midtrained checkpoint):
uv run train 07_chat_sft_scaled --config experiments/09_midtrain/sft_config.toml --run-name sft_from_mid_v1
```

## Results (mid_v1, 3000 steps + sft_from_mid_v1)

Midtraining: final val loss 3.469 on the mixed objective (not comparable to
01–08).

| model | facts | overall (minimal pairs) |
|---|---|---|
| 06_scaled (init checkpoint) | 58.3% | 77.4% |
| 07_chat_sft_scaled / sft_v1 (previous best) | 66.7% | 81.2% |
| **09_midtrain / mid_v1** | **91.7%** | **83.9%** |
| 07_chat_sft_scaled / sft_from_mid_v1 (SFT on 09) | 87.5% | 80.1% |

Midtraining lifted the 110M model's facts category by **+33 points** while
also improving grammar — the best overall score of any experiment.

Chat SFT on the midtrained checkpoint (expanded dialogue set, 2,389
dialogues): best val masked loss 0.212 (ppl 1.24) at step 275. On the
held-out chat eval (evals/chat_eval.py, keyword scoring, seed 1457):

| checkpoint | default sampling | top-p 0.95 + rep 1.1 |
|---|---|---|
| sft_v1 (pre-midtrain) | 25.4% | 27.1% |
| **sft_from_mid_v1** | **45.8%** | **49.2%** |

"Quis fuit Caesar?" now answers with Caesar (Gaul, the Rubicon, the Ides of
March), and the held-out phrasing "Quis Galliam armis domuit?" retrieves
Caesar correctly — the entity-misbinding failure that motivated this line
of work.
