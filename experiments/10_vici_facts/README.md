# 10 — Long-tail facts: auto-paraphrased Vicipaedia leads

Experiments 08/09 proved the mechanism: facts bind when the same fact
appears under many surface forms (87.5% and 91.7% on the minimal-pairs
facts category, vs ~58–67% for every verbatim-exposure model). But that
bank covered ~31 hand-written facts, so everything else — "Quis fuit
Georgius Bush?" — falls through to a memorized-biography attractor
(Hercules, as it happens).

This experiment scales the recipe to the long tail. Vicipaedia biography
leads are nearly templated ("Name (born …) est/fuit description."), so
`extract_facts.py` parses them into (name, verb, description) triples,
ranks entities by article length (a popularity proxy), keeps the top
5,000 (3,279 persons, 1,721 places/things), and emits ~7 surfaces per
entity:

* statement as written, plus a verb-final reorder (clause-free short
  descriptions only — "X …, qui Y facit est." is not Latin)
* three wrapper paraphrases (Notum est quod …, Scriptores tradunt quod …,
  Ut legimus, …)
* two chat-format QA pairs ("Quis fuit X?", "Dic mihi: quis fuit X?") —
  names stay in the nominative slot everywhere, since names cannot be
  auto-declined

`make_data.py` then builds a 52M-token midtrain mix — 09's recipe with the
facts budget enlarged and split:

| share | stream |
|---|---|
| 45% | Vicipaedia articles |
| 20% | original-corpus replay |
| 25% | auto-extracted facts (~1.2M tokens/pass → ~11 passes) |
| 5%  | 08's hand-written fact bank |
| 5%  | chat dialogues |

Same init (06_scaled), same schedule, same val construction as 09, so the
two runs differ only in the fact stream.

## Run

```
uv run python experiments/10_vici_facts/extract_facts.py
uv run python experiments/10_vici_facts/make_data.py
uv run train 10_vici_facts --run-name vf_v1
uv run python evals/minimal_pairs.py

# SFT on top (07's recipe; includes the nescio dialogues):
uv run train 07_chat_sft_scaled --config experiments/10_vici_facts/sft_config.toml --run-name sft_from_vf_v1
```

The measures that matter:

* chat probes of entities only Vicipaedia knows ("Quis fuit Georgius
  H. W. Bush?") — the headline; before this experiment the model answered
  with Hercules
* minimal-pairs facts + grammar vs 09 (91.7% / 83.9%) — the classical
  facts should hold; grammar should not degrade from the larger synthetic
  share
* unknown names should still get "nescio" (the seed_dialogues_4 behavior),
  not confabulated biographies

## Results (vf_v1 + SFT iterations)

**Midtrain (vf_v1, 3000 steps):** best minimal-pairs model yet — overall
**85.5%** (09: 83.9%), facts 87.5%, with grammar *improving* (sv_number
85.0%, obj_case 75.0%). The 25% synthetic share did not hurt form.

**SFT interference (the real finding).** The midtrained base demonstrably
holds the long-tail facts (its own samples answer "Dic mihi: quis fuit
Iosephus Bidez?" correctly), but what the *chat model* does with them is
decided by the SFT data composition — it acts as a routing layer:

| SFT data | result |
|---|---|
| nescio dialogues only (sft_from_vf_v1) | long tail severed: Bush -> "nescio" |
| + 400 vici QA drills (v2) | Bush answers correctly, but unknowns confabulate again |
| + 300 generated nescio drills (v3) | Latin-style unknowns refuse; foreign-style still confabulate |
| 150 + 150, classical majority restored (v4) | **both routes hold**: Bush correct, all invented unknowns refuse, 0 misbinding |

sft_from_vf_v4 probes (none of these entities were in its SFT drills —
the route generalizes, the facts come from midtrain weights):

* "Quis fuit Georgius H. W. Bush?" -> "Georgius Herbertus Walker Bush fuit
  vir publicus Civitatum Foederatarum Americae."  (was: Hercules)
* "Quis fuit David Humius?" -> correct philosopher biography
* "Quis fuit timothy snodgrass?" / "Gaius Tenebricus?" -> nescio
* Caesar, Ovidius, held-out phrasings -> unchanged

**Trade-off vs the 09 line:** on the all-classical chat eval, vf_v4 scores
52.5% vs sft_from_mid_v2's 62.7%; the gap is concentrated in honesty
(1/5 vs 4/5) and identity, where the knowledge-dense base's
answer-everything prior leaks through. fact_person is equal (6/11). The
eval has no long-tail prompts, so vf_v4's actual advantage — 5,000
entities vs ~31 — is invisible in that headline number. Known remaining
rough edges: English-orthography names ("george h.w. bush") confabulate,
"Quid est Estonia?"-style thing-questions misbind, "Georgius W. Bush est
politicus Chiliae" (right template, wrong country — a binding error at
the 110M scale).

## Results (vf_v2: alias-clause fix + 8,000 entities)

Driven by a live probe: "quis est Gulielmus Clinton?" -> Faulkner. Two
root causes, two general fixes: (1) the extractor silently dropped any
lead with an alias clause between name and parenthesis ("Gulielmus
Clinton, vulgo plene William Jefferson Clinton sed saepissime Bill
Clinton (natus...) est..."); skipping alias clauses (vulgo/sive/Anglice/
cognomine/...) recovered ~1,200 candidates, and the bank grew 5,000 ->
8,000 entities (facts_auto share 25% -> 28%, ~7.7 passes). (2) the
nescio drill generator never produced modern Latinized praenomina, so
"familiar first name + unknown surname" retrieved the famous namesake;
it now invents Gulielmus/Iohannes/Carolus/... + unknown surnames.

**Midtrain (vf_v2, 3000 steps):** minimal pairs overall 83.3%, facts
87.5% (vf_v1: 85.5/87.5 - obj_case noise accounts for the overall dip).
Base-model probes: Clinton retrieves his exact bank fact ("gubernator
Arcansiae... quadragesimus secundus Praeses") but only ~1/3 of draws;
Estonia correct ~1/3; English-spelled "george h.w. bush" still 0/3.

**SFT (sft_from_vf2_v1, 150/150 drills):** chat eval 52.5% (= vf_v4),
2 misbindings. The namesake bug is fixed - Clinton never retrieves
Faulkner again. But weak bindings route to nescio under SFT ("quis est
Gulielmus Clinton?" -> nescio 4/4), and canonical-form prompts surface a
template attractor (an Italian-politician continuation). Multi-seed
probing (4 seeds per prompt) is now the standard: single draws overstate
both passes and failures - vf_v4's "Bush correct" probe was a lucky draw
(0/4 on reprobe).

**Where this leaves the fact pipeline:** bank breadth is no longer the
bottleneck; per-entity binding strength is (~54 exposures/entity is
marginal at 110M). The candidate next levers: fewer entities x more
exposures, cross-tense QA (est-facts asked with "fuit" fail), and
alias surfaces (English spellings) in the paraphrase set.

## Results (vf_v3: aliases, cross-tense QA, expanded thing-heads)

Driven by live probes: "quid est latvia?" / "quis est Donald Trump?" ->
confabulated near-miss biographies. Extractor fixes: lowercase epithets
("Baracus Obama minor"), comma-less alias chains ("Lettonia vel Lettia
vel Latvia"), thing-heads + terra/res/regnum/... Alias clauses are now
captured, not discarded: 2,065 entities carry 2,635 alternate spellings,
each emitted as direct statement + "X etiam Y appellatur" + QA subject;
persons also get cross-tense QA. QA pairs 16,000 -> 23,749; facts_auto
share 28% -> 30% (~6.8 passes).

**Scorecard (4-seed probes on sft_from_vf3_v1):**

* **"Quis est Gulielmus Clinton?" is fixed** - 3/4 seeds retrieve the
  bank fact near-verbatim (gubernator Arcansiae, quadragesimus secundus
  Praeses; year digits drift 1993->1994/96/97). Cross-tense "fuit" gets
  1/4 correct + 3/4 honest nescio. The original bug (Faulkner) is gone.
* Refusals stay perfect (8/8); Caesar/Metamorphoses/salve stable.
* **Aliases did not bind in one midtrain**: "Bill Clinton" 0/4 (and
  "Latvia" pulls the *Latina* attractor - one edit distance from the
  most frequent word in the corpus). "Quid est Lettonia/Estonia?" still
  confabulate: thing-facts bind far worse than person-facts throughout.
* Obama 1/4 near-exact; Bush regressed to a CDU-template attractor.
* Base val 3.551 (best yet); minimal pairs 83.3/83.3 (noise-flat);
  chat eval 45.8% (vf_v2-based: 52.5%) - the fact-heavier mix cost
  classical-eval points.

**Reading:** canonical-title person binding now works at this scale; the
failure surface has narrowed to (1) alias spellings, (2) thing-facts,
(3) classical-eval regression. All three point the same way: 8,000
entities x ~6.8 passes spreads exposure too thin - the next experiment
should cut the bank (or split: full exposure for the top 2,000,
canonical-only for the rest) rather than widen it again.

## Results (vf_v4: tiered bank — concentrate exposure on top entities)

The v3 "spread too thin" hypothesis, tested. The bank keeps all 8,000
entities but tiers the surfaces: the top 2,000 by article length, plus
every entity with captured aliases (1,503 more — Vicipaedia listing
alternate names is itself a fame signal), keep the full set (wrappers,
aliases, cross-tense QA); the other 4,497 drop to canonical-only
(medial statement + reorder + one QA). Tokens/pass 2.30M -> 1.56M, so
~10.0 passes at the same 30% fraction (was ~6.8).

**Base:** val 3.536 @ 2500 (best yet; v3 3.551). Minimal pairs
82.3/83.3 (noise-flat vs v3 83.3/83.3).

**Scorecard (4-seed probes on sft_from_vf4_v1):**

* **Person binding is now broadly solid.** Clinton est 3/4 (4th seed
  nescio; years now consistently "1994-2001" — one-digit drift from
  1993). **"Quis est Bill Clinton?" 3/4** — the alias bound (v3: 0/4).
  Obama core fact 4/4 (run-on tails, end-year drifts). G. H. W. Bush
  4/4 clean (v3: 0/4 templates). Humius 4/4 near-verbatim (v3: 2/4).
* Refusals perfect 8/8; Caesar/Metamorphoses/salve stable 4/4.
* **Thing-facts still 0/12** (latvia/Latvia/Lettonia/Estonia).
  Lettonia now gives the *same wrong* fact on all 4 seeds (a Caribbean
  "terra" description) — a stable misbinding rather than noise, i.e.
  things do bind, but to the wrong row. Latvia still pulls the
  Latina/urbs attractors.
* Trump still confabulates (not in the ingested corpus; nescio is the
  ceiling and the router doesn't choose it).
* Chat eval **50.8%** (v3: 45.8%; v2: 52.5%) — most of the classical
  regression recovered; best remains sft_from_mid_v2 at 62.7%.

**Reading:** exposure concentration worked exactly where it was
applied — every full-tier *person* probe improved, none regressed.
The remaining failure surface is thing-facts (a representation issue,
not an exposure issue: stable wrong bindings at 10 passes) and the
lowercase/English-spelling long tail. Next levers: investigate how
thing QA answers collide (many share "terra/urbs in ..." templates),
and SFT-side routing for famous-but-absent names (Trump).
