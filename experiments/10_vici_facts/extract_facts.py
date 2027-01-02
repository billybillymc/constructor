"""Extract paraphrase-ready facts from Vicipaedia article leads.

Experiment 08 proved facts bind through paraphrase diversity; its bank was
~31 hand-written facts. This scales the recipe: every Vicipaedia biography
(and simple "X est <thing>" article) opens with a near-templated lead
sentence — name, optional parenthetical (birth/death data), copula,
description. We extract (name, verb, description), rank entities by article
length (a popularity proxy), keep the top N, and emit the same kinds of
surfaces 08 used:

  * statement, verb-medial:   "Georgius W. Bush est politicus Texiae ..."
  * statement, verb-final:    "Georgius W. Bush politicus Texiae ... est."
  * 3 wrapper variants:       "Notum est quod ...", "Scriptores tradunt ..."
  * 2 QA surfaces (chat-format): "Quis fuit X?" / "Dic mihi: quis fuit X?"

Names are never declined — every template keeps the entity in the
nominative slot, so generation stays grammatical without morphology.

    uv run python experiments/10_vici_facts/extract_facts.py [--top 5000]

writes data/processed/vici_facts/facts.jsonl: one record per entity with
title, name, verb, desc, kind, n_chars (article length), surfaces, qa.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# description must look like prose, not infobox residue
_BAD_DESC = re.compile(r"[:;=|]|Res apud|Vicidata|\d{4}.*\d{4}.*\d{4}")
_THING_HEADS = (
    "urbs", "oppidum", "flumen", "mons", "insula", "lacus", "regio",
    "provincia", "civitas", "vicus", "lingua", "liber", "carmen", "opus",
    "terra", "res", "regnum", "imperium", "gens", "populus", "mare",
)

# a Name: 1-6 capitalized words or initials ("W."), possibly 'de', 'van', etc.
# A word never contains a period, so sentence ends stop the match.
_NAME_TOKEN = r"(?:[A-Z]\.|[A-Z][\w'-]*)"
_NAME_RE = rf"{_NAME_TOKEN}(?:\s+(?:de|del|della|van|von|le|la|al|ibn|{_NAME_TOKEN})){{0,6}}"


def _find_matching_paren(s: str, start: int) -> int:
    """Index just past the ')' matching the '(' at start, or -1."""
    depth = 0
    for i in range(start, min(len(s), start + 500)):
        if s[i] == "(":
            depth += 1
        elif s[i] == ")":
            depth -= 1
            if depth == 0:
                return i + 1
    return -1


def extract_lead(title: str, body: str) -> dict | None:
    """Find 'Name (optional paren) est|fuit|erat description.' in the lead."""
    first_word = title.split()[0]
    if not first_word[:1].isupper():
        return None
    window = body[:3000]
    for m in re.finditer(rf"\b{re.escape(first_word)}\b", window):
        rest = window[m.start():]
        nm = re.match(_NAME_RE, rest)
        if not nm:
            continue
        name = nm.group(0)
        # the match must start with the title's first word exactly, not a
        # declined form of it ("Nicaraguae est ..." is not a lead for
        # "Nicaragua")
        if name.split()[0].rstrip(".") != first_word:
            continue
        pos = nm.end()
        paren = ""
        after = rest[pos:]
        # skip a lowercase epithet that ends a name ("Baracus Obama minor")
        em = re.match(r"\s+(?:minor|maior|senior|iunior)\b", after)
        if em:
            after = after[em.end():]
        # skip an alias clause between name and paren/verb — with a comma
        # ("Gulielmus Clinton, vulgo plene William Jefferson Clinton sed
        # saepissime Bill Clinton (natus ...) est ...") or without one
        # ("Lettonia vel Lettia vel Latvia (Lettonice Latvija) est ...").
        # Consumption stops before a paren or the copula so comma-less
        # paren-free leads keep their verb. The clause is kept: the alias
        # names inside it are exactly the alternate spellings users type.
        aliases: list[str] = []
        am = re.match(
            r",?\s*(?:vulgo|sive|seu|vel|etiam|plene|saepe|saepissime|Anglice|"
            r"Latine|Graece|Francogallice|Theodisce|Hispanice|Italiane|"
            r"cognomine|natione)\b"
            r"(?:(?!\best\b|\bfuit\b|\berat\b)[^(.;])*",
            after)
        if am:
            aliases = _aliases_from_clause(am.group(0), title, name)
            after = after[am.end():]
        stripped = after.lstrip()
        if stripped.startswith("("):
            off = len(after) - len(stripped)
            end = _find_matching_paren(after, off)
            if end < 0:
                continue
            paren = after[off:end]
            after = after[end:]
        vm = re.match(r"[\s,]*(est|fuit|erat)\s+", after)
        if not vm:
            continue
        desc_raw = after[vm.end():]
        sm = re.match(r"([^.?!]{10,220})[.?!](?:\s|$)", desc_raw)
        if not sm:
            continue
        desc = " ".join(sm.group(1).split())
        if _BAD_DESC.search(desc) or len(desc.split()) > 28:
            continue
        verb = vm.group(1)
        is_person = bool(re.search(r"\bnat[ua]s?\b|\bmortu[ua]s?\b", paren)) or bool(
            re.match(r"(vir|femina|politicus|poeta|scriptor|rex|regina|imperator|"
                     r"praeses|dux|episcopus|papa|philosophus|historicus|pictor|"
                     r"musicus|cantor|cantrix|athleta|actor|actrix|medicus|"
                     r"mathematicus|physicus|astronomus|theologus|iurista|orator)\b",
                     desc))
        is_thing = desc.split()[0] in _THING_HEADS
        if not (is_person or is_thing):
            return None
        return {"name": name, "verb": verb, "desc": desc, "aliases": aliases,
                "kind": "person" if is_person else "thing"}
    return None


# capitalized language adverbs that introduce aliases but are not names
_ALIAS_KEYWORDS = {"Anglice", "Latine", "Graece", "Francogallice",
                   "Theodisce", "Hispanice", "Italiane"}


def _aliases_from_clause(clause: str, title: str, name: str) -> list[str]:
    """Alternate names inside an alias clause ("vel Lettia vel Latvia",
    "vulgo plene Barack Hussein Obama II"). These are the spellings users
    actually type, so they become extra surfaces and QA subjects."""
    out = []
    for m in re.finditer(_NAME_RE, clause):
        toks = m.group(0).split()
        while toks and toks[0] in _ALIAS_KEYWORDS:
            toks.pop(0)
        if not toks:
            continue
        alias = " ".join(toks)
        if len(toks) == 1 and len(toks[0]) < 4:
            continue  # stray initials / numerals
        if alias in (title, name) or alias in out:
            continue
        out.append(alias)
    return out[:3]


_WRAPPERS = (
    "Notum est quod {s}",
    "Scriptores tradunt quod {s}",
    "Ut legimus, {s}",
)


def make_surfaces(title: str, fact: dict,
                  tier: str = "full") -> tuple[list[str], list[tuple[str, str]]]:
    """Plain-text surfaces and chat-format QA pairs for one entity.

    tier="full": the whole exposure set (paraphrase wrappers, aliases,
    cross-tense QA). tier="lite": canonical statement + one reorder + one
    QA pair only — coverage without spending the token budget that full
    binding needs (exp 05 showed low-diversity exposure doesn't bind
    anyway, so the extra surfaces were wasted on tail entities).
    """
    name, verb, desc = fact["name"], fact["verb"], fact["desc"]
    s_medial = f"{name} {verb} {desc}."
    surfaces = [s_medial]
    # verb-final reorder only for short, clause-free descriptions —
    # "X ..., qui Y facit est." is ungrammatical
    if "," not in desc and len(desc.split()) <= 12:
        surfaces.append(f"{name} {desc} {verb}.")
    else:
        surfaces.append(f"Omnes sciunt quod {s_medial}")
    if tier == "lite":
        q_verb = "est" if verb == "est" else "fuit"
        q_word = "Quis" if fact["kind"] == "person" else "Quid"
        return surfaces, [(f"{q_word} {q_verb} {title}?", s_medial)]
    surfaces += [w.format(s=s_medial) for w in _WRAPPERS]
    aliases = fact.get("aliases") or []
    for alias in aliases:
        # bind the alternate spelling directly, and link it to the
        # canonical name ("appellatur" is gender- and number-neutral here
        # because the alias stays in the nominative slot)
        surfaces.append(f"{alias} {verb} {desc}.")
        surfaces.append(f"{title} etiam {alias} appellatur.")
    q_verb = "est" if verb == "est" else "fuit"
    q_word = "Quis" if fact["kind"] == "person" else "Quid"
    questions = [f"{q_word} {q_verb} {title}?",
                 f"Dic mihi: {q_word.lower()} {q_verb} {title}?"]
    if fact["kind"] == "person":
        # cross-tense: facts stored with "est" fail when asked with "fuit"
        # (and vice versa); both tenses map to the same canonical answer
        alt = "fuit" if q_verb == "est" else "est"
        questions.append(f"{q_word} {alt} {title}?")
    for alias in aliases:
        questions.append(f"{q_word} {q_verb} {alias}?")
    answer = s_medial
    qa = [(q, answer) for q in questions]
    return surfaces, qa


def extract_all(corpus_path: Path, top: int, full_top: int = 0) -> list[dict]:
    """full_top > 0 enables tiered exposure: the top full_top entities by
    article length, plus every entity with captured aliases (Vicipaedia
    listing vulgar/alternate names is itself a fame signal, and alias
    surfaces only help if they are trained), get the full surface set;
    the rest get canonical-only lite surfaces."""
    records = []
    with corpus_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            parts = r["text"].split("\n\n", 1)
            if len(parts) != 2:
                continue
            title, body = parts[0].strip(), parts[1]
            if not title or "(" in title:
                continue
            fact = extract_lead(title, body)
            if fact is None:
                continue
            records.append({"title": title, **fact, "n_chars": len(r["text"]),
                            "_body_len": len(r["text"])})
    records.sort(key=lambda r: -r["n_chars"])
    records = records[:top]
    for rank, rec in enumerate(records):
        tier = "full"
        if full_top and rank >= full_top and not rec.get("aliases"):
            tier = "lite"
        surfaces, qa = make_surfaces(rec["title"], rec, tier)
        rec.pop("_body_len")
        rec["tier"] = tier
        rec["surfaces"] = surfaces
        rec["qa"] = qa
    return records


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=8000)
    ap.add_argument("--full-top", type=int, default=2000,
                    help="entities ranked above this (or having aliases) get "
                         "the full surface set; the rest canonical-only. "
                         "0 = full surfaces for everyone (pre-v4 behavior)")
    ap.add_argument("--sample", type=int, default=0,
                    help="print this many sample records and exit")
    args = ap.parse_args()

    records = extract_all(ROOT / "data" / "corpus" / "vicipaedia.jsonl",
                          args.top, args.full_top)
    n_person = sum(1 for r in records if r["kind"] == "person")
    n_full = sum(1 for r in records if r["tier"] == "full")
    print(f"{len(records)} entities kept ({n_person} persons, "
          f"{len(records) - n_person} things; "
          f"{n_full} full tier, {len(records) - n_full} lite)")
    if args.sample:
        for r in records[:args.sample]:
            print(f"--- {r['title']} [{r['kind']}, {r['n_chars']} chars]")
            print("   ", r["surfaces"][0])
            print("   ", r["qa"][0][0], "->", r["qa"][0][1][:90])
        return 0

    out_dir = ROOT / "data" / "processed" / "vici_facts"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "facts.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_tokens_est = sum(len(" ".join(r["surfaces"]).split()) for r in records)
    print(f"wrote {out} (~{n_tokens_est:,} words of statement surfaces)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
