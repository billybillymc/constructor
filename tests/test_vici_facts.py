"""Tests for experiment 10's Vicipaedia fact extraction."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "10_vici_facts"))

from extract_facts import extract_lead, make_surfaces  # noqa: E402


def test_extracts_simple_person_lead():
    fact = extract_lead(
        "Paulus Deschanel",
        "Paulus Eugenius Ludovicus Deschanel fuit vir publicus et scriptor "
        "Francogallus. Alia sententia sequitur.")
    assert fact is not None
    assert fact["kind"] == "person"
    assert fact["verb"] == "fuit"
    assert fact["name"] == "Paulus Eugenius Ludovicus Deschanel"
    assert fact["desc"].startswith("vir publicus")


def test_skips_infobox_junk_and_finds_real_lead():
    body = ("Georgius H. W. Bush Res apud Vicidata repertae: Nativitas: 1924 "
            "Patria: Civitates Foederatae. "
            "Georgius Herbertus Walker Bush (die 12 Iunii 1924 natus) fuit "
            "vir publicus Americanus. Postea plura.")
    fact = extract_lead("Georgius H. W. Bush", body)
    assert fact is not None
    assert fact["name"] == "Georgius Herbertus Walker Bush"
    assert fact["desc"] == "vir publicus Americanus"
    assert fact["kind"] == "person"


def test_rejects_declined_prefix_match():
    # "Nicaraguae est ..." must not bind as a lead for "Nicaragua"
    fact = extract_lead(
        "Nicaragua",
        "Respublica Nicaraguae est civitas sui iuris in America Media sita.")
    assert fact is None


def test_thing_detection_and_quid_question():
    fact = extract_lead("Roma", "Roma est urbs in Latio ad Tiberim sita.")
    assert fact is not None and fact["kind"] == "thing"
    surfaces, qa = make_surfaces("Roma", fact)
    assert qa[0][0] == "Quid est Roma?"
    assert any(s.startswith("Notum est quod") for s in surfaces)


def test_no_verb_final_reorder_for_relative_clauses():
    fact = {"name": "Noam Chomsky", "verb": "est", "kind": "person",
            "desc": "linguista Americanus, qui activismo politico incumbit"}
    surfaces, _ = make_surfaces("Noam Chomsky", fact)
    assert not any(s.endswith("incumbit est.") for s in surfaces)
    # the slot is filled by an extra wrapper instead
    assert sum(1 for s in surfaces if "quod" in s or s.startswith("Ut legimus")) >= 4


def test_names_never_get_sentence_period():
    fact = extract_lead(
        "Estonia",
        "Estonia. Estonia est civitas sui iuris in regione Baltica. Plura.")
    assert fact is not None
    assert fact["name"] == "Estonia"
    assert "." not in fact["name"]


def test_alias_clause_between_name_and_paren():
    fact = extract_lead(
        "Gulielmus Clinton",
        "Gulielmus Clinton, vulgo plene William Jefferson Clinton sed "
        "saepissime Bill Clinton (natus die 19 Augusti 1946) est vir "
        "publicus, gubernator Arcansiae. Cetera sequuntur.")
    assert fact is not None
    assert fact["name"] == "Gulielmus Clinton"
    assert fact["kind"] == "person"
    assert fact["desc"].startswith("vir publicus")


def test_alias_capture_and_alias_qa():
    fact = extract_lead(
        "Gulielmus Clinton",
        "Gulielmus Clinton, vulgo plene William Jefferson Clinton sed "
        "saepissime Bill Clinton (natus die 19 Augusti 1946) est vir "
        "publicus, gubernator Arcansiae. Cetera sequuntur.")
    assert fact["aliases"] == ["William Jefferson Clinton", "Bill Clinton"]
    surfaces, qa = make_surfaces("Gulielmus Clinton", fact)
    questions = [q for q, _ in qa]
    assert "Quis est Bill Clinton?" in questions
    # cross-tense: an est-fact must also answer a fuit-question
    assert "Quis fuit Gulielmus Clinton?" in questions
    # every alias question maps to the canonical-name answer
    assert all(a.startswith("Gulielmus Clinton est") for _, a in qa)
    assert any(s == "Gulielmus Clinton etiam Bill Clinton appellatur."
               for s in surfaces)


def test_commaless_vel_alias_chain():
    fact = extract_lead(
        "Lettonia",
        "Lettonia vel Lettia vel Latvia (Lettonice Latvija) est terra in "
        "litore orientali maris Baltici sita. Cetera sequuntur.")
    assert fact is not None
    assert fact["kind"] == "thing"
    assert fact["aliases"] == ["Lettia", "Latvia"]
    _, qa = make_surfaces("Lettonia", fact)
    assert "Quid est Latvia?" in [q for q, _ in qa]


def test_lowercase_epithet_after_name():
    fact = extract_lead(
        "Baracus Obama",
        "Baracus Husseinus Obama minor, vulgo plene Barack Hussein Obama II "
        "(natus die 4 Augusti 1961) est causidicus et politicus Americanus. "
        "Cetera sequuntur.")
    assert fact is not None
    assert fact["name"] == "Baracus Husseinus Obama"
    assert fact["aliases"] == ["Barack Hussein Obama II"]


def test_lite_tier_canonical_only():
    fact = extract_lead("Roma", "Roma est urbs in Latio ad Tiberim sita.")
    assert fact is not None
    surfaces, qa = make_surfaces("Roma", fact, tier="lite")
    # two statement surfaces (medial + reorder), one canonical QA pair
    assert len(surfaces) == 2
    assert surfaces[0] == "Roma est urbs in Latio ad Tiberim sita."
    assert qa == [("Quid est Roma?", "Roma est urbs in Latio ad Tiberim sita.")]
    # no wrappers in lite
    assert not any("Notum est" in s or "tradunt" in s for s in surfaces)
