"""The experiment oracle's matcher (exp_oracle/matcher.py): readout matching by whole token, slot
resolution, the cell's four steps, background and carrier keys, grades, labels and rank, the pool, on the
synthetic mini atlas (tests/atlas_fixtures.py). No model, no /lfs.

Run with `uv run pytest tests/test_exp_oracle_matcher.py -q`.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import re
from pathlib import Path
from typing import Any

import pytest
from atlas_fixtures import PAPER_SUFFIX, mini_index, mini_store, row_id

from p2c_task_re.atlas.view import TEXT_MATCH, TaskRef, View
from p2c_task_re.exp_oracle import matcher as matcher_module
from p2c_task_re.exp_oracle.config import OracleProfile, OracleSettings, as_atlas_profile
from p2c_task_re.exp_oracle.matcher import (
    CELL_GRADES,
    LABELS,
    CellTarget,
    Matcher,
    Proposal,
    key_sign,
    key_symbol,
    parse_readout,
    readout_reported,
    text_chunks,
)

ORACLE_SOURCES = Path(matcher_module.__file__).resolve().parent
# The store's outcome readers that the oracle must never call itself: it reads outcomes through the View.
STORE_OUTCOME_READERS = {"search_outcome_text", "outcome_word_counts", "end_links", "end_state_eids"}
VIEW_OUTCOME_READERS = {"outcomes", "search_outcomes"}


def oracle_profile(
    rules: tuple[str, ...] = (), blocklist: Path | None = None, **changes: Any
) -> OracleProfile:
    leakage: dict[str, Any] = {"rules": list(rules)}
    if blocklist is not None:
        leakage["blocklist_path"] = str(blocklist)
    data = {"name": "mini-oracle", "index": str(mini_index()), "leakage": leakage, **changes}
    return OracleProfile.model_validate(data)


DEFAULT_TASK = TaskRef("task-1", PAPER_SUFFIX[8])  # a question from P8: hiding it leaves the pool whole


def matcher_for(
    task: TaskRef = DEFAULT_TASK,
    rules: tuple[str, ...] = ("source_paper",),
    settings: OracleSettings | None = None,
    blocklist: Path | None = None,
) -> Matcher:
    profile = oracle_profile(rules, blocklist)
    view = View.open(as_atlas_profile(profile), task)
    return Matcher(view, profile.index, settings or profile.oracle)


def run(matcher: Matcher, k: int = 3, **arguments: Any):
    resolved = matcher.resolve(Proposal.from_arguments(arguments))
    return resolved, matcher.match(resolved, k)


# ------------------------------------------------------------------------------------- readouts


@pytest.mark.parametrize(
    ("readout", "text", "reported"),
    [
        # A Greek letter, its name and the Latin letter of the symbol are one.
        ("NFκB", "NF-κB p65 nuclear translocation", True),
        ("NFκB", "activation of NF-kB signalling", True),
        ("NFκB", "NFkB reporter up", True),
        ("NFκB", "NF-kappaB target genes", True),
        ("NFκB", "NFκB-GFP intensity increased", True),
        ("NF-kB", "NFκB activity", True),
        ("TNF-α", "TNF-alpha mRNA up", True),
        ("TNF-alpha", "TNFα secretion", True),
        ("TNF-α", "TNFA transcripts", True),
        # By whole token: IL-6 is not IL-6R; ERK is not inside PERK.
        ("IL-6", "IL6 secretion doubled", True),
        ("IL-6", "IL-6 up 3-fold", True),
        ("IL-6", "IL-6-induced STAT3", True),
        ("IL-6", "IL-6R surface level down", False),
        ("IL-6", "IL6R down", False),
        ("IL-6", "IL-6/IL-10 ratio", True),
        ("IL-6", "IL-16 up", False),
        ("ERK", "PERK activation and eIF2a phosphorylation", False),
        ("ERK", "pERK up", True),
        ("ERK", "ERK1/2 phosphorylation increased", True),
        ("ERK", "MERK and SERK", False),
        # pERK is phospho-ERK; PERK is EIF2AK3: the two stay apart.
        ("pERK", "PERK activation", False),
        ("pERK", "p-ERK up 2-fold", True),
        ("pERK", "pERK up 2-fold", True),
        ("pERK", "phospho-ERK1/2 increased", True),
        ("pERK", "ERK phosphorylation increased", True),
        ("pERK", "phosphorylation of ERK was lost", True),
        ("pERK", "total ERK unchanged", False),
        ("PERK", "pERK up", False),
        ("PERK", "PERK activation", True),
        ("p-STAT3", "pSTAT3 nuclear", True),
        # A symbol in lower case is a word; a mouse symbol is written with a capital.
        ("WAS", "expression was reduced", False),
        ("IL6", "Il6 mRNA up in mouse cells", True),
        ("Ki-67", "Ki67+ cells halved", True),
        ("p65", "NF-κB p65 phosphorylation", True),
        # Words, and readouts of several words.
        ("apoptosis", "apoptosis increased", True),
        ("apoptosis", "Apoptosis was induced", True),
        ("apoptosis", "no apoptotic bodies", False),
        ("macrophages", "macrophage infiltration", True),
        ("NF-κB p65", "NF-kB p65 phosphorylation", True),
        ("NF-κB p65", "NF-kB and p65 apart", False),
        ("cell migration", "cell migration halved", True),
        ("cell migration", "cell death and migration", False),
        # A Greek letter spelled out after a single digit, and a family member named by a Greek letter.
        ("IL-1β", "IL-1beta secretion", True),
        ("IL1B", "IL-1beta secretion", True),
        ("IL-1beta", "IL-1β up", True),
        ("IL-1β", "IL-1alpha secretion", False),
        ("PKC", "PKCδ activation", True),
        ("PKC", "PKCdelta activation", True),
        ("p38", "p38γ up", True),
        ("HIF1", "HIF1α stabilized", True),
        ("GSK3", "GSK3β inhibited", True),
        # ... but only a letter written as a Greek letter: "ERK" is no member of "ER", nor "CDKN1A" of "CDK".
        ("ER", "ERK up", False),
        ("CDK", "CDKN1 up", False),
        ("IL6", "IL61 up", False),
    ],
)
def test_a_readout_is_matched_by_whole_token(readout, text, reported):
    assert readout_reported(parse_readout(readout), text_chunks(text)) is reported


def test_a_readout_matches_the_other_symbols_it_is_given():
    readout = parse_readout("IL-6", ("IL6", "BSF2"))
    assert readout.gene == "IL6"
    assert readout_reported(readout, text_chunks("BSF2 release"))
    assert not readout_reported(parse_readout("IL-6"), text_chunks("BSF2 release"))
    assert not readout_reported(readout, text_chunks("BSF-20"))


def test_parse_readout_takes_the_phosphorylation_prefix_off():
    for written in ("pERK", "p-ERK", "phospho-ERK", "ERK phosphorylation"):
        readout = parse_readout(written)
        assert readout.phospho and readout.variants == (("ERK",),), written
    assert not parse_readout("PERK").phospho
    assert not parse_readout("p65").phospho and parse_readout("p65").variants == (("p65",),)


def test_text_chunks_fold_greek_letters_and_mark_phosphorylation():
    (chunk,) = text_chunks("NF-κB")
    assert chunk.parts == ("NF", "kB")
    (chunk,) = text_chunks("p-AKT")
    assert chunk.parts == ("AKT",) and chunk.phospho == (True,)
    (chunk,) = text_chunks("pAKT")
    assert chunk.parts == ("AKT",) and chunk.phospho == (True,)
    (chunk,) = text_chunks("PAK1")
    assert chunk.parts == ("PAK1",) and chunk.phospho == (False,)
    assert [chunk.parts for chunk in text_chunks("TNF-alpha/IFN-γ (both)")] == [
        ("TNF", "a"),
        ("IFN", "g"),
        ("both",),
    ]


def test_keys_have_a_symbol_and_a_sign():
    assert key_symbol("gene|lof|BRD4") == "BRD4" and key_sign("gene|lof|BRD4") == -1
    assert key_symbol("gene|gof|MGMT") == "MGMT" and key_sign("gene|gof|MGMT") == 1
    assert key_symbol("gene|mut|KRAS") == "KRAS" and key_sign("gene|mut|KRAS") == 0
    assert key_symbol("biologic|TNF") == "TNF" and key_sign("biologic|TNF") == 1
    assert key_symbol("biologic|ANTI-CD3E") == "CD3E" and key_sign("biologic|ANTI-CD3E") == -1
    assert key_symbol("biologic|factor f9") is None and key_sign("biologic|factor f9") == 0
    assert key_symbol("compound|jq1") is None and key_sign("compound|jq1") == 0


# ------------------------------------------------------------------------------------- resolution


def test_each_slot_fixes_the_action():
    matcher = matcher_for()
    resolved = matcher.resolve(Proposal(knockdown=("GENEA",)))
    assert resolved.keys == {"gene|lof|GENEA"}
    resolved = matcher.resolve(Proposal(overexpress=("GENEA",)))
    assert resolved.keys == {"gene|gof|GENEA"}
    resolved = matcher.resolve(Proposal(mutate=("GENEC V12D",)))
    assert resolved.keys == {"gene|mut|GENEC"}
    resolved = matcher.resolve(Proposal(agents=("ZX-17", "factor F9")))
    assert resolved.keys == {"compound|zx17", "biologic|factor f9"}
    # An HGNC symbol of the gene, and a name given in another case and spelling.
    assert matcher.resolve(Proposal(knockdown=("OLDA1",))).keys == {"gene|lof|GENEA"}
    assert matcher.resolve(Proposal(agents=("zx17",))).keys == {"compound|zx17"}


def test_action_words_in_an_agent_are_read_as_a_gene_change():
    matcher = matcher_for()
    for written, key in [
        ("shGENEA", "gene|lof|GENEA"),
        ("GENEA knockout", "gene|lof|GENEA"),
        ("GENEA KO", "gene|lof|GENEA"),
        ("GENEA OE", "gene|gof|GENEA"),
        ("GENEA overexpression", "gene|gof|GENEA"),
        ("GENEC V12D", "gene|mut|GENEC"),
    ]:
        resolved = matcher.resolve(Proposal(agents=(written,)))
        assert resolved.keys == {key}, written
    # The action words are taken off a gene slot's name too.
    assert matcher.resolve(Proposal(knockdown=("GENEA knockout",))).keys == {"gene|lof|GENEA"}


def test_a_name_nothing_matches_is_unresolved_and_a_symbol_without_its_key_is_kept():
    matcher = matcher_for()
    resolved = matcher.resolve(Proposal(agents=("unobtainium",), readouts=("M3",)))
    assert resolved.unresolved == ("unobtainium",) and resolved.readout_mode
    # GENEB is only lost in the atlas: its gain of function is kept as a symbol, matched by target.
    resolved = matcher.resolve(Proposal(overexpress=("GENEB",)))
    assert resolved.keys == frozenset() and resolved.symbols == {"GENEB": 1}
    assert resolved.asked["by_target"] == ["GENEB"] and not resolved.readout_mode
    assert any("no visible record carries gene|gof|GENEB" in note for note in resolved.notes)


def test_a_disease_model_named_as_an_agent_is_background():
    matcher = matcher_for()
    resolved = matcher.resolve(Proposal(agents=("ZX-17", "omega syndrome model")))
    assert resolved.keys == {"compound|zx17"}
    assert resolved.background == {"disease_state|omega syndrome model"}


def test_a_disease_model_asked_alone_is_matched_on():
    matcher = matcher_for(rules=())
    resolved, result = run(matcher, agents=["omega syndrome model"])
    assert resolved.keys == {"disease_state|omega syndrome model"}
    every = graded(matcher, agents=["omega syndrome model"])
    holders = {
        ref.rid for ref in matcher.view.refs_by_key("perturbagen", "disease_state|omega syndrome model")
    }
    assert set(every) == holders and result.pool["records"] == len(holders)
    assert every[33].perturbation == "same" and every[60].perturbation == "same"
    assert every[24].perturbation == "contains" and every[24].extra == ["compound|zx17"]
    assert result.matches and not any("no visible record" in line for line in result.relaxed)


def test_a_name_only_records_mention_is_unresolved_and_its_candidates_are_named():
    matcher = matcher_for(rules=())
    # "carcinoma" is no name of the atlas; the records whose setup holds it carry ZX-17 most often.
    assert any(c.via == TEXT_MATCH for c in matcher.view.resolve("carcinoma", "any"))
    resolved, result = run(matcher, agents=["carcinoma"])
    assert resolved.keys == frozenset() and resolved.unresolved == ("carcinoma",)
    assert any("'carcinoma'" in note and "compound|zx17" in note for note in resolved.notes)
    assert result.matches == []
    # Next to a name that resolves, it is still named as unresolved, never dropped in silence.
    resolved = matcher.resolve(Proposal(agents=("ZX-17", "carcinoma")))
    assert resolved.keys == {"compound|zx17"} and resolved.unresolved == ("carcinoma",)


def test_a_name_that_only_starts_another_name_is_not_read_as_it():
    matcher = matcher_for(rules=())
    # "ZX" starts "zx17" inside one word (as "PBS" starts "pbs57"): no key, the candidate is named.
    resolved = matcher.resolve(Proposal(agents=("ZX",)))
    assert resolved.keys == frozenset() and resolved.unresolved == ("ZX",)
    assert any("compound|zx17" in note for note in resolved.notes)
    for written, name, holds in [
        ("UV", "UV radiation", True),
        ("anti-CD3", "anti-CD3 epsilon subunit of T-cell receptor complex", True),
        ("anti-CD3", "anti-CD3-epsilon", True),
        ("PBS", "pbs57", False),
        ("the", "therapeutic hbv dna vaccine", False),
        ("estrogen", "estrogen deprivation", False),
        ("serum", "serum starvation", False),
        ("radiation", "ionizing radiation", True),
        ("IFN", "IFN-gamma", True),
        ("IL", "IL-6", False),
        ("anti-PD", "anti-PD-1", False),
        ("ZX", "ZX-17", False),
    ]:
        assert matcher_module._guess_holds(written, name) is holds, (written, name)


def test_a_guess_by_a_longer_name_is_never_close():
    matcher = matcher_for(rules=())
    # "heat" starts "heat pulse 41C" as a whole word: read as its key, but only as a guess.
    resolved, result = run(matcher, agents=["heat"])
    assert resolved.keys == {"environmental|heat pulse 41c"}
    assert any("guess" in note for note in resolved.notes)
    assert result.matches and all(match.label != "close" for match in result.matches)
    assert all(match.label != "close" for match in matcher.ranked(resolved))
    exact = graded(matcher, agents=["heat pulse 41C"])
    assert any(match.label == "close" for match in exact.values())


def test_a_combination_name_is_read_as_its_parts():
    matcher = matcher_for(rules=())
    for written in ("ZX-17+QR-5", "ZX-17 + QR-5", "ZX-17/QR-5", "ZX-17 and QR-5"):
        resolved = matcher.resolve(Proposal(agents=(written,)))
        assert resolved.keys == {"compound|zx17", "compound|qr5"}, written
        assert resolved.unresolved == () and any("ZX-17" in note for note in resolved.notes), written
    # A part that resolves to nothing is named as unresolved.
    resolved = matcher.resolve(Proposal(agents=("ZX-17+carcinoma",)))
    assert resolved.keys == {"compound|zx17"} and resolved.unresolved == ("carcinoma",)
    _, result = run(matcher, agents=["ZX-17+QR-5"])
    assert result.matches[0].rid == 12 and result.matches[0].perturbation == "same"


@pytest.mark.parametrize(
    ("written", "parts"),
    [
        # A part that is only digits, a Greek letter or digits and a Greek letter takes the stem before it.
        ("TGF-β1/2", [("TGF-β1", False), ("TGF-β2", True)]),
        ("IL-4/13", [("IL-4", False), ("IL-13", True)]),
        ("IL-12/18", [("IL-12", False), ("IL-18", True)]),
        ("IFN-α/β", [("IFN-α", False), ("IFN-β", True)]),
        ("IFN-alpha/beta", [("IFN-alpha", False), ("IFN-beta", True)]),
        ("TGF-β1/β2", [("TGF-β1", False), ("TGF-β2", True)]),
        ("IL-1α/1β", [("IL-1α", False), ("IL-1β", True)]),
        ("anti-CD3/28", [("anti-CD3", False), ("anti-CD28", False)]),
        # A single letter takes no stem, and a fragment with no stem before it keeps the name whole.
        ("OGD/R", [("OGD/R", False)]),
        ("H/R", [("H/R", False)]),
        ("A/B", [("A/B", False)]),
        ("2/IL-4", [("2/IL-4", False)]),
        # T-cell activation written as one name is anti-CD3 and anti-CD28.
        ("Dynabeads CD3/CD28", [("anti-CD3", False), ("anti-CD28", False)]),
        ("CD3/CD28 beads", [("anti-CD3", False), ("anti-CD28", False)]),
        ("anti-CD3/CD28", [("anti-CD3", False), ("anti-CD28", False)]),
        ("anti-CD3/anti-CD28 + IL-2", [("anti-CD3", False), ("anti-CD28", False), ("IL-2", False)]),
        ("LPS+IFNg", [("LPS", False), ("IFNg", False)]),
        ("PMA/ionomycin", [("PMA", False), ("ionomycin", False)]),
    ],
)
def test_a_combination_part_that_is_no_name_takes_the_stem_before_it(written, parts):
    assert matcher_module._agent_parts(written) == parts


def test_a_fragment_is_never_an_agent_of_its_own():
    matcher = matcher_for(rules=())
    # "5" takes ZX-'s stem: ZX-5 is no name, so it is unresolved, and never a guess from "5".
    resolved = matcher.resolve(Proposal(agents=("ZX-17/5",)))
    assert resolved.keys == {"compound|zx17"} and resolved.unresolved == ("ZX-5",)
    # A single letter takes no stem: the name is read whole, not as "ZX-17" and "R".
    resolved = matcher.resolve(Proposal(agents=("ZX-17/R",)))
    assert not any("agents:" in note for note in resolved.notes)
    assert "compound|zx17" not in resolved.keys or resolved.unresolved == ()


def test_a_part_of_a_combination_is_read_as_the_name_alone_is():
    matcher = matcher_for(rules=())
    # OLDA1 is an HGNC name of GENEA (of one gene only): alone and as a part it is read as GENEA.
    assert matcher.resolve(Proposal(agents=("OLDA1",))).keys == {"gene|lof|GENEA"}
    resolved = matcher.resolve(Proposal(agents=("ZX-17+OLDA1",)))
    assert resolved.keys == {"compound|zx17", "gene|lof|GENEA"} and resolved.unresolved == ()
    # KRN7 names two genes: as a part it is no name of either, as alone.
    resolved = matcher.resolve(Proposal(agents=("ZX-17+KRN7",)))
    assert resolved.keys == {"compound|zx17"} and resolved.unresolved == ("KRN7",)


@pytest.mark.parametrize(
    ("written", "parts"),
    [
        # A dose is no combination: its "/" joins units.
        ("JQ1 50 mg/kg/day", [("JQ1 50 mg/kg/day", False)]),
        ("ZX-17 1 ng/ml + QR-5 2 ng/ml", [("ZX-17 1 ng/ml", False), ("QR-5 2 ng/ml", False)]),
        # A letter after a name that ends in digits and a letter takes its stem ("IL-17A/F").
        ("IL-17A/F", [("IL-17A", False), ("IL-17F", True)]),
        ("anti-IL-17A/F", [("anti-IL-17A", False), ("anti-IL-17F", True)]),
        # "anti" written on a later part says each part is written as it is.
        ("anti-CD3/anti-CD28/IL-2", [("anti-CD3", False), ("anti-CD28", False), ("IL-2", False)]),
        ("anti-PD-1/anti-CTLA-4/IL-2", [("anti-PD-1", False), ("anti-CTLA-4", False), ("IL-2", False)]),
        ("anti-PD-1/PD-L1", [("anti-PD-1", False), ("anti-PD-L1", False)]),
        # The species of an antibody is no agent.
        ("anti-mouse CD3/CD28", [("anti-CD3", False), ("anti-CD28", False)]),
        ("anti-human CD3/CD28 beads", [("anti-CD3", False), ("anti-CD28", False)]),
        # T-cell activation written as one name with a third target: an antibody too.
        ("CD3/CD28/CD137", [("anti-CD3", False), ("anti-CD28", False), ("anti-CD137", False)]),
    ],
)
def test_a_dose_a_letter_and_anti_in_a_combination(written, parts):
    assert matcher_module._agent_parts(written) == parts


def test_a_part_is_never_a_guess():
    matcher = matcher_for(rules=())
    # "heat" alone is a guess for "heat pulse 41C"; as a part of a combination it is unresolved.
    assert [item.how for item in matcher.resolve(Proposal(agents=("heat",))).wanted] == ["guess"]
    resolved = matcher.resolve(Proposal(agents=("ZX-17+heat",)))
    assert resolved.keys == {"compound|zx17"} and resolved.unresolved == ("heat",)


def test_a_species_or_a_route_written_with_an_agent_is_no_part_of_it():
    for written, form in [
        ("IFN-γ, murine", "IFN-γ"),
        ("murine IFN-γ", "IFN-γ"),
        ("human TNF-α", "TNF-α"),
        ("JQ1 50 mg/kg i.p.", "JQ1"),
        ("JQ1 50 mg/kg/day orally", "JQ1"),
        ("1% O2", "hypoxia"),
    ]:
        assert form in [found for found, _ in matcher_module._normal_forms(written)], written
    assert "hypoxia" not in [found for found, _ in matcher_module._normal_forms("21% O2")]


def test_a_target_drug_pair_and_an_enantiomer_are_no_name_of_each_other():
    # "p38 (SB203580)" says the drug acts on p38; "temozolomide (TMZ)" defines TMZ.
    for short, long, defines in [
        ("TMZ", "temozolomide", True),
        ("5-FU", "5-fluorouracil", True),
        ("IRE", "irreversible electroporation", True),
        ("CHX", "cycloheximide", True),
        ("PA", "palmitic acid", True),
        ("DAC", "decitabine", True),  # the letters in any order, the first first
        ("6-OHDA", "6-hydroxydopamine", True),
        ("p38", "SB203580", False),
        ("HDAC", "panobinostat", False),
        ("TAK1", "takinib", False),
        ("ERK1/2", "temuterkib", False),
        ("CBP/p300", "carboplatin", False),
        ("mTORC1", "sirolimus", False),
    ]:
        assert matcher_module._abbreviates(short, long) is defines, (short, long)
    for written in ("β-alanine", "D-serine", "L-glucose", "D-arginine", "α-ketoglutarate"):
        forms = [form for form, why in matcher_module._normal_forms(written) if why == "position"]
        assert forms == [], (written, forms)
    for written, form in [
        ("L-glutamine", "glutamine"),
        ("17β-estradiol", "estradiol"),
        ("5-FU", "fluorouracil"),
    ]:
        assert form in [found for found, _ in matcher_module._normal_forms(written)], written
    # A number in brackets glued to a name is part of it ("BE(2)-C"), not a dose.
    assert all(why != "dose" for _, why in matcher_module._normal_forms("BE(2)-C"))


def test_an_hgnc_name_of_two_genes_is_no_name_of_either():
    matcher = matcher_for(rules=())
    # KRN7 is an HGNC name of GENEA and of GENEC.
    resolved = matcher.resolve(Proposal(agents=("KRN7",)))
    assert resolved.keys == frozenset() and resolved.unresolved == ("KRN7",)
    assert any("more than one gene (GENEA, GENEC)" in note for note in resolved.notes)
    # A name that is only digits or a Greek letter is no guess for a longer name either.
    for written in ("5", "β"):
        resolved = matcher.resolve(Proposal(agents=(written,)))
        assert resolved.keys == frozenset() and resolved.unresolved == (written,), written


@pytest.mark.parametrize(
    ("written", "form"),
    [
        ("LPS (100 ng/mL)", "LPS"),
        ("TNF-α (10 ng/ml)", "TNF-α"),
        ("JQ1 500 nM", "JQ1"),
        ("JQ1 (500 nM, 24 h)", "JQ1"),
        ("TNF-α 10 ng/ml for 24 h", "TNF-α"),
        ("100 ng/ml LPS", "LPS"),
        ("R848 (resiquimod)", "resiquimod"),
        ("rhIL-2", "IL-2"),
        ("recombinant IL-2", "IL-2"),
        ("rmIFN-γ", "IFN-γ"),
        ("17β-estradiol", "estradiol"),
        ("17-beta-estradiol", "estradiol"),
        ("5-fluorouracil", "fluorouracil"),
        ("PD-1 blockade", "anti-PD-1"),
        ("IL-6 neutralizing antibody", "anti-IL-6"),
        ("αPD-1", "anti-PD-1"),
        ("anti PD-1", "anti-PD-1"),
        ("5-FU", "fluorouracil"),
        ("ATRA", "all-trans retinoic acid"),
        ("2-DG", "2-deoxyglucose"),
        ("IR", "ionizing radiation"),
        ("H2O2", "hydrogen peroxide"),
        ("OKT3", "anti-CD3"),
        ("pembrolizumab", "anti-PD-1"),
        ("CpG ODN 1826", "CpG"),
        ("10 Gy", "ionizing radiation"),
    ],
)
def test_normal_forms_of_an_agent_name(written, form):
    assert form in [found for found, _ in matcher_module._normal_forms(written)]


def test_normal_forms_never_leave_a_dose_or_a_bare_gas():
    for written in ("10 Gy", "500 nM", "1% O2"):
        forms = [found for found, _ in matcher_module._normal_forms(written)]
        assert not any(form in ("", "Gy", "nM", "O2") for form in forms), (written, forms)


def test_an_agent_with_a_dose_or_a_prefix_is_read_exactly():
    matcher = matcher_for(rules=())
    for written, key in [
        ("ZX-17 (500 nM)", "compound|zx17"),
        ("ZX-17 500 nM", "compound|zx17"),
        ("100 nM ZX-17", "compound|zx17"),
        ("recombinant factor F9", "biologic|factor f9"),
    ]:
        resolved = matcher.resolve(Proposal(agents=(written,)))
        assert resolved.keys == {key}, written
        assert [item.how for item in resolved.wanted] == ["exact"], written
        _, result = run(matcher, agents=[written])
        assert any(match.label == "close" for match in result.matches), written


def test_a_note_names_each_candidate_by_a_name_that_reads_as_it():
    matcher = matcher_for(rules=())
    resolved = matcher.resolve(Proposal(agents=("carcinoma",)))
    named = re.findall(r"'([^']+)' \(([^)]+)\)", " ".join(resolved.notes))
    assert named and ("ZX-17", "compound|zx17") in named
    for name, key in named:
        again = matcher.resolve(Proposal(agents=(name,)))
        assert again.keys == {key} and [item.how for item in again.wanted] == ["exact"], (name, key)


# ------------------------------------------------------------------------------------- the cell


def test_the_cell_resolves_by_the_first_step_that_holds():
    matcher = matcher_for()
    line = matcher.resolve(Proposal(agents=("ZX-17",), cell="ALPHA-1")).cell
    assert (line.step, line.line_keys) == (1, {"ALPHA1"})
    assert line.phrase == "ALPHA1 (human, alpha carcinoma cell, tumor)"
    assert matcher.resolve(Proposal(agents=("ZX-17",), cell="human BETA-2 cells")).cell.line_keys == {"BETA2"}
    cell_type = matcher.resolve(Proposal(agents=("ZX-17",), cell="delta T cells")).cell
    assert cell_type.step == 3 and cell_type.cell_type_names == ("delta T cell",)
    assert cell_type.lineage == "T cell" and cell_type.is_cancer is False
    # A cell type written without "cell", in the singular or the plural.
    cancer = matcher.resolve(Proposal(agents=("ZX-17",), cell="alpha carcinoma")).cell
    assert cancer.step == 3 and cancer.cell_type_names == ("alpha carcinoma cell",)
    # Words that name no cell type: the majority profile of the records whose setup holds them.
    profile = matcher.resolve(Proposal(agents=("ZX-17",), cell="liver")).cell
    assert profile.step == 4 and profile.lineage == "hepatocyte"
    nothing = matcher.resolve(Proposal(agents=("ZX-17",), cell="xylophone"))
    assert nothing.cell.step == 0 and "xylophone" in nothing.unresolved


def test_a_line_whose_holders_are_hidden_is_found_where_a_visible_text_names_it(tmp_path):
    # Every record that carries the ALPHA1 key is blocked; R12 names ALPHA-1 in its perturbation text.
    store = mini_store()
    alpha = [ref.rid for ref in store.refs_by_key("cell_line", "ALPHA1")]
    listed = [record.row_id for record in store.records(alpha)]
    blocklist = tmp_path / "blocklist.json"
    blocklist.write_text(json.dumps({"task-1": listed}), encoding="utf-8")
    matcher = matcher_for(TaskRef("task-1", PAPER_SUFFIX[8]), ("blocklist",), blocklist=blocklist)
    resolved, result = run(matcher, agents=["ZX-17", "QR-5"], cell="ALPHA-1")
    assert resolved.cell.step == 2 and resolved.cell.line_names == ("ALPHA-1",)
    assert resolved.cell.phrase.startswith("ALPHA-1 (named in text; human")
    first = result.matches[0]
    assert (first.rid, first.perturbation, first.cell, first.label) == (12, "same", "named_in_text", "close")


def graded(matcher: Matcher, **arguments: Any) -> dict[int, Any]:
    """rid -> its Match, for every record of the pool (the one-per-paper rule set aside)."""
    return {match.rid: match for match in matcher.ranked(matcher.resolve(Proposal.from_arguments(arguments)))}


def test_cell_grades_follow_the_ladder():
    matcher = matcher_for(rules=())
    every = graded(matcher, agents=["ZX-17"], cell="ALPHA-1")
    assert every[1].cell == "same_line"  # ALPHA-1 itself
    assert every[46].cell == "same_line"  # GENEA-null ALPHA-1 cells are still the line
    assert every[10].cell == "same_lineage"  # BETA-2: epithelial and tumor, another cell type
    assert every[24].cell == "other"  # mouse macrophages
    assert every[40].cell == "other"  # mouse fibroblasts
    by_type = graded(matcher, agents=["ZX-17"], cell="alpha carcinoma cell")
    assert by_type[1].cell == "same_cell_type" and by_type[10].cell == "same_lineage"
    human = graded(matcher, agents=["factor F9"], cell="theta neurons", species="human")
    assert human[58].cell == "same_cell_type" and human[19].cell == "same_species"
    assert human[42].cell == "other"
    # No cell and no species asked: no cell grade, and the cell does not hold a match back.
    loose = graded(matcher, agents=["ZX-17"])
    assert loose[24].cell is None and loose[24].label == "close"
    # Only a species (or a cell that matched nothing): same_species is below same_cell_type, so the
    # match is related, as the label table says (plan section 4.1, step 6).
    species = graded(matcher, agents=["ZX-17"], species="mouse")
    assert species[24].cell == "same_species" and species[24].label == "related"
    assert species[1].cell == "other" and species[1].label == "related"
    unknown = graded(matcher, agents=["ZX-17"], cell="xylophone", species="human")
    assert unknown[1].cell == "same_species" and unknown[1].label == "related"
    assert unknown[24].label == "related"
    assert not any(match.label == "close" for match in species.values())


def test_a_qualifier_joined_to_a_line_name_by_a_hyphen_is_split_off():
    matcher = matcher_for()
    for written in ("ALPHA-1-derived cells", "ALPHA-1-like cells", "ALPHA-1-differentiated delta T cells"):
        cell = matcher.resolve(Proposal(agents=("ZX-17",), cell=written)).cell
        assert cell.step == 1 and cell.line_keys == {"ALPHA1"}, written


def test_a_short_line_name_gives_way_to_a_longer_one_and_a_state_word_to_the_cell_type():
    matcher = matcher_for()
    found = matcher._line_alias
    # As if "Q7" and "M1" were names of the mouse line GAMMA-3 (the atlas has M1, a mouse kidney line).
    matcher._line_alias = lambda span: "GAMMA3" if span in ("Q7", "M1") else found(span)
    for written in ("Q7 ALPHA-1 cells", "Q7-polarized ALPHA-1 cells", "M1-polarized ALPHA-1 cells"):
        cell = matcher.resolve(Proposal(agents=("ZX-17",), cell=written)).cell
        assert cell.line_keys == {"ALPHA1"}, written
    assert matcher.resolve(Proposal(agents=("ZX-17",), cell="Q7 cells")).cell.line_keys == {"GAMMA3"}
    assert matcher.resolve(Proposal(agents=("ZX-17",), cell="M1")).cell.line_keys == {"GAMMA3"}
    # "M1 epsilon macrophages" is a polarization state of a cell type, not the line M1.
    state = matcher.resolve(Proposal(agents=("ZX-17",), cell="M1 epsilon macrophages")).cell
    assert state.step == 3 and state.cell_type_names == ("epsilon macrophage",)


def test_markers_stages_and_culture_words_are_no_line_names():
    words = ["CD8+", "CD14+", "CD8", "3D", "2D", "E18", "P7", "E14.5", "Th17", "M1", "M2", "U373", "HEK293T"]
    assert matcher_module._line_like(words) == ["U373", "HEK293T"]
    matcher = matcher_for()
    cell = matcher.resolve(Proposal(agents=("ZX-17",), cell="CD8+ delta T cells")).cell
    assert cell.step == 3 and cell.cell_type_names == ("delta T cell",)


def test_a_bare_number_does_not_make_a_profile_of_a_name_that_matches_nothing():
    matcher = matcher_for()
    for written in ("xylophone-1", "xylophone 7", "xylophone-7 b"):
        resolved = matcher.resolve(Proposal(agents=("ZX-17",), cell=written))
        assert resolved.cell.step == 0 and written in resolved.unresolved, written
        assert any("matched nothing" in note for note in resolved.notes), written
    assert matcher.resolve(Proposal(agents=("ZX-17",), cell="liver")).cell.step == 4


def test_a_qualifier_after_a_dash_and_an_agent_before_a_qualifier():
    assert matcher_module._cell_words("THP-1–derived macrophages") == ["THP-1", "derived", "macrophages"]
    assert matcher_module._cell_words("THP-1—like cells") == ["THP-1", "like", "cells"]
    # What an agent qualifier follows is the agent, not the cell.
    # What an agent qualifier says is no part of the cell either ("activated" is no "activated B cell").
    assert matcher_module._cell_words("IL-2-activated NK cells") == ["NK", "cells"]
    assert matcher_module._cell_words("CD3/CD28-activated T cells") == ["T", "cells"]
    assert matcher_module._cell_words("H2O2-treated fibroblasts") == ["fibroblasts"]
    assert matcher_module._cell_words("Dox-induced HEK293T") == ["HEK293T"]
    # A stem cell a cell was derived from is no line; `origin` keeps it for an atlas type that names it.
    assert matcher_module._cell_words("hESC-derived hepatocytes") == ["derived", "hepatocytes"]
    assert matcher_module._cell_words("iPSC-derived neurons", origin=True) == ["iPSC", "derived", "neurons"]
    matcher = matcher_for()
    for written in ("ALPHA-1–derived cells", "ZX-17-treated ALPHA-1 cells", "QR-5-stimulated ALPHA-1 cells"):
        cell = matcher.resolve(Proposal(agents=("ZX-17",), cell=written)).cell
        assert cell.step == 1 and cell.line_keys == {"ALPHA1"}, written
    # An agent written before the cell, joined or apart, never becomes a line named in text.
    for written in (
        "ZX-17-treated delta T cells",
        "ZX-17 treated delta T cells",
        "QR-5 treated delta T cells",
    ):
        cell = matcher.resolve(Proposal(agents=("ZX-17",), cell=written)).cell
        assert cell.step == 3 and cell.cell_type_names == ("delta T cell",), written


def test_state_words_and_line_names():
    is_line = {"E14", "P815"}.__contains__
    words = ["P815", "E0771", "B16", "E14", "E18", "P7", "sh2", "si3", "U373"]
    assert matcher_module._line_like(words, is_line) == ["P815", "E0771", "B16", "E14", "U373"]
    assert matcher_module._line_like(["P815", "E14"]) == ["P815"]
    # A word of two letters and digits only when it is all the cell's text says.
    assert matcher_module._line_like(["H4", "cells"]) == ["H4"]
    assert matcher_module._line_like(["Zorblax", "A1"]) == []


def test_a_genotype_a_tag_or_a_roman_numeral_makes_no_profile():
    matcher = matcher_for()
    for written in (
        "xylophone-7b",
        "xylophone-A1",
        "xylophone IV",
        "xylophone-ii",
        "xylophone-7 KO",
        "xylophone-7 WT",
        "xylophone-7 sh2",
        "xylophone 7 b",
    ):
        resolved = matcher.resolve(Proposal(agents=("ZX-17",), cell=written))
        assert resolved.cell.step == 0 and written in resolved.unresolved, written
    assert matcher.resolve(Proposal(agents=("ZX-17",), cell="liver KO")).cell.step == 4
    assert matcher.resolve(Proposal(agents=("ZX-17",), cell="delta T cells")).cell.step == 3
    # A profile needs a visible record that holds every word kept: a name no record holds makes none,
    # whatever words of a culture or a construct are written with it.
    for written in ("xylophone liver", "xylophone-7 liver cells"):
        resolved = matcher.resolve(Proposal(agents=("ZX-17",), cell=written))
        assert resolved.cell.step == 0 and written in resolved.unresolved, written


def test_a_stem_cell_word_is_a_cell_type_and_no_line():
    assert matcher_module._stem_cell_type("hESCs") == "embryonic stem cell"
    assert matcher_module._stem_cell_type("hiPSC") == "induced pluripotent stem cell"
    assert matcher_module._stem_cell_type("ES") == "embryonic stem cell"
    assert matcher_module._stem_cell_type("HeLa") is None
    matcher = matcher_for()
    found = matcher._line_alias
    # As if "hESC" were the alias of a line, as it is of the endometrial stromal line HESC in the atlas.
    matcher._line_alias = lambda span: "GAMMA3" if span.lower() == "hesc" else found(span)
    assert matcher.resolve(Proposal(agents=("ZX-17",), cell="ALPHA-1 hESC")).cell.line_keys == {"ALPHA1"}
    assert "GAMMA3" not in matcher.resolve(Proposal(agents=("ZX-17",), cell="hESC")).cell.line_keys
    endometrial = matcher.resolve(Proposal(agents=("ZX-17",), cell="endometrial hESC")).cell
    assert endometrial.line_keys == {"GAMMA3"}
    # "HESC" in capitals is how the endometrial line is written; "hESC" is the human stem cell.
    assert matcher.resolve(Proposal(agents=("ZX-17",), cell="HESC")).cell.line_keys == {"GAMMA3"}
    assert (
        matcher_module._stem_species("hESCs") == "human" and matcher_module._stem_species("mESC") == "mouse"
    )
    assert matcher_module._stem_species("hiPSC") == "human" and matcher_module._stem_species("iPSC") is None
    assert matcher_module._stem_species("HESC") is None


# ------------------------------------------------------------------------------------- grades


def test_perturbation_grades_and_the_background():
    matcher = matcher_for(rules=())
    every = graded(matcher, agents=["ZX-17"])
    assert every[1].perturbation == "same"
    assert every[14].perturbation == "contains" and every[14].extra == ["biologic|factor f9"]
    # The disease model is background on both sides: R24 and R30 are the same perturbation.
    assert every[24].perturbation == "same" and every[30].perturbation == "same"
    two = graded(matcher, agents=["ZX-17", "QR-5"])
    assert two[12].perturbation == "same"
    assert two[1].perturbation == "partial" and two[1].missing == ["compound|qr5"]
    assert two[3].perturbation == "partial" and two[3].missing == ["compound|zx17"]
    # The proposal's background is left out of the record too.
    with_f9 = graded(matcher, agents=["ZX-17"], background=["factor F9"])
    assert with_f9[14].perturbation == "same"


def test_a_carrier_key_extra_to_the_proposal_is_background_and_counts_when_named():
    matcher = matcher_for(rules=(), settings=OracleSettings(carrier_keys=["compound|qr5"]))
    every = graded(matcher, agents=["ZX-17"])
    assert every[12].perturbation == "same" and every[12].background == ["compound|qr5"]
    # Named as the only perturbation, a carrier is what is asked: it is matched on.
    named = graded(matcher, agents=["QR-5"])
    assert named[12].perturbation == "contains" and named[12].extra == ["compound|zx17"]
    assert named[3].perturbation == "same"


def test_a_carrier_named_beside_another_agent_is_ignored_on_both_sides():
    matcher = matcher_for(rules=(), settings=OracleSettings(carrier_keys=["compound|qr5"]))
    resolved = matcher.resolve(Proposal(agents=("ZX-17", "QR-5")))
    assert resolved.keys == {"compound|zx17"} and resolved.background == {"compound|qr5"}
    assert any("compound|qr5" in note and "background" in note for note in resolved.notes)
    assert resolved.names == "ZX-17"
    every = graded(matcher, agents=["ZX-17", "QR-5"])
    # R12 carries both, R1 ZX-17 alone: the same perturbation; R3 (QR-5 alone) is not in the pool.
    assert every[12].perturbation == "same" and every[12].background == ["compound|qr5"]
    assert every[1].perturbation == "same" and 3 not in every
    # Two carriers and nothing else: they are what is asked.
    both = OracleSettings(carrier_keys=["compound|qr5", "compound|zx17"])
    resolved = matcher_for(rules=(), settings=both).resolve(Proposal(agents=("ZX-17", "QR-5")))
    assert resolved.keys == {"compound|zx17", "compound|qr5"} and resolved.background == frozenset()


def test_a_carrier_of_one_culture_is_a_carrier_only_there(monkeypatch):
    # As IL2 is a carrier in T-cell culture only: ZX-17 here is one in macrophage culture only.
    monkeypatch.setattr(matcher_module, "_CARRIER_ONLY_IN", {"compound|zx17": ("monocyte/macrophage", ())})
    matcher = matcher_for(rules=(), settings=OracleSettings(carrier_keys=["compound|zx17"]))
    every = graded(matcher, agents=["omega syndrome model"])
    assert every[24].perturbation == "same" and every[24].background == ["compound|zx17"]  # macrophages
    assert every[30].perturbation == "contains" and every[30].extra == ["compound|zx17"]  # liver
    assert every[30].background == []
    # On the proposal's side, by the proposal's cell.
    macrophage = matcher.resolve(Proposal(agents=("QR-5", "ZX-17"), cell="epsilon macrophages"))
    assert macrophage.keys == {"compound|qr5"} and macrophage.background == {"compound|zx17"}
    carcinoma = matcher.resolve(Proposal(agents=("QR-5", "ZX-17"), cell="ALPHA-1"))
    assert carcinoma.keys == {"compound|qr5", "compound|zx17"}


def test_a_t_cell_therapy_is_t_cell_culture_whatever_the_lineage():
    record = mini_store().record(1)
    car_t = dataclasses.replace(
        record,
        lineage="epithelial",
        perturbagen_keys=("biologic|IL2", "cell|anti-cdh3 car t cell transfer", "compound|cyclophosphamide"),
    )
    til = dataclasses.replace(
        record,
        lineage="dendritic cell",
        perturbagen_keys=("biologic|IL2", "cell|autologous tumor-infiltrating lymphocyte transfer"),
    )
    nk = dataclasses.replace(
        record, lineage="NK/ILC", perturbagen_keys=("biologic|IL2", "cell|nk cell transfer")
    )
    assert matcher_module._record_t_cells(car_t) and matcher_module._record_t_cells(til)
    assert not matcher_module._record_t_cells(nk) and not matcher_module._record_t_cells(record)
    assert matcher_module._is_carrier("biologic|IL2", ["biologic|IL2"], "epithelial", (), t_cells=True)
    assert not matcher_module._is_carrier("biologic|IL2", ["biologic|IL2"], "T cell", (), t_cells=False)


def test_a_carrier_of_t_cell_culture_by_the_proposal_words(monkeypatch):
    monkeypatch.setattr(matcher_module, "_CARRIER_ONLY_IN", {"compound|zx17": ("T cell", ())})
    matcher = matcher_for(rules=(), settings=OracleSettings(carrier_keys=["compound|zx17"]))
    # The words name T cells (CAR-T) although the cell is a carcinoma line: a carrier.
    car_t = matcher.resolve(Proposal(agents=("QR-5", "ZX-17", "CAR-T"), cell="ALPHA-1"))
    assert car_t.keys == {"compound|qr5"} and car_t.background == {"compound|zx17"}
    # The words name NK cells although the lineage read is T cell: what is tested.
    matcher._cell = lambda proposal, notes: CellTarget(proposal.cell, 3, "NK cell", lineage="T cell")
    nk = matcher.resolve(Proposal(agents=("QR-5", "ZX-17"), cell="IL-2-activated NK cells"))
    assert nk.keys == {"compound|qr5", "compound|zx17"}
    t_cells = matcher.resolve(Proposal(agents=("QR-5", "ZX-17"), cell="CD8+ T cells"))
    assert t_cells.keys == {"compound|qr5"}


def test_t_cells_depleted_are_no_t_cell_culture():
    names = matcher_module._names_t_cells
    assert names("CD8+ T cells") and names("CAR-T cells") and names("OT-I T cell transfer")
    for text in (
        "CD8 depletion",
        "CD8+ T cell depletion",
        "CD3+ T-cell depletion",
        "T cell-depleted",
        "anti-CD8",
    ):
        assert not names(text), text
    monkeypatched = matcher_for(rules=(), settings=OracleSettings(carrier_keys=["compound|zx17"]))
    matcher_module._CARRIER_ONLY_IN["compound|zx17"] = ("T cell", ())
    try:
        resolved = monkeypatched.resolve(Proposal(agents=("ZX-17", "CD8 depletion"), cell="ALPHA-1"))
        assert "compound|zx17" in resolved.keys and resolved.background == frozenset()
    finally:
        del matcher_module._CARRIER_ONLY_IN["compound|zx17"]


def test_il2_is_a_carrier_in_t_cell_culture_only():
    # T-cell culture: a T-cell lineage, or T-cell activation (anti-CD3, anti-CD28) given with it.
    assert matcher_module._CARRIER_ONLY_IN == {
        "biologic|IL2": ("T cell", ("biologic|ANTI-CD3E", "biologic|ANTI-CD28"))
    }


def test_same_target_has_a_direction():
    matcher = matcher_for(rules=())
    every = graded(matcher, knockdown=["GENEA"])
    assert every[5].perturbation == "same"
    assert every[6].perturbation == "same_target" and every[6].direction == "opposite"
    assert every[6].label == "distant"
    by_target = graded(matcher, overexpress=["GENEB"])
    assert {match.direction for match in by_target.values()} == {"opposite"}
    mutant = graded(matcher, mutate=["GENEA"])  # no visible mutant: kept as a symbol, direction unclear
    assert {match.direction for match in mutant.values()} == {"unclear"}


def test_labels_and_rank_never_disagree_and_one_record_per_paper():
    matcher = matcher_for(rules=())
    proposals = [
        {"agents": ["ZX-17"], "cell": "ALPHA-1"},
        {"agents": ["ZX-17"], "cell": "epsilon macrophages", "readouts": ["M4"]},
        {"agents": ["ZX-17", "QR-5"], "cell": "BETA-2"},
        {"knockdown": ["GENEA"], "cell": "delta T cells", "readouts": ["M2"]},
        {"agents": ["factor F9"], "cell": "theta neurons", "setting": "in_vitro"},
        {"readouts": ["M4"], "cell": "epsilon macrophages"},
        {"readouts": ["M3"]},
    ]
    for arguments in proposals:
        _, result = run(matcher, k=3, **arguments)
        labels = [LABELS.index(match.label) for match in result.matches]
        assert labels == sorted(labels), arguments
        assert len({match.pid for match in result.matches}) == len(result.matches) <= 3
        ranked = matcher.ranked(matcher.resolve(Proposal.from_arguments(arguments)))
        order = [LABELS.index(match.label) for match in ranked]
        assert order == sorted(order), arguments
        for match in ranked:
            assert match.cell is None or match.cell in CELL_GRADES


def test_the_rank_after_the_label():
    matcher = matcher_for(rules=())
    _, result = run(matcher, k=3, agents=["ZX-17"], cell="ALPHA-1", readouts=["M3"])
    first = result.matches[0]
    # close, same, same_line, M3 reported, validated, lowest rid of the papers that qualify.
    assert (first.label, first.perturbation, first.cell, first.readouts) == (
        "close",
        "same",
        "same_line",
        {"M3": "reported"},
    )
    assert first.rid == 1
    pids = [match.pid for match in result.matches]
    assert pids == [1, 2, 6]
    # setting equal ranks first among otherwise equal records.
    _, in_vivo = run(matcher, k=3, agents=["ZX-17"], cell="BETA-2", setting="in_vivo")
    assert in_vivo.matches[0].rid == 34 and in_vivo.matches[0].setting == "same"


def test_pool_counts_are_over_visible_records():
    matcher = matcher_for(TaskRef("task-1", PAPER_SUFFIX[1]), ("source_paper",))
    resolved, result = run(matcher, agents=["ZX-17"], readouts=["M3"])
    visible = matcher.view.refs_by_key("perturbagen", "compound|zx17")
    assert result.pool["records"] == len(visible) and all(ref.pid != 1 for ref in visible)
    assert result.pool["papers"] == len({ref.pid for ref in visible})
    reported = [rid for rid in (13, 14, 40, 44, 46, 55, 34) if rid in {ref.rid for ref in visible}]
    assert result.pool["readout_reported"]["M3"] == len(reported)
    assert "capped" not in result.pool


def test_readout_mode_ranks_by_the_cell():
    matcher = matcher_for(rules=())
    resolved, result = run(matcher, readouts=["M4"], cell="epsilon macrophages")
    assert resolved.readout_mode and resolved.asked["mode"] == "readouts"
    assert result.matches and all(match.perturbation is None for match in result.matches)
    assert result.matches[0].label == "related" and result.matches[0].cell == "same_cell_type"
    assert all(match.readouts["M4"] == "reported" for match in result.matches)


def test_readout_mode_finds_a_readout_by_each_of_its_spellings():
    matcher = matcher_for(rules=())
    search = matcher.view.search_outcomes
    asked: list[str] = []

    def literal(query, filters=None, *, limit=3):
        # A full-text search that finds only the bare symbol, as a real one misses "p-STAT3" for
        # "phospho-STAT3 Y705".
        asked.append(query)
        return search(query, filters, limit=limit) if query == "M3" else []

    expected = run(matcher_for(rules=()), readouts=["M3"], cell="ALPHA-1")[1]
    matcher.view.search_outcomes = literal
    resolved, result = run(matcher, readouts=["M-3"], cell="ALPHA-1")
    assert "M3" in asked
    assert (result.pool["records"], result.pool["papers"]) == (
        expected.pool["records"],
        expected.pool["papers"],
    )
    assert result.matches[0].cell == "same_line" and result.relaxed == []


def test_relaxed_says_what_had_to_give():
    matcher = matcher_for(rules=())
    _, result = run(matcher, agents=["ZX-17"], cell="theta neurons", readouts=["M99"])
    assert "cell: no visible ZX-17 record in theta neuron" in result.relaxed
    assert "readout: no visible ZX-17 record reports M99" in result.relaxed
    _, close = run(matcher, agents=["ZX-17"], cell="ALPHA-1", readouts=["M3"])
    assert close.relaxed == []
    _, apart = run(matcher, agents=["ZX-17", "heat pulse 41C"])
    assert apart.relaxed == ["perturbation: no visible record has ZX-17 + heat pulse 41C together"]


def test_relaxed_says_the_cell_gave_when_only_a_species_was_asked():
    matcher = matcher_for(rules=())
    _, result = run(matcher, agents=["ZX-17"], species="mouse")
    assert not any(match.label == "close" for match in result.matches)
    assert result.relaxed == ["cell: no cell was asked; matched by species only"]
    _, readouts = run(matcher, readouts=["M3"], species="mouse")
    assert "cell: no cell was asked; matched by species only" in readouts.relaxed
    _, nothing = run(matcher, agents=["ZX-17"], cell="xylophone", species="human")
    assert "cell: xylophone matched nothing; matched by species only" in nothing.relaxed
    # Never "same species only" when a match shown is of another species.
    for relaxed in (result.relaxed, nothing.relaxed):
        assert not any("same species only" in line for line in relaxed), relaxed
    _, other = run(matcher, agents=["ZX-17"], species="other")
    assert other.matches and all(match.record.species_group != "other" for match in other.matches)
    assert other.relaxed == ["cell: no cell was asked; no visible ZX-17 record is other"]


def test_a_readout_of_two_members_of_a_family():
    matcher = matcher_for(rules=())
    readout = matcher._readout("pERK1/2")
    assert readout.phospho and {("ERK",), ("ERK1",), ("ERK2",)} <= set(readout.variants)
    for text, reported in [
        ("p-ERK1/2 increased", True),
        ("pERK up", True),
        ("phospho-ERK2 down", True),
        ("ERK1/2 phosphorylation rose", True),
        ("PERK activation", False),  # EIF2AK3, not phospho-ERK
        ("total ERK1 unchanged", False),
    ]:
        assert readout_reported(readout, text_chunks(text)) is reported, text
    assert {("ERK1",), ("ERK2",)} <= set(matcher._readout("ERK1/2").variants)
    assert ("CD",) not in matcher._readout("CD3/28").variants
    # The family's name is matched as written, never as another member of the family.
    for written, text in [
        ("ERK1/2", "ERK5 phosphorylation"),
        ("CDK4/6", "CDK2 levels"),
        ("SMAD2/3", "SMAD4 up"),
        ("pSmad1/5/8", "pSmad2 up"),
        ("TLR7/8", "TLR2, TLR4 and TLR5 expression"),
        ("MAPK1/3", "MAPK14 up"),
    ]:
        assert not readout_reported(matcher._readout(written), text_chunks(text)), (written, text)
    assert readout_reported(matcher._readout("SMAD2/3"), text_chunks("SMAD3 nuclear"))


def test_a_symbol_is_searched_with_its_greek_letter():
    assert {"IL-1β", "IL1β", "IL-1beta"} <= set(matcher_module._greek_spellings("IL1B"))
    assert "HIF-1α" in matcher_module._greek_spellings("HIF1A")
    assert "IFN-γ" in matcher_module._greek_spellings("IFNG")
    assert "TGF-β1" in matcher_module._greek_spellings("TGFB1")
    assert matcher_module._greek_spellings("STAT3") == [] and matcher_module._greek_spellings("TNF") == []


def test_the_same_proposal_gives_the_same_matches():
    first = run(matcher_for(), k=3, agents=["ZX-17"], cell="ALPHA-1", readouts=["M3"])[1]
    again = run(matcher_for(), k=3, agents=["ZX-17"], cell="ALPHA-1", readouts=["M3"])[1]
    assert [(m.rid, m.label, m.differs) for m in first.matches] == [
        (m.rid, m.label, m.differs) for m in again.matches
    ]
    assert first.pool == again.pool and first.relaxed == again.relaxed


def test_hidden_rows_never_enter_the_pool(tmp_path):
    store = mini_store()
    blocklist = tmp_path / "blocklist.json"
    blocked = [row_id(6, 0), row_id(1, 1)]  # R43 (ends in E16) and R2 (ends in E2)
    blocklist.write_text(json.dumps({"task-3": blocked}), encoding="utf-8")
    matcher = matcher_for(
        TaskRef("task-3", PAPER_SUFFIX[3]), ("source_paper", "blocklist"), blocklist=blocklist
    )
    hidden = {ref.rid for ref in store.refs_of_papers([3])} | {43, 2}
    hidden |= {ref.rid for eid in (16, 2) for ref in store.refs_of_experiment(eid)}
    for arguments in (
        {"agents": ["ZX-17"]},
        {"knockdown": ["GENEA"]},
        {"readouts": ["M2"]},
        {"agents": ["factor F9"]},
    ):
        for match in matcher.ranked(matcher.resolve(Proposal.from_arguments(arguments))):
            assert match.rid not in hidden, arguments


# ------------------------------------------------------------------------------------- the real index

REAL_INDEX = Path(__file__).resolve().parents[1] / "outputs" / "atlas" / "p2c_v2_r3"
needs_real_index = pytest.mark.skipif(
    not (REAL_INDEX / "atlas.sqlite").is_file(), reason="the r3 index is not built here"
)


@pytest.fixture(scope="module")
def real_matcher() -> Matcher:
    """native_eval (the r3 index) with its source_paper rule only, for a question of a paper the
    examples do not use."""
    from p2c_task_re.exp_oracle.config import load_profile, resolve_profile

    root = REAL_INDEX.parents[2]
    found = resolve_profile(load_profile(root / "configs" / "exp_oracle" / "native_eval.yaml"), root)
    found = found.model_copy(
        update={
            "leakage": found.leakage.model_copy(update={"rules": ["source_paper"], "blocklist_path": None})
        }
    )
    view = View.open(as_atlas_profile(found), TaskRef("probe", "2025.11.20.689631"))
    return Matcher(view, found.index, found.oracle)


@needs_real_index
@pytest.mark.parametrize(
    ("written", "keys"),
    [
        ("TGF-β1/2", {"biologic|TGFB1", "biologic|TGFB2"}),
        ("IL-4/13", {"biologic|IL4", "biologic|IL13"}),
        ("IFN-α/β", {"biologic|IFNA", "biologic|IFNB1"}),
        ("IL-12/18", {"biologic|IL12", "biologic|IL18"}),
        ("OGD/R", {"environmental|oxygen-glucose deprivation/reoxygenation"}),
        ("LPS+IFN-γ", {"microbial_product|lps", "biologic|IFNG"}),
        # Read whole: a blockade of two targets, a pathway.
        ("PD-1/PD-L1 blockade", set()),
    ],
)
def test_real_combinations(real_matcher, written, keys):
    resolved = real_matcher.resolve(Proposal(agents=(written,)))
    assert set(resolved.keys) == keys, resolved.notes
    assert "biologic|SNCA" not in resolved.keys and all(item.how != "guess" for item in resolved.wanted)


@needs_real_index
def test_real_t_cell_activation_written_as_one_name(real_matcher):
    for written in ("Dynabeads CD3/CD28", "CD3/CD28 beads", "anti-CD3/CD28", "CD3/CD28 antibodies"):
        resolved = real_matcher.resolve(Proposal(agents=(written,)))
        assert resolved.keys == {"biologic|ANTI-CD3E", "biologic|ANTI-CD28"}, written
        assert "gene|lof|CD28" not in resolved.keys


@needs_real_index
@pytest.mark.parametrize(
    ("written", "key"),
    [
        ("LPS (100 ng/mL)", "microbial_product|lps"),
        ("TNF-α (10 ng/ml)", "biologic|TNF"),
        ("17β-estradiol", "compound|estradiol"),
        ("5-FU", "compound|fluorouracil"),
        ("5-fluorouracil", "compound|fluorouracil"),
        ("pembrolizumab", "biologic|ANTI-PDCD1"),
        ("OKT3", "biologic|ANTI-CD3E"),
        ("rhIL-2", "biologic|IL2"),
        ("2-DG", "compound|2deoxyglucose"),
        ("ATRA", "compound|tretinoin"),
        ("IR", "environmental|ionizing radiation"),
        ("H2O2", "compound|hydrogenperoxide"),
        ("PD-1 blockade", "biologic|ANTI-PDCD1"),
        ("anti-CD3", "biologic|ANTI-CD3E"),
        ("TMZ", "compound|temozolomide"),
        ("S. pneumoniae", "pathogen|streptococcus pneumoniae"),
        ("CpG ODN 1826", "microbial_product|cpg"),
        ("CoCl2", "compound|cobaltchloride"),
        ("10 Gy", "environmental|ionizing radiation"),
        ("JQ1 (500 nM)", "compound|jq1"),
        ("atezolizumab", "biologic|ANTI-CD274"),
    ],
)
def test_real_names_read_exactly(real_matcher, written, key):
    resolved = real_matcher.resolve(Proposal(agents=(written,)))
    assert resolved.keys == {key} or resolved.background == {key}, resolved.notes
    assert [item.how for item in resolved.wanted] == ["exact"]


@needs_real_index
def test_real_text_only_guesses_stay_unresolved_and_name_their_candidates(real_matcher):
    for written in ("estrogen", "PD-1", "PA", "the", "PBS"):
        resolved = real_matcher.resolve(Proposal(agents=(written,)))
        assert resolved.keys == frozenset() and resolved.unresolved == (written,), written
        named = re.findall(r"'([^']+)' \(([^)]+)\)", " ".join(resolved.notes))
        for name, key in named:
            again = real_matcher.resolve(Proposal(agents=(name,)))
            assert key in again.keys | again.background, (written, name, key)
            assert [item.how for item in again.wanted] == ["exact"], (written, name)
    assert "biologic|SNCA" not in " ".join(real_matcher.resolve(Proposal(agents=("PD-1",))).notes)


@needs_real_index
@pytest.mark.parametrize(
    ("written", "line", "types"),
    [
        ("H9 hESC", "H9", ()),
        ("H1 hESC", "H1", ()),
        ("H9 cells (hESC)", "H9", ()),
        ("H9 hESC-derived neurons", "H9", ("neuron",)),
        ("THP-1–derived macrophages", "THP1", ()),
        ("HeLa", "HELA", ()),
        ("MC38", "MC38", ()),
        ("THP-1", "THP1", ()),
        ("E0771", "E0771", ()),
        ("B16", "B16", ()),
    ],
)
def test_real_cell_lines(real_matcher, written, line, types):
    cell = real_matcher.resolve(Proposal(agents=("LPS",), cell=written)).cell
    assert cell.step == 1 and cell.line_keys == {line}, cell.phrase
    assert all(name in cell.cell_type_names for name in types), cell.phrase


@needs_real_index
@pytest.mark.parametrize(
    ("written", "step", "phrase"),
    [
        ("hESC-derived hepatocytes", 3, "hepatocyte"),
        ("hESC-derived cardiomyocytes", 3, "cardiomyocyte"),
        ("hESC", 3, "embryonic stem cell"),
        ("IL-2-activated NK cells", 3, "NK cell"),
        ("IL-13-treated airway epithelial cells", 3, "airway epithelial cell"),
        ("H2O2-treated fibroblasts", 3, "fibroblast"),
        ("anti-CD3-stimulated T cells", 3, "T cell"),
        ("CD3/CD28-activated T cells", 3, "T cell"),
        ("IL-4-polarized macrophages", 3, "macrophage"),
        ("IL-4 polarized macrophages", 3, "macrophage"),
        ("primary human hepatocytes", 3, "hepatocyte"),
        ("P815 cells", 2, "P815 (named in text"),
        ("P815 target cells", 2, "P815 (named in text"),
        ("H4", 2, "H4 (named in text"),
        ("U373", 2, "U373 (named in text"),
    ],
)
def test_real_cell_types_and_lines_named_in_text(real_matcher, written, step, phrase):
    cell = real_matcher.resolve(Proposal(agents=("LPS",), cell=written)).cell
    assert cell.step == step and cell.phrase.startswith(phrase), cell.phrase


@needs_real_index
def test_real_tags_and_genotypes_make_no_profile(real_matcher):
    for written in (
        "Zorblax-7b",
        "Zorblax-A1",
        "Zorblax IV",
        "Zorblax-ii",
        "Zorblax-7 KO",
        "Zorblax-7 WT",
        "Zorblax-7 sh2",
        "Zorblax 7 b",
    ):
        resolved = real_matcher.resolve(Proposal(agents=("LPS",), cell=written))
        assert resolved.cell.step == 0 and written in resolved.unresolved, (written, resolved.cell.phrase)


@needs_real_index
@pytest.mark.parametrize(
    ("readout", "cell", "at_least"),
    [("IL1B", "THP-1", 80), ("IL-1β", "THP-1", 80), ("HIF1A", "HeLa", 5), ("pERK1/2", "A549", 10)],
)
def test_real_readout_mode_finds_each_spelling(real_matcher, readout, cell, at_least):
    resolved = real_matcher.resolve(Proposal(readouts=(readout,), cell=cell))
    same_line = [match for match in real_matcher.ranked(resolved) if match.cell == "same_line"]
    assert len(same_line) >= at_least


@needs_real_index
def test_real_il2_carrier(real_matcher):
    # IL2 given with a CAR-T transfer to tumor cells (R19111) is a carrier there.
    resolved = real_matcher.resolve(Proposal(agents=("cyclophosphamide",)))
    every = {match.rid: match for match in real_matcher.ranked(resolved)}
    assert "biologic|IL2" in every[19111].background and "biologic|IL2" not in every[19111].extra
    # Named for NK cells beside IL-15, IL2 is what is tested.
    resolved = real_matcher.resolve(Proposal(agents=("IL-2", "IL-15"), cell="IL-2-activated NK cells"))
    assert "biologic|IL2" in resolved.keys and resolved.background == frozenset()


@needs_real_index
def test_real_species_only_says_what_gave(real_matcher):
    _, result = run(real_matcher, agents=["JQ1"], species="human")
    assert result.matches and "cell: no cell was asked; matched by species only" in result.relaxed
    for arguments in (
        {"agents": ["BRD4"], "species": "human"},
        {"agents": ["JQ1"], "species": "mouse"},
        {"agents": ["JQ1"], "species": "other"},
        {"agents": ["Clostridioides difficile"], "species": "human"},
    ):
        _, result = run(real_matcher, **arguments)
        assert not any("same species only" in line for line in result.relaxed), arguments


@needs_real_index
@pytest.mark.parametrize(
    ("written", "keys", "unresolved"),
    [
        # A part of a combination is read as the name alone is: by an HGNC name of one gene too.
        ("TNF-α + LPS", {"biologic|TNF", "microbial_product|lps"}, ()),
        ("TNF-α/IL-1β", {"biologic|TNF", "biologic|IL1B"}, ()),
        ("IFNγ+TNFα", {"biologic|IFNG", "biologic|TNF"}, ()),
        ("anti-PD-1/PD-L1", {"biologic|ANTI-PDCD1", "biologic|ANTI-CD274"}, ()),
        ("GM-CSF + IL-4", {"biologic|CSF2", "biologic|IL4"}, ()),
        ("RANKL/M-CSF", {"biologic|TNFSF11", "biologic|CSF1"}, ()),
        ("UV + LPS", {"microbial_product|lps"}, ("UV",)),  # UV alone is a guess; a part never is
        ("anti-mouse CD3/CD28", {"biologic|ANTI-CD3E", "biologic|ANTI-CD28"}, ()),
        ("LPS/PD-1 antibody", {"microbial_product|lps", "biologic|ANTI-PDCD1"}, ()),
        ("IL-17A/F", {"biologic|IL17A"}, ("IL-17F",)),  # the atlas has no IL17F key
        ("JQ1 50 mg/kg/day", {"compound|jq1"}, ()),
        ("LPS 100 ng/ml + IFN-γ 20 ng/ml", {"microbial_product|lps", "biologic|IFNG"}, ()),
        ("PD-1/PD-L1 blockade", set(), ("PD-1/PD-L1 blockade",)),
        # A blockade of two proteins is no protein added ("IL-4" is no part of it).
        ("IL-4/IL-13 blockade", set(), ("IL-4/IL-13 blockade",)),
        ("CD3/CD28/CD137", {"biologic|ANTI-TNFRSF9"}, ()),  # anti-CD3 and anti-CD28: carriers
        ("IFN-γ, murine", {"biologic|IFNG"}, ()),
        ("JQ1 50 mg/kg i.p.", {"compound|jq1"}, ()),
        ("JAK1/2 inhibitor", {"gene|lof|JAK1"}, ("2 inhibitor",)),
    ],
)
def test_real_combination_parts(real_matcher, written, keys, unresolved):
    resolved = real_matcher.resolve(Proposal(agents=(written,)))
    assert set(resolved.keys) == keys, resolved.notes
    assert resolved.unresolved == unresolved, resolved.notes


@needs_real_index
def test_real_a_drug_is_no_name_of_its_target_nor_an_enantiomer_of_the_racemate(real_matcher):
    for written in (
        "p38",
        "HDAC",
        "mTORC1",
        "TAK1",
        "DNA-PK",
        "CHK1",
        "CPT1",
        "MEK1/2",
        "ERK1/2",
        "CBP/p300",
    ):
        resolved = real_matcher.resolve(Proposal(agents=(written,)))
        assert not any(key.startswith("compound|") for key in resolved.keys), (written, resolved.keys)
    for written in ("β-alanine", "D-serine", "L-glucose", "D-arginine"):
        resolved = real_matcher.resolve(Proposal(agents=(written,)))
        assert resolved.keys == frozenset(), (written, resolved.keys)
    for written, key in [
        ("TMZ", "compound|temozolomide"),
        ("CHX", "compound|cycloheximide"),
        ("DAC", "compound|decitabine"),
        ("6-OHDA", "compound|6hydroxydopamine"),
        ("SAHA", "compound|vorinostat"),
        ("GSH", "compound|glutathione"),
        ("1% O2", "environmental|hypoxia"),
    ]:
        assert real_matcher.resolve(Proposal(agents=(written,))).keys == {key}


@needs_real_index
@pytest.mark.parametrize(
    ("written", "step", "phrase"),
    [
        # What an agent qualifier says is no cell type of the line.
        ("PMA-activated Jurkat", 1, "JURKAT (human, T cell, tumor)"),
        ("LPS-activated THP-1", 1, "THP1 (human, macrophage, tumor)"),
        ("Dox-induced HEK293T", 1, "HEK293T (human, HEK293 cell, normal)"),
        ("TGF-β1-induced HK-2 cells", 1, "HK2 (human, renal proximal tubular epithelial cell, normal)"),
        ("TGF-β-induced A549", 1, "A549 (human, lung adenocarcinoma cell, tumor)"),
        # A stem-cell origin named by an atlas type; the species an "h" says.
        ("iPSC-derived neurons", 3, "iPSC-derived neuron (human"),
        ("hESC", 3, "embryonic stem cell (human"),
        ("hESC-derived hepatocytes", 3, "hepatocyte (human"),
        ("hiPSC-derived neurons", 3, "iPSC-derived neuron (human"),
        # The endometrial line: written in capitals, as T HESC, or said.
        ("HESC", 1, "HESC (human, endometrial stromal cell"),
        ("T HESCs", 1, "THESC"),
        ("hESCs (endometrial)", 1, "HESC (human, endometrial stromal cell"),
        # A number in brackets is part of a line's name.
        ("BE(2)-C", 2, "BE(2)-C (named in text"),
    ],
)
def test_real_qualifiers_stem_cells_and_endometrial_lines(real_matcher, written, step, phrase):
    cell = real_matcher.resolve(Proposal(agents=("LPS",), cell=written)).cell
    assert cell.step == step and cell.phrase.startswith(phrase), cell.phrase
    assert "induced pluripotent" not in cell.phrase and "activated B cell" not in cell.phrase


@needs_real_index
def test_real_a_construct_or_culture_word_makes_no_profile_of_an_unknown_name(real_matcher):
    suffixes = ["GFP", "Luc", "Cas9", "parental", "clone 3", "p12", "shCtrl", "(ATCC CRL-1234)", "BRCA1 KO"]
    suffixes += ["CD8+", "p53-/-", "KRAS G12D", "spheroids", "xenograft", "M2", "P5"]
    for suffix in suffixes:
        written = f"Zorblax-7 {suffix}"
        resolved = real_matcher.resolve(Proposal(agents=("LPS",), cell=written))
        assert resolved.cell.step == 0 and written in resolved.unresolved, (written, resolved.cell.phrase)
    assert real_matcher.resolve(Proposal(agents=("LPS",), cell="M2")).cell.step == 4
    # Every word kept is held by a visible record, singular or plural ("MEFs").
    assert real_matcher.resolve(Proposal(agents=("LPS",), cell="E14.5 MEFs")).cell.step in (3, 4)


@needs_real_index
def test_real_family_readouts_name_their_members_only(real_matcher):
    for written, text in [("JAK1/2", "JAK-STAT signaling"), ("STAT1/3", "IRF/STAT"), ("TLR7/8", "TLR4 up")]:
        assert not readout_reported(real_matcher._readout(written), text_chunks(text)), (written, text)
    for written, text in [("pERK1/2", "pERK up"), ("ERK1/2", "MAPK3 up"), ("AKT1/2", "AKT up")]:
        assert readout_reported(real_matcher._readout(written), text_chunks(text)), (written, text)


@needs_real_index
def test_real_il2_beside_a_t_cell_depletion_is_what_is_tested(real_matcher):
    resolved = real_matcher.resolve(Proposal(agents=("IL-2", "CD8 depletion"), cell="MC38"))
    assert "biologic|IL2" in resolved.keys and "biologic|IL2" not in resolved.background
    resolved = real_matcher.resolve(Proposal(agents=("IL-2", "anti-PD-1"), cell="CD8+ T cells"))
    assert resolved.background == {"biologic|IL2"}


# ------------------------------------------------------------------------------------- discipline


def test_the_oracle_reads_outcomes_through_the_view_only():
    for path in sorted(ORACLE_SOURCES.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        # The one exception: the audit's own set (tools.audit_rows) reads which experiments the task's
        # blocklisted rows end in, without the View, to hold such handles back; it is never shown.
        allowed = {
            id(inner)
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and (path.name, node.name) == ("tools.py", "audit_rows")
            for inner in ast.walk(node)
            if isinstance(inner, ast.Attribute) and inner.attr == "end_links"
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and id(node) not in allowed:
                assert node.attr not in STORE_OUTCOME_READERS, f"{path.name}:{node.lineno} calls {node.attr}"
                assert node.attr != "_store", f"{path.name}:{node.lineno} reaches into the View's store"
            called = isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            if called and node.func.attr in VIEW_OUTCOME_READERS:
                receiver = ast.unparse(node.func.value)
                assert receiver.endswith(("view", "_view")), (
                    f"{path.name}:{node.lineno}: {receiver}.{node.func.attr}"
                )
