"""Offline tests for S0 (stages/select.py): the seed tiers and every rich-delta sub-rule (PLAN §8), each
family's seed builder, the token pre-filter and the sibling-echo screen, the entailment vote count, the
graded vote the candidate leak gate casts on what an F5/F7 task grades (its prompt, its three-way verdict,
the binding of a saved verdict to its prompt), and the two choosers' constraints (docs/pipeline.md §5).

The triplets are tiny synthetic extractions, so each rule is visible in the row it is about. The
entailment tests run on `m1_helpers.fake_context`, which serves the pilot roster's calls from a
responder; no test here touches the network or /lfs.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from m1_helpers import fake_context, pilot_config, reply

from p2c_task_re.config import Pilot
from p2c_task_re.context import StageError, load_prompt
from p2c_task_re.data.extraction import PaperExtraction, Triplet
from p2c_task_re.data.jats import PaperText, Section
from p2c_task_re.records import Entailment, FactSheet, Seed, TripletCheck
from p2c_task_re.stages import select

PAPER_ID = "2026.01.01.000001"
SELECT = pilot_config().stages.select  # token_prefilter 0.5, sibling_echo 0.34, entailment_votes 3


# ── fixtures and tiny builders ────────────────────────────────────────────────────────────────────


def triplet(index: int, **fields: Any) -> Triplet:
    """A triplet that passes the tier gate unless the test changes a field."""
    row = {
        "index": index,
        "starting_cell_state": "Resting CD8+ T cell",
        "ending_cell_state": "Activated CD8+ T cell",
        "species": "Mus musculus",
        "description_of_perturbation": f"Perturbation {index}",
        "context": "in vitro, 72 h",
        "perturbation_modality": "genetic",
        "cell_assay": "flow cytometry",
        "evidence_source": "primary",
        "delta": "Increased CD25 and CD69 expression (~30%)",
        "mechanism": "",
        "mechanism_source": "inferred_from_data",
        "experiment_confidence": "validated",
        "sample_size": "n=3",
    }
    return Triplet.model_validate(row | fields)


def extraction(*rows: Triplet) -> PaperExtraction:
    return PaperExtraction(
        doi=f"10.64898/{PAPER_ID}",
        paper_id=PAPER_ID,
        title="A title",
        authors=[],
        journal="",
        url="",
        uuid="uuid",
        corpus="immunology",
        path=Path("extraction.json"),
        cell_states=[],
        triplets=list(rows),
        acronyms=[],
    )


def paper(title: str = "A title", abstract: str = "An abstract.") -> PaperText:
    text = f"{title}\n\n{abstract}"
    return PaperText(
        text=text,
        sections=[
            Section(kind="title", title=title, start=0, end=len(title)),
            Section(kind="abstract", title="", start=len(title) + 2, end=len(text)),
        ],
    )


def tiers(*rows: Triplet) -> dict[int, select.TierVerdict]:
    return {row.index: select.tier_of(row) for row in rows}


def seed_of(**fields: Any) -> Seed:
    base = {
        "seed_id": "s",
        "paper_id": PAPER_ID,
        "family": "F1",
        "direction": "forward",
        "target": [0],
        "context": [],
        "distractors": [],
        "reveal": [],
        "withhold": [],
        "tier": "A'",
        "flags": [],
        "token_leak": 0.0,
    }
    return Seed.model_validate(base | fields)


def pilot(**fields: Any) -> Pilot:
    base = {
        "max_tasks": 10,
        "max_tasks_per_paper": 3,
        "candidates_per_paper": 2,
        "min_backward": 1,
        "min_forward": 1,
        "max_per_family": 3,
        "families": ["F1", "F2", "F4", "F5"],
        "exclude_targets": [],
        "papers": [PAPER_ID],
    }
    return Pilot.model_validate(base | fields)


# ── rich delta, the three sub-rules PLAN §8 says the prototype got wrong ───────────────────────────


@pytest.mark.parametrize(
    "text",
    [
        "CD8+ dropped from ~30% to ~11%",  # a percentage
        "PRMT7 degradation (DC50 ~2.4 µM)",  # a number with a unit
        "a 3-fold increase in IL-6",  # a fold change
        "Cd22 upregulated at 13 weeks",  # a number with a time unit
    ],
)
def test_a_quantitative_value_is_a_number_with_a_unit_a_percentage_or_a_fold_change(text: str) -> None:
    assert select.has_quantity(text)


@pytest.mark.parametrize("text", ["Increased CD22 and IL-6", "Elevated p65 in CCRF-CEM cells", "Ki67 up"])
def test_a_digit_inside_a_gene_name_is_not_a_quantitative_value(text: str) -> None:
    assert not select.has_quantity(text)


def test_two_named_markers_make_a_delta_rich_without_any_number() -> None:
    assert select.informative("Increased CD25 and CD69")
    assert not select.informative("Increased CD25")
    assert select.markers("Increased CD25 and CD69 by RT-qPCR") == {"cd25", "cd69"}


@pytest.mark.parametrize(
    "delta",
    [
        "No change in Il1b or Il6 expression; no distinct phenotype beyond phagocytosis reported",
        "Increased splenic CD3+ and CD8+ frequency (~10%) — abundance change without a distinct phenotype",
        "mHTT expression alone did not induce CD22 upregulation; no state change",
        "None of these cytokines induced nephrogenic gene expression (failed induction)",
        "No CD22 clustering observed upon co-culture; no state change (negative result)",
    ],
)
def test_the_null_phenotype_exclusion_is_a_family_of_phrasings(delta: str) -> None:
    """PLAN §8 (a): matching only the literal "no distinct phenotype" left 448 A' rows carrying it."""
    assert select.null_delta(delta)
    assert select.tier_of(triplet(0, delta=delta, ending_cell_state="Resting CD8+ T cell")).tier == "C"


def test_a_delta_whose_only_clause_is_a_no_change_clause_is_not_a_seed_at_all() -> None:
    row = triplet(0, delta="No significant change in Api5, LMW FGF2 or HMW FGF2 expression.")
    verdict = select.tier_of(row)  # not a self-loop, so it is not C either
    assert verdict.tier is None and verdict.reason == "null or thin delta"


def test_a_no_change_clause_beside_a_real_result_keeps_the_row_rich() -> None:
    """The hand-built F4 gold says "did NOT promote ... instead decreased from ~30% to ~11%"."""
    row = triplet(
        0,
        delta="SGC3027 did NOT promote CD8+ expansion; instead decreased CD8+ from ~30% to ~11%",
        experiment_confidence="validated",
    )
    assert select.tier_of(row).tier == "A'"


# ── the tiers themselves ──────────────────────────────────────────────────────────────────────────


def test_a_prime_needs_primary_evidence_and_a_validated_or_carved_out_experiment() -> None:
    assert select.tier_of(triplet(0)).tier == "A'"
    assert select.tier_of(triplet(0, evidence_source="reanalysis")).tier is None
    assert select.tier_of(triplet(0, experiment_confidence="preliminary")).tier is None
    carve_out = select.tier_of(triplet(0, experiment_confidence="single_experiment"))
    assert carve_out.tier == "A'" and carve_out.flags == ("needs_replication",)


def test_tier_a_is_a_prime_plus_an_explicitly_described_mechanism() -> None:
    row = triplet(0, mechanism_source="explicitly_described", mechanism="PRMT7 binds p65.")
    assert select.tier_of(row).tier == "A"
    assert select.meets("A", "A'") and not select.meets("A'", "A") and not select.meets(None, "A'")


def test_tier_c_is_a_self_loop_with_abolish_or_no_change_language() -> None:
    null_arm = triplet(
        0,
        ending_cell_state="Resting CD8+ T cell",
        delta="Abolished the increase in CD8+ frequency, restoring it to control levels",
    )
    assert select.tier_of(null_arm).tier == "C"


def test_a_prime_and_c_are_mutually_exclusive() -> None:
    """PLAN §8 (b): otherwise a null arm can claim to be a validated gold."""
    for delta in ("No change in CD25 or CD69; no distinct phenotype reported", "Increased CD25 and CD69"):
        for end_state in ("Resting CD8+ T cell", "Activated CD8+ T cell"):
            verdict = select.tier_of(triplet(0, delta=delta, ending_cell_state=end_state))
            assert verdict.tier != "C" or not select.rich_delta(delta)


def test_an_intent_leaking_perturbation_is_excluded() -> None:
    row = triplet(0, description_of_perturbation="Hydrogen peroxide to induce oxidative stress")
    assert select.tier_of(row).reason == "intent-leaking perturbation"


# ── the family builders ───────────────────────────────────────────────────────────────────────────


def test_f1_needs_three_markers_in_mixed_directions_so_a_discordant_marker_exists() -> None:
    mixed = triplet(0, delta="Increased CD25 and CD69; decreased IL-17 (~20%)")
    concordant = triplet(1, delta="Increased CD25, CD69 and IFNγ (~20%)")
    rows = [mixed, concordant]
    specs = select.family_specs(rows, tiers(*rows), "F1")
    assert [spec.target for spec in specs] == [(0,)]
    assert specs[0].direction == "forward"


def test_f2_pairs_a_tier_c_null_arm_with_a_non_null_arm_on_the_same_start_state() -> None:
    effect = triplet(0, delta="Increased CD25 and CD69 (~30%)")
    null_arm = triplet(
        1,
        ending_cell_state="Resting CD8+ T cell",
        description_of_perturbation="BAY 11-7082 blockade with activation",
        delta="No change in CD25 or CD69; no distinct phenotype reported",
    )
    elsewhere = triplet(2, starting_cell_state="Melanoma cell")
    rows = [effect, null_arm, elsewhere]
    specs = select.family_specs(rows, tiers(*rows), "F2")
    assert [(spec.direction, spec.target, spec.context) for spec in specs] == [
        ("forward", (1,), (0,)),
        ("backward", (1,), (0,)),
    ]
    assert all("paired_null" in spec.flags for spec in specs)
    # backward is a closed choice over the paper's own interventions
    assert specs[1].distractors == (0,)


def test_f2_skips_a_tier_c_arm_whose_delta_still_reports_a_measured_result() -> None:
    effect = triplet(0, delta="Increased CD25 and CD69 (~30%)")
    engagement = triplet(
        1,
        ending_cell_state="Resting CD8+ T cell",
        delta="Degradation (DC50 ~2.4 µM) blocked by MG132; no distinct whole-cell phenotype reported",
    )
    rows = [effect, engagement]
    assert select.tier_of(engagement).tier == "C"
    assert select.family_specs(rows, tiers(*rows), "F2") == []


def test_f3_needs_three_arms_on_one_start_state_with_the_same_named_readout() -> None:
    arms = [triplet(i, cell_assay="ELISA") for i in range(3)]
    other_assay = triplet(3, cell_assay="RNA-seq")
    no_assay = triplet(4, cell_assay="")
    rows = [*arms, other_assay, no_assay]
    specs = select.family_specs(rows, tiers(*rows), "F3")
    assert [spec.target for spec in specs] == [(0, 1, 2)]

    too_few = [triplet(0, cell_assay="ELISA"), triplet(1, cell_assay="ELISA")]
    assert select.family_specs(too_few, tiers(*too_few), "F3") == []


def test_f4_needs_two_distractors_with_a_different_reported_outcome() -> None:
    target = triplet(0, delta="Decreased CD8+ from ~30% to ~11%")
    up_one = triplet(1, delta="Increased CD8+ from ~30% to ~48%")
    up_two = triplet(2, delta="Increased CD8+ from ~15% to ~30%")
    rows = [target, up_one, up_two]
    specs = select.family_specs(rows, tiers(*rows), "F4")
    target_spec = next(spec for spec in specs if spec.target == (0,))
    assert target_spec.direction == "backward" and target_spec.distractors == (1, 2)
    # the two up arms share the target's outcome signature, so neither gets its own seed
    assert [spec.target for spec in specs] == [(0,)]


def test_f1_a_direction_in_a_qualifier_naming_no_readout_does_not_make_a_panel_mixed() -> None:
    """D4: "(unchanged size)" qualifies no marker, so this panel moves one way only."""
    qualified = (
        "Increased CD25 and CD69; secretes EVs enriched for CD81 (Alix+, unchanged size/concentration)"
    )
    assert select.directions(qualified) == {"up", "unchanged"}
    assert not select.mixed_panel(qualified)
    assert select.mixed_panel("Increased CD25, CD69 and IL-2R; decreased IL-17 (~20%)")
    carried = select.marker_directions("Increased IL-6, IL-8 and TNFα")  # carried along the clause
    assert carried == {"il6": {"up"}, "il8": {"up"}, "tnfα": {"up"}}


def test_f2_admits_a_null_arm_only_when_a_pair_measures_the_same_readout() -> None:
    """D1 (i): sharing only an assay method ("ELISA") is not sharing a readout."""
    null_arm = triplet(
        1,
        ending_cell_state="Resting CD8+ T cell",  # a self-loop: Tier C
        description_of_perturbation="IL-1α plus IL-15 with BAY 11-7082",
        cell_assay="ELISA",
        delta="No change in IL-6; no distinct phenotype reported",
    )
    other_readout = triplet(
        0,
        description_of_perturbation="IL-1α plus IL-15",
        cell_assay="ELISA",
        delta="Increased TNFα (~3-fold)",
        mechanism="BAY blocks IKK.",
    )
    rows = [other_readout, null_arm]
    specs = select.family_specs(rows, tiers(*rows), "F2")
    assert {spec.reject for spec in specs} == {"null_not_licensable"}

    same_readout = other_readout.model_copy(update={"delta": "Increased IL-6 and TNFα (~3-fold)"})
    rows = [same_readout, null_arm]
    specs = select.family_specs(rows, tiers(*rows), "F2")
    assert {spec.reject for spec in specs} == {None}
    assert specs[0].rank == (-1, -1)  # one shared readout (il-6), one pair


def test_f2_needs_every_name_of_the_null_agent_stated_elsewhere_in_the_paper() -> None:
    """D1 (ii): an agent the paper never characterises (IL-9) cannot license "no change"."""
    pair = triplet(0, description_of_perturbation="IL-1α plus IL-15", delta="Increased IL-6 (~3-fold)")
    null_arm = triplet(
        1,
        ending_cell_state="Resting CD8+ T cell",
        description_of_perturbation="IL-1α plus IL-9, alone, after pre-treatment",
        delta="No change in IL-6; no distinct phenotype reported",
    )
    rows = [pair, null_arm]
    assert {spec.reject for spec in select.family_specs(rows, tiers(*rows), "F2")} == {"null_not_licensable"}
    named = triplet(2, starting_cell_state="Mast cell", delta="IL-9 receptor upregulated (~2-fold)")
    rows = [pair, null_arm, named]  # plain words ("alone", "pre-treatment") never count as an agent
    assert {spec.reject for spec in select.family_specs(rows, tiers(*rows), "F2")} == {None}
    assert select.name_keys("CD22R130A-expressing pFGFR1") >= {"cd22r130a", "fgfr1", "pfgfr1"}


def test_a_rejected_null_arm_is_recorded_as_a_dropped_seed() -> None:
    pair = triplet(0, delta="Increased TNFα (~3-fold)")
    null_arm = triplet(
        1,
        ending_cell_state="Resting CD8+ T cell",
        description_of_perturbation="IL-9",
        delta="No change in IL-6; no distinct phenotype",
    )
    seeds = select.build_seeds(extraction(pair, null_arm), paper(), SELECT)
    f2 = [seed for seed in seeds if seed.family == "F2"]
    assert f2 and {(seed.status, seed.reason) for seed in f2} == {("dropped", "null_not_licensable")}


def test_f4_drops_a_distractor_that_reports_the_targets_readout_the_same_way_or_with_no_direction() -> None:
    """D4: an arm whose delta could equally have produced the target's outcome is not a distractor."""
    target = triplet(0, delta="Increased phosphorylation of FGFR1 Y653/654 (2-fold)")
    no_direction = triplet(1, delta="Activated pFGFR1 Y653/654 (~2-fold)")
    same_way = triplet(2, delta="Increased pFGFR1 Y653/654 (~3-fold)", ending_cell_state="Spheroid")
    down_one = triplet(3, delta="Decreased pFGFR1 Y653/654 (~50%)")
    down_two = triplet(4, delta="Reduced FGFR1 Y653/654 phosphorylation (~40%)")
    rows = [target, no_direction, same_way, down_one, down_two]
    assert not select.separable(target, no_direction) and not select.separable(target, same_way)
    specs = select.family_specs(rows, tiers(*rows), "F4")
    assert next(spec for spec in specs if spec.target == (0,)).distractors == (3, 4)


def test_an_excluded_target_builds_no_seed_and_an_f3_group_keeps_its_other_arms() -> None:
    rows = [
        triplet(i, cell_assay="ELISA", delta=f"Increased IL-6 and TNFα (~{i + 2}-fold)") for i in range(4)
    ]
    seeds = select.build_seeds(extraction(*rows), paper(), SELECT, excluded={0})
    assert all(0 not in seed.target for seed in seeds)
    assert [seed.target for seed in seeds if seed.family == "F3"] == [[1, 2, 3]]


def test_f4_offers_an_intervention_only_if_every_one_of_its_arms_is_separable() -> None:
    """A second arm of the same intervention moving the target's readout the same way makes it a right
    answer too, whatever order the rows come in."""
    target = triplet(0, delta="Decreased CD8+ from ~30% to ~11%", description_of_perturbation="P")
    q_other = triplet(1, delta="Increased IL-6 and TNFα (~2-fold)", description_of_perturbation="Q")
    q_same = triplet(2, delta="Decreased CD8+ from ~30% to ~12%", description_of_perturbation="Q")
    r_up = triplet(3, delta="Increased CD8+ from ~30% to ~48%", description_of_perturbation="R")
    s_up = triplet(4, delta="Increased CD8+ from ~30% to ~40%", description_of_perturbation="S")
    for rows in ([target, q_other, q_same, r_up, s_up], [target, q_same, q_other, r_up, s_up]):
        specs = select.family_specs(rows, tiers(*rows), "F4")
        assert next(spec for spec in specs if spec.target == (0,)).distractors == (3, 4)


def test_f2_never_pairs_a_null_arm_with_its_own_intervention() -> None:
    same = triplet(
        0, description_of_perturbation="IL-1α plus IL-9", delta="Increased IL-6 and IL-13 (~2-fold)"
    )
    null_arm = triplet(
        1,
        ending_cell_state="Resting CD8+ T cell",
        description_of_perturbation="IL-1α plus IL-9",
        delta="No change in IL-6; no distinct phenotype reported",
    )
    other = triplet(2, description_of_perturbation="IL-1α plus IL-15", delta="Increased IL-6 (~3-fold)")
    rows = [same, null_arm, other]
    assert {spec.distractors for spec in select.family_specs(rows, tiers(*rows), "F2")} == {(), (2,)}


def test_f2_represents_each_intervention_by_its_arm_on_the_null_arms_readout() -> None:
    elsewhere = triplet(0, description_of_perturbation="IL-1α plus IL-15", delta="Increased TNFα (~2-fold)")
    on_readout = triplet(2, description_of_perturbation="IL-1α plus IL-15", delta="Increased IL-6 (~3-fold)")
    null_arm = triplet(
        1,
        ending_cell_state="Resting CD8+ T cell",
        description_of_perturbation="IL-1α plus IL-15 with BAY 11-7082",
        delta="No change in IL-6; no distinct phenotype reported",
        mechanism="",
    )
    named = triplet(3, starting_cell_state="Mast cell", delta="BAY 11-7082 reduced IKK activity (~50%)")
    rows = [elsewhere, null_arm, on_readout, named]
    specs = select.family_specs(rows, tiers(*rows), "F2")
    assert {(spec.context, spec.reject) for spec in specs} == {((2,), None)}


def test_shared_readouts_are_named_markers_not_assay_words_or_the_perturbed_gene() -> None:
    def arm(index: int, delta: str, assay: str, perturbation: str = "Perturbation") -> Triplet:
        return triplet(
            index, delta=delta, cell_assay=assay, description_of_perturbation=f"{perturbation} {index}"
        )

    for assay in ("ELISA of culture supernatants", "RT-qPCR of mRNA", "luciferase reporter assay", "qRT-PCR"):
        assert not select.shared_readouts(arm(0, "No change in IL-6", assay), arm(1, "Increased TNFα", assay))
    gene = arm(0, "No change in FoxP3+ cells; Prmt7 loss does NOT alter them", "flow", "Prmt7 cKO")
    other = arm(
        1, "SGC3027 did NOT promote CD8+ expansion, unlike Prmt7 cKO", "flow", "SGC3027 with Prmt7 cKO"
    )
    assert select.shared_readouts(gene, other) == set()
    assert select.readouts("pAkt, p-FGFR1, phospho-ERK1/2, Il6 and IL-6") == {"akt", "fgfr1", "erk12", "il6"}


def test_direction_words_are_whole_words_and_a_negated_fragment_states_none() -> None:
    assert not select.mixed_panel("Reduced LPS-induced IL-6, TNFα and IL-1β secretion (~50%)")
    assert not select.mixed_panel("Increased IL-6, IL-8 and TNFα mRNA (normalized to GAPDH, ~3-fold)")
    assert not select.mixed_panel("Increased CD25 (comparable viability), CD69 and CD71 (~2-fold)")
    assert not select.mixed_panel("Abolished the cKO-driven increase in CD8+ T cell frequency (~30%)")
    assert select.mixed_panel("Decreased pAkt, increased CD25 and CD69 (~2-fold)")
    negated = "SGC3027 did NOT promote CD8+ expansion; instead decreased CD8+ from ~30% to ~11%"
    assert select.marker_directions(negated)["cd8"] == {"down"}
    assert select.separable(triplet(0, delta=negated), triplet(1, delta="Increased CD8+ (~48%)"))
    following = "IL-6, IL-8 and TNFα were all reduced (~50%)"
    assert select.marker_directions(following) == {"il6": {"down"}, "il8": {"down"}, "tnfα": {"down"}}


def test_arms_naming_the_same_agents_are_one_intervention_whatever_the_dose_timepoint_or_assay() -> None:
    cko = triplet(
        0,
        description_of_perturbation="Prmt7 deletion (Prmt7fl/fl;CD4-Cre)",
        starting_cell_state="CD8+ T cell",
    )
    sorted_cko = triplet(
        1,
        description_of_perturbation="Prmt7fl/fl;CD4-Cre Prmt7 cKO, sorted CD8+ T cells",
        starting_cell_state="CD8+ T cell",
    )
    assert select._same_perturbation(cko, sorted_cko)  # the setup's CD8 and the cKO label are not agents
    dose = triplet(2, description_of_perturbation="IL-1α + IL-15, dose-response (1-100 ng/mL)")
    timed = triplet(3, description_of_perturbation="IL-1α plus IL-15 for 3 h")
    blocked = triplet(4, description_of_perturbation="IL-1α plus IL-15 with BAY 11-7082")
    assert select._same_perturbation(dose, timed)
    assert not select._same_perturbation(dose, blocked)  # an added agent is a new intervention
    assert select._distinct_perturbations([dose, timed, blocked]) == [dose, blocked]


def test_an_arm_that_never_reports_the_targets_readout_is_not_a_backward_option() -> None:
    target = triplet(0, delta="Decreased CD8+ from ~30% to ~11%")
    elsewhere = triplet(1, delta="Increased IL-6 and TNFα (~2-fold)", ending_cell_state="Inflamed")
    assert not select.separable(target, elsewhere)
    null_arm = triplet(
        2,
        ending_cell_state="Resting CD8+ T cell",
        description_of_perturbation="Perturbation 0 with BAY 11-7082",
        delta="No change in CD8+ frequency; no distinct phenotype reported",
    )
    on_readout = triplet(3, description_of_perturbation="Perturbation 3", delta="Increased CD8+ (~2-fold)")
    named = triplet(4, starting_cell_state="Mast cell", delta="BAY 11-7082 reduced IKK activity (~50%)")
    rows = [elsewhere, null_arm, on_readout, named]
    specs = {spec.direction: spec for spec in select.family_specs(rows, tiers(*rows), "F2")}
    assert specs["backward"].distractors == (3,)  # the IL-6 arm licenses nothing about CD8+ and is no option
    assert set(specs["forward"].context) == {1, 3}


def test_f5_takes_tier_a_only() -> None:
    explicit = triplet(0, mechanism_source="explicitly_described", mechanism="PRMT7 binds p65.")
    inferred = triplet(1)
    rows = [explicit, inferred]
    specs = select.family_specs(rows, tiers(*rows), "F5")
    assert [spec.target for spec in specs] == [(0,)] and specs[0].direction is None


def test_f7_takes_a_control_arm_with_two_competing_results_but_not_an_empty_vector_mention() -> None:
    arm_one = triplet(0, delta="Increased CD25 and CD69 (~30%)")
    arm_two = triplet(1, delta="Increased IFNγ and IL-2 (~40%)")
    decisive = triplet(
        2,
        description_of_perturbation="Catalytically dead PRMT7 mutant with activation",
        mechanism_source="explicitly_described",
        mechanism="The brake is not catalytic.",
    )
    vector_control = triplet(
        3,
        description_of_perturbation="Stable overexpression of Api5 (mCherry empty-vector control)",
        mechanism_source="explicitly_described",
        mechanism="Api5 drives FGF2.",
    )
    rows = [arm_one, arm_two, decisive, vector_control]
    specs = select.family_specs(rows, tiers(*rows), "F7")
    assert [spec.target for spec in specs] == [(2,)]
    assert specs[0].context == (0, 1, 3) and specs[0].direction is None  # every non-null arm is context


def test_an_unknown_family_is_an_error_and_f6_is_not_built_in_m1() -> None:
    rows = [triplet(0)]
    with pytest.raises(ValueError, match="F6"):
        select.family_specs(rows, tiers(*rows), "F6")
    assert "F6" not in select.FAMILIES


# ── reveal / withhold, ids, and the two screens ───────────────────────────────────────────────────


def test_each_direction_reveals_and_withholds_the_plan_fields() -> None:
    forward = triplet(0, delta="Increased CD25 and CD69 (~30%)")
    rows = [
        forward,
        triplet(1, delta="Decreased CD25 and IFNγ (~40%)"),
        triplet(2, delta="Reduced CD69 (~20%)"),
    ]
    seeds = select.build_seeds(extraction(*rows), paper(), SELECT)
    by_family = {(seed.family, seed.direction): seed for seed in seeds}

    f4 = by_family["F4", "backward"]
    assert "delta" in f4.reveal and "ending_cell_state" in f4.reveal
    assert f4.withhold == ["description_of_perturbation", "perturbation_modality", "mechanism"]
    assert f4.seed_id == f"{PAPER_ID}-f4-bwd-s01"

    f3 = by_family["F3", "forward"]
    assert "description_of_perturbation" in f3.reveal and "delta" in f3.withhold


def test_an_f5_seed_id_drops_the_direction() -> None:
    row = triplet(0, mechanism_source="explicitly_described", mechanism="PRMT7 binds p65.")
    seeds = select.build_seeds(extraction(row), paper(), SELECT)
    f5 = next(seed for seed in seeds if seed.family == "F5")
    assert f5.seed_id == f"{PAPER_ID}-f5-s01" and f5.direction is None and f5.withhold == ["mechanism"]


def test_the_token_prefilter_counts_distinctive_withheld_tokens_in_title_and_abstract() -> None:
    withheld, revealed = "nuclear p65 translocation", "activation"
    assert select.token_leak(withheld, revealed, "nuclear p65 translocation rises") == 1.0
    assert select.token_leak(withheld, revealed, "p65 translocation rises") == pytest.approx(2 / 3)
    assert select.token_leak(withheld, revealed, "an unrelated abstract") == 0.0
    # a token the solver is given anyway is not distinctive, so it cannot leak
    assert select.token_leak("p65", "p65 is revealed", "p65 everywhere") == 0.0


def test_a_seed_above_the_prefilter_is_dropped_with_reason_token_leak() -> None:
    panel = "Increased CD25 and CD69, decreased IL-17 (~20%)"
    row = triplet(0, delta=panel)
    leaky = paper(abstract=f"{panel} in activated CD8+ T cells of this model.")
    seeds = select.build_seeds(extraction(row, triplet(1), triplet(2)), leaky, SELECT)
    f1 = next(seed for seed in seeds if seed.family == "F1")
    assert f1.token_leak > SELECT.token_prefilter
    assert (f1.status, f1.reason) == ("dropped", "token_leak")


def test_the_sibling_echo_screen_counts_the_targets_perturbation_in_a_revealed_siblings_delta() -> None:
    target = triplet(0, description_of_perturbation="Trametinib MEK inhibitor with co-stimulation")
    quiet = triplet(1, delta="Synergistic amplification of IL-6 and TNFα secretion")
    echoing = triplet(2, delta="Reduced IL-6 after trametinib and MEK inhibitor treatment")
    assert select.sibling_echo(target, [quiet]) == 0.0
    assert select.sibling_echo(target, [echoing]) >= SELECT.sibling_echo
    assert select.sibling_echo(target, []) == 0.0


def test_a_banned_sibling_mechanism_is_not_counted_as_an_echo() -> None:
    """PLAN §8: the mechanism field is banned from P for a control arm, so it cannot leak through it."""
    target = triplet(0, description_of_perturbation="Trametinib MEK inhibitor with co-stimulation")
    sibling = triplet(1, delta="Increased IL-6 and TNFα", mechanism="Trametinib blocks the MEK step.")
    assert select.sibling_echo(target, [sibling], include_mechanism=True) > 0.0
    assert select.sibling_echo(target, [sibling], include_mechanism=False) == 0.0


def test_an_echoing_seed_is_dropped_and_a_control_arm_bans_the_sibling_mechanism() -> None:
    effect = triplet(0, delta="Increased CD25 and CD69 (~30%)", mechanism="Trametinib blocks MEK.")
    null_arm = triplet(
        1,
        ending_cell_state="Resting CD8+ T cell",
        description_of_perturbation="Trametinib MEK inhibitor with co-stimulation",
        delta="No change in CD25 or CD69; no distinct phenotype reported",
    )
    seeds = select.build_seeds(extraction(effect, null_arm), paper(), SELECT)
    f2 = [seed for seed in seeds if seed.family == "F2"]
    assert f2 and all("no_sibling_mechanism" in seed.flags for seed in f2)
    assert all(seed.status == "candidate" for seed in f2)

    loud = triplet(0, delta="Reduced CD25 and IL-6 after trametinib, a MEK inhibitor, with co-stimulation")
    seeds = select.build_seeds(extraction(loud, null_arm), paper(), SELECT)
    echoed = next(seed for seed in seeds if seed.family == "F2" and seed.direction == "forward")
    assert (echoed.status, echoed.reason) == ("dropped", "sibling_echo")


def test_within_a_family_and_direction_the_strongest_tier_comes_first() -> None:
    panel = "Increased CD25 and CD69; decreased IL-17 (~20%)"
    a_prime = triplet(0, delta=panel)
    tier_a = triplet(1, delta=panel, mechanism_source="explicitly_described", mechanism="m")
    seeds = select.build_seeds(extraction(a_prime, tier_a), paper(), SELECT)
    f1 = [seed for seed in seeds if seed.family == "F1"]
    assert [(seed.target, seed.tier) for seed in f1] == [([1], "A"), ([0], "A'")]
    assert f1[0].seed_id == f"{PAPER_ID}-f1-fwd-s01"


def test_the_cap_keeps_the_first_live_seeds_of_each_family_and_direction_after_the_vote() -> None:
    """D3: a seed the vote dropped does not use a place, so the third built seed can still be kept."""
    seeds = [seed_of(seed_id=f"s{i}", family="F4", direction="backward") for i in range(4)]
    seeds.append(seed_of(seed_id="other", family="F5", direction=None))
    seeds[0].status, seeds[0].reason = "dropped", "abstract_entails"
    select.cap_seeds(seeds)
    assert [(seed.seed_id, seed.reason) for seed in seeds] == [
        ("s0", "abstract_entails"),
        ("s1", None),
        ("s2", None),
        ("s3", "over_cap"),
        ("other", None),
    ]


def test_seeds_are_built_uncapped_in_rank_order() -> None:
    rows = [
        triplet(i, mechanism_source="explicitly_described" if i < 3 else "inferred_from_data", mechanism="m")
        for i in range(4)
    ]
    f5 = [seed for seed in select.build_seeds(extraction(*rows), paper(), SELECT) if seed.family == "F5"]
    assert [seed.target for seed in f5] == [[0], [1], [2]]
    assert [seed.seed_id for seed in f5] == [f"{PAPER_ID}-f5-s01", f"{PAPER_ID}-f5-s02", f"{PAPER_ID}-f5-s03"]


# ── the entailment leak gate ──────────────────────────────────────────────────────────────────────


def votes(tmp_path: Path, monkeypatch, replies: list[str]) -> tuple[Any, list[dict]]:
    """A Context whose checker votes come from `replies` (the last one repeats), and the calls made."""
    calls: list[dict] = []

    def responder(role, spec, user, system, schema):
        calls.append({"model": spec.model, "role": role, "user": user, "schema": schema})
        text = replies[min(len(calls) - 1, len(replies) - 1)]
        return text if text.startswith("{") else reply(text, refusal=True)

    return fake_context(tmp_path, monkeypatch, responder), calls


ENTAILED = '{"verdict": "entailed", "evidence": "PRMT7 deletion expands CD8+ T cells."}'
NOT_ENTAILED = '{"verdict": "not_entailed", "evidence": "The abstract names the pathway only."}'


def test_three_votes_run_each_checker_model_once_then_the_non_generator_model(tmp_path, monkeypatch) -> None:
    ctx, calls = votes(tmp_path, monkeypatch, [NOT_ENTAILED])
    verdict = select.entailment(ctx, "a claim", "a title", "an abstract", tag="select/p")
    assert [call["model"] for call in calls] == ["gpt-6.1-sol", "claude-sonnet-5-5", "gpt-6.1-sol"]
    assert not verdict.entailed and len(verdict.votes) == 3
    assert calls[0]["schema"]["additionalProperties"] is False  # strict structured output
    assert ctx.ledger.spent(tag="select/p") > 0  # every vote is billed to the paper's tag


def test_a_majority_of_entailed_votes_drops_the_seed(tmp_path, monkeypatch) -> None:
    ctx, _ = votes(tmp_path, monkeypatch, [ENTAILED, NOT_ENTAILED, ENTAILED])
    assert select.entailment(ctx, "c", "t", "a", tag="t").entailed


def test_a_split_vote_is_not_a_majority(tmp_path, monkeypatch) -> None:
    ctx, _ = votes(tmp_path, monkeypatch, [ENTAILED, NOT_ENTAILED, NOT_ENTAILED])
    assert not select.entailment(ctx, "c", "t", "a", tag="t").entailed


def test_an_unusable_vote_is_recorded_and_does_not_count(tmp_path, monkeypatch) -> None:
    ctx, _ = votes(tmp_path, monkeypatch, ["I cannot answer that", ENTAILED, NOT_ENTAILED])
    verdict = select.entailment(ctx, "c", "t", "a", tag="t")
    assert [vote["verdict"] for vote in verdict.votes] == ["unusable", "entailed", "not_entailed"]
    assert not verdict.entailed  # one entailed against one not_entailed is not a majority


def test_no_usable_vote_raises_rather_than_reading_as_a_pass(tmp_path, monkeypatch) -> None:
    ctx, _ = votes(tmp_path, monkeypatch, ["I cannot answer that"])
    with pytest.raises(StageError, match="no usable checker vote"):
        select.entailment(ctx, "c", "t", "a", tag="t")


def fact(fact_id: str, kind: str, statement: str, triplets: list[int]) -> dict:
    return {
        "fact_id": fact_id,
        "kind": kind,
        "statement": statement,
        "quote": statement,
        "start": 0,
        "end": 1,
        "section": "results",
        "reported": True,
        "triplets": triplets,
    }


def leak_sheet() -> FactSheet:
    facts = [
        fact("f01", "result", "Trametinib reduced IL-6 secretion by neutrophils to 20% of control.", [0]),
        fact("f02", "setup", "Neutrophils were isolated from bone marrow.", [0]),
        fact(
            "f03", "result", "Untreated cells were viable at 72 h.", [0]
        ),  # names neither the agent nor a readout
        fact("f04", "mechanism", "Trametinib blocks MEK, upstream of ERK-driven IL-6 transcription.", [0]),
        fact("f05", "result", "Trametinib lowered TNFα release by 60%.", [0]),
    ]
    check = TripletCheck(
        index=0, verified=True, replicated=True, fact_ids=["f01", "f02", "f03", "f05"], note=""
    )
    return FactSheet.model_validate({"paper_id": PAPER_ID, "facts": facts, "triplets": [check.model_dump()]})


LEAK_ROWS = {
    0: triplet(0, description_of_perturbation="Trametinib (10 nM)", delta="Reduced IL-6 and TNFα (~80%)")
}


def test_the_leak_claims_are_the_target_facts_the_candidate_gate_will_vote_on() -> None:
    """D2: S0 votes the facts `build.leak_claim` will state, one at a time, not a prose paraphrase. (For
    F5 and F7 the candidate gate also votes what the recipe grades, its gold sentence and core criteria,
    which S0 cannot: it has no recipe.)"""
    forward = select.leak_claims(seed_of(family="F2"), LEAK_ROWS, leak_sheet())
    assert [fact_id for fact_id, _ in forward] == ["f01", "f05"]  # not the setup fact, not the unrelated one
    backward = select.leak_claims(seed_of(family="F4", direction="backward"), LEAK_ROWS, leak_sheet())
    assert backward[0][1].endswith("\nThis result was produced by: Trametinib (10 nM).")
    mechanism = select.leak_claims(seed_of(family="F5", direction=None), LEAK_ROWS, leak_sheet())
    assert [fact_id for fact_id, _ in mechanism] == ["f04"]
    empty = FactSheet(
        paper_id=PAPER_ID,
        facts=[],
        triplets=leak_sheet().triplets[:0]
        + [TripletCheck(index=0, verified=True, replicated=True, fact_ids=[], note="")],
    )
    assert select.leak_claims(seed_of(family="F2"), LEAK_ROWS, empty) == [
        ("", select.claim_of(LEAK_ROWS, seed_of(family="F2")))
    ]


def test_one_entailed_fact_drops_a_seed_but_a_panel_needs_most_and_votes_are_shared(
    tmp_path, monkeypatch
) -> None:
    calls: list[str] = []

    def responder(role, spec, user, system, schema):
        calls.append(user)
        return ENTAILED if "TNFα release" in user else NOT_ENTAILED

    ctx = fake_context(tmp_path, monkeypatch, responder)
    verdicts: dict = {}
    path = tmp_path / "leak_votes.json"
    claims = {
        family: select.leak_claims(seed_of(family=family), LEAK_ROWS, leak_sheet()) for family in ("F2", "F1")
    }
    for family in ("F2", "F1"):
        select.vote_claims(ctx, [c for _, c in claims[family]], paper(), verdicts, path=path, tag="select/p")
    single = select.leak_verdict(seed_of(family="F2"), claims["F2"], verdicts)
    assert single is not None and single.entailed  # f05 is in the abstract: part of the answer is public
    assert {vote["fact_id"] for vote in single.votes} == {"f01", "f05"}
    panel = select.leak_verdict(seed_of(family="F1"), claims["F1"], verdicts)
    assert panel is not None and not panel.entailed  # one of two panel facts is not most of the panel
    assert len(calls) == 6  # two claims x three votes; the F1 seed reused both
    assert select.read_leak_votes(path).keys() == verdicts.keys()  # saved for a resume


def test_a_claim_no_checker_would_vote_on_drops_its_seed_and_is_asked_again_on_resume(
    tmp_path, monkeypatch
) -> None:
    """Finding: one refused claim must neither abort S0 nor read as a pass."""

    def responder(role, spec, user, system, schema):
        return reply("no", refusal=True) if "TNFα release" in user else NOT_ENTAILED

    ctx = fake_context(tmp_path, monkeypatch, responder)
    verdicts: dict = {}
    path = tmp_path / "leak_votes.json"
    claims = select.leak_claims(seed_of(family="F2"), LEAK_ROWS, leak_sheet())
    select.vote_claims(ctx, [claim for _, claim in claims], paper(), verdicts, path=path, tag="select/p")
    assert select.leak_verdict(seed_of(family="F2"), claims, verdicts) is None  # never a pass
    assert len(select.read_leak_votes(path)) == 1  # only the voted claim is saved


def test_a_fact_sharing_only_a_plain_word_with_a_named_perturbation_is_not_a_target_fact() -> None:
    sheet = leak_sheet()
    sheet.facts.append(
        FactSheet.model_validate(
            {
                "paper_id": PAPER_ID,
                "facts": [fact("f06", "result", "Vehicle treatment left cells viable.", [0])],
                "triplets": [],
            }
        ).facts[0]
    )
    sheet.triplets[0].fact_ids.append("f06")
    rows = {
        0: triplet(
            0, description_of_perturbation="MEK inhibitor trametinib treatment", delta="Reduced IL-6 and TNFα"
        )
    }
    assert [fact_id for fact_id, _ in select.leak_claims(seed_of(family="F2"), rows, sheet)] == ["f01", "f05"]


def test_s0_votes_only_the_seeds_the_cap_could_keep_and_resumes_from_saved_votes(
    tmp_path, monkeypatch
) -> None:
    """The leak vote runs in rank order until SEEDS_PER_SPEC seeds of a family and direction pass."""
    calls: list[str] = []

    def responder(role, spec, user, system, schema):
        calls.append(user)
        return NOT_ENTAILED

    ctx = fake_context(tmp_path, monkeypatch, responder)
    rows = [
        triplet(i, mechanism_source="explicitly_described", mechanism=f"Mechanism {i} acts via kinase K{i}.")
        for i in range(4)
    ]
    select.write_paper_material(ctx.run_dir, extraction(*rows), paper())
    sheet = sheet_of(*[(i, True, True) for i in range(4)])
    seeds = select.select_seeds(ctx, [PAPER_ID], {PAPER_ID: sheet})
    f5 = [seed for seed in seeds if seed.family == "F5"]
    assert [(seed.status, seed.reason) for seed in f5] == [("candidate", None)] * 2 + [
        ("dropped", "over_cap")
    ] * 2
    assert [seed.entailment is None for seed in f5] == [False, False, True, True]  # never voted
    voted = len(calls)
    select.select_seeds(ctx, [PAPER_ID], {PAPER_ID: sheet})
    assert len(calls) == voted  # a resume reads leak_votes.json back


def test_two_facts_the_abstract_states_only_together_drop_the_seed_and_public_facts_are_named() -> None:
    """The candidate gate votes the target facts joined, so S0 votes the facts it found private joined."""
    claims = [("f01", "A rose."), ("f02", "B fell."), ("f03", "C rose.")]

    def verdict(entailed: bool) -> Entailment:
        votes = [{"model": "m", "verdict": "entailed" if entailed else "not_entailed", "evidence": ""}] * 3
        return Entailment(entailed=entailed, votes=votes)

    verdicts = {"A rose.": verdict(False), "B fell.": verdict(False), "C rose.": verdict(True)}
    joint = select.joint_claim(claims, verdicts)
    assert joint == "A rose. B fell."  # the public fact is left out of the joint claim
    verdicts[joint] = verdict(True)
    panel = select.leak_verdict(seed_of(family="F1"), claims, verdicts, joint)
    assert panel is not None and panel.entailed
    verdicts[joint] = verdict(False)
    panel = select.leak_verdict(seed_of(family="F1"), claims, verdicts, joint)
    assert panel is not None and not panel.entailed  # one public fact of three is not most of the panel
    assert select.public_facts(seed_of(family="F1", entailment=panel)) == {"f03"}
    backward = [
        ("f01", "A rose.\nThis result was produced by: X."),
        ("f02", "B fell.\nThis result was produced by: X."),
    ]
    both = {claim: verdict(False) for _, claim in backward}
    assert select.joint_claim(backward, both) == "A rose. B fell.\nThis result was produced by: X."


def test_the_claim_states_the_withheld_result_concretely() -> None:
    row = triplet(0, delta="Decreased CD8+ from ~30% to ~11%", mechanism="A non-catalytic brake.")
    rows = {0: row}
    forward = select.claim_of(rows, seed_of(family="F2", direction="forward"))
    backward = select.claim_of(rows, seed_of(family="F4", direction="backward"))
    mechanism = select.claim_of(rows, seed_of(family="F5", direction=None))
    assert "Perturbation 0" in forward and "Decreased CD8+ from ~30% to ~11%" in forward
    assert backward.endswith("was produced by Perturbation 0.")
    assert "Decreased CD8+ from ~30% to ~11%" in backward
    assert mechanism.endswith("A non-catalytic brake.")


# ── graded claims: what an F5/F7 task grades (build.leak_gate) ────────────────────────────────────

STATED = "PRMT7 associated with RelA and restricted its nuclear translocation."


def graded_vote(verdict: str, stated: Any = (STATED,), missing: str = "", general: bool = False) -> str:
    stated = stated if isinstance(stated, str) else list(stated)
    vote = {"stated": stated, "missing": missing, "verdict": verdict}
    return json.dumps(vote | {"missing_is_general_knowledge": general})


G_ENTAILED = graded_vote("entailed")
G_PARTIAL = graded_vote("partial", missing="that the restraint needs no methyltransferase activity")
G_NOT = graded_vote("not_entailed", stated=(), missing="every relation")


def graded(ctx) -> Entailment:
    return select.entailment(
        ctx,
        "a criterion",
        "a title",
        "an abstract",
        tag="t/v1/leak",
        kind="graded",
        role="a grading criterion",
    )


def test_the_graded_prompt_has_its_two_sections_and_four_slots() -> None:
    prompt = load_prompt(select.PROMPTS / "entailment_graded.md")
    assert set(prompt) == {"system", "user"}
    assert set(re.findall(r"\{\{([A-Z0-9_]+)\}\}", prompt["user"])) == {"TITLE", "ABSTRACT", "ROLE", "CLAIM"}
    assert "{{" not in prompt["system"]
    assert "REQUIREMENT ({{ROLE}})\n{{CLAIM}}" in prompt["user"]


def test_the_graded_prompt_reads_a_mechanism_whatever_system_states_it() -> None:
    system = load_prompt(select.PROMPTS / "entailment_graded.md")["system"]
    for rule in (
        "- `entailed`: the title or abstract states, or directly implies, every required part",
        "- `partial`: it states at least one required relation, or the manipulation of the experiment, and "
        "leaves at least one required part unstated.",
        "- `not_entailed`: it names at most the topic, the molecules, the disease or the assay",
        "The answer is graded on the mechanism or the design, not on where the paper showed it.",
        "Never answer `partial` or `not_entailed` only because the system differs.",
        "A named pathway or pair of molecules is not a stated relation",
        "a part a specialist would guess is still unstated",
    ):
        assert rule in system, rule


def test_the_graded_prompt_keeps_a_negative_finding_apart_from_a_rejected_rival_account() -> None:
    """Pilot 720790-f5-01 v3 c1 states its only unstated part as "(binding or scaffolding rather than
    methylation)": read as a rejected rival account it would count as met, and the criterion as public."""
    system = load_prompt(select.PROMPTS / "entailment_graded.md")["system"]
    assert "A clause that only rejects a rival account and adds no claim about the mechanism" in system
    assert "A negative finding about the mechanism itself is a required part like any other" in system
    for wording in ('"independent of"', '"does not require"', '"not through"', '"X rather than Y"'):
        assert wording in system
    assert "where X is the claimed mode of action" in system
    assert "When the text is silent on it, it is missing." in system
    assert '"Rather than X"' not in system  # the first draft's Exclusions rule


def test_the_graded_prompt_defines_the_reading_of_an_experiment() -> None:
    """The leak gate sends an F7 task's core criteria one by one, never its whole experiment
    (build.leak_claims): a criterion requires only the elements it names, or a checker would count the
    others as missing and vote `partial`."""
    system = load_prompt(select.PROMPTS / "entailment_graded.md")["system"]
    assert (
        "- A criterion about an experiment to propose. Its required parts are only the elements it names: "
        "what is manipulated, the comparison, the readout, or what each hypothesis predicts."
    ) in system
    assert "An experiment to propose. Its required parts are what is manipulated" not in system
    assert (
        "A text that reports an experiment states its manipulation, its comparison and its readout." in system
    )
    assert (
        "What each hypothesis predicts is stated only when the text reports that experiment together with "
        "its outcome"
    ) in system


def test_the_graded_reply_puts_the_split_before_a_verdict_it_does_not_suggest() -> None:
    system = load_prompt(select.PROMPTS / "entailment_graded.md")["system"]
    template = system.split("its fields in this order:", 1)[1]
    order = [template.index(f'"{field}"') for field in select._GradedVote.model_fields]
    assert order == sorted(order)
    assert list(select._GradedVote.model_fields) == [
        "stated",
        "missing",
        "verdict",
        "missing_is_general_knowledge",
    ]
    assert '"verdict": "<entailed|partial|not_entailed>"' in template  # no value to anchor on
    assert "does not change the verdict" in template  # missing_is_general_knowledge is record-only


def test_the_result_prompt_still_reads_a_result_for_its_own_system() -> None:
    """S0 and the target claim keep prompts/entailment.md: a result in another cell type is another result."""
    prompt = load_prompt(select.PROMPTS / "entailment.md")
    assert set(prompt) == {"system", "user"}
    assert set(re.findall(r"\{\{([A-Z0-9_]+)\}\}", prompt["user"])) == {"TITLE", "ABSTRACT", "CLAIM"}
    assert (
        "A result about a different arm, a different cell type, a different\nreadout or a different "
        "direction is not this result."
    ) in prompt["system"]
    assert select.ENTAILMENT_KINDS["result"] == ("entailment.md", select._Vote)
    assert select.ENTAILMENT_KINDS["graded"] == ("entailment_graded.md", select._GradedVote)


def test_a_graded_vote_uses_the_graded_prompt_and_a_strict_three_way_schema(tmp_path, monkeypatch) -> None:
    ctx, calls = votes(tmp_path, monkeypatch, [G_PARTIAL])
    verdict = graded(ctx)
    assert len(calls) == 3 and all(call["role"] == "checker" for call in calls)
    assert calls[0]["user"].endswith(
        "REQUIREMENT (a grading criterion)\na criterion\n\n"
        "Would an answer that repeats only what the title and abstract say meet this requirement?"
    )
    schema = calls[0]["schema"]
    assert schema["additionalProperties"] is False
    assert list(schema["properties"]) == ["stated", "missing", "verdict", "missing_is_general_knowledge"]
    assert schema["required"] == list(schema["properties"])
    assert schema["properties"]["verdict"]["enum"] == ["entailed", "partial", "not_entailed"]
    assert schema["properties"]["stated"] == {"items": {"type": "string"}, "type": "array"}
    assert not verdict.entailed  # three usable `partial` votes: no StageError, and not public
    assert verdict.votes[0] == {"model": "gpt-6.1-sol"} | json.loads(G_PARTIAL)
    assert ctx.ledger.spent(tag="t/v1/leak") > 0


def test_the_default_kind_is_the_result_vote_as_before(tmp_path, monkeypatch) -> None:
    ctx, calls = votes(tmp_path, monkeypatch, [NOT_ENTAILED])
    verdict = select.entailment(ctx, "a claim", "a title", "an abstract", tag="select/p")
    assert calls[0]["user"].endswith(
        "RESULT\na claim\n\nDoes the title or the abstract state, or directly imply, this result?"
    )
    assert list(calls[0]["schema"]["properties"]) == ["verdict", "evidence"]
    assert calls[0]["schema"]["properties"]["verdict"]["enum"] == ["entailed", "not_entailed"]
    assert verdict.votes[0] == {"model": "gpt-6.1-sol"} | json.loads(NOT_ENTAILED)


@pytest.mark.parametrize(
    ("replies", "entailed"),
    [
        ([G_ENTAILED, G_ENTAILED, G_PARTIAL], True),
        ([G_PARTIAL, G_PARTIAL, G_ENTAILED], False),  # a partial vote never counts towards the majority
        ([G_ENTAILED, G_PARTIAL, G_NOT], False),
        ([G_ENTAILED, "I cannot answer that", G_PARTIAL], False),  # one of two usable votes
        ([G_ENTAILED, "I cannot answer that", "I cannot answer that"], True),
    ],
)
def test_only_entailed_votes_make_a_graded_claim_public(tmp_path, monkeypatch, replies, entailed) -> None:
    ctx, _ = votes(tmp_path, monkeypatch, replies)
    assert graded(ctx).entailed is entailed


def test_stated_is_a_list_of_sentences_and_a_single_string_is_unusable(tmp_path, monkeypatch) -> None:
    two = graded_vote("entailed", stated=("PRMT7 associated with RelA", "and restricted its translocation."))
    ctx, _ = votes(tmp_path, monkeypatch, [two, graded_vote("entailed", stated=STATED), G_NOT])
    verdict = graded(ctx)
    assert [vote["verdict"] for vote in verdict.votes] == ["entailed", "unusable", "not_entailed"]
    assert verdict.votes[0]["stated"] == ["PRMT7 associated with RelA", "and restricted its translocation."]
    assert "stated" in verdict.votes[1]["evidence"] and "stated" not in verdict.votes[1]
    assert not verdict.entailed


@pytest.mark.parametrize(
    ("missing", "verdict"),
    [
        ("that the restraint is independent of methyltransferase activity", "partial"),
        ("- the compartment", "partial"),
        ("", "entailed"),
        ("  ", "entailed"),
        ("None.", "entailed"),
        ("nothing", "entailed"),
        ("N/A", "entailed"),
        ("No required parts are missing.", "entailed"),
        # ordinary ways of saying that nothing is missing: these were read as naming a missing part, so a
        # unanimously public core passed the gate
        ("Nothing is missing.", "entailed"),
        ("None missing.", "entailed"),
        ("None of the required parts is missing.", "entailed"),
        ("No parts missing", "entailed"),
        ("no missing parts", "entailed"),
        ("All required parts are stated.", "entailed"),
        ("Not applicable", "entailed"),
        ("None identified", "entailed"),
        ("None — the abstract states both required parts.", "entailed"),
        ("None; all required parts are stated.", "entailed"),
        ("None (all parts stated).", "entailed"),
        ("Nothing - all required parts are stated.", "entailed"),
        ("Nothing is unstated.", "entailed"),
        ("No required part is unstated", "entailed"),
        ("(none)", "entailed"),
        ("null", "entailed"),
        ("N/A.", "entailed"),
        # a negation that opens the name of a missing part is still a missing part
        ("No statement that the restraint is independent of methyltransferase activity", "partial"),
        ("None of the text states the compartment", "partial"),
        ("Nothing about methyltransferase independence", "partial"),
        ("no mention of the cytoplasmic compartment", "partial"),
        ("Not stated: the direction", "partial"),
        ("Nothing on what each hypothesis predicts", "partial"),
        ("None, except that the restraint is independent of catalysis", "partial"),
        ("N-terminal binding of RelA", "partial"),
        ("NA-dependent retention of p65", "partial"),
    ],
)
def test_an_entailed_vote_that_names_a_missing_part_is_recorded_as_partial(
    tmp_path, monkeypatch, missing, verdict
) -> None:
    ctx, _ = votes(tmp_path, monkeypatch, [graded_vote("entailed", missing=missing)])
    result = graded(ctx)
    assert [vote["verdict"] for vote in result.votes] == [verdict] * 3
    assert all(vote.get("sent") == ("entailed" if verdict == "partial" else None) for vote in result.votes)
    assert result.entailed is (verdict == "entailed")


def test_a_graded_claim_no_checker_would_vote_on_raises(tmp_path, monkeypatch) -> None:
    ctx, _ = votes(tmp_path, monkeypatch, ["I cannot answer that"])
    with pytest.raises(StageError, match="no usable checker vote"):
        graded(ctx)


def test_vote_claims_names_the_kind_and_role_only_when_they_are_not_the_defaults(
    tmp_path, monkeypatch
) -> None:
    """A stand-in for `entailment` with the signature S0's tests use keeps serving the result votes."""
    seen: list[dict] = []

    def entailment(ctx, claim, title, abstract, *, tag, **how):
        seen.append({"claim": claim, **how})
        return Entailment(entailed=False, votes=[{"model": "m", "verdict": "not_entailed", "evidence": ""}])

    monkeypatch.setattr(select, "entailment", entailment)
    ctx = fake_context(tmp_path, monkeypatch, lambda *args: "{}")
    verdicts: dict = {}
    path = tmp_path / "leak_votes.json"
    select.vote_claims(ctx, ["a result"], paper(), verdicts, path=path, tag="t")
    select.vote_claims(ctx, ["a criterion"], paper(), verdicts, path=path, tag="t", kind="graded", role="r")
    assert seen == [{"claim": "a result"}, {"claim": "a criterion", "kind": "graded", "role": "r"}]


def test_a_bound_votes_file_is_read_back_only_under_its_own_binding(tmp_path, monkeypatch) -> None:
    ctx, calls = votes(tmp_path, monkeypatch, [G_PARTIAL])
    binding = select.vote_binding(ctx, "graded")
    assert set(binding) == {"prompt_sha256", "entailment_votes"} and binding["entailment_votes"] == 3
    assert binding != select.vote_binding(ctx, "result")  # another prompt file
    path = tmp_path / "leak_votes_graded.json"
    verdicts: dict = {}
    select.vote_claims(
        ctx, ["a criterion"], paper(), verdicts, path=path, tag="t", kind="graded", role="r", binding=binding
    )
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved == binding | {"verdicts": {"a criterion": verdicts["a criterion"].model_dump(mode="json")}}
    assert select.read_leak_votes(path, binding) == verdicts
    assert select.read_leak_votes(path, binding | {"prompt_sha256": "edited"}) == {}
    assert select.read_leak_votes(path, binding | {"entailment_votes": 5}) == {}
    assert select.read_leak_votes(tmp_path / "missing.json", binding) == {}

    bare = tmp_path / "leak_votes.json"  # S0's file: the bare map, read without a binding
    select.vote_claims(ctx, ["a criterion"], paper(), {}, path=bare, tag="t", kind="graded", role="r")
    assert list(json.loads(bare.read_text(encoding="utf-8"))) == ["a criterion"]
    assert list(select.read_leak_votes(bare)) == ["a criterion"]
    assert select.read_leak_votes(bare, binding) == {}  # not this gate's verdicts


# ── choosing candidates and the final dataset ─────────────────────────────────────────────────────


def seeds_for(*specs: tuple[str, str, str | None]) -> list[Seed]:
    """One seed per (paper, family, direction) triple, named so the order is readable."""
    return [
        seed_of(
            seed_id=f"{paper_id}-{family.lower()}-{direction or 'na'}",
            paper_id=paper_id,
            family=family,
            direction=direction,
            target=[index],
        )
        for index, (paper_id, family, direction) in enumerate(specs)
    ]


def test_choose_candidates_respects_the_per_paper_cap_and_only_pilot_families() -> None:
    seeds = seeds_for(
        ("p1", "F1", "forward"),
        ("p1", "F4", "backward"),
        ("p1", "F5", None),
        ("p2", "F3", "forward"),  # not a pilot family here
        ("p2", "F2", "forward"),
    )
    chosen = select.choose_candidates(seeds, pilot(candidates_per_paper=2))
    assert len(chosen) == 3
    assert sum(seed.paper_id == "p1" for seed in chosen) == 2
    assert all(seed.family != "F3" for seed in chosen)


def test_choose_candidates_skips_dropped_seeds() -> None:
    seeds = seeds_for(("p1", "F1", "forward"), ("p1", "F4", "backward"), ("p1", "F5", None))
    seeds[0].status, seeds[0].reason = "dropped", "abstract_entails"
    seeds[1].status, seeds[1].reason = "dropped", "over_cap"
    assert [seed.family for seed in select.choose_candidates(seeds, pilot())] == ["F5"]


def test_choose_candidates_reaches_the_backward_minimum_and_covers_families() -> None:
    seeds = seeds_for(
        ("p1", "F1", "forward"),
        ("p1", "F1", "forward"),
        ("p1", "F4", "backward"),
        ("p1", "F5", None),
    )
    seeds[1].seed_id = "p1-f1-forward-2"
    chosen = select.choose_candidates(seeds, pilot(candidates_per_paper=3, min_backward=1))
    assert sum(seed.direction == "backward" for seed in chosen) >= 1
    assert {seed.family for seed in chosen} == {"F1", "F4", "F5"}


def test_choose_candidates_is_deterministic() -> None:
    seeds = seeds_for(("p1", "F1", "forward"), ("p1", "F4", "backward"), ("p1", "F5", None))
    settings = pilot(candidates_per_paper=2)
    assert [seed.seed_id for seed in select.choose_candidates(seeds, settings)] == [
        seed.seed_id for seed in select.choose_candidates(list(reversed(seeds)), settings)
    ]


def outcome(task_id: str, paper_id: str, family: str, direction: str | None, **fields: Any) -> dict:
    base = {
        "task_id": task_id,
        "paper_id": paper_id,
        "family": family,
        "direction": direction,
        "status": "accepted",
        "revisions": 0,
    }
    return base | fields


def test_choose_final_takes_accepted_candidates_under_every_cap() -> None:
    outcomes = [
        outcome("t1", "p1", "F1", "forward"),
        outcome("t2", "p1", "F1", "forward"),
        outcome("t3", "p1", "F1", "forward"),
        outcome("t4", "p1", "F4", "backward"),
        outcome("t5", "p2", "F5", None),
        outcome("t6", "p2", "F2", "forward", status="dropped"),
    ]
    chosen = select.choose_final(outcomes, pilot(max_tasks=4, max_tasks_per_paper=2, max_per_family=1))
    assert "t6" not in chosen  # dropped candidates are not eligible
    assert len(chosen) == 3 and len(set(chosen)) == 3
    picked = {row["task_id"]: row for row in outcomes if row["task_id"] in chosen}
    assert len({row["family"] for row in picked.values()}) == 3  # one per family under max_per_family
    assert sum(row["paper_id"] == "p1" for row in picked.values()) <= 2


def test_choose_final_breaks_ties_on_fewer_revisions_then_task_id() -> None:
    outcomes = [
        outcome("t2", "p1", "F1", "forward", revisions=0),
        outcome("t1", "p1", "F1", "forward", revisions=3),
        outcome("t3", "p1", "F1", "forward", revisions=0),
    ]
    settings = pilot(max_tasks=2, max_tasks_per_paper=2, max_per_family=2)
    assert select.choose_final(outcomes, settings) == ["t2", "t3"]


def test_choose_final_swaps_a_greedy_pick_that_cost_a_family() -> None:
    """Finding 17: the greedy pass takes the backward task first and then has no room for F1."""
    outcomes = [
        outcome("a", "p1", "F1", "forward"),
        outcome("b", "p1", "F2", "backward"),
        outcome("c", "p2", "F2", "forward"),
    ]
    settings = pilot(
        max_tasks=2,
        max_tasks_per_paper=1,
        max_per_family=2,
        min_backward=1,
        min_forward=0,
        families=["F1", "F2"],
    )
    assert sorted(select.choose_final(outcomes, settings)) == ["a", "c"]


def test_choose_final_fills_the_room_a_swap_frees() -> None:
    """Finding: one-for-one swaps alone never add a task, so a freed paper or family slot stayed empty."""
    outcomes = [
        outcome("t0", "p1", "F4", "backward", revisions=2),
        outcome("t1", "p3", "F4", "forward"),
        outcome("t2", "p2", "F2", "forward"),
        outcome("t4", "p3", "F1", "backward", revisions=1),
    ]
    settings = pilot(
        max_tasks=4,
        max_tasks_per_paper=1,
        max_per_family=1,
        min_backward=1,
        min_forward=1,
        families=["F1", "F2", "F4"],
    )
    chosen = select.choose_final(outcomes, settings)
    assert sorted(chosen) == ["t0", "t2", "t4"]
    assert select.shortfalls(chosen, outcomes, settings) == ["3 of 4 tasks: not enough accepted candidates"]
    two = [
        outcome("a", "p1", "F1", "forward"),
        outcome("b", "p1", "F2", "forward"),
        outcome("c", "p2", "F1", "forward"),
    ]
    settings = pilot(
        max_tasks=2,
        max_tasks_per_paper=1,
        max_per_family=1,
        min_backward=0,
        min_forward=0,
        families=["F1", "F2"],
    )
    assert sorted(select.choose_final(two, settings)) == ["b", "c"]


def test_choose_final_never_fabricates_a_quota_and_shortfalls_say_which() -> None:
    outcomes = [outcome("t1", "p1", "F1", "forward")]
    settings = pilot(max_tasks=10, min_backward=3, min_forward=5, families=["F1", "F2", "F4", "F5"])
    chosen = select.choose_final(outcomes, settings)
    assert chosen == ["t1"]
    notes = select.shortfalls(chosen, outcomes, settings)
    assert any("1 of 10 tasks" in note for note in notes)
    assert any("0 of 3 backward" in note for note in notes)
    assert any("no task for F2, F4, F5" in note for note in notes)


# ── the fact sheet's verdict (S1 runs first; S0 drops before it chooses) ─────────────────────────────


def sheet_of(*checks: tuple[int, bool, bool]) -> FactSheet:
    """A fact sheet with one (index, verified, replicated) verdict per triplet."""
    return FactSheet(
        paper_id=PAPER_ID,
        facts=[],
        triplets=[
            TripletCheck(index=i, verified=v, replicated=r, fact_ids=[], note="") for i, v, r in checks
        ],
    )


SINGLE = {i: triplet(i, experiment_confidence="single_experiment") for i in range(3)}


def test_a_seed_whose_target_is_not_verified_is_dropped() -> None:
    sheet = sheet_of((0, True, False), (1, False, False))
    assert select.fact_drop(seed_of(target=[0]), sheet, SINGLE) is None
    assert select.fact_drop(seed_of(target=[1]), sheet, SINGLE) == "target_unverified"
    assert select.fact_drop(seed_of(target=[0, 2]), sheet, SINGLE) == "target_unverified"  # 2 has no verdict


def test_a_carve_out_seed_is_dropped_unless_replicated_or_a_paired_null() -> None:
    sheet = sheet_of((0, True, True), (1, True, False))
    carved = seed_of(target=[1], flags=["needs_replication"])
    assert select.fact_drop(carved, sheet, SINGLE) == "not_replicated"
    assert select.fact_drop(seed_of(target=[0], flags=["needs_replication"]), sheet, SINGLE) is None
    null_half = seed_of(target=[1], flags=["needs_replication", "paired_null"])
    assert select.fact_drop(null_half, sheet, SINGLE) is None  # PLAN §8 allows the null half of a pair


def test_only_the_carved_out_targets_need_replication() -> None:
    """A validated target of a seed that also has a single_experiment target needs no replication."""
    rows = {0: triplet(0, experiment_confidence="single_experiment"), 1: triplet(1)}
    sheet = sheet_of((0, True, True), (1, True, False))
    assert select.fact_drop(seed_of(target=[0, 1], flags=["needs_replication"]), sheet, rows) is None
    sheet = sheet_of((0, True, False), (1, True, True))
    assert (
        select.fact_drop(seed_of(target=[0, 1], flags=["needs_replication"]), sheet, rows) == "not_replicated"
    )


# ── the run folder ────────────────────────────────────────────────────────────────────────────────


def test_seeds_jsonl_round_trips_and_the_paper_material_is_written(tmp_path: Path) -> None:
    rows = [triplet(0), triplet(1)]
    extract = extraction(*rows)
    select.write_paper_material(tmp_path, extract, paper())
    folder = tmp_path / "papers" / PAPER_ID
    assert {path.name for path in folder.iterdir()} == {"paper.txt", "paper.json", "extraction.json"}
    again, text = select.read_paper(tmp_path, PAPER_ID)
    assert [row.index for row in again.triplets] == [0, 1] and text.title == "A title"

    seeds = select.build_seeds(extract, paper(), SELECT)
    select.write_seeds(tmp_path, seeds)
    assert [seed.seed_id for seed in select.read_seeds(tmp_path)] == [seed.seed_id for seed in seeds]


def test_every_file_resume_reads_back_is_written_atomically(tmp_path: Path, monkeypatch) -> None:
    """A kill mid-write must never leave seeds.jsonl or the paper material truncated."""
    written: list[str] = []
    monkeypatch.setattr(select, "write_atomic", lambda path, text: written.append(path.name))
    extract = extraction(triplet(0), triplet(1))
    select.write_paper_material(tmp_path, extract, paper())
    select.write_seeds(tmp_path, select.build_seeds(extract, paper(), SELECT))
    assert written == ["paper.txt", "paper.json", "extraction.json", "seeds.jsonl"]
