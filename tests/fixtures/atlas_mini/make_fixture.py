"""Writes the synthetic mini atlas: the six source files beside this script, in the real column layout.

Everything here is invented (cell lines ALPHA-1 / BETA-2 / GAMMA-3, compounds ZX-17 / QR-5, genes GENEA..C,
markers M1..M9); only the column names and the categorical vocabularies (setting, lineage, kind, action,
modality) follow the real atlas. 8 papers, 20 experiments, 60 records, and an HGNC table (hgnc.txt, the
first eleven columns of HGNC's hgnc_complete_set.txt) with other names for the three genes. The special
cases the index must survive are listed in tests/atlas_fixtures.py, which also names the rows that carry
them.

    uv run python tests/fixtures/atlas_mini/make_fixture.py     # rewrites the files in place

tests/test_atlas_index.py checks that the checked-in files are exactly what `render()` returns.

`render(quirks=True)` returns a second set of files that is never checked in: the same 60 records first
(same ids), then two more papers (`EXTRA_PAPERS`) and more HGNC rows that carry the awkward cases of the
real tables the mini atlas does without, with the side tables in another row order than triplets.csv.
tests/atlas_fixtures.py builds it into a temporary folder (`quirks_index()`) for the index tests; the
tests of the tools keep to the mini atlas, whose rows and counts therefore never move.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

TRIPLET_COLUMNS = [
    "row_id",
    "paper_id",
    "doi",
    "title",
    "state_key",
    "starting_cell_state",
    "state_name",
    "ending_cell_state",
    "state_text",
    "pert_text",
    "modality",
    "modality_group",
    "species",
    "species_group",
    "context",
    "delta",
    "experiment_confidence",
    "source",
    "pert_umap1",
    "pert_umap2",
    "pert_cluster",
    "joint_umap1",
    "joint_umap2",
    "joint_cluster",
    "state_cluster",
]
NORM_COLUMNS = [
    "row_id",
    "paper_id",
    "source",
    "state_key",
    "species",
    "starting_cell_state",
    "triplet_cell_line",
    "setting",
    "n_perturbagens",
    "perturbagen_keys",
    "cell_type",
    "lineage",
    "is_cancer",
    "cancer_type",
    "cell_line",
    "cell_line_source",
    "cell_line_keys",
    "cell_line_key",
    "context_key",
    "parse_types",
]
PERTURBAGEN_COLUMNS = ["row_id", "name", "kind", "model_kind", "action", "perturbagen_key"]
TRAJECTORY_COLUMNS = [
    "row_id",
    "paper_id",
    "source",
    "state_cluster",
    "pert_cluster",
    "final_cluster",
    "change",
    "final_method",
    "final_vote_share",
    "end_key",
    "end_text",
]
HGNC_COLUMNS = [
    "hgnc_id",
    "symbol",
    "name",
    "locus_group",
    "locus_type",
    "status",
    "location",
    "alias_symbol",
    "alias_name",
    "prev_symbol",
    "prev_name",
]

# An agent is (name, kind, action, perturbagen_key).
ZX = ("ZX-17", "compound", "treatment", "compound|zx17")
ZX_SALT = ("ZX17 mesylate", "compound", "treatment", "compound|zx17")  # second name, same key
QR = ("QR-5", "compound", "treatment", "compound|qr5")
KO_A = ("GENEA", "gene", "loss_of_function", "gene|lof|GENEA")
OE_A = ("GENEA", "gene", "gain_of_function", "gene|gof|GENEA")  # same name as KO_A, other key
KO_B = ("Geneb", "gene", "loss_of_function", "gene|lof|GENEB")
MUT_C = ("GENEC V12D", "gene", "mutation", "gene|mut|GENEC")
F9 = ("factor F9", "biologic", "treatment", "biologic|factor f9")
L4 = ("ligand L4-β", "other", "treatment", "other|ligand l4-β")
OMEGA = ("omega syndrome model", "disease_state", "other", "disease_state|omega syndrome model")
HEAT = ("heat pulse 41C", "environmental", "exposure", "environmental|heat pulse 41c")
K2 = ("microbe K2", "pathogen", "infection", "pathogen|microbe k2")
DIET = ("high-sigma diet", "diet", "exposure", "diet|high-sigma diet")
# Agents of the extra papers (`render(quirks=True)` only).
LIGQ = ("LIGQ", "biologic", "treatment", "biologic|LIGQ")  # a protein under its gene symbol
ANTI_LIGQ = ("ANTI-LIGQ", "biologic", "treatment", "biologic|ANTI-LIGQ")  # an antibody against it
TAUK = ("TAUK", "compound", "treatment", "compound|tauk")  # also an HGNC alias of LIGQ
TAUK_SALT = ("TAUK zymphor salt", "compound", "treatment", "compound|tauk")  # "zymphor": in no other text
KO_W = ("GENEW", "gene", "loss_of_function", "gene|lof|GENEW")  # its HGNC entry is withdrawn

# HGNC rows: (symbol, name, alias symbols, previous symbols, status, alias names, previous names).
HGNC_ROWS = [
    # A previous name: what the gene was called before, in words.
    (
        "GENEA",
        "kernel assembly protein 7",
        ["KRN7", "p88"],
        ["OLDA1"],
        "Approved",
        [],
        ["tessera lattice binder"],
    ),
    # Alias names: other names in words; HGNC also files the name of a disorder of the gene there.
    (
        "GENEB",
        "branch regulator B",
        ["BRX2", "BRXG"],
        [],
        "Approved",
        ["quillon spindle organizer", "nodal weave disorder"],
        [],
    ),
    ("GENEC", "cascade kinase C", ["KRN7", "p61"], [], "Approved", [], []),  # KRN7: also an alias of GENEA
    ("UNUSED9", "a gene no record names", ["ZX-17"], ["GENEA"], "Approved", ["unused organizer"], []),
]
EXTRA_HGNC_ROWS = [
    # "ligq" is the symbol again and "LQ-1" is listed twice; "TAUK" is the atlas name of another key; the
    # "A" of "relay A" is a stopword of the text search; "LQ-γ" and "LQG" are one name in two spellings.
    # Among the alias names "relay A" is there again, and one name holds a comma and brackets; the
    # previous names repeat a previous symbol.
    (
        "LIGQ",
        "ligand Q precursor",
        ["LQ-1", "ligq", "TAUK", "relay A", "relay B", "LQ-γ", "LQG"],
        ["LQ-1", "OLDQ"],
        "Approved",
        ["relay A", "Q relay ligand (long form, type 2)"],
        ["OLDQ", "quaternary ligand"],
    ),
    ("GENEW", "withdrawn gene W", ["WDR9"], [], "Entry Withdrawn", ["withdrawn relay"], []),
]

MODALITY = {
    "compound": "chemical",
    "gene": "genetic",
    "biologic": "signaling",
    "other": "signaling",
    "disease_state": "disease",
    "environmental": "environmental",
    "diet": "environmental",
    "pathogen": "other",
}

# What triplets_norm says about a starting state: species, cell_type, lineage, is_cancer, cancer_type,
# cell_line, cell_line_key, context_key, state_cluster, default setting.
PROFILES: dict[str, dict[str, Any]] = {
    "alpha": {
        "species": "Homo sapiens",
        "cell_type": "alpha carcinoma cell",
        "lineage": "epithelial",
        "is_cancer": True,
        "cancer_type": "alpha carcinoma",
        "cell_line": "ALPHA-1",
        "line_key": "ALPHA1",
        "context_key": "ALPHA1",
        "cluster": 0,
        "setting": "in_vitro",
    },
    "beta": {
        "species": "Homo sapiens",
        "cell_type": "beta carcinoma cell",
        "lineage": "epithelial",
        "is_cancer": True,
        "cancer_type": "beta carcinoma",
        "cell_line": "BETA-2",
        "line_key": "BETA2",
        "context_key": "BETA2",
        "cluster": 0,
        "setting": "in_vitro",
    },
    "gamma": {
        "species": "Mus musculus",
        "cell_type": "gamma fibroblast",
        "lineage": "fibroblast/stromal",
        "is_cancer": False,
        "cancer_type": "",
        "cell_line": "GAMMA-3",
        "line_key": "GAMMA3",
        "context_key": "GAMMA3",
        "cluster": 1,
        "setting": "in_vitro",
    },
    "delta_t": {
        "species": "Homo sapiens",
        "cell_type": "delta T cell",
        "lineage": "T cell",
        "is_cancer": False,
        "cancer_type": "",
        "cell_line": "",
        "line_key": "",
        "context_key": "hs|T cell|delta t cell|normal",
        "cluster": 2,
        "setting": "ex_vivo",
    },
    "epsilon": {
        "species": "Mus musculus",
        "cell_type": "epsilon macrophage",
        "lineage": "monocyte/macrophage",
        "is_cancer": False,
        "cancer_type": "",
        "cell_line": "",
        "line_key": "",
        "context_key": "mm|monocyte/macrophage|epsilon macrophage|normal",
        "cluster": 2,
        "setting": "in_vitro",
    },
    "liver": {
        "species": "Mus musculus",
        "cell_type": "omega-model hepatocyte",
        "lineage": "hepatocyte",
        "is_cancer": False,
        "cancer_type": "",
        "cell_line": "",
        "line_key": "",
        "context_key": "mm|hepatocyte|omega-model hepatocyte|normal",
        "cluster": 1,
        "setting": "in_vivo",
    },
    # A line found by the text scan only: a key, no `cell_line` name.
    "beta_xeno": {
        "species": "Mus musculus",
        "cell_type": "beta carcinoma cell",
        "lineage": "epithelial",
        "is_cancer": True,
        "cancer_type": "beta carcinoma",
        "cell_line": "",
        "line_key": "BETA2",
        "context_key": "BETA2",
        "cluster": 0,
        "setting": "in_vivo",
    },
    "zeta": {
        "species": "Danio rerio",
        "cell_type": "zeta organoid cell",
        "lineage": "epithelial",
        "is_cancer": False,
        "cancer_type": "",
        "cell_line": "",
        "line_key": "",
        "context_key": "danio_rerio|epithelial|zeta organoid cell|normal",
        "cluster": 1,
        "setting": "organoid",
    },
    "theta": {
        "species": "Homo sapiens",
        "cell_type": "theta neuron",
        "lineage": "neural/glial",
        "is_cancer": False,
        "cancer_type": "",
        "cell_line": "",
        "line_key": "",
        "context_key": "hs|neural/glial|theta neuron|normal",
        "cluster": 2,
        "setting": "in_vitro",
    },
}

# Profiles of the extra papers.
EXTRA_PROFILES: dict[str, dict[str, Any]] = {
    # A line whose name holds ";" and ","; "myoblast", "muscle" and "yarrow" are in no state text.
    "rho": {
        "species": "Homo sapiens",
        "cell_type": "rho myoblast",
        "lineage": "muscle",
        "is_cancer": False,
        "cancer_type": "",
        "cell_line": "RS-9;11, subline Yarrow",
        "line_key": "RS911",
        "context_key": "RS911",
        "cluster": 1,
        "setting": "in_vitro",
    },
    # A line the normalizer named but gave no key. "micro-endothelial" is in no text but the cell type.
    "tau": {
        "species": "Homo sapiens",
        "cell_type": "tau micro-endothelial cell",
        "lineage": "endothelial",
        "is_cancer": False,
        "cancer_type": "",
        "cell_line": "TAU-7",
        "line_key": "",
        "context_key": "hs|endothelial|tau micro-endothelial cell|normal",
        "cluster": 2,
        "setting": "in_vitro",
    },
}

SUFFIX = {"in_vitro": "in vitro", "in_vivo": "in vivo", "ex_vivo": "ex vivo", "organoid": "in vitro"}


def rec(agents: list[tuple[str, str, str, str]], pert: str, delta: str, end: str | None = None, **over: Any):
    """One record: its agents, the perturbation text, the outcome text, and the end state (None = the
    record ends in the state it started from). `over` overrides norm fields for this row only."""
    return {"agents": agents, "pert": pert, "delta": delta, "end": end, **over}


def exp(start: str, description: str, profile: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    return {"start": start, "description": description, "profile": profile, "records": records}


PAPERS: list[dict[str, Any]] = [
    {
        "doi": "10.1101/2025.03.14.000001",
        "source": "mini_a",
        "title": "Compound ZX-17 remodels marker programs in ALPHA-1 carcinoma cells",
        "experiments": [
            exp(
                "ALPHA-1 cells",
                "Adherent ALPHA-1 carcinoma line grown in standard medium, marker M3 high at baseline.",
                "alpha",
                [
                    rec([ZX], "ZX-17 at 1 uM for 24 h", "marker M3 down 40%; viability unchanged"),
                    rec(
                        [ZX, ZX_SALT],
                        "ZX-17 (supplied as ZX17 mesylate) at 10 uM for 6 days",
                        "marker M7 up 3-fold; proliferation halted (quorvex index 0.2)",
                        end="ZX-17-tolerant ALPHA-1 cells",
                    ),
                    rec([QR], "QR-5 at 5 uM for 24 h", "no change in marker M3; marker M5 up 15%"),
                    rec(
                        [],
                        "extended passage without any added agent",
                        "spontaneous drift: marker M2 down 5%",
                        modality="other",
                    ),
                ],
            ),
            exp(
                "ZX-17-tolerant ALPHA-1 cells",
                "ALPHA-1 cells that keep dividing slowly after six days of ZX-17, marker M7 high.",
                "alpha",
                [
                    rec(
                        [KO_A],
                        "GENEA knockout by guide pair g1/g2",
                        "tolerance lost; marker M7 back to baseline",
                        end="resensitized ALPHA-1 cells",
                    ),
                    rec(
                        [OE_A],
                        "GENEA overexpression from a strong promoter",
                        "tolerance deepened; marker M7 up a further 2-fold",
                    ),
                    rec(
                        [QR, KO_A],
                        "QR-5 at 5 uM in GENEA knockout cells",
                        "cell death in 70% of cells; marker M9 cleaved",
                        end="apoptotic ALPHA-1 cells",
                    ),
                ],
            ),
            exp(
                "ALPHA-1 cells: resting (Homo sapiens)",
                "Serum-starved ALPHA-1 cells held in a resting phase for 48 h.",
                "alpha",
                [
                    rec(
                        [F9],
                        "factor F9 at 20 ng/mL for 2 h",
                        "re-entry into cycle; marker M1 up 5-fold",
                        end="activated ALPHA-1 cells",
                    ),
                    rec(
                        [HEAT], "heat pulse at 41C for 30 min", "marker M4 up 2-fold; no re-entry into cycle"
                    ),
                ],
            ),
            exp(
                "BETA-2 cells",
                "Suspension BETA-2 carcinoma line, marker M3 low at baseline.",
                "beta",
                [
                    rec([ZX], "ZX-17 at 1 uM for 24 h", "marker M3 unchanged; viability down 10%"),
                    rec(
                        [QR],
                        "QR-5 at 5 uM for 24 h",
                        "marker M5 up 60%; cells flatten",
                        end="flattened BETA-2 cells",
                    ),
                    # A row that names two lines: no single cell_line_key, context_key falls back.
                    rec(
                        [ZX, QR],
                        "ZX-17 plus QR-5 in a mixed ALPHA-1 and BETA-2 culture",
                        "marker M3 down 55% across the mixed culture",
                        cell_line="",
                        line_key="",
                        line_keys="ALPHA1;BETA2",
                        context_key="hs|epithelial|beta carcinoma cell|tumor",
                    ),
                ],
            ),
        ],
    },
    {
        "doi": "10.1101/2025.11.02.000002",
        "source": "mini_a",
        "title": "A survey of ZX-17 and factor F9 responses across three cell models",
        "experiments": [
            exp(
                "ALPHA-1 cells",
                "ALPHA-1 carcinoma line from a second laboratory stock.",
                "alpha",
                [
                    rec([ZX], "ZX-17 at 0.5 uM for 48 h", "marker M3 down 25%; marker M8 unchanged"),
                    rec(
                        [ZX, F9],
                        "ZX-17 at 0.5 uM together with factor F9",
                        "marker M3 restored to baseline; marker M1 up 2-fold",
                    ),
                    rec([KO_B], "GENEB knockout", "growth rate down 30%", end="slow-growing ALPHA-1 cells"),
                ],
            ),
            exp(
                "GAMMA-3 cells (Mus musculus)",
                "Immortalised GAMMA-3 fibroblasts, contact inhibited.",
                "gamma",
                [
                    rec([KO_B], "Geneb knockout", "contact inhibition lost; marker M6 down 80%"),
                    rec([QR], "QR-5 at 2 uM for 72 h", "marker M6 up 20%; morphology unchanged"),
                    rec(
                        [K2],
                        "infection with microbe K2 at low dose",
                        "marker M4 up 8-fold; 15% of cells detach",
                        end="K2-infected GAMMA-3 cells",
                    ),
                ],
            ),
            exp(
                "primary delta T cells",
                "Freshly isolated delta T cells from donor blood, resting.",
                "delta_t",
                [
                    rec(
                        [F9],
                        "factor F9 at 50 ng/mL for 3 days",
                        "expansion 6-fold; marker M2 up 4-fold",
                        end="expanded delta T cells",
                    ),
                    rec(
                        [L4], "ligand L4-β at 10 ng/mL for 3 days", "expansion 1.2-fold; marker M2 unchanged"
                    ),
                    rec(
                        [F9, L4],
                        "factor F9 together with ligand L4-β",
                        "expansion 9-fold; marker M2 up 4-fold; marker M5 down 30%",
                        end="expanded delta T cells",
                    ),
                ],
            ),
        ],
    },
    {
        "doi": "10.64898/2026.01.20.000003",
        "source": "mini_b",
        "title": "Microbe K2 and ligand L4-β set opposing states in epsilon macrophages",
        "experiments": [
            exp(
                "epsilon macrophages (Mus musculus)",
                "Bone-marrow-derived epsilon macrophages rested for 7 days.",
                "epsilon",
                [
                    rec(
                        [K2],
                        "infection with microbe K2 for 6 h",
                        "marker M4 up 12-fold; marker M8 down 50%",
                        end="K2-primed epsilon macrophages",
                    ),
                    rec(
                        [L4],
                        "ligand L4-β at 10 ng/mL for 24 h",
                        "marker M8 up 3-fold; marker M4 unchanged",
                        end="L4-conditioned epsilon macrophages",
                    ),
                    # The disease model is the background here, ZX-17 the tested agent.
                    rec(
                        [OMEGA, ZX],
                        "ZX-17 at 1 uM in macrophages from omega syndrome model mice",
                        "marker M4 down 35% relative to untreated model cells",
                    ),
                ],
            ),
            exp(
                "primary delta T cells",
                "Delta T cells sorted from donor blood and rested overnight.",
                "delta_t",
                [
                    rec(
                        [F9],
                        "factor F9 at 50 ng/mL for 5 days",
                        "expansion 7-fold followed by loss of marker M2 (plimsoll phenotype)",
                        end="exhausted delta T cells",
                    ),
                    rec([MUT_C], "GENEC V12D knock-in", "expansion without factor; marker M2 up 2-fold"),
                ],
            ),
            exp(
                "exhausted delta T cells",
                "Delta T cells after five days of factor F9, marker M2 lost.",
                "delta_t",
                [
                    rec([QR], "QR-5 at 1 uM for 48 h", "marker M2 partly regained (30% of cells)"),
                    rec(
                        [KO_A],
                        "GENEA knockout",
                        "marker M2 fully regained; expansion resumes",
                        end="rescued delta T cells",
                    ),
                    rec([HEAT], "heat pulse at 41C for 30 min", "no change in marker M2; viability down 20%"),
                ],
            ),
        ],
    },
    {
        "doi": "10.64898/2026.02.17.000004",
        "source": "mini_b",
        "title": "Diet and ZX-17 in a mouse model of omega syndrome",
        "experiments": [
            exp(
                "omega-model liver cells (Mus musculus)",
                "Hepatocytes of omega syndrome model mice at 12 weeks, marker M6 depleted.",
                "liver",
                [
                    rec(
                        [OMEGA, ZX],
                        "oral ZX-17 daily for 4 weeks in omega syndrome model mice",
                        "marker M6 restored to 80% of healthy level",
                        end="ZX-17-treated omega-model liver cells",
                    ),
                    rec(
                        [OMEGA, QR],
                        "oral QR-5 daily for 4 weeks in omega syndrome model mice",
                        "marker M6 unchanged; liver weight down 10%",
                    ),
                    rec(
                        [OMEGA, DIET],
                        "high-sigma diet for 8 weeks in omega syndrome model mice",
                        "marker M6 down a further 25%; marker M9 up 2-fold",
                        end="diet-stressed omega-model liver cells",
                    ),
                    rec(
                        [OMEGA],
                        "omega syndrome model compared with healthy littermates",
                        "marker M6 down 60% relative to healthy littermates",
                        setting="observational",
                    ),
                ],
            ),
            exp(
                "BETA-2 xenograft cells (Mus musculus)",
                "BETA-2 cells grown as flank xenografts for 3 weeks.",
                "beta_xeno",
                [
                    rec(
                        [ZX], "ZX-17 by injection twice weekly", "tumour volume down 45%; marker M3 unchanged"
                    ),
                    rec(
                        [KO_B],
                        "GENEB knockout before implantation",
                        "tumour volume down 70%; marker M5 up 2-fold",
                    ),
                    rec(
                        [ZX, KO_B],
                        "ZX-17 by injection in GENEB knockout xenografts",
                        "no tumours detected at 3 weeks",
                        end="regressed BETA-2 xenograft cells",
                        confidence="single_experiment",
                    ),
                ],
            ),
        ],
    },
    {
        "doi": "10.1101/000042",  # old-style DOI, no date
        "source": "mini_a",
        "title": "Temperature and diet responses of zeta organoids",
        "experiments": [
            exp(
                "zeta organoids (Danio rerio)",
                "Zeta organoids grown from larval tissue for 10 days.",
                "zeta",
                [
                    rec(
                        [HEAT], "heat pulse at 41C for 30 min", "budding stops for 24 h; marker M4 up 6-fold"
                    ),
                    rec(
                        [DIET],
                        "high-sigma medium for 5 days",
                        "organoid diameter down 35%; marker M9 up 3-fold",
                        end="shrunken zeta organoids",
                    ),
                    rec([QR], "QR-5 at 5 uM for 5 days", "organoid diameter unchanged; marker M5 up 10%"),
                ],
            ),
            exp(
                "GAMMA-3 cells (Mus musculus)",
                "GAMMA-3 fibroblasts at low passage.",
                "gamma",
                [
                    rec(
                        [ZX],
                        "ZX-17 at 1 uM for 24 h",
                        "marker M3 not detected before or after; viability unchanged",
                    ),
                    rec(
                        [OE_A],
                        "GENEA overexpression",
                        "cells lose contact inhibition; marker M6 down 50%",
                        end="transformed GAMMA-3 cells",
                        confidence="preliminary",
                    ),
                    rec([F9], "factor F9 at 20 ng/mL for 2 h", "marker M1 up 3-fold"),
                ],
            ),
        ],
    },
    {
        "doi": "10.1101/2026.03.05.000006",
        "source": "mini_b",
        "title": "GENEA loss rewires the ALPHA-1 response to small molecules",
        "experiments": [
            exp(
                "ALPHA-1 cells",
                "ALPHA-1 carcinoma line, parental clone.",
                "alpha",
                [
                    rec(
                        [KO_A],
                        "GENEA knockout, clonal",
                        "marker M3 down 20%; growth rate unchanged",
                        end="GENEA-null ALPHA-1 cells",
                    ),
                    rec(
                        [KO_A, ZX],
                        "ZX-17 at 1 uM in a GENEA knockout pool",
                        "marker M3 down 90%; viability down 50%",
                        end="apoptotic ALPHA-1 cells",
                    ),
                    rec([MUT_C], "GENEC V12D knock-in", "marker M1 up 4-fold; growth without serum"),
                ],
            ),
            exp(
                "GENEA-null ALPHA-1 cells",
                "Clonal ALPHA-1 cells with both GENEA alleles disrupted.",
                "alpha",
                [
                    rec([ZX], "ZX-17 at 1 uM for 24 h", "marker M3 down 85%; viability down 45%"),
                    rec([QR], "QR-5 at 5 uM for 24 h", "marker M5 unchanged"),
                    rec(
                        [F9],
                        "factor F9 at 20 ng/mL for 2 h",
                        "marker M1 up 2-fold",
                        confidence="single_experiment",
                    ),
                ],
            ),
        ],
    },
    {
        "doi": "10.1101/2025.06.30.000007",
        "source": "mini_a",
        "title": "Microbe K2 infection of epsilon macrophages and theta neurons",
        "experiments": [
            exp(
                "epsilon macrophages (Mus musculus)",
                "Peritoneal epsilon macrophages, freshly plated.",
                "epsilon",
                [
                    rec(
                        [K2],
                        "infection with microbe K2 for 6 h",
                        "marker M4 up 10-fold; marker M8 down 40%",
                        end="K2-primed epsilon macrophages",
                    ),
                    rec(
                        [K2, ZX],
                        "ZX-17 at 1 uM during microbe K2 infection",
                        "marker M4 up only 3-fold; marker M8 unchanged",
                    ),
                    rec([L4], "ligand L4-β at 10 ng/mL for 24 h", "marker M8 up 2-fold"),
                ],
            ),
            exp(
                "theta neurons",
                "Theta neurons differentiated from progenitors for 21 days.",
                "theta",
                [
                    rec([HEAT], "heat pulse at 41C for 30 min", "firing rate down 30%; marker M4 up 2-fold"),
                    rec(
                        [QR],
                        "QR-5 at 1 uM for 7 days",
                        "neurite length up 25%",
                        end="long-neurite theta neurons",
                    ),
                    rec(
                        [],
                        "three further weeks in culture, nothing added",
                        "firing rate up 15% with maturation",
                        modality="other",
                    ),
                ],
            ),
        ],
    },
    {
        "doi": "10.64898/2026.04.11.000008",
        "source": "mini_b",
        "title": "Dose matters: ZX-17 in BETA-2 cells and factor F9 in theta neurons",
        "experiments": [
            exp(
                "BETA-2 cells",
                "BETA-2 carcinoma line adapted to serum-free medium.",
                "beta",
                [
                    # Two rows with the same starting state and the same key, differing in dose only.
                    rec([ZX], "ZX-17 at 1 uM for 24 h", "marker M3 unchanged; viability down 5%"),
                    rec(
                        [ZX],
                        "ZX-17 at 25 uM for 24 h",
                        "viability down 80%; marker M9 cleaved",
                        end="apoptotic BETA-2 cells",
                    ),
                    rec([QR], "QR-5 at 5 uM for 24 h", "marker M5 up 55%"),
                ],
            ),
            exp(
                "theta neurons",
                "Theta neurons at day 28 of differentiation.",
                "theta",
                [
                    rec(
                        [F9],
                        "factor F9 at 20 ng/mL for 7 days",
                        "neurite length down 40%; marker M1 up 2-fold",
                    ),
                    rec(
                        [KO_B],
                        "GENEB knockdown by hairpin",
                        "firing rate down 60%",
                        end="silent theta neurons",
                    ),
                    rec(
                        [OMEGA],
                        "neurons derived from omega syndrome donors compared with controls",
                        "firing rate down 20% relative to control donors",
                        setting="observational",
                    ),
                ],
            ),
        ],
    },
]

# The two papers `render(quirks=True)` adds after the eight above. `interleave` writes a paper's rows in
# turn from each of its experiments, so that the rows of one starting state are not next to each other.
EXTRA_PAPERS: list[dict[str, Any]] = [
    {
        "doi": "10.64898/2026.05.09.000009",
        "source": "mini_c",
        "title": "LIGQ and TAUK in RS-9;11 and TAU-7 cells",
        "interleave": True,
        "experiments": [
            exp(
                "RS-9;11 cells",
                "Adherent RS-9;11 line kept at low density, marker M2 low.",
                "rho",
                [
                    # The first row is the odd one out: another species and another context key than the
                    # two rows after it.
                    rec(
                        [LIGQ],
                        "LIGQ at 8 ng/mL for 4 h",
                        "marker M2 up 3-fold; cells line up",
                        end="fused RS-9;11 cells",
                        species="Rattus norvegicus",
                        context_key="rn|muscle|rho myoblast|normal",
                    ),
                    # A second line found in the text, written "VEGA Lyr-2": its key VEGALYR2 is the one
                    # spelling of it that no text of the record gives.
                    rec(
                        [ANTI_LIGQ],
                        "blocking antibody to LIGQ for 4 h on VEGA Lyr-2 feeder cells",
                        "marker M2 unchanged",
                        cell_line="",
                        line_key="",
                        line_keys="RS911;VEGALYR2",
                    ),
                    rec(
                        [LIGQ, ANTI_LIGQ],
                        "LIGQ together with its blocking antibody",
                        "marker M2 up 1.1-fold",
                        end="stalled RS-9;11 cells",
                    ),
                ],
            ),
            exp(
                "TAU-7 cells",
                "TAU-7 endothelial cells from a single donor.",
                "tau",
                [
                    # One row each of two species and two context keys: a tie, the first row's wins.
                    rec([TAUK, TAUK_SALT], "TAUK at 3 uM for 12 h", "barrier tightens; marker M8 up 20%"),
                    rec(
                        [KO_W],
                        "GENEW knockout",
                        "barrier lost within a day",
                        species="Mus musculus",
                        context_key="mm|endothelial|tau micro-endothelial cell|normal",
                    ),
                ],
            ),
            exp(
                "fused RS-9;11 cells",
                "RS-9;11 cells after fusion into multinucleate tubes.",
                "rho",
                [
                    rec([LIGQ], "LIGQ withdrawal for 2 days", "tubes persist; marker M2 stays high"),
                    rec([KO_A], "GENEA knockout", "tubes collapse", end="RS-9;11 cells"),
                ],
            ),
        ],
    },
    {
        "doi": "10.1101/2026.13.45.000010",  # looks like a date and is not one
        "source": "mini_c",
        "title": "A short note on QR-5 in TAU-7 cells",
        "experiments": [
            exp(
                "TAU-7 cells",
                "TAU-7 cells at passage 4.",
                "tau",
                [
                    rec([QR], "QR-5 at 5 uM for 24 h", "marker M5 up 5%", no_trajectory=True),
                    # "WAS" is a stopword of the search and here a name.
                    rec(
                        [], "medium change only (WAS-null line)", "no change", modality="other", no_norm=True
                    ),
                ],
            ),
        ],
    },
]

# Descriptions of end states that are not the start of an experiment in the same paper.
END_DESCRIPTIONS = {
    "resensitized ALPHA-1 cells": "ALPHA-1 cells that respond to ZX-17 again.",
    "apoptotic ALPHA-1 cells": "ALPHA-1 cells with cleaved marker M9, detaching.",
    "expanded delta T cells": "Delta T cells after several rounds of division, marker M2 high.",
    # "vantrome" is in no delta and no end-state name: only in this description.
    "stalled RS-9;11 cells": "RS-9;11 cells that stop short of fusion (vantrome arrest).",
}


def paper_uuid(n: int) -> str:
    return f"00000000-0000-4000-8000-{n:012d}"


def _state_name(start: str) -> str:
    return re.sub(r" \([A-Z][a-z]+ [a-z]+\)$", "", start)


def _species_group(species: str) -> str:
    return {"Homo sapiens": "human", "Mus musculus": "mouse"}.get(species, "other")


def _shuffled(table: list[dict[str, Any]], *columns: str) -> list[dict[str, Any]]:
    """`table` in an order that has nothing to do with the order it was written in, the same every time."""

    def place(row: dict[str, Any]) -> str:
        return hashlib.sha256("|".join(str(row[column]) for column in columns).encode()).hexdigest()

    return sorted(table, key=place)


def rows(quirks: bool = False) -> dict[str, list[dict[str, Any]]]:
    """The four tables as lists of dicts, in source order. With `quirks`, the extra papers follow the
    eight, the three side tables are in another row order than the triplets, and two rows are missing
    from them (`no_norm`, `no_trajectory`)."""
    triplets, norm, perturbagens, trajectories = [], [], [], []
    profiles = PROFILES | EXTRA_PROFILES
    for n, paper in enumerate(PAPERS + EXTRA_PAPERS if quirks else PAPERS, start=1):
        uuid = paper_uuid(n)
        described = {e["start"]: e["description"] for e in paper["experiments"]}
        index = 0
        first_row = len(triplets)
        turns: list[tuple[int, int]] = []  # (the row's place in its experiment, the experiment's place)
        for place, experiment in enumerate(paper["experiments"]):
            start = experiment["start"]
            profile = profiles[experiment["profile"]]
            for turn, record in enumerate(experiment["records"]):
                turns.append((turn, place))
                row_id = f"{uuid}:{index}"
                serial = len(triplets)
                species = record.get("species", profile["species"])
                end = record["end"] or start
                setting = record.get("setting", profile["setting"])
                kinds = sorted({MODALITY[agent[1]] for agent in record["agents"]})
                modality = record.get("modality") or " + ".join(kinds)
                keys = sorted({agent[3] for agent in record["agents"]})
                line_key = record.get("line_key", profile["line_key"])
                line_keys = record.get("line_keys", line_key)
                cell_line = record.get("cell_line", profile["cell_line"])
                suffix = SUFFIX.get(setting, "")
                context = (
                    f"{_state_name(start)}, {suffix}" if suffix else f"{_state_name(start)}, donor cohort"
                )
                end_description = described.get(end) or END_DESCRIPTIONS.get(end) or f"{end} as described."
                triplets.append(
                    {
                        "row_id": row_id,
                        "paper_id": uuid,
                        "doi": paper["doi"],
                        "title": paper["title"],
                        "state_key": f"{uuid}:{start}",
                        "starting_cell_state": start,
                        "state_name": _state_name(start),
                        "ending_cell_state": end,
                        "state_text": f"{_state_name(start)}: {experiment['description']}",
                        "pert_text": record["pert"],
                        "modality": modality,
                        "modality_group": modality if " + " not in modality else "combination",
                        "species": species,
                        "species_group": _species_group(species),
                        "context": context,
                        "delta": record["delta"],
                        "experiment_confidence": record.get("confidence", "validated"),
                        "source": paper["source"],
                        "pert_umap1": f"{(serial * 37 % 100) / 10:.3f}",
                        "pert_umap2": f"{(serial * 53 % 100) / 10:.3f}",
                        "pert_cluster": serial % 3,
                        "joint_umap1": f"{(serial * 29 % 100) / 10:.3f}",
                        "joint_umap2": f"{(serial * 71 % 100) / 10:.3f}",
                        "joint_cluster": serial % 4,
                        "state_cluster": profile["cluster"],
                    }
                )
                norm.append(
                    {
                        "row_id": row_id,
                        "paper_id": uuid,
                        "source": paper["source"],
                        "state_key": f"{uuid}:{start}",
                        "species": species,
                        "starting_cell_state": start,
                        "triplet_cell_line": "",
                        "setting": setting,
                        "n_perturbagens": len(keys),
                        "perturbagen_keys": ";".join(keys),
                        "cell_type": profile["cell_type"],
                        "lineage": profile["lineage"],
                        "is_cancer": str(profile["is_cancer"]),
                        "cancer_type": profile["cancer_type"],
                        "cell_line": cell_line,
                        "cell_line_source": "model" if cell_line else ("text scan" if line_keys else ""),
                        "cell_line_keys": line_keys,
                        "cell_line_key": line_key,
                        "context_key": record.get("context_key", profile["context_key"]),
                        "parse_types": "",
                    }
                )
                if record.get("no_norm"):
                    norm.pop()
                for name, kind, action, key in record["agents"]:
                    perturbagens.append(
                        {
                            "row_id": row_id,
                            "name": name,
                            "kind": kind,
                            "model_kind": "biologic" if kind == "other" else kind,
                            "action": action,
                            "perturbagen_key": key,
                        }
                    )
                trajectories.append(
                    {
                        "row_id": row_id,
                        "paper_id": uuid,
                        "source": paper["source"],
                        "state_cluster": profile["cluster"],
                        "pert_cluster": serial % 3,
                        "final_cluster": profile["cluster"] if end == start else (profile["cluster"] + 1) % 3,
                        "change": "same state" if end == start else "new state, different cluster",
                        "final_method": "exact" if end in described else "knn",
                        "final_vote_share": "1.0" if end in described else "0.6",
                        "end_key": f"{uuid}:{end}",
                        "end_text": f"{_state_name(end)}: {end_description}",
                    }
                )
                if record.get("no_trajectory"):
                    trajectories.pop()
                index += 1
        if paper.get("interleave"):
            order = sorted(range(len(turns)), key=turns.__getitem__)
            triplets[first_row:] = [triplets[first_row + at] for at in order]
    if quirks:
        norm.reverse()
        perturbagens = _shuffled(perturbagens, "row_id", "name", "perturbagen_key")
        trajectories = _shuffled(trajectories, "row_id")
    return {
        "triplets": triplets,
        "triplets_norm": norm,
        "perturbagens_norm": perturbagens,
        "trajectories": trajectories,
    }


def _csv(columns: list[str], table: list[dict[str, Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    return buffer.getvalue()


def cluster_labels() -> dict[str, list[dict[str, Any]]]:
    def entry(cluster: int, label: str, description: str) -> dict[str, Any]:
        return {
            "cluster": cluster,
            "label": label,
            "description": description,
            "paper_dominated": False,
            "confidence": "high",
        }

    return {
        "state": [
            entry(0, "Carcinoma lines", "ALPHA-1 and BETA-2 carcinoma lines and their xenografts"),
            entry(
                1, "Fibroblasts, liver, organoids", "GAMMA-3 fibroblasts, model liver cells, zeta organoids"
            ),
            entry(2, "Immune cells and neurons", "delta T cells, epsilon macrophages, theta neurons"),
        ],
        "pert": [
            entry(i, f"Perturbation group {i}", f"synthetic perturbation cluster {i}") for i in range(3)
        ],
        "joint": [entry(i, f"Joint group {i}", f"synthetic joint cluster {i}") for i in range(4)],
    }


def hgnc(quirks: bool = False) -> str:
    """The HGNC table as HGNC writes it: tab-separated, a cell with several values quoted and "|"-joined."""

    def several(values: list[str]) -> str:
        return f'"{"|".join(values)}"' if len(values) > 1 else "".join(values)

    lines = ["\t".join(HGNC_COLUMNS)]
    for number, (symbol, name, aliases, previous, status, alias_names, previous_names) in enumerate(
        HGNC_ROWS + EXTRA_HGNC_ROWS if quirks else HGNC_ROWS, start=1
    ):
        cells = dict.fromkeys(HGNC_COLUMNS, "")
        cells |= {
            "hgnc_id": f"HGNC:{90000 + number}",
            "symbol": symbol,
            "name": name,
            "locus_group": "protein-coding gene",
            "locus_type": "gene with protein product",
            "status": status,
            "alias_symbol": several(aliases),
            "alias_name": several(alias_names),
            "prev_symbol": several(previous),
            "prev_name": several(previous_names),
        }
        lines.append("\t".join(cells.values()))
    return "\n".join(lines) + "\n"


def render(quirks: bool = False) -> dict[str, str]:
    """File name -> file text of the six source files (see the module docstring for `quirks`)."""
    tables = rows(quirks)
    return {
        "triplets.csv": _csv(TRIPLET_COLUMNS, tables["triplets"]),
        "triplets_norm.csv": _csv(NORM_COLUMNS, tables["triplets_norm"]),
        "perturbagens_norm.csv": _csv(PERTURBAGEN_COLUMNS, tables["perturbagens_norm"]),
        "trajectories.csv": _csv(TRAJECTORY_COLUMNS, tables["trajectories"]),
        "cluster_labels.json": json.dumps(cluster_labels(), indent=1, ensure_ascii=False) + "\n",
        "hgnc.txt": hgnc(quirks),
    }


def main() -> None:
    for name, text in render().items():
        (HERE / name).write_text(text, encoding="utf-8")
        print(f"wrote {HERE / name}")


if __name__ == "__main__":
    main()
