"""Compare a benchmark run on the shipped questions with a run on the premises-hidden copies.

    uv run python scripts/premise_ablation.py <out_dir> <full_results_dir> <hidden_results_dir> \
        <hidden_dataset> [--flags <json>]

The two results dirs are `scripts/bench_report.py` outputs (their responses.jsonl). `<hidden_dataset>` is
the `scripts/hide_premises.py` output (its rubrics give the core spec and the criteria). `--flags` names a
JSON file mapping task id to a reviewer's reading of the hidden copy (`well_posed`, `visible`,
`core_readable`). `--label <words>` names the variant in comparison.md where it is not the one-line set
(for example `--label "definitions only"` for a `scripts/keep_definitions.py` dataset). Writes into <out_dir>:
    comparison.json   every number below, for the results page
    comparison.md     per model, per family, per question, by criterion kind, and the outcome shifts

"Core right" is `s_core >= 0.9`, the pass rule's core condition. A trial is "readable" when the model
returned an answer the grader could parse (not refused, not cut off at the output cap, not malformed).
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean, median

from p2c_task_re.gates.difficulty import _background

CONTROLS = ("oracle", "nop")
CORE_BAR = 0.9
REJECTS = re.compile(
    r"\breject|\brules? out|\bexclud|\brather than\b|\bnot because\b|\bargues? against", re.I
)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load(results: Path) -> dict[tuple[str, str], dict]:
    rows = [json.loads(line) for line in (results / "responses.jsonl").read_text("utf-8").splitlines()]
    return {(r["task"], r["model"]): r for r in rows if r["model"] not in CONTROLS}


def outcome(row: dict) -> str:
    """P pass, J core right but rationale under the bar, W core not right, R refused, C cut off,
    M malformed."""
    if row["refusal"]:
        return "R"
    if row["cut_off"]:
        return "C"
    if row["malformed"]:
        return "M"
    if row["passed"]:
        return "P"
    return "J" if (row["s_core"] or 0.0) >= CORE_BAR else "W"


def readable(row: dict) -> bool:
    return outcome(row) in "PJW"


def core_right(row: dict) -> bool:
    return readable(row) and (row["s_core"] or 0.0) >= CORE_BAR


def chance(core: dict, gold: dict) -> float | None:
    """The odds that a blind guess gets the whole core right; None when the core is judged.

    A lower bound for marker panels (a guesser who knows that most markers move one way does better). For
    arm assignments whose gold uses every value at most once, which is what those questions tell the
    solver, the guess is a random matching, not an independent draw per arm."""
    kind = core.get("type")
    if kind == "marker_directions":
        return (1 / len(core["classes"])) ** len(core["markers"])
    if kind == "arm_enum":
        used = list((gold.get("answer") or {}).get("arms", {}).values())
        if used and len(set(used)) == len(used):
            return 1 / math.perm(len(core["values"]), len(core["arms"]))
        return (1 / len(core["values"])) ** len(core["arms"])
    if kind == "choice":
        return 1 / len(core["options"])
    return None


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def kept_share(background: str, setup: str, run: int = 5) -> float:
    """The share of the shipped Background's words that the hidden copy still shows word for word:
    words lying in a run of `run` or more consecutive words that also occurs in the setup line."""
    bg, kept = words(background), words(setup)
    grams = {tuple(kept[i : i + run]) for i in range(len(kept) - run + 1)}
    covered = [False] * len(bg)
    for i in range(len(bg) - run + 1):
        if tuple(bg[i : i + run]) in grams:
            covered[i : i + run] = [True] * run
    return sum(covered) / len(bg) if bg else 0.0


def rate(hits: int, n: int) -> float | None:
    return hits / n if n else None


def pct(value: float | None) -> str:
    return "–" if value is None else f"{100 * value:.0f}%"


def main(argv: list[str]) -> None:
    flags = {}
    if "--flags" in argv:
        at = argv.index("--flags")
        flags = read_json(Path(argv[at + 1]))
        argv = argv[:at] + argv[at + 2 :]
    variant = None
    if "--label" in argv:
        at = argv.index("--label")
        variant = argv[at + 1]
        argv = argv[:at] + argv[at + 2 :]
    out, full_dir, hidden_dir, dataset = (Path(a) for a in argv[:4])
    out.mkdir(parents=True, exist_ok=True)
    full, hidden = load(full_dir), load(hidden_dir)
    if set(full) != set(hidden):
        raise SystemExit(f"the two runs do not cover the same trials: {sorted(set(full) ^ set(hidden))[:5]}")
    rubrics = {p.parts[-3]: read_json(p) for p in dataset.glob("*/tests/rubric.json")}
    golds = {p.parts[-3]: read_json(p) for p in dataset.glob("*/tests/gold.json")}
    kept = {}
    for entry in read_json(dataset / "manifest.json"):
        shipped = _background((Path(entry["task"]) / "instruction.md").read_text(encoding="utf-8"))
        shown_now = entry.get("setup")  # the one-line set records its line; other variants are read back
        if shown_now is None:
            copy = (dataset / entry["task_id"] / "instruction.md").read_text(encoding="utf-8")
            shown_now = _background(copy).group("body")
        kept[entry["task_id"]] = kept_share(shipped.group("body"), shown_now)
    tasks = sorted({task for task, _ in full})
    models = list(dict.fromkeys(model for _, model in full))
    family = {
        t: rubrics[t]["family"] + (f" {rubrics[t]['direction']}" if rubrics[t].get("direction") else "")
        for t in tasks
    }

    def side(rows: list[dict]) -> dict:
        ok = [r for r in rows if readable(r)]
        return {
            "n": len(rows),
            "mean": round(fmean(r["s"] for r in rows), 3),
            "passed": sum(bool(r["passed"]) for r in rows),
            "core_right": sum(core_right(r) for r in rows),
            "rationale": round(fmean(r["s_judge"] or 0.0 for r in rows), 3),
            "readable": len(ok),
            "readable_mean": round(fmean(r["s"] for r in ok), 3) if ok else None,
            "readable_rationale": round(fmean(r["s_judge"] or 0.0 for r in ok), 3) if ok else None,
            "counts": dict(Counter(outcome(r) for r in rows)),
            "out_median": round(median(r["output_tokens"] or 0 for r in rows)),
        }

    def paired(keys: list[tuple[str, str]]) -> dict:
        """Core recovery over the trials that are readable in both runs, so that refusals and cut-offs
        on either side do not move the comparison."""
        both = [k for k in keys if readable(full[k]) and readable(hidden[k])]
        return {
            "n": len(both),
            "core_full": sum(core_right(full[k]) for k in both),
            "core_hidden": sum(core_right(hidden[k]) for k in both),
            "pass_full": sum(bool(full[k]["passed"]) for k in both),
            "pass_hidden": sum(bool(hidden[k]["passed"]) for k in both),
        }

    per_model = []
    for m in models:
        keys = [(t, m) for t in tasks]
        per_model.append(
            {
                "id": m,
                "full": side([full[k] for k in keys]),
                "hidden": side([hidden[k] for k in keys]),
                "paired": paired(keys),
            }
        )
    per_model.sort(key=lambda x: -x["hidden"]["mean"])

    per_task = []
    for t in tasks:
        keys = [(t, m) for m in models]
        core = rubrics[t]["core"]
        per_task.append(
            {
                "id": t,
                "family": family[t],
                "core_type": core.get("type"),
                "chance": chance(core, golds[t]),
                "kept": round(kept[t], 3),
                "flags": flags.get(t, {}),
                "full": side([full[k] for k in keys]),
                "hidden": side([hidden[k] for k in keys]),
                "paired": paired(keys),
            }
        )

    def group(label: str, wanted) -> dict:
        keys = [k for k in full if wanted(k[0])]
        n_tasks = len({k[0] for k in keys})
        return {
            "label": label,
            "questions": n_tasks,
            "full": side([full[k] for k in keys]),
            "hidden": side([hidden[k] for k in keys]),
            "paired": paired(keys),
        }

    by_family = [group(f, lambda t, f=f: family[t] == f) for f in sorted(set(family.values()))]
    by_flag = {}
    for field in ("core_readable", "well_posed", "visible"):
        values = sorted({v.get(field) for v in flags.values() if v.get(field)})
        by_flag[field] = [group(v, lambda t, v=v, f=field: flags.get(t, {}).get(f) == v) for v in values]

    # Rubric criteria, over the trials readable in both runs. A criterion is grounded in the paper (an
    # observation the hidden Background used to state) or in a premise; it either carries points or is a
    # zero-point "recognizes that" check.
    kinds: dict[str, dict[str, list[int]]] = {}
    for key in full:
        if not (readable(full[key]) and readable(hidden[key])):
            continue
        spec = {c["id"]: c for c in rubrics[key[0]]["criteria"]}
        for label, rows in (("full", full), ("hidden", hidden)):
            for c in rows[key]["criteria"]:
                d = spec[c["id"]]
                names = ["all"]
                if d.get("core"):
                    names.append("core (judged)")
                else:
                    names.append("points" if d["points"] else "zero-point")
                    source = (d.get("grounding") or {}).get("source") or "none"
                    names.append(f"{'points' if d['points'] else 'zero-point'}, grounded in {source}")
                    if d["points"]:
                        rejects = REJECTS.search(d["text"])
                        kind = "rejects an alternative" if rejects else "positive inference"
                        names.append("points, " + kind)
                for name in names:
                    cell = kinds.setdefault(name, {"full": [0, 0], "hidden": [0, 0]})[label]
                    cell[0] += c["verdict"] == "yes"
                    cell[1] += 1

    shifts = Counter(outcome(full[k]) + outcome(hidden[k]) for k in full)
    total = {
        "full": side(list(full.values())),
        "hidden": side(list(hidden.values())),
        "paired": paired(list(full)),
    }
    data = {
        "models": per_model,
        "questions": per_task,
        "by_family": by_family,
        "by_flag": by_flag,
        "criteria": kinds,
        "shifts": dict(shifts),
        "total": total,
    }
    (out / "comparison.json").write_text(json.dumps(data, indent=1), encoding="utf-8")

    def pair_cells(p: dict) -> list[str]:
        return [
            str(p["n"]),
            f"{p['core_full']} ({pct(rate(p['core_full'], p['n']))})",
            f"{p['core_hidden']} ({pct(rate(p['core_hidden'], p['n']))})",
            f"{p['pass_full']} ({pct(rate(p['pass_full'], p['n']))})",
            f"{p['pass_hidden']} ({pct(rate(p['pass_hidden'], p['n']))})",
        ]

    def unreadable(s: dict) -> str:
        c = s["counts"]
        return "/".join(str(c.get(k, 0)) for k in "RCM")

    md = [
        f"# Premises shown vs hidden: {len(tasks)} questions x {len(models)} models",
        "",
        "`Core right` is `s_core >= 0.9` on a readable answer (in this data always `s_core == 1`). A trial "
        "is readable when it was not refused, cut off at the output cap, or malformed; unreadable trials "
        "score 0 in the all-trial columns. `Paired` columns count only trials readable in both runs, so they "
        "cover a different set of questions for each model. The judge saw the full question, Background "
        "included, in both runs.",
        "",
        "## Whole run",
        "",
        "| | Mean score | Passed | Core right | Mean rationale | Refused / cut off / malformed "
        "| Mean score, readable only | Mean rationale, readable only |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, name in (("full", "Premises shown"), ("hidden", "Premises hidden")):
        s = total[label]
        md.append(
            f"| {name} | {s['mean']:.3f} | {s['passed']}/{s['n']} | {s['core_right']}/{s['n']} "
            f"| {s['rationale']:.2f} | {unreadable(s)} | {s['readable_mean']:.3f} "
            f"| {s['readable_rationale']:.2f} |"
        )
    p = total["paired"]
    md += [
        "",
        f"Paired ({p['n']} trials readable in both runs): core right {p['core_full']} shown, "
        f"{p['core_hidden']} hidden; "
        f"passed {p['pass_full']} shown, {p['pass_hidden']} hidden.",
        "",
        "## Per model",
        "",
        "| Model | Mean shown | Mean hidden | Readable-only mean shown | hidden | Passed shown "
        "| Passed hidden "
        "| Unreadable shown (R/C/M) | Unreadable hidden (R/C/M) | Paired trials | Paired: core right shown "
        "| Paired: core right hidden | Paired: passed shown | Paired: passed hidden "
        "| Median output tokens shown (all trials) | hidden |",
        "|" + "---|" * 16,
    ]
    for m in per_model:
        f, h = m["full"], m["hidden"]
        md.append(
            "| "
            + " | ".join(
                [
                    m["id"],
                    f"{f['mean']:.3f}",
                    f"{h['mean']:.3f}",
                    f"{f['readable_mean']:.3f}",
                    f"{h['readable_mean']:.3f}",
                    str(f["passed"]),
                    str(h["passed"]),
                    unreadable(f),
                    unreadable(h),
                    *pair_cells(m["paired"]),
                    str(f["out_median"]),
                    str(h["out_median"]),
                ]
            )
            + " |"
        )

    def group_table(title: str, groups: list[dict]) -> list[str]:
        lines = [
            title,
            "",
            "| Group | Questions | Paired trials | Core right shown | Core right hidden | Passed shown "
            "| Passed hidden |",
            "|---|---|---|---|---|---|---|",
        ]
        for g in groups:
            cells = [str(g["label"]), str(g["questions"]), *pair_cells(g["paired"])]
            lines.append("| " + " | ".join(cells) + " |")
        return [*lines, ""]

    md += ["", *group_table("## By family", by_family)]
    for field, title in (
        ("core_readable", "## By whether a reviewer could read the core answer off the visible text or ids"),
        ("well_posed", "## By whether the hidden copy is still well-posed"),
        ("visible", "## By how much Background content the hidden copy still shows"),
    ):
        if by_flag.get(field):
            md += group_table(title, by_flag[field])

    md += [
        "## Rubric criteria credited (trials readable in both runs)",
        "",
        "| Criterion kind | Judged | Credited shown | Credited hidden |",
        "|---|---|---|---|",
    ]
    for name in sorted(kinds):
        f, h = kinds[name]["full"], kinds[name]["hidden"]
        md.append(f"| {name} | {f[1]} | {pct(rate(*f))} | {pct(rate(*h))} |")

    md += [
        "",
        "## Outcome shifts (shown -> hidden)",
        "",
        "P pass, J core right with the rationale under the bar, W core not right (s_core < 0.9), R refused, "
        "C cut off, M malformed.",
        "",
        "| Shown \\ Hidden | " + " | ".join("PJWRCM") + " |",
        "|---|" + "---|" * 6,
    ]
    for a in "PJWRCM":
        md.append(f"| {a} | " + " | ".join(str(shifts.get(a + b, 0)) for b in "PJWRCM") + " |")

    flag_columns = [
        (key, title)
        for key, title in (
            ("well_posed", "Well-posed"),
            ("visible", "Visible"),
            ("core_readable", "Core readable"),
        )
        if any(q["flags"].get(key) for q in per_task)
    ]
    md += [
        "",
        f"## Per question (of {len(models)} models, not paired)",
        "",
        "`Background kept` is the share of the shipped Background's words that the hidden copy still shows "
        "word for word (runs of five or more words that recur in the setup line).",
        "",
        "| Question | Family | Blind guess | Background kept | "
        + "".join(f"{title} | " for key, title in flag_columns)
        + "Core right shown | Readable shown | Core right hidden | Readable hidden | Passed shown "
        "| Passed hidden |",
        "|" + "---|" * (10 + len(flag_columns)),
    ]
    for q in sorted(per_task, key=lambda q: (-q["hidden"]["core_right"], q["id"])):
        fl = q["flags"]
        md.append(
            "| "
            + " | ".join(
                [
                    f"`{q['id']}`",
                    q["family"],
                    "judged" if q["chance"] is None else f"{100 * q['chance']:.1f}%",
                    pct(q["kept"]),
                    *(fl.get(key, "") for key, _ in flag_columns),
                    str(q["full"]["core_right"]),
                    str(q["full"]["readable"]),
                    str(q["hidden"]["core_right"]),
                    str(q["hidden"]["readable"]),
                    str(q["full"]["passed"]),
                    str(q["hidden"]["passed"]),
                ]
            )
            + " |"
        )
    text = "\n".join(md) + "\n"
    if variant:  # the same tables for another variant of the hidden copy, named in its own words
        for old, new in (
            ("Premises shown vs hidden", f"Premises shown vs {variant}"),
            ("Premises hidden", variant[0].upper() + variant[1:]),
            ("recur in the setup line", "recur in the variant's Background"),
            ("hidden", variant),
            ("Hidden", variant[0].upper() + variant[1:]),
        ):
            text = text.replace(old, new)
    (out / "comparison.md").write_text(text, encoding="utf-8")
    print(f"{len(full)} trial pairs -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
