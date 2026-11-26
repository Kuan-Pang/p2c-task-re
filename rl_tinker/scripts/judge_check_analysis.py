"""Compare the batched single-sample judge (b1) with the current one (individual, 3 votes, the median
counts) on the same answers, from scripts/regrade.py's results and the stored grades.

    python3 -I scripts/judge_check_analysis.py            # prints the report; no judge or Tinker call

Arms, per answer:
- orig: the stored grade (individual x3), in each answer's grade folder.
- b1: a regrade with the batched single-sample judge
  (outputs/rl/judge_checks/{heldout,step9,train,retest_*}_b1).
- orig2: a second individual x3 grade (retest_*_orig), the current judge's own test-retest.
- ind1 (simulated, free): the stored grade recomputed from one of its 3 votes per criterion, which is what
  samples=1 in individual mode would have given. vote1 vs vote2 is its own test-retest.
"""

from __future__ import annotations

import json
import math
import random
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
J = REPO / "outputs" / "rl" / "judge_checks"
DATASETS = {"heldout": "m1_bench_defs_rewardkit", "train": "m1_atlas_rr106_defs_rewardkit"}
B1_SETS = {
    "heldout_b1": "heldout",
    "step9_b1": "heldout",
    "retest_heldout_b1": "heldout",
    "train_b1": "train",
    "retest_train_b1": "train",
}
ORIG2_SETS = {"retest_heldout_orig": "heldout", "retest_train_orig": "train"}
P2 = "rr106-qwen38-27b-med-lr4.275e-05-r32-g8x8-e2-20261126-0623"


def w_core(kind: str, task: str, cache: dict = {}) -> float:  # noqa: B006
    key = (kind, task)
    if key not in cache:
        text = (REPO / "outputs" / "datasets" / DATASETS[kind] / task / "tests" / "reward.toml").read_text()
        cache[key] = float(re.search(r"core\s*=\s*([0-9.]+)", text).group(1))
    return cache[key]


def load_jsonl(path: Path) -> list[dict]:
    return (
        [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []
    )


def stored(folder: str) -> tuple[dict, dict]:
    v = Path(folder) / "verifier"
    return json.loads((v / "reward.json").read_text()), json.loads((v / "reward-details.json").read_text())


def section_score(criteria: list[dict], pick) -> float | None:
    """A judged section's weighted mean, with each criterion's value from `pick(criterion)`."""
    num = den = 0.0
    for c in criteria:
        w = float(c.get("weight", 1.0))
        num += w * pick(c)
        den += w
    return num / den if den else None


def vote(c: dict, k: int) -> float:
    s = c.get("samples") or [c.get("raw")]
    raw = s[k] if k < len(s) else s[-1]
    return 1.0 if raw in ("yes", 1, 1.0, True) else 0.0


def majority(c: dict) -> float:
    return 1.0 if sum(vote(c, k) for k in range(3)) >= 2 else 0.0


def recompute(kind: str, task: str, rewards: dict, details: dict, pick) -> dict | None:
    """The reward from the stored grade's judged sections, recomputed with `pick`; None for a gated answer
    (scored 0 with no judge call) or one whose judged sections are missing."""
    sections = {k: d for k, d in details.items() if isinstance(d, dict) and d.get("kind") == "llm"}
    if "rationale" not in sections:
        return None
    rationale = section_score(sections["rationale"]["criteria"], pick)
    core = section_score(sections["core"]["criteria"], pick) if "core" in sections else rewards["core"]
    if rationale is None:
        rationale = rewards["rationale"]
    w = w_core(kind, task)
    return {"reward": w * core + (1 - w) * rationale, "rationale": rationale, "core": core}


def pearson(x, y):
    if len(x) < 3 or st.pstdev(x) == 0 or st.pstdev(y) == 0:
        return float("nan")
    return st.correlation(x, y)


def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for m in range(i, j + 1):
                r[order[m]] = (i + j) / 2
            i = j + 1
        return r

    return pearson(ranks(x), ranks(y))


def kappa(a: list[float], b: list[float]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def boot_ci(diffs: list[float], seed=0, n=10000) -> tuple[float, float]:
    rng = random.Random(seed)
    m = sorted(st.mean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return m[int(0.025 * n)], m[int(0.975 * n)]


def compare(name: str, pairs: list[tuple[float, float]]) -> None:
    if not pairs:
        print(f"  {name}: no pairs")
        return
    x, y = [p[0] for p in pairs], [p[1] for p in pairs]
    d = [b - a for a, b in pairs]
    lo, hi = boot_ci(d)
    print(
        f"  {name:44s} n={len(pairs):4d}  pearson {pearson(x, y):.3f}  spearman {spearman(x, y):.3f}  "
        f"mean diff {st.mean(d):+.4f} [{lo:+.4f}, {hi:+.4f}]  MAE {st.mean(abs(v) for v in d):.4f}  "
        f"same {sum(abs(v) < 1e-9 for v in d) / len(d):.0%}  noise SD {st.pstdev(d) / math.sqrt(2):.4f}"
    )


def main() -> None:
    # ---- the pairs: orig vs b1, orig vs orig2
    b1, orig2 = [], []
    for s, kind in B1_SETS.items():
        for r in load_jsonl(J / s / "results.jsonl"):
            b1.append((s, kind, r))
    for s, kind in ORIG2_SETS.items():
        for r in load_jsonl(J / s / "results.jsonl"):
            orig2.append((s, kind, r))
    print(
        f"regrades used: b1 {len(b1)} ({', '.join(f'{s} {sum(x[0] == s for x in b1)}' for s in B1_SETS)}), "
        f"orig2 {len(orig2)}"
    )
    answers = {a["key"]: a for f in J.glob("*_answers.jsonl") for a in load_jsonl(f)}

    def orig_of(r):
        return stored(answers[r["key"]]["folder"])

    gated_b1 = [r for _, _, r in b1 if r["gated"]]
    print(
        f"gated (scored 0 with no judge call) among b1 regrades: {len(gated_b1)}; "
        "they are left in (same in both)"
    )

    print("\n1. Per answer: reward, rationale, judged core (F5/F7)")
    for field in ("reward", "rationale"):
        print(f" {field}:")
        compare("orig vs b1 (all)", [(orig_of(r)[0][field], r[field]) for _, _, r in b1])
        compare(
            "orig vs b1 (held-out)", [(orig_of(r)[0][field], r[field]) for _, k, r in b1 if k == "heldout"]
        )
        compare("orig vs b1 (training)", [(orig_of(r)[0][field], r[field]) for _, k, r in b1 if k == "train"])
        compare(
            "orig vs orig2 (yardstick: current judge again)",
            [(orig_of(r)[0][field], r[field]) for _, _, r in orig2],
        )
        # b1 vs b1: answers graded twice by b1 (heldout/step9 and the retest set)
        by_key = defaultdict(list)
        for _, _, r in b1:
            by_key[r["key"]].append(r[field])
        compare("b1 vs b1 (its own test-retest)", [(v[0], v[1]) for v in by_key.values() if len(v) >= 2])
    judged_core = []
    for _, _, r in b1:
        rew, det = orig_of(r)
        if isinstance(det.get("core"), dict) and det["core"].get("kind") == "llm" and not r["gated"]:
            judged_core.append((rew["core"], r["core"]))
    print(" judged core:")
    compare("orig vs b1", judged_core)

    print("\n2. Per criterion: b1's vote vs the 3-vote majority, and one vote vs another (simulated)")
    a_vals, b_vals, v1, v2 = [], [], [], []
    for _, _, r in b1:
        if r["gated"]:
            continue
        _, det = orig_of(r)
        for section, crit in r["criteria"].items():
            stored_c = {c["name"]: c for c in (det.get(section) or {}).get("criteria") or []}
            for name, value in crit.items():
                if name in stored_c:
                    a_vals.append(majority(stored_c[name]))
                    b_vals.append(value)
    print(
        f"  b1 vs majority:  n={len(a_vals)}  agree "
        f"{sum(x == y for x, y in zip(a_vals, b_vals, strict=True)) / len(a_vals):.3f}"
        f"  kappa {kappa(a_vals, b_vals):.3f}  yes-rate majority {st.mean(a_vals):.3f}"
        f" b1 {st.mean(b_vals):.3f}"
    )
    # every stored grade: one vote vs another, and one vote vs the majority of the other two (not itself)
    folders = []
    for kind, out in (("heldout", f"{P2}-final-k16"), ("heldout", f"{P2}-step9-k16")):
        folders += [
            (kind, x["task"], x["grade_folder"])
            for x in load_jsonl(REPO / "outputs/rl/evals" / out / "rollouts.jsonl")
        ]
    for it in range(27):
        for line in (
            (REPO / "outputs/rl" / P2 / f"iteration_{it:06d}/train_rollout_summaries.jsonl")
            .read_text()
            .splitlines()
        ):
            lg = json.loads(line)["steps"][0]["logs"]
            folders.append(("train", lg["task"], lg["grade_folder"]))
    for _, _, f in folders:
        _, det = stored(f)
        for d in det.values():
            if isinstance(d, dict) and d.get("kind") == "llm":
                for c in d.get("criteria") or []:
                    if len(c.get("samples") or []) == 3:
                        v1.append(vote(c, 0))
                        v2.append(vote(c, 1))
    print(
        f"  vote 1 vs vote 2 (individual, 1 vote each; all stored grades): n={len(v1)}  agree "
        f"{sum(x == y for x, y in zip(v1, v2, strict=True)) / len(v1):.3f}  kappa {kappa(v1, v2):.3f}"
    )

    print("\n3. Simulated samples=1 (individual mode), on every stored grade: one vote vs the 3-vote median")
    sim = {"heldout": [], "train": []}
    retest_sim = {"heldout": [], "train": []}
    for kind, task, f in folders:
        rew, det = stored(f)
        m = recompute(kind, task, rew, det, majority)
        if m is None:
            continue
        assert abs(m["reward"] - rew["reward"]) < 2e-4, (
            f,
            m,
            rew,
        )  # the majority reproduces the stored grade
        one = recompute(kind, task, rew, det, lambda c: vote(c, 0))
        two = recompute(kind, task, rew, det, lambda c: vote(c, 1))
        sim[kind].append((rew["reward"], one["reward"]))
        retest_sim[kind].append((one["reward"], two["reward"]))
    print("  (check: the 3-vote majority reproduces every stored reward)")
    for kind in sim:
        compare(f"orig vs ind1 ({kind})", sim[kind])
        compare(f"ind1 vs ind1 ({kind}, vote 1 vs vote 2)", retest_sim[kind])

    print("\n4. Training signal: within-group advantages (reward minus the group mean)")
    tr = {a["key"]: a for a in load_jsonl(J / "train_answers.jsonl")}
    b1_train = {}
    for _, kind, r in b1:
        if kind == "train" and r["key"] not in b1_train:
            b1_train[r["key"]] = r
    groups = defaultdict(list)
    for key, a in tr.items():
        groups[a["group"]].append(key)
    full = [g for g, keys in groups.items() if all(k in b1_train for k in keys)]
    adv_o, adv_b, constant_flip, sign_agree, sign_n = [], [], 0, 0, 0
    for g in full:
        o = [stored(tr[k]["folder"])[0]["reward"] for k in groups[g]]
        b = [b1_train[k]["reward"] for k in groups[g]]
        mo, mb = st.mean(o), st.mean(b)
        adv_o += [x - mo for x in o]
        adv_b += [x - mb for x in b]
        constant_flip += (max(o) - min(o) < 1e-9) != (max(b) - min(b) < 1e-9)
        for x, y in zip(o, b, strict=True):
            if abs(x - mo) > 1e-9:
                sign_n += 1
                sign_agree += (x - mo > 0) == (y - mb > 0)
    print(f"  complete b1 groups: {len(full)} of {len(groups)} (8 rollouts each)")
    if full:
        print(
            f"  advantage pearson orig vs b1 {pearson(adv_o, adv_b):.3f}, "
            f"spearman {spearman(adv_o, adv_b):.3f}; sign agreement {sign_agree}/{sign_n}; "
            f"groups whose constant/non-constant status changes {constant_flip}"
        )
    # simulated, every training group of run 2 (27 steps x 8 groups)
    so, s1, s2 = [], [], []
    for it in range(27):
        by_group = defaultdict(list)
        for line in (
            (REPO / "outputs/rl" / P2 / f"iteration_{it:06d}/train_rollout_summaries.jsonl")
            .read_text()
            .splitlines()
        ):
            d = json.loads(line)
            lg = d["steps"][0]["logs"]
            by_group[d["group_idx"]].append((lg["task"], lg["grade_folder"]))
        for rows in by_group.values():
            o, a1, a2 = [], [], []
            for task, f in rows:
                rew, det = stored(f)
                one = recompute("train", task, rew, det, lambda c: vote(c, 0))
                two = recompute("train", task, rew, det, lambda c: vote(c, 1))
                o.append(rew["reward"])
                a1.append(one["reward"] if one else rew["reward"])
                a2.append(two["reward"] if two else rew["reward"])
            for src, dst in ((o, so), (a1, s1), (a2, s2)):
                mu = st.mean(src)
                dst += [x - mu for x in src]
    print(
        f"  simulated, all {len(so) // 8} run-2 groups: "
        f"advantage pearson orig vs ind1 {pearson(so, s1):.3f}; "
        f"ind1 vs ind1 (vote 1 vs vote 2) {pearson(s1, s2):.3f}"
    )

    print("\n5. Cost per grade, same answers")
    usd_o, usd_b = [], []
    for _, _, r in b1:
        if r["gated"]:
            continue
        _, det = orig_of(r)
        cost = sum(
            ((d.get("usage") or {}).get("cost_usd") or 0.0) for d in det.values() if isinstance(d, dict)
        )
        usd_o.append(cost)
        usd_b.append(r["judge_usd"])
    print(
        f"  judged answers n={len(usd_o)}: current ${st.mean(usd_o):.4f} per grade, b1 ${st.mean(usd_b):.4f} "
        f"({st.mean(usd_b) / st.mean(usd_o):.1%} of current, {1 - sum(usd_b) / sum(usd_o):.1%} saved)"
    )


if __name__ == "__main__":
    main()
