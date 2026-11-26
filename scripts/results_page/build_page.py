"""Fill template.html with data.json, examples.json, harbor.json, harness.json, oracle.json and effort.json and the prose built from them.

    uv run python scripts/results_page/build_page.py <folder>

<folder> holds data.json, examples.json, harbor.json, harness.json, oracle.json and effort.json (the build_*.py scripts
beside this one write them); the page is written there too. template.html is read from this script's own folder.

The page has five parts: the first benchmark (premises shown, in-process grader), the definitions-only
benchmark (a Harbor job graded by rewardkit), the same questions with the atlas to query (a second Harbor
job), the same questions through the experiment oracle (a third Harbor job) and the reasoning-effort sweep (definitions-only questions,
in-process grader). The numbers the prose quotes are asserted against the data, those typed into
template.html included, so a rebuild cannot leave a stale figure. Writes m1-benchmark-results.html and two previews (light and dark).
"""

import json
import sys
from pathlib import Path

here = Path(__file__).parent
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else here
data = json.loads((folder / "data.json").read_text())
data.pop("hidden", None)  # an earlier variant of the questions; no longer on the page
EX = json.loads((folder / "examples.json").read_text())
HB = json.loads((folder / "harbor.json").read_text())
HN = json.loads((folder / "harness.json").read_text())
OR = json.loads((folder / "oracle.json").read_text())
PILOT = 2.90
WORDS = {
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
    11: "eleven",
    12: "twelve",
    13: "thirteen",
    15: "fifteen",
    16: "sixteen",
}
ORD = {4: "4th", 14: "14th"}
text = {}

# ---- first part: the figures typed into template.html
first, tot, nq = data["models"], data["totals"], data["questions"]
by_name = {m["name"]: m for m in first}
gpt = [m for m in first if m["name"].startswith("GPT")]
others = [m for m in first if not m["name"].startswith("GPT")]
gaps = {m["name"]: m["crit"]["pos"][0] / m["crit"]["pos"][1] - m["crit"]["rej"][0] / m["crit"]["rej"][1] for m in first}
passes = sorted(q["passed_by"] for q in nq)
(f7,) = [q for q in nq if q["fam"] == "F7"]
tokens = sorted((m["out_median"], m["name"]) for m in first)
assert (len(first), data["n_trials"], data["n_trials"] - tot["P"]) == (17, 595, 115)
assert (tot["P"], tot["J"], tot["W"], tot["R"], tot["M"], tot["C"]) == (480, 80, 10, 12, 9, 4)
assert sum(m["counts"]["J"] for m in gpt) == 45 and max(m["counts"]["W"] for m in first) == 1
assert (min(m["words_median"] for m in gpt), max(m["words_median"] for m in gpt)) == (58, 108)
assert (min(m["words_median"] for m in others), max(m["words_median"] for m in others)) == (95, 213)
assert sorted((q["counts"]["W"], q["fam"]) for q in nq if q["counts"]["W"])[-2:] == [(3, "F5"), (3, "F7")]
assert sum(q["counts"]["W"] > 0 for q in nq) == 5 and by_name["Claude Opus 5.5"]["counts"]["R"] == 12
assert {m["name"]: m["counts"]["M"] for m in first if m["counts"]["M"]} == {
    "Claude Haiku 5.5": 4,
    "Qwen 3.8 27B": 2,
    "GPT-6 Luna": 2,
    "Claude Sonnet 5.5": 1,
}
assert [round(100 * a / b) for a, b in (data["crit_all"]["rej"], data["crit_all"]["pos"])] == [60, 78]
assert min(gaps.values()) > 0
assert set(sorted(gaps, key=gaps.get)[-3:]) == {"GPT-6.2 Astra", "GPT-6.1 Terra", "GPT-6 Luna"}
assert (passes[17], passes.count(17), sum(p <= 12 for p in passes)) == (15, 5, 9)
assert (f7["passed_by"], f7["counts"]["J"]) == (1, 11)
assert tokens[0] == (340, "GPT-6.2 Astra") and tokens[-1] == (14835, "Gemini 4 Carbon")
assert round(tokens[-1][0] / tokens[0][0]) == 44 and first[0]["out_median"] == 831
keep = [i for i, q in enumerate(nq) if q["call"] != "reject"]
mean_kept = {m["id"]: sum(data["cells"][m["id"]][i][1] for i in keep) for m in first}
assert sorted(mean_kept, key=mean_kept.get, reverse=True)[:5] == [m["id"] for m in first[:5]]

# ---- second part: the definitions-only benchmark, a Harbor job graded by rewardkit
hn, hs, cal, B = HB["total"], HB["shown17"], HB["calibration"], HB["build"]
hb_rank = sorted(HB["models"], key=lambda m: -m["now"]["mean"])
hb_by = {m["id"]: m for m in HB["models"]}
shown_rank = {m["id"]: i + 1 for i, m in enumerate(sorted(HB["models"], key=lambda m: -m["shown"]["mean"]))}
now_rank = {m["id"]: i + 1 for i, m in enumerate(hb_rank)}
o55, carbon_hb, neon_hb, luna_hb = (
    hb_by[k] for k in ("claude-opus-5-5", "gemini-4-carbon", "gemini-4-neon", "gpt-6-luna")
)
k31, k3 = hb_by["moonshotai__kimi-k3.1-pro"], hb_by["moonshotai__kimi-k3"]
pack = hb_rank[2:13]
pack_means = [m["now"]["mean"] for m in pack]
hb_se = [m["now"]["se"] for m in HB["models"] if m["id"] != "claude-opus-5-5"]
lead, fin = HB["lead"], HB["finished"]
fin_others = [v for k, v in fin["same"].items() if k != fin["id"]]
hq = HB["questions"]
q_any = sum(q["passed"][1] > 0 for q in hq)
q_top = sorted((q["passed"][1] for q in hq), reverse=True)[:4]
q_high = sum(q["core"][1] >= 13 for q in hq)
q_low = sum(q["core"][1] <= 2 for q in hq)
fams = {f["fam"]: f for f in HB["by_family"]}
cut_hb = sorted(
    ((m["now"]["counts"]["C"], m["name"]) for m in HB["models"] if m["now"]["counts"]["C"]), reverse=True
)
judge_per_trial = HB["spend"]["judge"] / hn["judged"]
core_share = round(100 * hn["core_right"] / hn["judged"])
pass_share = round(100 * hn["passed"] / hn["judged"])


def grid_se(cells):
    out = []
    for row in cells.values():
        v = [c[1] for c in row]
        m = sum(v) / len(v)
        out.append((sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)) ** 0.5)
    return sorted(out)


se_shown = grid_se(HB["cells_shown"])
se_shown_mid = se_shown[len(se_shown) // 2]
se_o55 = o55["now"]["se"]

assert hn["n"] == hs["n"] == 595 and len(HB["models"]) == 17 and HB["errors"] == 0 and HB["retries"] == 1
assert (hs["passed"], hn["passed"], hs["core_right"], hn["core_right"]) == (480, 76, 560, 310)
assert (hn["judged"], hs["readable"], core_share, pass_share) == (507, 570, 61, 15)
assert (
    hn["counts"]["R"] == o55["now"]["counts"]["R"] == 27
    and o55["shown"]["counts"]["R"] == hs["counts"]["R"] == 12
)
assert [m["id"] for m in hb_rank[:2]] == ["claude-opus-5", "qwen__qwen4-max"] and [
    m["id"] for m in hb_rank[-4:]
] == ["gemini-4-neon", "gpt-6-luna", "gemini-4-carbon", "claude-opus-5-5"]
assert [x["id"] for x in lead] == ["claude-opus-5", "qwen__qwen4-max"] and HB["third"] == "gemini-4-argon"
assert all(0 < x["delta"] < x["se"] for x in lead), lead
assert (
    len(pack) == 11
    and max(pack_means) - min(pack_means) < 0.06 < 2 * min(hb_se)
    and min(hb_se) >= 0.05
    and max(hb_se) <= 0.065
)
assert (
    fin["id"] == "gemini-4-carbon"
    and fin["n"] == 9
    and set(fin["core"]) == {15, 16}
    and len(fin_others) == 13
)
assert min(fin_others) < fin["same"][fin["id"]] < max(fin_others)
assert round(fin["same"][fin["id"]], 4) == round(carbon_hb["now"]["judged_mean"], 4)
assert (carbon_hb["now"]["judged"], o55["now"]["judged"], o55["now"]["core_right"], o55["now"]["passed"]) == (
    9,
    8,
    4,
    0,
)
assert (neon_hb["now"]["counts"]["C"], luna_hb["now"]["counts"]["M"], carbon_hb["now"]["counts"]["C"]) == (
    12,
    5,
    26,
)
assert (shown_rank["gemini-4-neon"], now_rank["gemini-4-neon"]) == (4, 14)
assert (shown_rank["claude-opus-5"], shown_rank["qwen__qwen4-max"]) == (1, 2) and all(
    q["passed"][0] > 0 for q in hq
)
assert cal["defs"]["passed"] == [6, 6] and all(
    abs(c["reward"][1] - c["reward"][0] + 0.016) < 0.002 for c in cal.values()
)
assert min(HB["by_family"], key=lambda f: f["core_right"] / f["judged"])["fam"] == "F5"
assert all(m["shown"]["readable"] == 35 == m["now"]["judged"] for m in (k31, k3))
assert hn["counts"]["C"] == 50 and hs["counts"]["C"] == 4 and hn["counts"]["M"] == 11 and len(cut_hb) == 5
assert [n for n, _ in cut_hb[2:]] == [4, 4, 4]
assert (HB["criteria"], HB["split"], HB["zero_weight"], HB["boundary"]) == (3734, 40, 1209, [7, 5, 2])
assert len(set(HB["boundary_models"])) == 7 and HB["judged_core"] == 8
assert q_any == 15 and sum(q_top) == 49 and (q_high, q_low) == (14, 11), (q_any, q_top, q_high, q_low)
assert (
    fams["F5"]["questions"] == 7
    and fams["F5"]["passed"] == 1
    and fams["F7"]["questions"] == 1
    and fams["F7"]["passed"] == 0
)
assert B["clean"] == 19 and B["open"] == 16 and B["well_posed"] == {"yes": 27, "partly": 7, "no": 1}
assert (
    B["undefined_questions"] == 8
    and B["leftover_questions"] == 4
    and round(100 * B["kept_share"]["F2b"]) == 63
)
assert max(B["kept_share"], key=B["kept_share"].get) == "F2b"
assert cal["shown"]["n"] == cal["defs"]["n"] == 35 and HB["minutes"] == 123 and HB["n_concurrent"] == 8
assert abs(HB["spend"]["solver"] + HB["spend"]["judge"] - 117.53) < 0.006
assert se_shown[0] >= 0.01 and se_shown[-1] <= 0.08 and 0.02 <= se_shown_mid <= 0.03 and 0.035 < se_o55 < 0.04
assert len(EX) == 4 and [e["id"] for e in HB["examples"]] == [e["id"] for e in EX]
core_share_shown = round(100 * hs["core_right"] / hs["readable"])
pass_share_shown = round(100 * hs["passed"] / hs["readable"])
assert (core_share_shown, pass_share_shown) == (98, 84) and fams["F2b"]["questions"] == 10
EARLIER_PASSES = HB["earlier_in_process"]["passed"]  # an in-process run of the same models, kept off the page
assert EARLIER_PASSES == 109 and HB["earlier_in_process"]["n"] == 595
calls = {q["id"]: q["call"] for q in data["questions"]}
n_call = {c: sum(v == c for v in calls.values()) for c in ("accept", "reject", "fix", "pending")}
rejected = [q for q in hq if calls[q["id"]] == "reject"]
rej_pass = sum(q["passed"][1] for q in rejected)
rej_with = sum(q["passed"][1] > 0 for q in rejected)
assert n_call == {"accept": 18, "reject": 5, "fix": 5, "pending": 7} and (rej_pass, rej_with) == (37, 3)

text.update(
    {
        "__HB_JUMP__": 'Also on this page: <a href="#hb">the same questions with only their definitions</a>, run as a Harbor '
        f"job and graded by rewardkit ({hn['passed']} of {hn['n']} trials pass, {hn['core_right']} have the core answer "
        'right), <a href="#harness">those questions with the p2c atlas to query</a>, <a href="#oracle">those questions '
        'through the experiment oracle</a>, and <a href="#effort">a reasoning-effort sweep</a> of four OpenAI models on them.',
        "__HB_TITLE__": "With only the definitions, half the core answers are right and one trial in eight passes",
        "__HB_LEDE__": "The second benchmark gives each model the same 35 questions with the Background cut down to "
        "definitions: the experimental system and conditions, the definition of every option, arm and marker, and for "
        "backward questions the outcomes being asked about. The paper's other results, the mechanism and the general facts "
        f"are dropped. The median Background is {B['median_kept']:.0f} words, against {B['median_shipped']:.0f} as shipped; the "
        "Question and the answer format are unchanged. It ran as a Harbor job: <code>harbor run</code> makes the model calls "
        f"and rewardkit grades each answer. Of {hn['n']} trials, {hn['core_right']} have the core answer right and "
        f"{hn['passed']} pass, against {hs['core_right']} and {hs['passed']} for the same 17 models with the premises shown. "
        f"The core answer survives better than the pass: of the {hn['judged']} answers that were graded, {core_share}% "
        f"have the core right and {pass_share}% pass, against {core_share_shown}% and {pass_share_shown}% of the "
        f"{hs['readable']} graded with premises shown. The rationale earns {hn['judged_rationale']:.2f} of its points on "
        f"average, against {hs['rationale']:.2f}; part of that drop is built in, because the rubric still credits results "
        "that this Background no longer states. The two benchmarks were graded by different graders, and rewardkit is the "
        "stricter; a 70-answer check made with an earlier version of the judge prompt puts that difference well below this "
        "gap.",
        "__HB_PAIR_NOTE__": f"Both rows count the same 17 models and {hn['n']} model-and-question pairs. Premises shown is "
        "the first benchmark, graded in process; definitions only is the Harbor run, graded by rewardkit. On 70 answers "
        f"graded both ways rewardkit's mean reward was lower by about 0.02; on the {cal['shown']['n']} with premises shown it "
        f"passed {cal['shown']['passed'][1]} where the in-process grader passed {cal['shown']['passed'][0]}, and on the "
        f"{cal['defs']['n']} with definitions only both passed {cal['defs']['passed'][0]}, with {cal['defs']['flipped']} "
        "trials changing side. The check is small and predates one sentence added to the judge prompt, so it sizes the "
        "graders' part of the difference between the rows only roughly; the caveats below give the one other figure there is. In the Harbor run an answer that the task scored 0 without calling the judge is "
        "refused, cut off or malformed according to the record of its model call; any other answer passed when "
        "<code>passed</code> is 1, has the right answer when <code>core</code> is 0.9 or more, and is wrong below that. The "
        f"rationale figure is the mean over the answers that were graded, {hs['readable']} with premises shown and "
        f"{hn['judged']} with definitions only.",
        "__HB_EX__": "Each card shows the Background a model received in this benchmark. A sentence of the shipped "
        "Background is kept as written, cut down using its own words plus a short fixed list of function words, or "
        "dropped. The Question and the Answer format are unchanged.",
        "__HB_MODEL_TITLE__": "The top of the table is not separated, and the bottom is set by answers that never arrived",
        "__HB_MODEL__": f"Claude Opus 5 ({hb_rank[0]['now']['mean']:.3f}, {hb_rank[0]['now']['passed']} passes) and Qwen 4 Max "
        f"({hb_rank[1]['now']['mean']:.3f}, {hb_rank[1]['now']['passed']} passes) have the two highest mean rewards, as they "
        "have the two highest mean scores with premises shown. Within this run they are "
        f"{lead[0]['delta']:.3f} and {lead[1]['delta']:.3f} ahead of the third model, Gemini 4 Argon, against standard errors of "
        f"{lead[0]['se']:.3f} and {lead[1]['se']:.3f} for those differences taken question by question. The {WORDS[len(pack)]} "
        f"models behind them run from {min(pack_means):.3f} to {max(pack_means):.3f}, a spread of "
        f"{max(pack_means) - min(pack_means):.2f}, under twice the standard error of one model's mean (the standard error is "
        f"about {max(hb_se):.2f}). The order of the top thirteen is not established. The four lowest rows are shaped by "
        f"answers that never reached the judge: {neon_hb['now']['counts']['C']} cut off for Gemini 4 Neon, "
        f"{luna_hb['now']['counts']['M']} malformed for GPT-6 Luna, {carbon_hb['now']['counts']['C']} cut off for Gemini 4 "
        f"Carbon and {o55['now']['counts']['R']} refused for Claude Opus 5.5. Gemini 4 Neon is "
        f"{ORD[shown_rank['gemini-4-neon']]} of 17 with premises shown and {ORD[now_rank['gemini-4-neon']]} here for that "
        f"reason. The {fin['n']} answers Gemini 4 Carbon finished are on questions that {min(fin['core'])} or "
        f"{max(fin['core'])} of the 17 models get right; it scores {carbon_hb['now']['judged_mean']:.3f} there, level with "
        f"the other models on the same nine ({min(fin_others):.2f} to {max(fin_others):.2f} for the {len(fin_others)} that "
        f"answered all nine). The output cap that stopped {hs['counts']['C']} answers with premises shown stops "
        f"{hn['counts']['C']} here.",
        "__HB_MODEL_NOTE__": "Premises-shown figures are the first benchmark's, graded in process; the arrows cross two "
        "graders as well as two versions of the questions. Mean reward counts an answer that could not be graded as 0; the "
        "next column is the mean over the answers that were graded, with their number in brackets, and is not comparable "
        "between models, because each model's graded answers are a different set of questions. Refused, malformed and "
        "cut-off counts are for the definitions-only run. Solver cost is the model's own tokens at list price, thinking "
        "included. Judge cost is Claude Sonnet 5.5 voting three times on every rubric criterion, "
        f"${judge_per_trial:.2f} per graded answer on average.",
        "__HB_Q_TITLE__": f"The passes sit on {q_any} questions, and four of them hold {sum(q_top)} of the {hn['passed']}",
        "__HB_Q__": f"With premises shown every question is passed by at least one of the 17 models. Here "
        f"{35 - q_any} are passed by none, and four questions hold {sum(q_top)} of the {hn['passed']} passes. The core answer "
        f"is close to all or nothing on most questions: on {q_high} at least 13 of the 17 models still have it right, on "
        f"{q_low} at most two do, and the other {35 - q_high - q_low} fall between. The {WORDS[fams['F5']['questions']]} mechanism questions have the lowest share of core answers right: "
        f"{fams['F5']['core_right']} of {fams['F5']['judged']} graded answers have the core right and "
        f"{WORDS[fams['F5']['passed']] if fams['F5']['passed'] > 1 else 'one'} passes. The "
        f"{WORDS[fams['F2b']['questions']]} backward paired-control questions keep the most Background, a median of {round(100 * B['kept_share']['F2b'])}% of its words, because the outcome of every arm "
        f"is the data the question asks about; they hold {fams['F2b']['passed']} of the passes.",
        "__HB_Q_NOTE__": "Counts are of the 17 models. Core right counts a core score of 0.9 or more; an answer that could "
        "not be graded counts as not right. Build checks are clean when neither the mechanical checks nor a second model's "
        "audit and blind reading object to the rebuilt Background. Blind reading is that second model's judgement of the "
        "rebuilt question read on its own. Review call is the review's verdict on the shipped question. The premises-shown "
        "side of each arrow is the first benchmark, graded in process, so the Passed arrow crosses two graders; for the "
        f"{WORDS[HB['judged_core']]} mechanism and discriminating-experiment questions the core is scored by the judge as "
        "well, so there the Core arrow crosses them too.",
        "__HB_KEYS__": "Each trial has a folder under <code>jobs/bench-m1-defs/</code> with the question as sent, the model's "
        "answer with its tokens and cost, five reward keys, and every rubric criterion with the judge's three votes and "
        f"reasoning. All {hn['n']} gradings were recomputed independently from the stored answers and votes, with no "
        "difference. Harbor's viewer reads the folders directly; the command below opens it on this job and the other "
        "jobs beside it, the atlas-harness run included.",
        "__HB_KEYS_NOTE__": "In the viewer, the job's Overview tab has one row per model with the mean of each key: "
        "<code>core</code>, <code>passed</code> and <code>reward</code> show by default and the other two are under Columns. "
        "Rows come unsorted, so click Mean reward to rank them. The jobs list shows "
        f"{o55['now']['mean']:.2f} as this job's result; that is Claude Opus 5.5's mean reward, the first model in the job "
        "file, not the job's. Setting <code>HARBOR_TELEMETRY=0</code> stops Harbor reporting usage to an outside service. "
        f"The means in the table above are over all {hn['n']} trials.",
        "__HB_CAVEATS__": "\n".join(
            "      <li><b>" + head + "</b> " + body + "</li>"
            for head, body in [
                (
                    "Definitions kept is not evidence kept.",
                    "A kept sentence is meant to say what something is, what was done or "
                    "what was measured, not what happened or why. The build's checks still object to a leftover result or "
                    f"mechanism clause in {WORDS[B['leftover_questions']]} questions.",
                ),
                (
                    f"{B['open']} of the 35 rebuilt questions have an open build issue.",
                    f"{WORDS[B['undefined_questions']].capitalize()} use a term that is not defined, such as an abbreviation that is "
                    "never expanded; in all but one the shipped question does not define it either, so the same gap is in the "
                    "first benchmark. Two mechanism questions ask the solver to cite observations that are no longer there. The "
                    f"rest are disputes over one to three sentences. A blind reading rated {B['well_posed']['yes']} questions "
                    f"well-posed, {B['well_posed']['partly']} partly and {B['well_posed']['no']} not.",
                ),
                (
                    "The judge saw the full question.",
                    "The judge reads the shipped Background the solver did not, and the "
                    "rubrics are those of the first benchmark. Criteria that rest on a result from the paper cannot be met from "
                    "this Background unless the model supplies the result from memory.",
                ),
                (
                    "A different grader from the first benchmark's.",
                    "The core of the families with a fixed answer is scored by "
                    "the same code, an unusable answer is still 0, and the pass rule is the same. The judge is the same model at "
                    "the same settings with three votes per criterion, but it is called through rewardkit, with rewardkit's "
                    "message layout, and the in-process grader's extra rules have no counterpart, chiefly that a yes vote had to "
                    "quote evidence that occurs in the answer and that a rationale contradicting its answer lost its credit. Before this run, 70 "
                    f"stored answers were graded both ways, {cal['shown']['n']} with premises shown and {cal['defs']['n']} with "
                    f"definitions only. The graders gave the same verdict on {cal['shown']['share']}% and {cal['defs']['share']}% of "
                    f"criteria, and where they differed rewardkit said no more often ({cal['shown']['stricter']} against "
                    f"{cal['shown']['looser']}, and {cal['defs']['stricter']} against {cal['defs']['looser']}). The mean rationale "
                    f"score went from {cal['shown']['rationale'][0]:.3f} to {cal['shown']['rationale'][1]:.3f} and from "
                    f"{cal['defs']['rationale'][0]:.3f} to {cal['defs']['rationale'][1]:.3f}; passes went from "
                    f"{cal['shown']['passed'][0]} to {cal['shown']['passed'][1]} and from {cal['defs']['passed'][0]} to "
                    f"{cal['defs']['passed'][1]}, with {cal['shown']['flipped']} and {cal['defs']['flipped']} trials changing side. "
                    "The judge prompt of this run has one sentence more than the one measured (a quote that is only about the "
                    "same topic does not count), and the comparison has not been repeated with it. One other figure bears on "
                    "the size of the difference: an earlier set of answers from the same 17 models to these questions, graded in "
                    f"process and not shown on this page, had {EARLIER_PASSES} passes where this run has {hn['passed']}. Those are "
                    "different answers, so how much of that is the grader is not known, and regrading them with rewardkit was "
                    "started and not finished. A mean reward here is not on the same scale as a mean score in the first "
                    "benchmark or the effort sweep.",
                ),
                (
                    "Claude Opus 5.5's row measures refusals.",
                    f"Its provider refused {o55['now']['counts']['R']} of its 35 "
                    f"answers here, against {o55['shown']['counts']['R']} with premises shown. Its {o55['now']['judged']} graded "
                    f"answers have a mean reward of {o55['now']['judged_mean']:.3f}, {WORDS[o55['now']['core_right']]} with the core "
                    "right and none passing.",
                ),
                (
                    "Cut-offs and malformed answers are zeros.",
                    f"{hn['counts']['C']} answers stopped at the 32,000-token output "
                    f"cap, all with nothing written: {cut_hb[0][1]} {cut_hb[0][0]}, {cut_hb[1][1]} {cut_hb[1][0]}, and 4 each for "
                    + ", ".join(sorted(n for _, n in cut_hb[2:])[:-1])
                    + f" and {sorted(n for _, n in cut_hb[2:])[-1]}. "
                    f"{hn['counts']['M']} more answers are not strict JSON and score 0 under the rule the first benchmark used; "
                    f"{luna_hb['now']['counts']['M']} of them are GPT-6 Luna's, each a complete answer followed by one stray closing "
                    "brace.",
                ),
                (
                    "Split votes alone can move a model's pass count by one.",
                    f"The judge's three votes split two to one on "
                    f"{HB['split']} of {HB['criteria']:,} criteria. For {WORDS[HB['boundary'][0]]} of them the other outcome would "
                    f"change the trial's pass flag: {WORDS[HB['boundary'][1]]} fails would pass and {WORDS[HB['boundary'][2]]} passes "
                    f"would fail. The {WORDS[HB['boundary'][0]]} trials are in {WORDS[len(set(HB['boundary_models']))]} different "
                    f"models, so on this count the job's {hn['passed']} passes could be anywhere from "
                    f"{hn['passed'] - HB['boundary'][2]} to {hn['passed'] + HB['boundary'][1]}.",
                ),
                (
                    "A third of the judging moves no score.",
                    f"{HB['zero_weight']:,} of the {HB['criteria']:,} judged criteria "
                    "carry no points in their rubric. They are judged and shown beside the others, and take about a third of the "
                    f"${HB['spend']['judge']:.2f} of judge spend.",
                ),
            ]
        ),
    }
)

# ---- fourth part: the effort sweep (in-process grader)
EF = json.loads((folder / "effort.json").read_text())
EP = {p["effort"]: p for p in EF["pooled"]}
EM = {m["id"]: {p["effort"]: p for p in m["points"]} for m in EF["models"]}
EV = {m["id"]: m["vs_low"] for m in EF["models"]}
astra, sol, terra, luna = (EM[k] for k in ("gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"))
LV = EF["levels"]
NT = EF["n_trials"]
e_ratio = EP["max"]["cost"] / EP["low"]["cost"]
e_pv = {lv: EF["pooled_vs_low"][lv]["mean"] for lv in LV[1:]}
e_d = e_pv["max"]
e_core = [EP[lv]["core_right"] for lv in LV]
e_pass = [EP[lv]["passed"] for lv in LV]
e_rat = [EP[lv]["rationale"] for lv in LV]
e_means = {mid: [pts[lv]["mean"] for lv in LV] for mid, pts in EM.items()}
e_cmp = [(m["name"], lv, d["mean"]) for m in EF["models"] for lv, d in m["vs_low"].items()]
e_sig = [(n, lv) for n, lv, d in e_cmp if d["lo"] > 0 or d["hi"] < 0]
e_sig_all = [(n, lv) for n, lv, d in e_cmp if d["lo_all"] > 0 or d["hi_all"] < 0]
e_se = [p["se"] for m in EF["models"] for p in m["points"]]
e_sed = [d["se"] for _, _, d in e_cmp]
e_sed_pool = [d["se"] for d in e_pv.values()]
e_cut = [
    (m["name"], p["effort"], p["counts"]["C"]) for m in EF["models"] for p in m["points"] if p["counts"]["C"]
]
e_mal = {
    m["name"]: [p["counts"]["M"] for p in m["points"]]
    for m in EF["models"]
    if any(p["counts"]["M"] for p in m["points"])
}
e_one = [p["judge_one_pass"] for m in EF["models"] for p in m["points"]]
e_spent = [p["judge_usd"] for m in EF["models"] for p in m["points"]]
e_shown = [m["shown"]["passed"] for m in HB["models"] if m["id"] in EM]
e_luna_len = [luna[lv]["mean_lenient"] for lv in LV]
e_vm = [d["mean"]["delta"] for d in EF["pooled_vs_medium"].values()]
e_hi_max = [EV[m]["max"]["mean"]["hi"] for m in EM]
assert all(d["mean"]["lo"] < 0 < d["mean"]["hi"] for d in EF["pooled_vs_medium"].values()) and len(e_vm) == 3
assert (
    sorted(e_sed)[0] < 0.01
    and e_cmp[0][:2] == ("GPT-6.2 Astra", "medium")
    and e_cmp[0][2]["se"] == min(e_sed)
)
assert all(
    a["out_median"] < b["out_median"]
    for m in EF["models"]
    for a, b in zip(m["points"], m["points"][1:], strict=False)
)
e_luna_d = EV["gpt-6-luna"]["max"]["mean_lenient"]
e_mal_n = sum(sum(v) for v in e_mal.values())
e_mal_right = sum(p["mal_core_right"] for m in EF["models"] for p in m["points"])
e_mal_judged = sum(p["mal_core_judged"] for m in EF["models"] for p in m["points"])
e_same = [m for m in EF["models"] if m["id"] == "gpt-6.1-terra"][0]["same_questions"]["max"]
GH, TO, SV = EF["grading"], EF["turnover"], EF["split_votes"]


def sgn(v: float) -> str:
    return ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):.3f}"


assert (
    EF["new_trials"] == 595
    and NT == 140
    and EF["comparisons"] == 16
    and all(p["n"] == 35 for m in EF["models"] for p in m["points"])
)
assert e_pass == [14, 14, 15, 14, 13] and round(e_ratio) == 38, (e_pass, e_ratio)
assert (
    min(e_core) == e_core[0]
    and max(e_core) == e_core[-1]
    and EP["low"]["mean"] == min(EP[lv]["mean"] for lv in LV)
)
assert all(d["delta"] > 0 for d in e_pv.values()) and [lv for lv, d in e_pv.items() if d["lo"] > 0] == [
    "medium"
]
assert all(d["lo_all"] < 0 < d["hi_all"] for d in e_pv.values()) and e_d["lo"] < 0 < e_d["hi"]
assert e_sig == [("GPT-6.1 Terra", "high"), ("GPT-6 Luna", "max")] and not e_sig_all, (e_sig, e_sig_all)
assert e_cut == [("GPT-6.1 Terra", "max", 4)] and not any(
    p["counts"]["R"] for m in EF["models"] for p in m["points"]
)
assert max(e_means["gpt-6.2-astra"]) == astra["low"]["mean"]
assert all(
    min(e_means[k]) == EM[k]["low"]["mean"] and max(e_means[k]) == EM[k]["high"]["mean"]
    for k in ("gpt-6.2-sol", "gpt-6.1-terra")
)
assert (
    max(e_means["gpt-6-luna"]) == luna["max"]["mean"] and min(e_means["gpt-6-luna"]) == luna["high"]["mean"]
)
assert e_mal == {"GPT-6.1 Terra": [1, 0, 0, 0, 0], "GPT-6 Luna": [6, 1, 4, 3, 0]} and (
    e_mal_n,
    e_mal_right,
    e_mal_judged,
) == (15, 9, 1)
assert min(e_luna_len) == e_luna_len[0] and max(e_luna_len) == e_luna_len[-1] and 0 < e_luna_d["lo"] < 0.01, (
    e_luna_d
)
assert min(e_se) >= 0.05 and max(e_se) <= 0.06 and min(e_one) >= 4 and max(e_one) < 5 < max(e_spent), (
    e_se,
    e_one,
)
assert (
    e_same["n"] == 31
    and e_same["means"]["max"] == terra["max"]["mean_readable"]
    and e_same["means"]["high"] > e_same["means"]["max"]
)
assert (
    GH["fallback_votes_left"] == 0
    and GH["pass_changed"] == 0
    and GH["score_changed"] == 3
    and len(e_shown) == 3
)
assert (TO["every_level"], TO["some_level"], TO["questions_ever_passed"]) == (8, 22, 9), TO
text.update(
    {
        "__EFF_TITLE__": f"Raising reasoning effort from low to max multiplies the solver bill by {e_ratio:.0f} and passes no more "
        "questions",
        "__EFF_LEDE__": "GPT-6.2 Astra, GPT-6.2 Sol, GPT-6.1 Terra and GPT-6 Luna answered the 35 definitions-only questions at "
        "each of the pipeline's five reasoning-effort levels, all of which the API accepts: low, medium, high, xhigh and max. "
        "The questions and the 32,000-token output allowance are those of the definitions-only benchmark above. The grader "
        "is not: the sweep was graded in process, by the grader of the first benchmark, so its mean scores sit beside each "
        "other and not beside the mean rewards above. Across the four models the solver bill "
        f"for the 35 questions rises from ${EP['low']['cost']:.2f} at low to ${EP['max']['cost']:.2f} at max. Passes are "
        + ", ".join(str(n) for n in e_pass[:-1])
        + f" and {e_pass[-1]} of {NT} from low to max. Core answers right are "
        + ", ".join(str(n) for n in e_core[:-1])
        + f" and {e_core[-1]}, and the mean score is "
        + ", ".join(f"{EP[lv]['mean']:.3f}" for lv in LV[:-1])
        + f" and {EP['max']['mean']:.3f}. Low is the lowest of the five "
        f"on both. Every level above it scores a little higher, by {sgn(min(d['delta'] for d in e_pv.values()))} to "
        f"{sgn(max(d['delta'] for d in e_pv.values()))}; only the step from low to medium has a 95% interval that excludes zero "
        f"({sgn(e_pv['medium']['delta'])}, {sgn(e_pv['medium']['lo'])} to {sgn(e_pv['medium']['hi'])}), and it does not once "
        f"the interval is widened for the comparisons made. From low to max the difference is {sgn(e_d['delta'])} "
        f"({sgn(e_d['lo'])} to {sgn(e_d['hi'])}). Against medium the higher levels differ by {sgn(min(e_vm))} to "
        f"{sgn(max(e_vm))}, each with an interval spanning zero: no further gain is detectable past medium, though one "
        f"smaller than about {2 * max(d['mean']['se'] for d in EF['pooled_vs_medium'].values()):.2f} would not show. The rationale "
        "score of readable "
        f"answers stays between {min(e_rat):.2f} and {max(e_rat):.2f} at every level. These "
        "questions withhold the evidence a passing rationale has to cite, and thinking longer does not supply it.",
        "__EFF_CHART_NOTE__": "One point per model and level: 35 questions, one trial each. Points are joined in order of "
        "effort, low to max. Cost is the solver's own tokens at list price, thinking included, summed over the 35 questions; "
        f"one grading of a point costs ${min(e_one):.2f} to ${max(e_one):.2f} whatever the level. The cost axis is logarithmic "
        "because list prices differ 80-fold between the cheapest and the dearest of the four models. The bar at the right spans "
        f"one standard error either side of a single point, about ±{max(e_se):.2f} on the mean score. Levels of one model are "
        f"compared on the same 35 questions, so a step from low has a standard error of {sorted(e_sed)[1]:.2f} to "
        f"{max(e_sed):.2f} ({min(e_sed):.2f} for GPT-6.2 Astra's step to medium), against about 0.08 for the difference "
        "between two unrelated points. The switch changes the vertical axis to the "
        "share of core answers right or the share passed. GPT-6.2 Sol is drawn in a neutral grey because no fourth hue stays "
        "distinguishable from the other three for colour-blind readers in both light and dark mode.",
        "__EFF_TABLE_TITLE__": "Model by model, no gain from more effort holds up",
        "__EFF_TABLE__": f"GPT-6.2 Astra shows no gain: its mean score is highest at low ({astra['low']['mean']:.3f}) and stays "
        f"between {min(e_means['gpt-6.2-astra']):.3f} and {max(e_means['gpt-6.2-astra']):.3f} while its median answer grows "
        f"from {astra['low']['out_median']:,} to {astra['max']['out_median']:,} output tokens and its bill from "
        f"${astra['low']['cost']:.2f} to ${astra['max']['cost']:.2f}. GPT-6.2 Sol and GPT-6.1 Terra have the same shape as each "
        f"other: lowest at low ({sol['low']['mean']:.3f} and {terra['low']['mean']:.3f}), highest at high "
        f"({sol['high']['mean']:.3f} and {terra['high']['mean']:.3f}), and no higher after that. At max GPT-6.1 Terra ran out of "
        f"output allowance on {terra['max']['counts']['C']} questions, the only cut-offs in the sweep. GPT-6 Luna's means run "
        + ", ".join(f"{v:.3f}" for v in e_means["gpt-6-luna"])
        + ", but about half of that zigzag is formatting. "
        f"{WORDS[e_mal_n].capitalize()} answers in the sweep were scored zero as malformed, "
        f"{sum(e_mal['GPT-6 Luna'])} of them GPT-6 Luna's ("
        + ", ".join(str(n) for n in e_mal["GPT-6 Luna"])
        + " from low to "
        "max), and every one is a complete answer followed by a single stray closing brace. Read without the brace, "
        f"{e_mal_n - e_mal_judged} of the {e_mal_n} have a core that can be checked without the judge "
        f"({sum(e_mal['GPT-6 Luna']) - e_mal_judged} of GPT-6 Luna's and GPT-6.1 Terra's one); {e_mal_right} of them, all GPT-6 "
        "Luna's, have it right, and crediting the stray-brace answers their core alone puts GPT-6 Luna at "
        + ", ".join(f"{v:.3f}" for v in e_luna_len)
        + f". Of the "
        f"{WORDS[EF['comparisons']]} comparisons against low, two have a 95% interval that narrowly excludes zero: GPT-6.1 Terra "
        f"at high ({sgn(EV['gpt-6.1-terra']['high']['mean']['delta'])}) and GPT-6 Luna at max "
        f"({sgn(EV['gpt-6-luna']['max']['mean']['delta'])}). Neither survives widening the interval for "
        f"{WORDS[EF['comparisons']]} comparisons, and GPT-6 Luna's falls to {sgn(e_luna_d['delta'])} ({sgn(e_luna_d['lo'])} to "
        f"{sgn(e_luna_d['hi'])}) once its stray-brace answers are read.",
        "__EFF_TABLE_NOTE__": "Mean score against low is the mean difference over the same 35 questions, with a 95% "
        "interval from resampling the questions 10,000 times. Core right counts readable answers with the core answer right; "
        "malformed and cut-off answers score zero. Output tokens include thinking. Seconds are wall-clock per answer: the "
        "levels ran side by side and some calls stalled for minutes, so compare medians loosely.",
        "__EFF_CAVEATS__": "\n".join(
            "      <li><b>" + head + "</b> " + body + "</li>"
            for head, body in [
                (
                    "One trial per question.",
                    "Each point is 35 trials, and levels are compared question by question. For one "
                    f"model a difference from low has to be about {2 * sorted(e_sed)[1]:.2f} to {2 * max(e_sed):.2f} before its 95% "
                    f"interval excludes zero ({2 * min(e_sed):.2f} for GPT-6.2 Astra's step from low to medium, where the answers "
                    f"barely change), and about {2 * min(e_sed_pool):.2f} to {2 * max(e_sed_pool):.2f} for the four models "
                    f"together. From low to max the sweep rules out gains above about {e_d['hi']:.2f} for the four models together "
                    f"({min(e_hi_max):.2f} to {-(-max(e_hi_max) * 100 // 1) / 100:.2f} for one model) and cannot speak to smaller ones. More trials per "
                    "question should narrow that.",
                ),
                (
                    "The same number of passes is not the same passes.",
                    f"Of the {NT} model-and-question pairs, "
                    f"{TO['some_level']} pass at one level or more, all on {WORDS[TO['questions_ever_passed']]} of the 35 questions, "
                    f"and only {TO['every_level']} of the {TO['some_level']} pass at all five levels. The pass counts rest on those "
                    f"{WORDS[TO['questions_ever_passed']]} questions.",
                ),
                (
                    "A malformed answer here is a stray brace.",
                    f"All {e_mal_n} malformed answers are a complete answer object "
                    "with one extra closing brace, which the grader's strict parser rejects. The scores on this page keep them as "
                    "zeros, as both benchmarks do. The figures with those answers read count their core only, so they are a "
                    "lower bound; grading them fully would take new judge calls and a change to the grader.",
                ),
                (
                    "High is not always from the sweep.",
                    "For the three models that are also in the benchmarks above, the high "
                    "points are their trials from an in-process run of the 17 models on the definitions-only questions, made the "
                    "same day with the same settings and judge; that run is not shown on this page. Their other four levels ran "
                    "about four hours later. GPT-6.2 Sol was added after that and all five of its levels, high included, ran "
                    "together about an hour later still.",
                ),
                (
                    "These are not the Harbor run's answers or its grader.",
                    "The sweep has its own answers and the in-process "
                    "grader, so a model's row at high here does not repeat its row in the definitions-only table above: GPT-6.1 "
                    f"Terra has a mean score of {terra['high']['mean']:.3f} here and a mean reward of {hb_by['gpt-6.1-terra']['now']['mean']:.3f} "
                    "there. On the same answers rewardkit credits a little less of the reasoning than the in-process grader. "
                    "Compare levels within the sweep.",
                ),
                (
                    "Cut-offs count as zeros.",
                    f"GPT-6.1 Terra at max spent the whole 32,000-token allowance on "
                    f"{terra['max']['counts']['C']} questions and returned nothing; its median answer at max used "
                    f"{terra['max']['out_median']:,} tokens. Over the {e_same['n']} answers it finished its mean score is "
                    f"{e_same['means']['max']:.3f}, against {terra['max']['mean']:.3f} with the zeros. On those same "
                    f"{e_same['n']} questions it scored {e_same['means']['high']:.3f} at high and {e_same['means']['xhigh']:.3f} "
                    "at xhigh, so the cut-offs do not hide a gain at max. The cap was left where every other run had it.",
                ),
                (
                    "Grading took repeat passes.",
                    "While several levels ran at once, judge calls timed out: "
                    f"{GH['ungraded_first_pass']} trials were left ungraded and {GH['fallback_first_pass']} more had a vote from the "
                    f"fallback judge. All {GH['ungraded_first_pass'] + GH['fallback_first_pass']} were graded again by the primary "
                    f"judge, {GH['graded_twice_more']} of them twice, and every trial now carries primary-judge votes only. No "
                    f"answer was generated again. Of the {GH['compared']} trials with an earlier fallback-assisted grading to "
                    f"compare (the {GH['fallback_first_pass']}, and {GH['compared'] - GH['fallback_first_pass']} of the ungraded ones "
                    f"whose second grading also used the fallback judge), {WORDS[GH['score_changed']]} changed score and none changed between pass and fail. In the gradings "
                    f"kept, the judge's three votes disagreed on {SV['split']} of {SV['criteria']:,} criteria.",
                ),
                (
                    "This is the version where effort has least to work with.",
                    "The definitions-only questions hide the "
                    "premises, and the rubric still asks for them. The sweep was not run on the premises-shown questions, where "
                    f"the three models that are in the first benchmark pass {min(e_shown)} to {max(e_shown)} of 35 at high, so it says "
                    "nothing about effort there.",
                ),
                (
                    "Effort is a request, not a budget.",
                    "The level is the API's reasoning-effort setting; a probe of every "
                    "model and level, kept with the results, shows the API accepting each one and reporting it back. What a model "
                    f"spends at a level is its own choice: at max the median answer used {astra['max']['out_median']:,}, "
                    f"{sol['max']['out_median']:,}, {terra['max']['out_median']:,} and {luna['max']['out_median']:,} output tokens "
                    "for Astra, Sol, Terra and Luna. Median output tokens rise at every step for every model.",
                ),
                (
                    "Which models.",
                    "GPT-6 Luna is the Luna model already in the benchmark; the account also lists "
                    "<code>gpt-5.6-luna</code>, which was not run. GPT-6.2 Sol is not in the 17-model runs, which have GPT-6.1 Sol.",
                ),
            ]
        ),
    }
)

# ---- third part: the definitions-only questions with the atlas to query
ha, hi, ho = HN["all"], HN["inside"], HN["outside"]
signed = lambda v, d=3: f"{v:+.{d}f}".replace("-", "\u2212")  # noqa: E731
span = lambda c: (  # noqa: E731
    f"change {signed(c['harness'] - c['single'])}, 95% interval {signed(c['interval'][0])} to {signed(c['interval'][1])}"
)
assert (ha["n"], hi["n"], ho["n"], sum(HN["in_atlas"])) == (595, 102, 493, 6)
assert [round(x, 3) for c in (ha, hi, ho) for x in (c["single"], c["harness"])] == [
    *(0.365, 0.409),
    *(0.326, 0.598),
    *(0.373, 0.370),
]
assert ha["interval"][0] < 0 < ha["interval"][1] and hi["interval"][0] > 0 and ho["interval"][0] < 0 < ho["interval"][1]
assert (HN["counts"]["M"], HN["single_counts"]["M"], HN["counts"]["C"], HN["single_counts"]["C"]) == (56, 11, 22, 50)
assert HN["own_shown"] == 95 and HN["counts"]["R"] == 24
assert (HN["outside_counts"]["M"], HN["outside_single"]["M"]) == (49, 11)
assert sorted(d > 0 for d in HN["inside_by_question"]) == [False] + [True] * 5
assert (round(HN["actions"], 1), round(HN["reveals"], 1)) == (11.0, 6.9)
assert (HN["solver"], HN["judge"], round(HN["solver"] + HN["judge"], 2)) == (90.47, 79.84, 170.31)
text.update(
    {
        "__HN_TITLE__": "With the atlas to query, the gain is on the six questions whose paper is in it",
        "__HN_LEDE__": "The same 35 definitions-only questions, 17 models, reasoning level, 32,000-token cap and grader as the "
        "Harbor run above. Here a model may first query the p2c atlas, 44,523 perturbation records from preprints, through "
        "eight read-only actions: at most 20 charged actions and 15 revealed outcomes per question. No record is hidden, so a "
        f"model can find the paper a question was built from. Mean reward goes from {ha['single']:.3f} to {ha['harness']:.3f} "
        f"({span(ha)}). On the six questions whose paper is in the atlas it goes from {hi['single']:.3f} to "
        f"{hi['harness']:.3f} ({span(hi)}; five rise and one falls), and an outcome of that paper was shown in {HN['own_shown']} of their "
        f"{hi['n']} trials. On the other 29 it goes from {ho['single']:.3f} to {ho['harness']:.3f} ({span(ho)}).",
        "__HN_NOTE__": "Change compares each square with the same model's single-shot answer to the same question, in the "
        "definitions-only run above. Intervals resample whole papers; the six questions come from five papers, so theirs is "
        f"rough. A malformed answer counts as zero, and there are {HN['counts']['M']} of them against "
        f"{HN['single_counts']['M']} single-shot ({HN['outside_counts']['M']} against {HN['outside_single']['M']} on the 29): with the tools on, models more often write a sentence before the JSON or "
        f"an extra brace after it. Cut-off answers fall from {HN['single_counts']['C']} to {HN['counts']['C']}; the output "
        "cap applies to each model call. Models used "
        f"{HN['actions']:.1f} actions and {HN['reveals']:.1f} reveals per question on average. One trial per square.",
    }
)

# ---- fourth part: the definitions-only questions through the experiment oracle
osa, osi, oso = OR["vs_single"]["all"], OR["vs_single"]["inside"], OR["vs_single"]["outside"]
oao, oai = OR["vs_atlas"]["outside"], OR["vs_atlas"]["inside"]
ogs, oga = OR["graded_vs_single"], OR["graded_vs_atlas"]
ospan = lambda c: (  # noqa: E731
    f"change {signed(c['oracle'] - c['base'])}, 95% interval {signed(c['interval'][0])} to {signed(c['interval'][1])}"
)
assert (osa["n"], osi["n"], oso["n"], oao["n"], sum(OR["in_atlas"])) == (595, 102, 493, 493, 6)
assert OR["in_atlas"] == HN["in_atlas"]
assert [round(x, 3) for c in (osa, osi, oso, oao, oai) for x in (c["base"], c["oracle"])] == [
    *(0.365, 0.405),
    *(0.326, 0.330),
    *(0.373, 0.420),
    *(0.370, 0.420),
    *(0.598, 0.330),
]
assert osa["interval"][0] > 0 and oso["interval"][0] > 0 and oao["interval"][0] > 0
assert osi["interval"][0] < 0 < osi["interval"][1] and oai["interval"][1] < 0
assert (ogs["n"], round(ogs["base"], 3), round(ogs["oracle"], 3)) == (420, 0.435, 0.430)
assert ogs["interval"][0] < 0 < ogs["interval"][1] and oga["interval"][0] < 0 < oga["interval"][1]
assert (oga["n"], round(oga["base"], 3), round(oga["oracle"], 3)) == (402, 0.450, 0.433)
assert OR["counts"] == {"P": 70, "J": 280, "W": 221, "R": 20, "C": 4, "M": 0}
assert OR["base_counts"]["single"] == HB["total"]["counts"] and OR["base_counts"]["atlas"]["M"] == HN["counts"]["M"]
assert (OR["base_counts"]["single"]["C"], OR["base_counts"]["single"]["M"], OR["base_counts"]["single"]["P"]) == (50, 11, 76)
assert OR["sources"] == {"S": 519, "J": 28, "F": 24, "X": 24} and OR["over_cap"] == 2
assert (round(OR["queries"], 1), round(OR["opens"], 2)) == (4.6, 0.15)
assert OR["labels"] == {"close": 719, "related": 3018, "distant": 1238}
assert (OR["solver"], OR["judge"], round(OR["solver"] + OR["judge"], 2)) == (66.94, 93.58, 160.52)
assert (OR["minutes"], OR["n_concurrent"]) == (67, 160)
o_single_core = OR["base_counts"]["single"]["P"] + OR["base_counts"]["single"]["J"]
o_core = OR["counts"]["P"] + OR["counts"]["J"]
assert (o_core, o_single_core) == (350, 310)
o_matches = sum(OR["labels"].values())
text.update(
    {
        "__OR_TITLE__": "Through the oracle more answers arrive, and the answers that arrive score no higher",
        "__OR_LEDE__": "The same 35 definitions-only questions, 17 models, reasoning level, 32,000-token cap and grader as the "
        "Harbor run above. Here a model may describe an experiment to an oracle over the extended p2c atlas and get back the "
        "closest experiments that were really done, at most two and one per paper, each with its outcome and a label saying "
        "how close it is. It has six queries or opens per question and hands its answer in through a tool that checks it "
        "against the answer format. The question's own paper and its companion preprints are hidden on every question, "
        "and an audit would have stopped any trial about to see one of their rows; none was. Mean reward goes from "
        f"{osa['base']:.3f} single-shot to {osa['oracle']:.3f} ({ospan(osa)}). On the 29 questions whose paper the atlas "
        f"harness could not see either, it goes from {oso['base']:.3f} to {oso['oracle']:.3f} ({ospan(oso)}), and from "
        f"{oao['base']:.3f} with the atlas harness ({ospan(oao)}). On the six whose paper the atlas harness could read, the "
        f"oracle hides it and the score stays where single-shot is, {osi['oracle']:.3f} against {osi['base']:.3f}; the "
        f"atlas harness reached {oai['base']:.3f} there. The gain is in answers that arrive: {OR['counts']['C']} are cut off "
        f"and {OR['counts']['M']} malformed, against {OR['base_counts']['single']['C']} and "
        f"{OR['base_counts']['single']['M']} single-shot. Where both runs' answers on the 29 were graded, the oracle scores "
        f"{ogs['oracle']:.3f} against {ogs['base']:.3f} ({ospan(ogs)}).",
        "__OR_BAR_NOTE__": "A bar is one model's mean reward over the chosen questions. Solid plus blue hatch is the oracle "
        "score, with the solid part the other run's score; where the oracle scored lower, solid is the oracle score and "
        "solid plus orange hatch the other run's. The number is the oracle score, with its difference from the other run in "
        "brackets. The second switch picks the run compared with: the single-shot Harbor run or the atlas-harness run, both "
        "above. The scale is the same in every view.",
        "__OR_NOTE__": "Change compares each square with the same model's single-shot answer to the same question. "
        "Intervals resample whole papers. The marked six questions have their paper in the atlas harness's index; the "
        "oracle's index holds the paper of all 35 and hides it on every one. "
        f"{OR['sources']['S']} answers were handed in with the answer tool, {OR['sources']['J']} written as JSON in a reply, "
        f"{OR['sources']['F']} forced when a trial reached the end of its budget, and {OR['sources']['X']} are not an answer "
        f"object, {OR['counts']['R']} of them Claude Opus 5.5's refusals. Core answers right rise from {o_single_core} to "
        f"{o_core} of 595 and passes fall from {OR['base_counts']['single']['P']} to {OR['counts']['P']}. Models asked "
        f"{OR['queries']:.1f} queries and opened {OR['opens']:.2f} experiments per question on average; of the "
        f"{o_matches:,} matches returned, {OR['labels']['close']} were labelled close, {OR['labels']['related']:,} related "
        f"and {OR['labels']['distant']:,} distant. {WORDS[OR['over_cap']].capitalize()} graded answers ran over the "
        "word cap and keep their reward. One trial per square; the run took "
        f"{OR['minutes']} minutes at {OR['n_concurrent']} trials at a time, six trials stopped by a provider's rate limit "
        "having been run again.",
    }
)

# ---- page-wide caveat and footer
e_se_all = [p["se"] for m in EF["models"] for p in m["points"]]
assert min(e_se_all) >= 0.05 and max(e_se_all) <= 0.065
text.update(
    {
        "__SE_CAVEAT__": "With 35 questions the standard error of a model's mean is "
        f"{se_shown[0]:.2f} to {se_shown[-1]:.2f} with premises shown ({se_shown_mid:.2f} for the median model, since most "
        f"scores there sit near the top) and about {max(hb_se):.2f} on the definitions-only questions "
        f"({se_o55:.2f} for Claude Opus 5.5, where most of its scores are zeros), so models within roughly 0.1 of each other "
        "are not separated.",
        "__SET_CAVEAT__": f"Review calls {WORDS[n_call['reject']]} of the 35 reject and {WORDS[n_call['fix']]} fix; "
        f"{WORDS[n_call['pending']]} have not been verified yet. Dropping the rejects leaves the first five places of the "
        f"first benchmark unchanged. In the definitions-only benchmark {rej_pass} of the {hn['passed']} passes are on "
        f"{WORDS[rej_with]} of the rejected questions; without the {WORDS[n_call['reject']]} rejects "
        f"{hn['passed'] - rej_pass} of {17 * (35 - n_call['reject'])} trials pass.",
        "__FOOTER__": "Sources. First benchmark: <code>outputs/review/m1_bench17/responses.jsonl</code> (one line per "
        "trial, with the response as written and per-criterion verdicts); grading by the tasks' own in-process grader, "
        f"three judge samples per criterion; spend ${data['spend'] + PILOT:.2f}. "
        "Definitions-only benchmark: <code>jobs/bench-m1-defs/</code>, with the per-model report and an independent "
        "recomputation of every grading in <code>outputs/review/harbor_native/</code> "
        "(<code>bench_m1_defs_report.md</code>, <code>bench_m1_defs_audit.txt</code>) and the grader notes in "
        f"<code>docs/harbor_native.md</code>; spend ${HB['spend']['solver'] + HB['spend']['judge']:.2f} "
        f"(${HB['spend']['solver']:.2f} of solver calls and ${HB['spend']['judge']:.2f} of judging). Atlas harness: "
        "<code>jobs/p2c-exp-simulation-harness-v1/</code>, with the comparison in "
        "<code>outputs/review/p2c_exp_simulation_harness_v1/</code> and the harness in <code>docs/atlas_harness.md</code>; "
        f"spend ${HN['solver'] + HN['judge']:.2f} (${HN['solver']:.2f} of solver calls and ${HN['judge']:.2f} of judging, "
        "retried attempts not counted). Experiment oracle: <code>jobs/m1-defs-oracle-v1/</code>, with the harness in "
        "<code>docs/exp_oracle.md</code>; "
        f"spend ${OR['solver'] + OR['judge']:.2f} (${OR['solver']:.2f} of solver calls and ${OR['judge']:.2f} of judging, "
        "the one-question canary and rate-limited attempts not counted). Effort sweep: "
        f"<code>outputs/review/m1_bench_defs_effort/</code>; spend ${EF['spend_total']:.2f} for its 595 new trials, repeat "
        "grading passes included.",
    }
)

page = (here / "template.html").read_text()
page = page.replace("/*DATA*/", json.dumps(data, separators=(",", ":")))
page = page.replace("/*EXAMPLES*/", (folder / "examples.json").read_text())
page = page.replace("/*EFFORT*/", (folder / "effort.json").read_text())
page = page.replace("/*HARBOR*/", (folder / "harbor.json").read_text())
page = page.replace("/*HARNESS*/", (folder / "harness.json").read_text())
page = page.replace("/*ORACLE*/", (folder / "oracle.json").read_text())
for key, value in text.items():
    assert key in page, key
    page = page.replace(key, value)
assert "__" not in page.split("<script>")[0].replace("__qwen", ""), "unfilled placeholder"
(folder / "m1-benchmark-results.html").write_text(page)
wrap = (
    '<!doctype html><html{attr}><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,'
    'initial-scale=1"><style>body{{margin:0;font:14px system-ui}}</style></head><body>'
)
(folder / "preview.html").write_text(wrap.format(attr="") + page + "</body></html>")
(folder / "preview_dark.html").write_text(wrap.format(attr=' data-theme="dark"') + page + "</body></html>")
print(len(page), "bytes")
