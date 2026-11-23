"""Fill template.html with the sweep data (build_data.py) and the page's prose.

    uv run python scripts/qwen_sweep/build_page.py <data.json> <prose.json> <out.html>

prose.json holds "date", "lede", "findings" and "method" (lists of HTML list items). The facts row and the
table are computed here and in the page from the data.
"""

import json
import sys
from pathlib import Path

FAMNAME = {
    "F1": "Marker direction panel",
    "F2b": "Paired control, backward",
    "F2f": "Paired control, forward",
    "F4": "Inverse inference",
    "F5": "Mechanism",
    "F7": "Discriminating experiment",
}
LABEL = {"single": "Single-shot", "atlas": "Atlas"}


def fam(task: dict) -> str:
    if task["family"] == "F2":
        return "F2b" if task["direction"] == "backward" else "F2f"
    return task["family"]


def main() -> None:
    data = json.loads(Path(sys.argv[1]).read_text())
    prose = json.loads(Path(sys.argv[2]).read_text())
    tasks = [{"id": t["id"], "fam": fam(t)} for t in data["tasks"]]
    rows = []
    for key in data["jobs"]:
        agent, effort = key.split("-")
        rows.append({"key": key, "agent": agent, "effort": effort, "label": f"{LABEL[agent]} · {effort}"})
    # columns: by family, then by the mean over every setting, highest first
    means = []
    for i in range(len(tasks)):
        vals = [j["cells"][i]["mean"] for j in data["jobs"].values() if j["cells"][i]["mean"] is not None]
        means.append(sum(vals) / len(vals) if vals else -1)
    order = sorted(range(len(tasks)), key=lambda i: (list(FAMNAME).index(tasks[i]["fam"]), -means[i]))
    sds = [c["sd"] for j in data["jobs"].values() for c in j["cells"] if c["sd"] is not None]
    graded = sum(j["summary"]["graded"] for j in data["jobs"].values())
    trials = sum(j["summary"]["trials"] for j in data["jobs"].values())
    page = {
        "tasks": tasks,
        "order": order,
        "rows": rows,
        "ks": data["ks"],
        "jobs": data["jobs"],
        "earlier": data["earlier"],
        "famname": FAMNAME,
        "sd_max": max(0.3, round(max(sds), 2)) if sds else 0.3,
        "facts": prose["facts"],
    }
    html = (Path(__file__).parent / "template.html").read_text()
    fills = {
        "__DATE__": prose["date"],
        "__LEDE__": prose["lede"],
        "__FINDINGS__": "\n".join(f"<li>{x}</li>" for x in prose["findings"]),
        "__METHOD__": "\n".join(f"<li>{x}</li>" for x in prose["method"]),
        "__DATA__": json.dumps(page, separators=(",", ":")),
    }
    for k, v in fills.items():
        assert html.count(k) == 1, k
        html = html.replace(k, v)
    Path(sys.argv[3]).write_text(html)
    print(f"{sys.argv[3]}: {len(html):,} bytes, {graded} of {trials} trials graded")


if __name__ == "__main__":
    main()
