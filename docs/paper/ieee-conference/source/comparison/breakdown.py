"""Where RepoMind is and is not better than standard RAG (post-hoc, added 1 Jan 2027, see PROTOCOL.md).

Reads the scored answers of the main run and splits the 215 answerable questions in three ways:
questions that begin with "Why" against the rest, question category, and project. It also gives
the difference in precision between the unguarded RepoMind drafts and standard RAG, with the
bootstrap interval of paired_tests.py, which shows how much the retrieval alone contributes.

    python comparison/breakdown.py      (from the source folder; writes comparison/out/breakdown.json)
"""
import json
from collections import defaultdict
from pathlib import Path

from paired_tests import precision_difference

HERE = Path(__file__).resolve().parent
SYSTEMS = ("standard_rag", "repomind_no_guard", "repomind")
load = lambda p: [json.loads(line) for line in p.read_text().splitlines()]

question = {(r["project"], r["id"]): r["question"] for r in load(HERE.parent / "e2e/run2/e2e.jsonl")}
res = defaultdict(dict)
for r in load(HERE / "out/judged.jsonl"):
    if r["type"] == "unanswerable" or r["system"] not in SYSTEMS:
        continue
    shown = bool(r["shown"])
    supported = shown and all(s["primary"] >= 0.5 for s in r["sentences"])
    res[r["system"]][(r["project"], r["id"])] = {
        "supported": supported, "unsupported": shown and not supported, "type": r["type"]}
keys = sorted(res["repomind"])
assert len(keys) == 215 and all(set(res[s]) == set(keys) for s in SYSTEMS)


def group(select):
    chosen = [k for k in keys if select(k)]
    out = {"questions": len(chosen)}
    for s in SYSTEMS:
        sup = sum(res[s][k]["supported"] for k in chosen)
        shown = sup + sum(res[s][k]["unsupported"] for k in chosen)
        out[s] = {"supported": sup, "shown": shown, "precision": sup / shown}
    return out


is_why = lambda k: question[k].strip().lower().startswith("why")
out = {
    "begins_with_why": {"yes": group(is_why), "no": group(lambda k: not is_why(k))},
    "category": {t: group(lambda k: res["repomind"][k]["type"] == t)
                 for t in sorted({v["type"] for v in res["repomind"].values()})},
    "project": {p: group(lambda k: k[0] == p) for p in sorted({k[0] for k in keys})},
    "drafts_minus_standard_rag": precision_difference(res["repomind_no_guard"], res["standard_rag"]),
}
(HERE / "out/breakdown.json").write_text(json.dumps(out, indent=2) + "\n")
for name in ("begins_with_why", "category", "project"):
    for g, v in out[name].items():
        print(f"{name:16s} {g:20s} n={v['questions']:3d} " + "  ".join(
            f"{s} {v[s]['supported']}/{v[s]['shown']}={100 * v[s]['precision']:.1f}%" for s in SYSTEMS))
print("drafts minus standard RAG", out["drafts_minus_standard_rag"])
