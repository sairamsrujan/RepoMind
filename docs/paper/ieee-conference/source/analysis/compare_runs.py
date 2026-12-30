"""Paired comparison of end-to-end run 1 (v1) and run 2 (v2) on the answerable questions.

Exact McNemar (binomial) tests on the questions where the two runs disagree, for:
  verified           - a verified answer was displayed
  verified_correct   - a verified answer judged fully supported was displayed
and an exact sign test on final-context recall@6. Reported for all answerable
questions and for the held-out test questions. Writes analysis/compare_runs.json.
Usage: python3 compare_runs.py <source root>
"""
import json
import math
import sys
from pathlib import Path

root = Path(sys.argv[1])
dev = set(json.loads((root / "ablation/dev_split.json").read_text()))
adj = {1: json.loads((root / "analysis/adjudication.json").read_text()),
       2: json.loads((root / "analysis/adjudication_run2.json").read_text())}
runs = {i: {f"{r['project']}|{r['id']}": r for r in map(json.loads, (root / f"e2e/run{i}/e2e.jsonl").read_text().splitlines())}
        for i in (1, 2)}


def src(x):
    return x.split("#", 1)[0]


def recall(r):
    g = set(map(src, r["gold"]))
    return len(g & set(map(src, r["retrieved"]))) / len(g)


def exact_two_sided(k, n):
    """Two-sided exact binomial p-value for k successes of n at p = 0.5."""
    if n == 0:
        return 1.0
    lo = min(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(lo + 1)) / 2 ** n)


def compare(keys, outcome):
    a = sum(1 for k in keys if outcome(1, k) and not outcome(2, k))   # lost in v2
    b = sum(1 for k in keys if not outcome(1, k) and outcome(2, k))   # gained in v2
    return dict(n=len(keys), v1=sum(outcome(1, k) for k in keys), v2=sum(outcome(2, k) for k in keys),
                only_v1=a, only_v2=b, p_mcnemar_exact=exact_two_sided(a, a + b))


def verified(i, k):
    return runs[i][k]["mode"] == "accepted"


def verified_correct(i, k):
    return verified(i, k) and adj[i].get(k, {}).get("verdict") == "correct"


out = {}
for part in ("all", "test"):
    keys = sorted(k for k, r in runs[1].items() if r["type"] != "unanswerable" and k in runs[2]
                  and (part == "all" or k not in dev))
    d = [recall(runs[2][k]) - recall(runs[1][k]) for k in keys]
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    out[part] = dict(verified=compare(keys, verified), verified_correct=compare(keys, verified_correct),
                     final_recall=dict(v1=sum(recall(runs[1][k]) for k in keys) / len(keys),
                                       v2=sum(recall(runs[2][k]) for k in keys) / len(keys),
                                       gain=pos, loss=neg, p_sign=exact_two_sided(min(pos, neg), pos + neg)))
(root / "analysis/compare_runs.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
