"""Collect the ablation results used in the paper into ablation/ablation_summary.json.

Inputs (all in ablation/):
  out/candidates_cpu.jsonl      second-stage cache for every question (cache_candidates.py)
  out/guard_rescore_base.jsonl  run-1 drafts re-checked with nli-deberta-v3-base
  out/guard_rescore_large_cpu.jsonl run-1 drafts re-checked with DeBERTa-v3-large (MNLI/FEVER/ANLI/Ling/WANLI), CPU
  adjudication_rescore.json     manual verdicts for drafts first verified by a new guard variant
  dev_split.json                the 50 development questions
Run from the RepoMind root with PYTHONPATH=. (uses query_pipeline.looks_like_declination).
"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

from query_pipeline import looks_like_declination

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
sys.path.insert(0, str(HERE))
import score_retrieval as sr  # noqa: E402

DEV = set(json.loads((HERE / "dev_split.json").read_text()))
ADJ1 = json.loads((SRC / "analysis/adjudication.json").read_text())
ADJR = json.loads((HERE / "adjudication_rescore.json").read_text())


def key(r):
    return f"{r['project']}|{r['id']}"


def lines(path):
    return [json.loads(l) for l in Path(path).read_text().split("\n") if l.strip()]


def paired(a, b, seed=20261218, B=10000):
    """Mean difference b-a with bootstrap CI and exact sign test."""
    d = [y - x for x, y in zip(a, b)]
    rng = random.Random(seed)
    n = len(d)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    m = pos + neg
    p = min(1.0, 2 * sum(math.comb(m, k) for k in range(0, min(pos, neg) + 1)) / 2 ** m) if m else 1.0
    return dict(mean=sum(d) / n, ci=[means[int(0.025 * B)], means[int(0.975 * B) - 1]],
                gain=pos, loss=neg, tie=n - m, p_sign=p)


# ---------------------------------------------------------------- second stage
SECOND = {
    "fused": "Fused top-6 (no second stage)",
    "v1": "Run 1: MMR(0.5, 12) + rerank",
    "mmr07_20": "MMR(0.7, 20) + rerank",
    "rr40": "Rerank fused top-40",
    "v2": "Rerank fused top-20",
}
cands = [r for r in lines(HERE / "out/candidates_cpu.jsonl") if r["gold"]]
second = {"n": {"dev": sum(key(r) in DEV for r in cands), "test": sum(key(r) not in DEV for r in cands),
                "all": len(cands)}}
per_q = {}
for short, name in SECOND.items():
    setting = sr.SETTINGS[name]
    vals = {key(r): sr.metrics(sr.select(r, setting), r["gold"]) for r in cands}
    per_q[short] = vals
    second[short] = {}
    for part in ("dev", "test", "all"):
        ks = [k for k in vals if part == "all" or (k in DEV) == (part == "dev")]
        second[short][part] = {m: sum(vals[k][m] for k in ks) / len(ks) for m in ("recall", "hit", "rr", "ndcg")}
test_keys = sorted(k for k in per_q["v2"] if k not in DEV)
second["v2_vs_v1_test"] = paired([per_q["v1"][k]["recall"] for k in test_keys],
                                 [per_q["v2"][k]["recall"] for k in test_keys])
second["v2_vs_fused_test"] = paired([per_q["fused"][k]["recall"] for k in test_keys],
                                    [per_q["v2"][k]["recall"] for k in test_keys])
allc = {key(r): r for r in lines(HERE / "out/candidates_cpu.jsonl")}
for run, short in (("run1", "v1"), ("run2", "v2")):
    logged = {key(r): r["retrieved"] for r in lines(SRC / f"e2e/{run}/e2e.jsonl")}
    second[f"reproduces_{run}"] = dict(
        same=sum(sr.select(allc[k], sr.SETTINGS[SECOND[short]]) == v for k, v in logged.items() if k in allc),
        n=len(logged))
types = sorted({r["type"] for r in cands})
second["by_type_all"] = {t: {s: sum(per_q[s][key(r)]["recall"] for r in cands if r["type"] == t) /
                             sum(1 for r in cands if r["type"] == t) for s in SECOND} for t in types}

# ---------------------------------------------------------------- guard on fixed drafts
VARIANTS = ["v1", "+canon", "+inherit", "+window", "v2"]


def verdict(k):
    return ADJ1.get(k, {}).get("verdict") or ADJR.get(k, {}).get("verdict")


guard = {}
for model, f in (("base", "guard_rescore_base.jsonl"), ("large", "guard_rescore_large_cpu.jsonl")):
    rows = lines(HERE / "out" / f)
    guard[model] = {"n": len(rows)}
    for v in (VARIANTS if model == "base" else ["v1", "v2"]):
        guard[model][v] = {}
        for part in ("dev", "test", "all"):
            sel = [r for r in rows if part == "all" or (key(r) in DEV) == (part == "dev")]
            ok = [r for r in sel if r[v]["passed"] and not looks_like_declination(r[v]["text"])]
            ans = [r for r in ok if r["type"] != "unanswerable"]
            guard[model][v][part] = dict(
                verified=len(ans), drafts=sum(r["type"] != "unanswerable" for r in sel),
                fictional_verified=len(ok) - len(ans),
                verdicts=dict(Counter(verdict(key(r)) or "unjudged" for r in ans)) if part == "dev" else None)
    guard[model]["v1_reproduces_run1"] = all(r["v1"]["passed"] == (r["v1_mode"] == "accepted") for r in rows) \
        if model == "base" else None

out = dict(second_stage=second, guard=guard)
(HERE / "ablation_summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in second.items() if k in ("n", "v2_vs_v1_test", "v2_vs_fused_test", "reproduces_run1", "reproduces_run2")}, indent=1))
for s in SECOND:
    print(f"{s:9s}", {p: round(second[s][p]["recall"], 3) for p in ("dev", "test", "all")},
          "hit", {p: round(second[s][p]["hit"], 3) for p in ("dev", "test", "all")})
for model in guard:
    print(model, guard[model]["n"], {v: {p: guard[model][v][p]["verified"] for p in ("dev", "test", "all")}
                                     for v in VARIANTS if v in guard[model]})
    print("  dev verdicts v1/v2:", guard[model]["v1"]["dev"]["verdicts"], guard[model]["v2"]["dev"]["verdicts"])
