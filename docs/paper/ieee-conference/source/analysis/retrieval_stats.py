"""Extra statistics for the IEEE paper, computed from the archived rankings only.

Inputs: study/measurements/rankings.jsonl (215 answerable questions, top-6 per method).
Outputs: printed tables + analysis/retrieval_stats.json.
"""
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

root = Path(sys.argv[1])
rows = [json.loads(l) for l in (root / "study/measurements/rankings.jsonl").read_text().splitlines()]
METHODS = ["bm25", "dense", "fused"]


def src(x):
    return x.split("#", 1)[0]


def metrics(row, method, k=6):
    gold = set(map(src, row["gold"]))
    top = [src(x) for x in row["rankings"][method][:k]]
    seen, gains = set(), []
    for item in top:
        rel = item in gold and item not in seen
        if item in gold:
            seen.add(item)
        gains.append(1.0 if rel else 0.0)
    recall = len(gold & set(top)) / len(gold)
    rr = next((1 / i for i, it in enumerate(top, 1) if it in gold), 0.0)
    dcg = sum(g / math.log2(i + 1) for i, g in enumerate(gains, 1))
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    hit = 1.0 if gold & set(top) else 0.0
    return dict(recall=recall, rr=rr, ndcg=dcg / ideal, hit=hit)


per = {m: [metrics(r, m) for r in rows] for m in METHODS}
for m in METHODS:  # sanity check against archived values
    for r, v in zip(rows, per[m]):
        assert abs(v["recall"] - r["recall6"][m]) < 1e-12 and abs(v["rr"] - r["rr6"][m]) < 1e-12

rng = random.Random(20261217)
B = 10000


def boot_ci(values):
    n = len(values)
    means = []
    for _ in range(B):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return means[int(0.025 * B)], means[int(0.975 * B) - 1]


def sign_test(diffs):
    pos = sum(d > 0 for d in diffs)
    neg = sum(d < 0 for d in diffs)
    n = pos + neg
    k = min(pos, neg)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n * 2
    return pos, neg, min(1.0, p)


def wilcoxon(diffs):
    """Two-sided Wilcoxon signed-rank test, normal approximation with tie correction."""
    d = [x for x in diffs if x != 0]
    n = len(d)
    ranked = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    tie_term = 0.0
    while i < n:
        j = i
        while j + 1 < n and abs(d[ranked[j + 1]]) == abs(d[ranked[i]]):
            j += 1
        avg = (i + j) / 2 + 1
        t = j - i + 1
        tie_term += t ** 3 - t
        for k in range(i, j + 1):
            ranks[ranked[k]] = avg
        i = j + 1
    w_plus = sum(r for r, x in zip(ranks, d) if x > 0)
    mean = n * (n + 1) / 4
    var = n * (n + 1) * (2 * n + 1) / 24 - tie_term / 48
    z = (w_plus - mean) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    return w_plus, z, p, n


out = {"n": len(rows), "overall": {}, "paired": {}, "by_type": {}, "by_project": {}}
print("Overall (n=%d)" % len(rows))
for m in METHODS:
    rec = [v["recall"] for v in per[m]]
    lo, hi = boot_ci(rec)
    o = {k: statistics.mean(v[k] for v in per[m]) for k in ["recall", "rr", "ndcg", "hit"]}
    o["recall_ci"] = [lo, hi]
    out["overall"][m] = o
    print(f"  {m:6s} R@6={o['recall']:.3f} [{lo:.3f},{hi:.3f}] MRR@6={o['rr']:.3f} nDCG@6={o['ndcg']:.3f} Hit@6={o['hit']:.3f}")

for a, b in [("fused", "bm25"), ("fused", "dense"), ("dense", "bm25")]:
    diffs = [x["recall"] - y["recall"] for x, y in zip(per[a], per[b])]
    lo, hi = boot_ci(diffs)
    pos, neg, p_sign = sign_test(diffs)
    w, z, p_w, n_nz = wilcoxon(diffs)
    rr_d = [x["rr"] - y["rr"] for x, y in zip(per[a], per[b])]
    rlo, rhi = boot_ci(rr_d)
    out["paired"][f"{a}-{b}"] = dict(mean=statistics.mean(diffs), ci=[lo, hi], gain=pos, loss=neg,
                                    tie=len(diffs) - pos - neg, p_sign=p_sign, wilcoxon_z=z,
                                    p_wilcoxon=p_w, rr_mean=statistics.mean(rr_d), rr_ci=[rlo, rhi])
    print(f"  {a}-{b}: dR={statistics.mean(diffs):+.4f} CI[{lo:+.4f},{hi:+.4f}] gain/loss/tie={pos}/{neg}/{len(diffs)-pos-neg} "
          f"sign p={p_sign:.2e} wilcoxon z={z:.2f} p={p_w:.2e}; dMRR={statistics.mean(rr_d):+.4f} CI[{rlo:+.4f},{rhi:+.4f}]")

# Complementarity of the two channels
only_bm25 = sum(1 for x, y in zip(per["bm25"], per["dense"]) if x["hit"] and not y["hit"])
only_dense = sum(1 for x, y in zip(per["bm25"], per["dense"]) if y["hit"] and not x["hit"])
neither = sum(1 for x, y in zip(per["bm25"], per["dense"]) if not x["hit"] and not y["hit"])
both = len(rows) - only_bm25 - only_dense - neither
fused_miss_when_either = sum(1 for r, x, y, f in zip(rows, per["bm25"], per["dense"], per["fused"])
                             if (x["hit"] or y["hit"]) and not f["hit"])
union_recall = statistics.mean(
    len(set(map(src, r["gold"])) & set(map(src, r["rankings"]["bm25"][:6] + r["rankings"]["dense"][:6])))
    / len(set(map(src, r["gold"]))) for r in rows)
out["complementarity"] = dict(both=both, only_bm25=only_bm25, only_dense=only_dense, neither=neither,
                              fused_miss_when_either_hit=fused_miss_when_either, union12_recall=union_recall)
print("  hit overlap: both=%d only_bm25=%d only_dense=%d neither=%d; fused misses despite a channel hit=%d; union-of-12 recall=%.3f"
      % (both, only_bm25, only_dense, neither, fused_miss_when_either, union_recall))

# Label size and ceiling
sizes = [len(set(map(src, r["gold"]))) for r in rows]
ceiling = statistics.mean(min(1.0, 6 / s) for s in sizes)
out["labels"] = dict(mean=statistics.mean(sizes), over6=sum(s > 6 for s in sizes),
                     dist=dict(Counter(sizes)), ceiling=ceiling)
print(f"  label sources/question: mean={statistics.mean(sizes):.2f} >6: {sum(s>6 for s in sizes)} ceiling R@6={ceiling:.3f}")

for key in ["type", "project"]:
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r[key]].append(i)
    print(f"By {key}")
    for g, idx in sorted(groups.items()):
        entry = {"n": len(idx), "labels_mean": statistics.mean(sizes[i] for i in idx),
                 "ceiling": statistics.mean(min(1.0, 6 / sizes[i]) for i in idx)}
        for m in METHODS:
            entry[m] = {k: statistics.mean(per[m][i][k] for i in idx) for k in ["recall", "rr", "ndcg", "hit"]}
        out["by_" + key][g] = entry
        print(f"  {g:18s} n={len(idx):3d} labels={entry['labels_mean']:.2f} ceil={entry['ceiling']:.3f} " +
              " ".join(f"{m}:R={entry[m]['recall']:.3f}/MRR={entry[m]['rr']:.3f}/nDCG={entry[m]['ndcg']:.3f}" for m in METHODS))

(root / "analysis/retrieval_stats.json").write_text(json.dumps(out, indent=2))
