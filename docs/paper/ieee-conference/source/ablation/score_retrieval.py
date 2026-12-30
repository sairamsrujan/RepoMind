"""Score second-stage retrieval settings offline from ablation/out/candidates.jsonl.

Every setting picks six passages from the same RRF pool of 40 per question, so
differences come from the second stage only. Recall@6 counts distinct labelled
source records (passages split from one record earn credit once), as in RQ1.

Usage: python3 score_retrieval.py <candidates.jsonl> [dev|test|all] [--json out.json]
"""
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEV = set(json.loads((HERE / "dev_split.json").read_text()))


def src(x):
    return x.split("#", 1)[0]


def metrics(top, gold_list, k=6):
    gold = set(map(src, gold_list))
    top = [src(x) for x in top[:k]]
    recall = len(gold & set(top)) / len(gold)
    rr = next((1 / i for i, t in enumerate(top, 1) if t in gold), 0.0)
    seen, dcg = set(), 0.0
    for i, t in enumerate(top, 1):
        if t in gold and t not in seen:
            dcg += 1 / math.log2(i + 1)
            seen.add(t)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return dict(recall=recall, rr=rr, ndcg=dcg / ideal, hit=float(bool(gold & set(top))))


def cap_per_record(ranked, cap):
    """Keep at most ``cap`` passages of one source record (None = no cap)."""
    if cap is None:
        return ranked
    out, count = [], {}
    for c in ranked:
        b = src(c)
        if count.get(b, 0) < cap:
            out.append(c)
            count[b] = count.get(b, 0) + 1
    return out


def rerank(ids, scores):
    return sorted(ids, key=lambda c: -scores[c])


def select(rec, setting):
    kind = setting["kind"]
    pool = rec["pool"]
    if kind == "fused":
        ranked = pool
    elif kind == "mmr_rerank":
        cand = rec["mmr"][str(setting["lam"])][:setting["n"]]
        ranked = rerank(cand, rec["rerank"])
    elif kind == "mmr_only":
        ranked = rec["mmr"][str(setting["lam"])]
    elif kind == "rerank_top":
        ranked = rerank(pool[:setting["n"]], rec["rerank"])
    elif kind == "rrf_rerank":
        # Reciprocal rank fusion of the RRF order and the reranker order.
        rr = rerank(pool[:setting["n"]], rec["rerank"])
        score = {}
        for lst in (pool[:setting["n"]], rr):
            for r, c in enumerate(lst, 1):
                score[c] = score.get(c, 0) + 1 / (60 + r)
        ranked = sorted(score, key=lambda c: -score[c])
    else:
        raise ValueError(kind)
    return cap_per_record(ranked, setting.get("cap"))[:6]


SETTINGS = {
    "Fused top-6 (no second stage)": dict(kind="fused"),
    "Run 1: MMR(0.5, 12) + rerank": dict(kind="mmr_rerank", lam=0.5, n=12),
    "MMR(0.7, 12) + rerank": dict(kind="mmr_rerank", lam=0.7, n=12),
    "MMR(0.85, 12) + rerank": dict(kind="mmr_rerank", lam=0.85, n=12),
    "MMR(0.5, 20) + rerank": dict(kind="mmr_rerank", lam=0.5, n=20),
    "MMR(0.7, 20) + rerank": dict(kind="mmr_rerank", lam=0.7, n=20),
    "MMR(0.5) only": dict(kind="mmr_only", lam=0.5),
    "Rerank fused top-12": dict(kind="rerank_top", n=12),
    "Rerank fused top-20": dict(kind="rerank_top", n=20),
    "Rerank fused top-40": dict(kind="rerank_top", n=40),
    "RRF(fused, rerank) top-12": dict(kind="rrf_rerank", n=12),
    "RRF(fused, rerank) top-20": dict(kind="rrf_rerank", n=20),
    "RRF(fused, rerank) top-40": dict(kind="rrf_rerank", n=40),
    "Fused top-6, 1 per record": dict(kind="fused", cap=1),
    "Rerank top-20, 1 per record": dict(kind="rerank_top", n=20, cap=1),
    "RRF(fused, rerank) top-20, 1 per record": dict(kind="rrf_rerank", n=20, cap=1),
    "RRF(fused, rerank) top-40, 1 per record": dict(kind="rrf_rerank", n=40, cap=1),
    "MMR(0.5, 12) + rerank, 1 per record": dict(kind="mmr_rerank", lam=0.5, n=12, cap=1),
}


def boot_ci(values, seed=20261218, B=10000):
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return means[int(0.025 * B)], means[int(0.975 * B) - 1]


def main(path, subset="all", json_out=None):
    recs = [json.loads(l) for l in Path(path).read_text().split("\n") if l.strip()]
    recs = [r for r in recs if r["gold"]]
    if subset != "all":
        recs = [r for r in recs if (f"{r['project']}|{r['id']}" in DEV) == (subset == "dev")]
    print(f"{len(recs)} answerable questions ({subset})")
    result = {}
    for name, s in SETTINGS.items():
        per = [metrics(select(r, s), r["gold"]) for r in recs]
        avg = {m: sum(p[m] for p in per) / len(per) for m in per[0]}
        by_type = {}
        for t in sorted({r["type"] for r in recs}):
            vals = [p["recall"] for p, r in zip(per, recs) if r["type"] == t]
            by_type[t] = sum(vals) / len(vals)
        result[name] = dict(setting=s, n=len(per), **avg, by_type=by_type,
                            per_question={f"{r['project']}|{r['id']}": p["recall"] for p, r in zip(per, recs)})
        print(f"{name:42s} R@6 {avg['recall']:.3f}  MRR {avg['rr']:.3f}  nDCG {avg['ndcg']:.3f}  "
              f"Hit {avg['hit']:.3f}  " + " ".join(f"{t[:5]} {v:.2f}" for t, v in by_type.items()))
    if json_out:
        Path(json_out).write_text(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    if out in args:
        args.remove(out)
    main(*args, json_out=out)
