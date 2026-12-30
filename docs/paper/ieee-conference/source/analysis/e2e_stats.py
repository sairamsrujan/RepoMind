"""Summarize an end-to-end run for the paper.

Usage: python e2e_stats.py <source root> [run name, default run1] [output json]
Reads e2e/<run>/e2e.jsonl; writes analysis/e2e_stats.json (run1) or
analysis/e2e_stats_<run>.json by default, and prints the tables.
"""
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

root = Path(sys.argv[1])
run = sys.argv[2] if len(sys.argv) > 2 else "run1"
target = Path(sys.argv[3]) if len(sys.argv) > 3 else (
    root / "analysis" / ("e2e_stats.json" if run == "run1" else f"e2e_stats_{run}.json"))
rows = [json.loads(l) for l in (root / "e2e" / run / "e2e.jsonl").read_text().splitlines()]
DEV = set(json.loads((root / "ablation/dev_split.json").read_text()))
rank = {(r["project"], r["id"]): r for r in
        (json.loads(l) for l in (root / "study/measurements/rankings.jsonl").read_text().splitlines())}


def src(x):
    return x.split("#", 1)[0]


def recall(top, gold):
    g = set(map(src, gold))
    return len(g & set(map(src, top[:6]))) / len(g)


out = {"n": len(rows), "projects": sorted({r["project"] for r in rows})}
ans = [r for r in rows if r["type"] != "unanswerable"]
una = [r for r in rows if r["type"] == "unanswerable"]
MODES = ["accepted", "excerpt", "refusal", "empty", "other"]


def dist(part):
    c = Counter(r["mode"] for r in part)
    return {m: c.get(m, 0) for m in MODES}


out["answerable"] = dict(n=len(ans), modes=dist(ans))
out["unanswerable"] = dict(n=len(una), modes=dist(una))
for name, keep in (("dev", True), ("test", False)):
    part = [r for r in rows if (f"{r['project']}|{r['id']}" in DEV) == keep]
    out[name] = dict(answerable=dict(n=sum(r["type"] != "unanswerable" for r in part),
                                     modes=dist([r for r in part if r["type"] != "unanswerable"])),
                     unanswerable=dict(n=sum(r["type"] == "unanswerable" for r in part),
                                       modes=dist([r for r in part if r["type"] == "unanswerable"])))
out["by_type"] = {t: dict(n=len(p), modes=dist(p)) for t, p in
                  sorted(((t, [r for r in ans if r["type"] == t]) for t in {r["type"] for r in ans}))}

# Final-context recall (after MMR + rerank) vs fused@6 on the same questions
pairs = [(recall(r["retrieved"], r["gold"]), rank[(r["project"], r["id"])]["recall6"]["fused"]) for r in ans]
final = [a for a, _ in pairs]
fused = [b for _, b in pairs]
diff = [a - b for a, b in pairs]
out["final_context"] = dict(final_recall=statistics.mean(final), fused_recall=statistics.mean(fused),
                            gain=sum(d > 0 for d in diff), loss=sum(d < 0 for d in diff),
                            tie=sum(d == 0 for d in diff),
                            final_hit=statistics.mean(1.0 if a > 0 else 0.0 for a in final))


# Citation of a labelled source, by display outcome (answerable only)
def cites_gold(r):
    g = set(map(src, r["gold"]))
    return bool(g & set(map(src, r["valid_citations"])))


out["gold_citation"] = {m: dict(n=sum(1 for r in ans if r["mode"] == m),
                                cites_gold=sum(1 for r in ans if r["mode"] == m and cites_gold(r)))
                        for m in ["accepted", "excerpt"]}

# Claims
claims = [c for r in rows for c in r["claims"]]
out["claims"] = dict(total=len(claims), status=dict(Counter(c["status"] for c in claims)),
                     per_answer=statistics.mean(len(r["claims"]) for r in rows))
out["invalid_citation_answers"] = sum(1 for r in rows if r["invalid_citations"])
out["contradiction_answers"] = sum(1 for r in rows if any(c["status"] == "contradicted" for c in r["claims"]))
reasons = Counter()
for r in rows:
    if r["mode"] in ("refusal", "excerpt"):
        for part in r["reason"].split("; "):
            reasons[part.split("=")[0]] += 1
out["rejection_reasons"] = dict(reasons)
out["declined_by_model"] = sum(1 for r in rows if r["mode"] == "refusal" and r["guard_pass"])

# What an unguarded system would have displayed: every draft, as generated.
def has(r, status):
    return any(c["status"] == status for c in r["claims"])
out["unguarded"] = dict(
    drafts=len(rows),
    fabricated_citation=sum(1 for r in rows if r["invalid_citations"]),
    contradicted_claim=sum(1 for r in rows if has(r, "contradicted")),
    unverified_claim=sum(1 for r in rows if has(r, "unverified")),
    uncited_claim=sum(1 for r in rows if has(r, "uncited")),
    no_citation=sum(1 for r in rows if not r["valid_citations"] and not r["invalid_citations"]),
    any_problem=sum(1 for r in rows if r["invalid_citations"] or any(
        c["status"] != "entailed" for c in r["claims"]) or not r["claims"]),
    answerable_contradicted_or_fabricated=sum(1 for r in ans if r["invalid_citations"] or has(r, "contradicted")),
    contradicted_or_fabricated=sum(1 for r in rows if r["invalid_citations"] or has(r, "contradicted")),
    fictional_asserted=sum(1 for r in una if r["mode"] != "refusal" and r["guard_pass"]))

# Latency
for key in ["generation_ms", "guard_ms", "total_ms"]:
    vals = sorted(r[key] for r in rows)
    out[key] = dict(median=statistics.median(vals), p90=vals[int(0.9 * (len(vals) - 1))], mean=statistics.mean(vals))
out["models"] = dict(Counter(r["model"] for r in rows))
out["accepted_unanswerable"] = [dict(project=r["project"], id=r["id"], question=r["question"], display=r["display"])
                                for r in una if r["mode"] == "accepted"]
target.write_text(json.dumps(out, indent=2))
print(json.dumps({k: v for k, v in out.items() if k != "accepted_unanswerable"}, indent=1))
print("accepted unanswerable:", len(out["accepted_unanswerable"]))
