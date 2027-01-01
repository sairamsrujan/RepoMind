"""Precision against coverage for RepoMind's verified answers (post-hoc, from the logged scores).

A verified answer is as strong as its weakest claim, so answers are ranked by their lowest claim
entailment score. Two questions are answered without running any model again:
  sweep           what remains if the entailment threshold were raised after the fact
  equal_coverage  how precise RepoMind is when it gives only as many answers as the baseline
                  (ties at the cut are averaged, so the result does not depend on their order)
Supported = the fact checker accepts every sentence (out/judged.jsonl). Added after scoring; no
setting of RepoMind was changed because of it.

    python comparison/coverage.py      (from the source folder)
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "comparison/out"


def lines(path):
    return [json.loads(x) for x in path.read_text().split("\n") if x.strip()]


def key(r):
    return f"{r['project']}|{r['id']}"


runs = {"baseline": lines(ROOT / "e2e/run1/e2e.jsonl"), "repomind": lines(ROOT / "e2e/run2/e2e.jsonl")}
labels = {"baseline": json.loads((ROOT / "analysis/adjudication.json").read_text()),
          "repomind": json.loads((ROOT / "analysis/adjudication_run2.json").read_text())}
judged = {(r["system"], key(r)): r for r in lines(OUT / "judged.jsonl")}


def verified(system):
    rows = []
    for r in runs[system]:
        if r["mode"] == "accepted" and r["type"] != "unanswerable":
            j = judged[(system, key(r))]
            assert j["shown"]
            rows.append({"score": min(c["entailment"] for c in r["claims"]),
                         "supported": all(s["primary"] >= 0.5 for s in j["sentences"]),
                         "full": labels[system][key(r)]["verdict"] == "correct",
                         "sentences": len(j["sentences"])})
    return sorted(rows, key=lambda r: -r["score"])


def expected_top(rows, n, field):
    """Expected count of ``field`` among the n best rows when tied scores are in random order."""
    cut = rows[n - 1]["score"]
    above, tied = [r for r in rows if r["score"] > cut], [r for r in rows if r["score"] == cut]
    return sum(r[field] for r in above) + (n - len(above)) * sum(r[field] for r in tied) / len(tied)


ours, base = verified("repomind"), verified("baseline")
n = len(base)
sweep = {}
for tau in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99):
    keep = [r for r in ours if r["score"] >= tau]
    sweep[str(tau)] = {"verified": len(keep), "supported": sum(r["supported"] for r in keep),
                       "precision": sum(r["supported"] for r in keep) / len(keep),
                       "labelled_full": sum(r["full"] for r in keep) / len(keep)}
out = {"sweep": sweep,
       "equal_coverage": {"answers": n,
                          "repomind_precision": expected_top(ours, n, "supported") / n,
                          "baseline_precision": sum(r["supported"] for r in base) / n,
                          "repomind_labelled_full": expected_top(ours, n, "full") / n,
                          "baseline_labelled_full": sum(r["full"] for r in base) / n,
                          "nearby": {str(m): round(expected_top(ours, m, "supported") / m, 3) for m in range(20, 41, 5)}}}
(OUT / "coverage.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
