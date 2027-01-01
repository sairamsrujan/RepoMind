"""Compare the authors' blind sample decisions with the AI-given labels and with the fact checker.

    python comparison/read_sample.py quick_1_*.json quick_2_*.json quick_3_*.json      (three authors, ten answers each)
    python comparison/read_sample.py quick_30_*.json                                   (one author, all 30)

The 30 answers were drawn at random from RepoMind's 132 verified answers; the page showed the question,
the answer and the full cited text, but no label. Prints the agreement and writes
analysis/sample_check.json (without names). It changes no label.
"""
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
labels = json.loads((ROOT / "analysis/adjudication_run2.json").read_text())
checker = {f"{r['project']}|{r['id']}": all(s["primary"] >= 0.5 for s in r["sentences"])
           for r in map(json.loads, (ROOT / "comparison/out/judged.jsonl").read_text().splitlines())
           if r["system"] == "repomind" and r["shown"] and r["type"] != "unanswerable"}
rows, people = [], []
for name in sys.argv[1:]:
    d = json.loads(Path(name).read_text())
    times = sorted(datetime.fromisoformat(v["at"].replace("Z", "+00:00")) for v in d["verdicts"].values())
    minutes = (times[-1] - times[0]).total_seconds() / 60
    people.append({"author": len(people) + 1, "answers": len(times), "minutes": round(minutes)})
    print(f"{d['person']}: {len(times)} of {d['total']} decided within {minutes:.0f} min")
    for key, v in d["verdicts"].items():
        q = key.split("|", 1)[1]
        rows.append({"key": q, "by": len(people), "author": v["verdict"], "label": labels[q]["verdict"],
                     "checker_supports": checker[q]})
assert len({r["key"] for r in rows}) == len(rows), "an answer was judged twice: use either the three pages or the page for one author"
n, same = len(rows), sum(r["author"] == r["label"] for r in rows)
a, b = Counter(r["author"] for r in rows), Counter(r["label"] for r in rows)
pe = sum(a[c] * b[c] for c in a) / n ** 2
kappa = round((same / n - pe) / (1 - pe), 2) if pe < 1 else 1.0


def wilson(x, m, z=1.96):
    p = x / m
    mid, half = (p + z * z / (2 * m)) / (1 + z * z / m), z * (p * (1 - p) / m + z * z / (4 * m * m)) ** 0.5 / (1 + z * z / m)
    return [round(mid - half, 3), round(mid + half, 3)]


full = [r for r in rows if r["author"] == "correct"]
rest = [r for r in rows if r["author"] != "correct"]
out = {"n": n, "people": len(people), "same": same, "kappa": kappa, "authors": dict(a), "labels": dict(b),
       "author_full_ci": wilson(len(full), n),
       "checker": {"accepts_author_full": sum(r["checker_supports"] for r in full), "author_full": len(full),
                   "accepts_other": sum(r["checker_supports"] for r in rest), "other": len(rest)},
       "sessions": people, "rows": rows}
print(f"same decision on {same} of {n}; Cohen's kappa {kappa}; author {dict(a)}; labels {dict(b)}; checker {out['checker']}")
(ROOT / "analysis/sample_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
