"""Export every displayed *verified* answer with its cited source text for manual checking.

Usage: python review_sheet.py <source root> <repo root> <out.md> [run name] [adjudication json]
"""
import json
import sys
from pathlib import Path

root, repo, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
run = sys.argv[4] if len(sys.argv) > 4 else "run1"
adj_file = sys.argv[5] if len(sys.argv) > 5 else "analysis/adjudication.json"
rows = [json.loads(l) for l in (root / "e2e" / run / "e2e.jsonl").read_text().splitlines()]
chunks = {}
for proj in sorted({r["project"] for r in rows}):
    slug = proj.replace("/", "_")
    for line in (repo / "repositories" / slug / "chunks/chunks.jsonl").read_text().split("\n"):
        if not line.strip():
            continue
        c = json.loads(line)
        chunks[(proj, c["chunk_id"])] = c
datasets = {}
for proj in {r["project"] for r in rows}:
    slug = proj.replace("/", "_")
    for line in (repo / "eval/datasets" / f"{slug}.jsonl").read_text().splitlines():
        d = json.loads(line)
        datasets[(proj, d["id"])] = d

adj = json.loads((root / adj_file).read_text())
acc = [r for r in rows if r["mode"] == "accepted"]
lines = [f"# Verified answers to check by hand ({run})", "",
         f"{len(acc)} answers were displayed as verified in end-to-end {run}. For each one, read the cited "
         "source text and mark the verdict: **Correct** (the source states this, with the same relation), "
         "**Partly** (some of it is unsupported or overstated), or **Wrong** (the source says something "
         "different). A preliminary verdict from the drafting assistant is shown under each item; the paper's "
         f"manual-check counts use those verdicts, so change {adj_file} and rebuild if you disagree. "
         "*Decline* marks a verified text that only says the evidence does not answer the question.", ""]
for i, r in enumerate(acc, 1):
    ref = datasets[(r["project"], r["id"])]
    lines += [f"## {i}. {r['project']} · {r['id']} ({r['type']})", "",
              f"**Question.** {r['question']}", "",
              f"**Benchmark reference answer.** {ref.get('ground_truth', '(none)')}", "",
              f"**Displayed answer.** {r['display']}", ""]
    for c in r["claims"]:
        lines.append(f"- claim status `{c['status']}`, entailment {c['entailment']:.3f}, contradiction {c['contradiction']:.3f}")
    lines.append("")
    for cid in r["valid_citations"]:
        base = cid
        ch = chunks.get((r["project"], base))
        if ch is None:  # unsuffixed record: show its first passage
            ch = next((v for (p, k), v in chunks.items() if p == r["project"] and k.split("#")[0] == base), None)
        if ch is None:
            continue
        text = ch["text"].strip().replace("\n", "\n> ")
        lines += [f"**Cited `{cid}`** ({ch.get('github_url', '')})", "", "> " + text[:1500], ""]
    pre = adj.get(f"{r['project']}|{r['id']}")
    if pre:
        lines += [f"**Assistant's preliminary verdict:** {pre['verdict'].capitalize()}. {pre['note']}", ""]
    lines += ["**Your verdict:** ______ (Correct / Partly / Wrong / Decline)", "", "---", ""]
out.write_text("\n".join(lines))
print(f"{len(acc)} verified answers written to {out}")
