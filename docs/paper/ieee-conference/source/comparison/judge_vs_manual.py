"""List the verified answers on which the fact checker and the answer labels disagree.

Reads out/judged.jsonl and the labels in analysis/adjudication*.json (given by an AI assistant) and
writes out/judge_vs_manual.md: the agreement counts, then every disagreement with
the sentence the checker scored lowest. These cases come first
on the authors' checking pages.

    python comparison/judge_vs_manual.py      (from the source folder)
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "comparison/out"
RUNS = (("baseline", "analysis/adjudication.json"), ("repomind", "analysis/adjudication_run2.json"))


def main():
    judged = [json.loads(l) for l in (OUT / "judged.jsonl").read_text().splitlines()]
    lines = ["# Fact checker vs answer labels on verified answers", "",
             "Supported = every sentence scored at least 0.5 by the checker (primary evidence).", ""]
    summary = {}
    for system, adj_file in RUNS:
        adj = json.loads((ROOT / adj_file).read_text())
        table, cases = Counter(), []
        for r in judged:
            if r["system"] != system or not r.get("shown") or r["type"] == "unanswerable":
                continue
            verdict = adj.get(f"{r['project']}|{r['id']}", {}).get("verdict")
            supported = all(s["primary"] >= 0.5 for s in r["sentences"])
            table[(verdict, supported)] += 1
            if (verdict == "correct") != supported:
                low = min(r["sentences"], key=lambda s: s["primary"])
                cases.append((r, verdict, supported, low))
        summary[system] = {f"{v}|{'supported' if s else 'unsupported'}": n for (v, s), n in sorted(table.items(), key=str)}
        lines += [f"## {system}", ""]
        lines += [f"* label {v}, checker {'supported' if s else 'unsupported'}: {n}"
                  for (v, s), n in sorted(table.items(), key=str)]
        lines += ["", f"### {len(cases)} disagreements", ""]
        for r, verdict, supported, low in cases:
            lines.append(f"- **{r['project']} {r['id']}** (label: {verdict}; checker: "
                         f"{'supported' if supported else 'unsupported'}; lowest {low['primary']:.3f}): "
                         f"{low['sentence']}")
        lines.append("")
    (OUT / "judge_vs_manual.md").write_text("\n".join(lines))
    (OUT / "judge_vs_manual.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
