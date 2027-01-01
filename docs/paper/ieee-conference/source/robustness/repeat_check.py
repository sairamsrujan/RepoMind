"""Does the repeated run differ from the first run only in the sampled drafts? (added after its scores were known)

Questions where both runs produced the same draft, word for word, must get the same guard result
and the same checker scores.

    python robustness/repeat_check.py      (from the source folder; writes robustness/repeat_check.json)
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
load = lambda p: [json.loads(line) for line in p.read_text().splitlines()]
key = lambda r: (r["project"], r["id"])

first = {key(r): r for r in load(HERE.parent / "e2e/run2/e2e.jsonl")}
again = {key(r): r for r in load(HERE / "repeat_run/e2e.jsonl")}
assert set(first) == set(again) and len(first) == 250
same = [k for k in first if first[k]["raw_draft"] == again[k]["raw_draft"]]

judged_first = {(key(r), r["system"]): r for r in load(HERE.parent / "comparison/out/judged.jsonl")}
judged_again = {(key(r), r["system"]): r for r in load(HERE / "repeat_judged.jsonl")}
pairs = [(judged_first[(k, "repomind_no_guard")], judged_again[(k, "drafts")]) for k in same
         if (k, "repomind_no_guard") in judged_first and (k, "drafts") in judged_again]
shown = [(a, b) for a, b in pairs if a["shown"] and b["shown"]]

out = {
    "questions": len(first),
    "same_passages": sum(first[k]["retrieved"] == again[k]["retrieved"] for k in first),
    "same_draft": len(same),
    "same_draft_same_outcome": sum(first[k]["mode"] == again[k]["mode"] for k in same),
    "same_draft_same_claim_scores": sum(first[k]["claims"] == again[k]["claims"] for k in same),
    "same_draft_shown_and_scored": len(shown),
    "same_draft_same_checker_scores": sum([s["primary"] for s in a["sentences"]] == [s["primary"] for s in b["sentences"]]
                                          for a, b in shown),
}
(HERE / "repeat_check.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
