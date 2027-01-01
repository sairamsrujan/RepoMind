"""Two extra measures for the second-generator run, added after its scores were known (see PROTOCOL.md).

1. How much the guard changes precision, with the same 95% bootstrap interval as
   comparison/paired_tests.py, for the main run (Qwen) and for the second generator (Llama).
2. The mean length, in words without citations, of the verified answers of both.

    python robustness/extra_measures.py      (from the source folder; writes robustness/extra_measures.json)
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "comparison"))
from paired_tests import precision_difference  # noqa: E402


def load(path, drafts):
    guarded, unguarded, words = {}, {}, []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r["type"] == "unanswerable" or r["system"] not in ("repomind", drafts):
            continue
        shown = bool(r["shown"])
        supported = shown and all(s["primary"] >= 0.5 for s in r["sentences"])
        target = guarded if r["system"] == "repomind" else unguarded
        target[(r["project"], r["id"])] = {"supported": supported, "unsupported": shown and not supported}
        if shown and r["system"] == "repomind":
            words.append(len(re.sub(r"\[[^\]]*\]", " ", r["text"]).split()))
    assert set(guarded) == set(unguarded) and len(guarded) == 215
    return {"guard_effect_on_precision": precision_difference(guarded, unguarded),
            "verified_answers": len(words), "mean_words": sum(words) / len(words)}


out = {"qwen": load(HERE.parent / "comparison/out/judged.jsonl", "repomind_no_guard"),
       "llama3": load(HERE / "llama3_judged.jsonl", "drafts")}
(HERE / "extra_measures.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
