"""Did RepoMind do better on questions that its own generator had phrased?

Qwen2.5-7B-Instruct phrased the FastAPI and Click questions (24 July 2026, when the question
generator could only call the local model); other models phrased the Requests, Black and Pydantic
questions later. Writes analysis/question_author.json from e2e/run2/e2e.jsonl.

    python analysis/question_author.py      (from the source folder)
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWN = {"fastapi/fastapi", "pallets/click"}
rows = [json.loads(x) for x in (ROOT / "e2e/run2/e2e.jsonl").read_text().split("\n") if x.strip()]
rows = [r for r in rows if r["type"] != "unanswerable"]


def share(own):
    part = [r for r in rows if (r["project"] in OWN) == own]
    return {"verified": sum(r["mode"] == "accepted" for r in part), "n": len(part)}


out = {"note": "own = FastAPI and Click, phrased by the generator itself; other = Requests, Black and Pydantic",
       "own": share(True), "other": share(False)}
(ROOT / "analysis/question_author.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
