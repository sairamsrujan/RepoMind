"""Why did the run-1 guard reject answerable drafts? Writes analysis/diagnosis_run1.json.

Counts, over answerable drafts that were not verified in run 1:
  line_scope   - a sentence without its own citation shares a line with a cited sentence
  bare_number  - the draft cites a bare number such as [14616] or [#14616]
  unverified   - at least one cited claim was judged unverified
and, over the distinct passages cited by any run-1 draft, how many exceed the
512-token input of the NLI cross-encoder (counted with its own tokenizer).
Run from the RepoMind root with PYTHONPATH=. and HF_HUB_OFFLINE=1.
"""
import json
import re
import sys
from pathlib import Path

from transformers import AutoTokenizer

from core.context import RepositoryContext
from core.repo_url import parse_repo_url
from guard.nli_verifier import split_claim_lines
from generation.answerer import _CITATION_RE

root = Path(sys.argv[1])
rows = [json.loads(l) for l in (root / "e2e/run1/e2e.jsonl").read_text().splitlines()]
ans = [r for r in rows if r["type"] != "unanswerable"]
rejected = [r for r in ans if r["mode"] != "accepted"]
BARE = re.compile(r"\[\s*(?:(?:pr|pull request|issue)\s*)?#?\s*\d{2,7}\s*\]", re.IGNORECASE)


def line_scope(text):
    for line in split_claim_lines(text):
        cited = [bool(_CITATION_RE.findall(c)) for c in line]
        if any(cited) and not all(cited):
            return True
    return False


out = dict(answerable=len(ans), rejected=len(rejected),
           line_scope=sum(line_scope(r["draft"]) for r in rejected),
           bare_number=sum(bool(BARE.search(r["draft"])) for r in rejected),
           unverified=sum(any(c["status"] == "unverified" for c in r["claims"]) for r in rejected),
           uncited=sum(any(c["status"] == "uncited" for c in r["claims"]) for r in rejected))

tok = AutoTokenizer.from_pretrained("cross-encoder/nli-deberta-v3-base")
texts = {}
for project in sorted({r["project"] for r in rows}):
    ctx = RepositoryContext.for_ref(parse_repo_url(project))
    texts[project] = {c["chunk_id"]: c["text"] for c in
                      (json.loads(l) for l in ctx.chunks_path.read_text().split("\n") if l.strip())}
cited = set()
for r in rows:
    for c in r["claims"]:
        for cid in c["citations"]:
            for rid in r["retrieved"]:
                if rid == cid or ("#" not in cid and rid.split("#")[0] == cid):
                    cited.add((r["project"], rid))
lengths = [len(tok(texts[p][cid], add_special_tokens=False)["input_ids"]) for p, cid in cited]
out["cited_passages"] = len(lengths)
out["cited_over_512_tokens"] = sum(n > 512 for n in lengths)
out["cited_over_450_tokens"] = sum(n > 450 for n in lengths)  # room left for a ~60-token claim
(root / "analysis/diagnosis_run1.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
