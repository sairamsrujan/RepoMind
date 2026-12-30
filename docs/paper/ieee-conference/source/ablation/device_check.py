"""Check that run 2's GPU segment would have come out the same on the CPU.

Run 2 executed the reranker and NLI model on the Apple GPU (MPS) for its first
86 questions; the MPS backend then failed on one input and the remaining
questions ran on the CPU. For every GPU-segment question this recomputes, on
the CPU: (a) the six retrieved passages, and (b) the guard decision and every
claim status for the logged draft over the logged passages. Writes
ablation/device_check.json.

Run from the RepoMind root with PYTHONPATH=. TORCH_DEVICE=cpu HF_HUB_OFFLINE=1.
"""
import json
import sys
from pathlib import Path

import config
from core.context import RepositoryContext
from core.repo_url import parse_repo_url
from guard.nli_verifier import NLIVerifier
from guard.reference_validator import validate_references
from retrieval.retriever import Retriever

assert config.TORCH_DEVICE == "cpu"
root = Path(sys.argv[1])
n_gpu = int(sys.argv[2]) if len(sys.argv) > 2 else 86
rows = [json.loads(l) for l in (root / "e2e/run2/e2e.jsonl").read_text().splitlines()][:n_gpu]
verifier = NLIVerifier()
retrievers, chunks = {}, {}
out = {"n": len(rows), "same_retrieval": 0, "same_guard": 0, "same_claims": 0, "diffs": []}
for r in rows:
    p = r["project"]
    if p not in retrievers:
        ctx = RepositoryContext.for_ref(parse_repo_url(p))
        retrievers[p] = Retriever(ctx)
        chunks[p] = {c["chunk_id"]: c for c in (json.loads(l) for l in
                     ctx.chunks_path.read_text().split("\n") if l.strip())}
    got = [c["chunk_id"] for c in retrievers[p].retrieve(r["question"])]
    same_r = got == r["retrieved"]
    ctx_chunks = [chunks[p][cid] for cid in r["retrieved"]]
    ref = validate_references(r["draft"], ctx_chunks)
    nli = verifier.verify(r["draft"], ctx_chunks)
    passed = bool(ref.is_valid and nli.is_grounded and not ref.uncited)
    statuses = [c.status for c in nli.claims]
    same_g = passed == r["guard_pass"]
    same_c = statuses == [c["status"] for c in r["claims"]]
    out["same_retrieval"] += same_r
    out["same_guard"] += same_g
    out["same_claims"] += same_c
    if not (same_r and same_g and same_c):
        out["diffs"].append(dict(project=p, id=r["id"], retrieval_same=same_r, guard_gpu=r["guard_pass"],
                                 guard_cpu=passed, claims_gpu=[c["status"] for c in r["claims"]],
                                 claims_cpu=statuses, retrieved_cpu=got))
    print(p, r["id"], same_r, same_g, same_c, flush=True)
(root / "ablation/device_check.json").write_text(json.dumps(out, indent=1))
print({k: v for k, v in out.items() if k != "diffs"}, len(out["diffs"]), "differences")
