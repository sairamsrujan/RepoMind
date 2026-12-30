"""Re-check the run-1 drafts with each guard variant (same drafts, same passages).

Only the guard changes between variants, so any difference in the number of
verified answers is caused by the guard alone. Thresholds are never changed.

Run from the RepoMind root with PYTHONPATH=. and the project's .venv:
  .venv/bin/python <this> <run1/e2e.jsonl> <out.jsonl> [nli-model]
"""
import json
import sys
import time
from pathlib import Path

import config
from core.context import RepositoryContext
from core.repo_url import parse_repo_url
from guard.nli_verifier import NLIVerifier
from guard.reference_validator import canonicalise_citations, validate_references

VARIANTS = {  # name: (canonicalise, inherit, window_chars)
    "v1": (False, False, 0),
    "+canon": (True, False, 0),
    "+inherit": (False, True, 0),
    "+window": (False, False, 1000),
    "v2": (True, True, 1000),
}


import os
_ONLY = [v for v in os.environ.get("RESCORE_VARIANTS", "").split(",") if v]
if _ONLY:  # e.g. RESCORE_VARIANTS=v1,v2 for the slower large model
    VARIANTS = {k: v for k, v in VARIANTS.items() if k in _ONLY}


def chunk_texts(project):
    ctx = RepositoryContext.for_ref(parse_repo_url(project))
    out = {}
    for line in ctx.chunks_path.read_text().split("\n"):
        if not line.strip():
            continue
        c = json.loads(line)
        out[c["chunk_id"]] = c
    return out


def main(run_path, out_path, model=None):
    rows = [json.loads(l) for l in Path(run_path).read_text().splitlines()]
    texts = {p: chunk_texts(p) for p in sorted({r["project"] for r in rows})}
    verifier = NLIVerifier(model) if model else NLIVerifier()
    if os.environ.get("RESCORE_CPU_FALLBACK") and config.TORCH_DEVICE != "cpu":
        # The MPS backend can fail on rare inputs ("gather: index -1 is out of bounds");
        # such a batch is recomputed with a CPU copy of the same model.
        from sentence_transformers import CrossEncoder
        verifier._load()
        cpu_model = CrossEncoder(verifier.model_name, max_length=512, device="cpu", local_files_only=True)
        gpu_predict = verifier.predict_nli_batch
        fallbacks = []

        def predict(pairs):
            try:
                return gpu_predict(pairs)
            except Exception as exc:  # noqa: BLE001
                fallbacks.append(str(exc)[:80])
                print("CPU fallback:", fallbacks[-1], flush=True)
                return [verifier._to_probs(row) for row in cpu_model.predict(pairs)]
        verifier.predict_nli_batch = predict
    done = set()
    if Path(out_path).exists():  # resumable
        done = {(d["project"], d["id"]) for d in map(json.loads, Path(out_path).read_text().splitlines())}
    with open(out_path, "a") as out:
        for r in rows:
            if (r["project"], r["id"]) in done:
                continue
            chunks = [texts[r["project"]][cid] for cid in r["retrieved"]]
            rec = {"project": r["project"], "id": r["id"], "type": r["type"], "v1_mode": r["mode"]}
            for name, (canon, inherit, window) in VARIANTS.items():
                config.NLI_INHERIT_LINE_CITATIONS = inherit
                config.NLI_WINDOW_CHARS = window
                text = canonicalise_citations(r["draft"], chunks) if canon else r["draft"]
                t0 = time.perf_counter()
                if canon:
                    ref = validate_references(text, chunks)
                    nli = verifier.verify(text, chunks)
                else:  # the run-1 guard had no rewriting step
                    import guard.reference_validator as rv
                    import guard.nli_verifier as nv
                    keep_rv, keep_nv = rv.canonicalise_citations, nv.canonicalise_citations
                    rv.canonicalise_citations = nv.canonicalise_citations = lambda t, c: t
                    try:
                        ref = validate_references(text, chunks)
                        nli = verifier.verify(text, chunks)
                    finally:
                        rv.canonicalise_citations, nv.canonicalise_citations = keep_rv, keep_nv
                passed = bool(ref.is_valid and nli.is_grounded and not ref.uncited)
                rec[name] = dict(
                    passed=passed, ms=round((time.perf_counter() - t0) * 1000, 1), text=text,
                    claims=[dict(claim=c.claim, citations=c.citations, status=c.status,
                                 entailment=round(float(c.entailment), 4),
                                 contradiction=round(float(c.contradiction), 4),
                                 inherited=c.inherited) for c in nli.claims],
                    invalid=list(ref.invalid_citations))
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(r["project"], r["id"], {k: rec[k]["passed"] for k in VARIANTS}, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
