"""End-to-end run of every mixed-set question through the live RepoMind pipeline.

Run from the RepoMind root with PYTHONPATH=. and the project's .venv.
Equivalent to query_pipeline.answer_query with ENABLE_ADAPTIVE_RETRY=false,
but keeps the model's raw draft so the guard's decision can be audited.
Resumable: rows already present in the output file are skipped.
Usage: e2e_study.py <out-dir> [all|dev|test]   (dev/test: see ablation/split.py)
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import config
import generation.prompt as prompt_module
from query_pipeline import finalize_attempt, guard_reason, run_attempt
from scripts.demo_check import _pipeline_for

PROJECTS = ("fastapi/fastapi", "pallets/click", "psf/black", "psf/requests", "pydantic/pydantic")
SOURCES = ["query_pipeline.py", "guard/nli_verifier.py", "guard/reference_validator.py",
           "generation/answerer.py", "generation/prompt.py", "retrieval/mmr.py",
           "retrieval/reranker.py", "retrieval/retriever.py", "scripts/demo_check.py", "config.py"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mode_of(result):
    if result.empty:
        return "empty"
    if result.refusal or result.declined:
        return "refusal"
    if result.evidence_only:
        return "excerpt"
    if result.guard_pass:
        return "accepted"
    return "other"


def subset_ids(subset):
    if subset == "all":
        return None
    dev = set(json.loads((Path(__file__).resolve().parents[1] / "ablation/dev_split.json").read_text()))
    return dev if subset == "dev" else ("test", dev)


def main(out_dir, subset="all"):
    out_dir.mkdir(parents=True, exist_ok=True)
    chosen = subset_ids(subset)
    assert not config.ENABLE_ADAPTIVE_RETRY and not config.ENABLE_GRAPH_EXPANSION
    assert config.GENERATION_PROVIDER == "ollama"
    prov = out_dir / "provenance.json"
    if not prov.exists():
        prov.write_text(json.dumps({
            "source_sha256": {p: digest(p) for p in SOURCES},
            "generator": config.GENERATION_MODEL, "provider": config.GENERATION_PROVIDER,
            "temperature": config.GENERATION_TEMPERATURE,
            "reranker": config.RERANKER_MODEL, "nli": config.NLI_MODEL,
            "torch_device": config.TORCH_DEVICE,
            "entail_threshold": config.NLI_ENTAILMENT_THRESHOLD,
            "contra_threshold": config.NLI_CONTRADICTION_THRESHOLD,
            "adaptive_retry": config.ENABLE_ADAPTIVE_RETRY,
            "graph_expansion": config.ENABLE_GRAPH_EXPANSION,
            "retrieval": {k: getattr(config, k) for k in (
                "DENSE_TOP_K", "SPARSE_TOP_K", "RRF_K", "RRF_POOL_SIZE", "MMR_LAMBDA", "MMR_TOP_N",
                "FINAL_TOP_K", "RERANK_POOL_SIZE") if hasattr(config, k)},
            "use_mmr": getattr(config, "ENABLE_MMR", True),
            "nli_window_chars": getattr(config, "NLI_WINDOW_CHARS", 0),
            "nli_window_stride": getattr(config, "NLI_WINDOW_STRIDE", 0),
            "nli_inherit_line_citations": getattr(config, "NLI_INHERIT_LINE_CITATIONS", False),
            "system_prompt_sha256": hashlib.sha256(prompt_module.SYSTEM_PROMPT.encode()).hexdigest(),
            "subset": subset,
            "selection": "every row of the five real-project mixed datasets",
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }, indent=2))
    rows_path = out_dir / "e2e.jsonl"
    done = set()
    if rows_path.exists():
        for line in rows_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["project"], r["id"]))
    with rows_path.open("a") as stream:
        for name in PROJECTS:
            ctx, retriever, answerer, verifier, since, until, _ = _pipeline_for(name)
            data = Path("eval/datasets") / f"{ctx.slug}.jsonl"
            rows = [json.loads(line) for line in data.read_text().splitlines()]
            for row in rows:
                if (name, row["id"]) in done:
                    continue
                key = f"{name}|{row['id']}"
                if chosen is not None and (
                        (isinstance(chosen, tuple) and key in chosen[1]) or
                        (not isinstance(chosen, tuple) and key not in chosen)):
                    continue
                t0 = time.perf_counter()
                attempt = run_attempt(retriever, answerer, verifier, row["question"], since, until,
                                      use_mmr=None)  # the live default (config)
                result = finalize_attempt(attempt, row["question"])
                total_ms = (time.perf_counter() - t0) * 1000.0
                claims = [dict(claim=c.claim, citations=c.citations, status=c.status,
                               entailment=round(float(c.entailment), 4),
                               contradiction=round(float(c.contradiction), 4),
                               inherited=getattr(c, "inherited", False))
                          for c in getattr(attempt.nli_report, "claims", []) or []]
                rec = dict(
                    project=name, id=row["id"], type=row["query_type"], question=row["question"],
                    gold=row["evidence"], mode=mode_of(result), guard_pass=attempt.guard_pass,
                    reason=guard_reason(attempt.ref_report, attempt.nli_report) if not attempt.empty else "empty",
                    draft=attempt.text, raw_draft=getattr(attempt, "raw_text", "") or attempt.text,
                    display=result.text, model=attempt.model,
                    valid_citations=list(attempt.ref_report.valid_citations) if attempt.ref_report else [],
                    invalid_citations=list(attempt.ref_report.invalid_citations) if attempt.ref_report else [],
                    claims=claims, retrieved=[c["chunk_id"] for c in attempt.chunks],
                    generation_ms=round(attempt.generation_ms, 1), guard_ms=round(attempt.guard_ms, 1),
                    total_ms=round(total_ms, 1))
                stream.write(json.dumps(rec) + "\n")
                stream.flush()
                print(name, row["id"], rec["mode"], f"{total_ms/1000:.1f}s", flush=True)
    (out_dir / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z"))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "all")
