"""Two comparison systems on the same 250 questions (see PROTOCOL.md).

  closedbook  Qwen2.5-7B-Instruct with no retrieval (plain LLM)
  rag         standard RAG: dense top 6, same generator and prompt as RepoMind,
              no reranker and no guard

Run from the RepoMind root with PYTHONPATH=. and the project's .venv:
    python docs/paper/ieee-conference/source/comparison/baselines.py closedbook
    python docs/paper/ieee-conference/source/comparison/baselines.py rag
Resumable: rows already in the output file are skipped.
"""
import json
import sys
import time
from pathlib import Path

import config
from core import manifest as manifest_mod
from core.context import RepositoryContext
from core.repo_url import parse_repo_url
from generation.answerer import Answerer
from guard.reference_validator import validate_references
from retrieval.retriever import Retriever

PROJECTS = ("fastapi/fastapi", "pallets/click", "psf/black", "psf/requests", "pydantic/pydantic")
OUT = Path(__file__).resolve().parent / "out"

CLOSED_SYSTEM = "You are a helpful assistant that answers questions about open-source software projects."


def closed_messages(repo, question):
    return [{"role": "system", "content": CLOSED_SYSTEM},
            {"role": "user", "content": f"Question about the GitHub repository {repo}: {question}\n\n"
                                        "Answer in one or two short sentences. If you do not know "
                                        "the answer, say so."}]


def main(system):
    assert system in ("closedbook", "rag")
    assert config.GENERATION_PROVIDER == "ollama"
    out_dir = OUT / system
    out_dir.mkdir(parents=True, exist_ok=True)
    prov = out_dir / "provenance.json"
    if not prov.exists():
        prov.write_text(json.dumps({
            "system": system, "generator": config.GENERATION_MODEL,
            "temperature": config.GENERATION_TEMPERATURE, "max_tokens": config.GENERATION_MAX_TOKENS,
            "retrieval": "none" if system == "closedbook" else
            "dense only (Qwen3-Embedding, Chroma), top 6, no BM25, no RRF partner, no MMR, no reranker",
            "guard": "none", "prompt": "plain question (see closed_messages)" if system == "closedbook"
            else "RepoMind's generation prompt (generation/prompt.py), unchanged",
            "torch_device": config.TORCH_DEVICE,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=2))
    rows_path = out_dir / "answers.jsonl"
    done = set()
    if rows_path.exists():
        done = {(r["project"], r["id"]) for r in map(json.loads, rows_path.read_text().splitlines())}
    answerer = Answerer()
    with rows_path.open("a") as stream:
        for name in PROJECTS:
            ctx = RepositoryContext.for_ref(parse_repo_url(name))
            cov = manifest_mod.read_manifest(ctx.manifest_path).get("coverage", {})
            retriever = Retriever(ctx, reranker=object()) if system == "rag" else None  # reranker unused
            data = Path("eval/datasets") / f"{ctx.slug}.jsonl"
            for row in map(json.loads, data.read_text().splitlines()):
                if (name, row["id"]) in done:
                    continue
                t0 = time.perf_counter()
                chunks, invalid = [], []
                if system == "closedbook":
                    text = answerer._chat_ollama(closed_messages(name, row["question"]))
                else:
                    chunks = retriever.retrieve(row["question"], use_mmr=False, use_reranker=False,
                                                use_sparse=False, use_graph=False)
                    text = answerer.answer(row["question"], chunks, cov.get("since", ""),
                                           cov.get("until", "")).text
                    invalid = list(validate_references(text, chunks).invalid_citations)
                rec = dict(project=name, id=row["id"], type=row["query_type"], question=row["question"],
                           gold=row["evidence"], answer=text,
                           retrieved=[c["chunk_id"] for c in chunks], invalid_citations=invalid,
                           total_ms=round((time.perf_counter() - t0) * 1000.0, 1))
                stream.write(json.dumps(rec) + "\n")
                stream.flush()
                print(system, name, row["id"], f"{rec['total_ms'] / 1000:.1f}s", flush=True)
    (out_dir / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z"))


if __name__ == "__main__":
    main(sys.argv[1])
