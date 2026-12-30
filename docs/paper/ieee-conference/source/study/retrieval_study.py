"""Run from the RepoMind root with PYTHONPATH=. and the project's Python environment."""
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from importlib.metadata import version

import requests

import config
from core.context import RepositoryContext
from core.repo_url import RepoRef
from eval.metrics import recall_at_k, mrr
from retrieval.retriever import Retriever

PROJECTS = ("fastapi/fastapi", "pallets/click", "psf/black", "psf/requests", "pydantic/pydantic")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    tags = requests.get(config.OLLAMA_HOST.rstrip("/") + "/api/tags", timeout=10).json()
    model = next(m for m in tags["models"] if m["name"] == config.EMBEDDING_MODEL)
    provenance = {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {str(p): digest(p) for p in [
            Path("retrieval/retriever.py"), Path("eval/metrics.py"), Path("config.py"),
            Path("index/vector_store.py"), Path("index/embedder.py")]},
        "embedding": model["name"], "digest": model["digest"], "rrf_constant": config.RRF_K,
        "python": platform.python_version(), "platform": platform.platform(),
        "versions": {k: version(k) for k in ["chromadb", "rank-bm25", "numpy"]},
        "projects": {},
    }
    with (out / "rankings.jsonl").open("w") as stream:
        for name in PROJECTS:
            ctx = RepositoryContext.for_ref(RepoRef(*name.split("/")))
            data = Path("eval/datasets") / (ctx.slug + ".jsonl")
            rows = [json.loads(line) for line in data.read_text().splitlines()]
            retriever = Retriever(ctx)
            manifest = json.loads(ctx.manifest_path.read_text())
            provenance["projects"][name] = {
                "dataset_sha256": digest(data), "corpus_sha256": digest(ctx.chunks_path),
                "coverage": manifest["coverage"], "chunks": manifest["stats"]["chunks"],
            }
            for row in rows:
                if not row["evidence"]:
                    continue
                question = row["question"]
                vec = retriever.embedder.embed_query(question)
                dense = retriever.dense_search(vec, 30, None)
                sparse = retriever.sparse_search(question, 30, None)
                fused = retriever.rrf_fuse([dense, sparse], 40)
                ranks = {k: v[:6] for k,v in [("bm25", sparse), ("dense", dense), ("fused", fused)]}
                gold = row["evidence"]
                record = {"project": name, "id": row["id"], "type": row["query_type"],
                          "gold": gold, "rankings": ranks,
                          "recall6": {k: recall_at_k(v,gold,6) for k,v in ranks.items()},
                          "rr6": {k: mrr(v,gold) for k,v in ranks.items()}}
                stream.write(json.dumps(record) + "\n")
            stream.flush()
            print(name, "complete", flush=True)
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
