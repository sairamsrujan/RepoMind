"""Cache the second-stage inputs for every benchmark question (retrieval ablation).

For each question this stores the dense and BM25 top-30 lists, the RRF pool of 40,
the BGE reranker score of every pooled passage, and the full greedy MMR order for
several lambda values (an MMR prefix of length n is the MMR selection of size n).
Any second-stage configuration can then be scored offline from this file.

Run from the RepoMind root with PYTHONPATH=. and the project's .venv:
  .venv/bin/python docs/paper/ieee-conference/source/ablation/cache_candidates.py <out.jsonl>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import config
from core.context import RepositoryContext
from core.repo_url import parse_repo_url
from retrieval.retriever import Retriever

PROJECTS = ("fastapi/fastapi", "pallets/click", "psf/black", "psf/requests", "pydantic/pydantic")
LAMBDAS = (0.3, 0.5, 0.7, 0.85, 1.0)


def mmr_order(rel, sim, lam):
    n = len(rel)
    selected = [int(np.argmax(rel))]
    remaining = set(range(n)) - set(selected)
    while remaining:
        best, best_score = None, -np.inf
        for i in sorted(remaining):
            score = lam * rel[i] - (1.0 - lam) * max(sim[i][j] for j in selected)
            if score > best_score:
                best, best_score = i, score
        selected.append(best)
        remaining.discard(best)
    return selected


def main(out_path, ids_file=None):
    keep = set(json.loads(Path(ids_file).read_text())) if ids_file else None
    done = set()
    if out_path.exists():
        done = {(r["project"], r["id"]) for r in map(json.loads, out_path.read_text().splitlines())}
    with out_path.open("a") as stream:
        for name in PROJECTS:
            ctx = RepositoryContext.for_ref(parse_repo_url(name))
            retriever = Retriever(ctx)
            rows = [json.loads(l) for l in (Path("eval/datasets") / f"{ctx.slug}.jsonl").read_text().splitlines()]
            for row in rows:
                if (name, row["id"]) in done or (keep is not None and f"{name}|{row['id']}" not in keep):
                    continue
                t0 = time.perf_counter()
                q = row["question"]
                vec = retriever.embedder.embed_query(q)
                dense = retriever.dense_search(vec, config.DENSE_TOP_K, None)
                sparse = retriever.sparse_search(q, config.SPARSE_TOP_K, None)
                pool = retriever.rrf_fuse([dense, sparse], config.RRF_POOL_SIZE)
                got = retriever._collection.get(ids=pool, include=["embeddings"])
                vec_by_id = dict(zip(got["ids"], got["embeddings"]))
                ids = [c for c in pool if vec_by_id.get(c) is not None]
                docs = np.asarray([list(vec_by_id[c]) for c in ids], dtype=np.float32)
                docs_n = docs / (np.linalg.norm(docs, axis=1, keepdims=True) + 1e-12)
                qv = np.asarray(vec, dtype=np.float32)
                qv = qv / (np.linalg.norm(qv) + 1e-12)
                rel = docs_n @ qv
                sim = docs_n @ docs_n.T
                mmr = {str(lam): [ids[i] for i in mmr_order(rel, sim, lam)] for lam in LAMBDAS}
                chunks = [dict(retriever._chunks[c]) for c in pool]
                ranked = retriever.reranker.rerank(q, chunks, top_k=len(chunks))
                rerank = {c["chunk_id"]: round(c["rerank_score"], 5) for c in ranked}
                rec = dict(project=name, id=row["id"], type=row["query_type"], gold=row["evidence"],
                           dense=dense, sparse=sparse, pool=pool, rerank=rerank, mmr=mmr,
                           cosine={c: round(float(r), 5) for c, r in zip(ids, rel)})
                stream.write(json.dumps(rec) + "\n")
                stream.flush()
                print(name, row["id"], f"{time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None)
