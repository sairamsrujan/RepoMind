"""Second-stage default after the 2026-12 benchmark: rerank the fused top-N, no MMR.

Uses a stub retriever, so it needs no index or model. Explicit use_mmr values
keep their old meaning (the retry path and the offline ablation rely on it).
"""
import config
from retrieval.retriever import Retriever


class _Reranker:
    def __init__(self):
        self.seen = []

    def rerank(self, query, chunks, top_k=None):
        self.seen.append([c["chunk_id"] for c in chunks])
        return list(reversed(chunks))[:top_k]


class _Embedder:
    def embed_query(self, q):
        return [1.0, 0.0]


def _stub(n=50):
    r = Retriever.__new__(Retriever)
    ids = [f"pr_{i}" for i in range(n)]
    r._chunks = {c: {"chunk_id": c, "text": c, "date": "2026-01-01"} for c in ids}
    r._ids, r._neighbours, r._by_base = ids, {}, {}
    r.embedder, r.reranker = _Embedder(), _Reranker()
    r.dense_search = lambda vec, k, where: ids[:k]
    r.sparse_search = lambda q, k, f: ids[10:10 + k]  # overlaps dense on 20 ids
    r.mmr_calls = []

    def mmr(vec, pool):
        r.mmr_calls.append(list(pool))
        return pool[:config.MMR_TOP_N]
    r._mmr = mmr
    return r


def test_default_reranks_fused_top_n_without_mmr(monkeypatch):
    monkeypatch.setattr(config, "ENABLE_MMR", False)
    r = _stub()
    out = r.retrieve("why?", use_graph=False)
    assert r.mmr_calls == []
    assert len(r.reranker.seen[0]) == config.RERANK_POOL_SIZE
    fused = Retriever.rrf_fuse([r.dense_search(None, config.DENSE_TOP_K, None),
                                r.sparse_search("why?", config.SPARSE_TOP_K, None)],
                               config.RRF_POOL_SIZE)
    assert r.reranker.seen[0] == fused[:config.RERANK_POOL_SIZE]
    assert len(out) == config.FINAL_TOP_K


def test_enable_mmr_restores_the_previous_pipeline(monkeypatch):
    monkeypatch.setattr(config, "ENABLE_MMR", True)
    r = _stub()
    r.retrieve("why?", use_graph=False)
    assert len(r.mmr_calls) == 1 and len(r.reranker.seen[0]) == config.MMR_TOP_N


def test_explicit_false_still_reranks_the_whole_pool(monkeypatch):
    monkeypatch.setattr(config, "ENABLE_MMR", False)
    r = _stub()
    r.retrieve("why?", use_mmr=False, use_graph=False)
    assert len(r.reranker.seen[0]) == config.RRF_POOL_SIZE
