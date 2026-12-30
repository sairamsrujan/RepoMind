"""Regressions for failures reproduced during the end-to-end project audit."""
from types import SimpleNamespace
import os
import time

import pytest

import config
from core import manifest, registry
from core.context import RepositoryContext
from core.repo_url import parse_repo_url
from eval import ablation, metrics
from guard.nli_verifier import ClaimVerdict, NLIReport, NLIVerifier
from guard.reference_validator import resolve_citation_ids, validate_references
from jobs.runner import RepoLock, LockError
from retrieval.filters import RetrievalFilters, build_chroma_where


@pytest.mark.parametrize('status', ['uncited', 'unverified', 'contradicted'])
def test_guard_requires_positive_support_for_every_claim(status):
    good = ClaimVerdict('Supported [pr_1].', ['pr_1'], .9, .01, 'entailed')
    bad = ClaimVerdict('Unsupported.', [], .1, .1, status)
    assert not NLIReport([good, bad]).is_grounded
    assert not NLIReport().is_grounded
    assert NLIReport([good]).is_grounded


def test_invented_split_and_ambiguous_sha_are_rejected():
    assert not validate_references('Claim [pr_1#99].', [{'chunk_id': 'pr_1#0'}]).is_valid
    assert not resolve_citation_ids('commit_abcdef1', ['commit_abcdef111111', 'commit_abcdef122222'])
    assert not resolve_citation_ids('commit_abcdef111111bad', ['commit_abcdef111111'])


def test_nli_short_sha_resolves_to_same_evidence(monkeypatch):
    verifier = NLIVerifier()
    premises = []
    def predict(pairs):
        premises.extend(p for p, _ in pairs)
        return [dict(entailment=.99, contradiction=.0, neutral=.01) for _ in pairs]
    monkeypatch.setattr(verifier, 'predict_nli_batch', predict)
    report = verifier.verify('Fixed the crash [commit_abcdef1].', [
        {'chunk_id': 'commit_abcdef123456', 'text': 'Fixed the crash.'}])
    assert report.is_grounded and 'Fixed the crash.' in premises


def test_ndcg_does_not_reward_duplicate_record_chunks():
    assert metrics.ndcg_at_k(['pr_1#0', 'pr_1#1'], ['pr_1'], 2) == 1


@pytest.mark.parametrize('value', [float('nan'), float('inf'), '-inf'])
def test_invalid_judge_scores_are_unavailable(value):
    assert metrics._clamp01(value) is None


@pytest.mark.parametrize('section', ['repo', 'coverage', 'pipeline', 'stats'])
def test_malformed_manifest_returns_validation_error(section):
    m = manifest.new_manifest(parse_repo_url('acme/widgets'))
    m[section] = None
    ok, reason = manifest.is_reusable(m)
    assert not ok and 'invalid manifest' in reason


@pytest.mark.parametrize('dim', [0, -1, '1024', None])
def test_ready_manifest_requires_real_dimension(dim):
    m = manifest.new_manifest(parse_repo_url('acme/widgets'))
    m['status'] = 'ready'
    m['pipeline']['embedding_dim'] = dim
    assert not manifest.is_reusable(m)[0]


def test_old_lock_with_live_holder_is_not_stolen(tmp_path):
    ctx = RepositoryContext.for_ref(parse_repo_url('acme/widgets'), tmp_path).ensure_dirs()
    lock = RepoLock(ctx).acquire()
    try:
        old = time.time() - 7200
        os.utime(ctx.lock_path, (old, old))
        with pytest.raises(LockError):
            RepoLock(ctx).acquire()
    finally:
        lock.release()


def test_date_filter_is_accepted_by_real_chroma():
    import chromadb
    client = chromadb.EphemeralClient()
    col = client.create_collection('audit_date_filter')
    try:
        col.add(ids=['old', 'new'], embeddings=[[1., 0.], [1., 0.]],
                metadatas=[{'date': '2023-01-01'}, {'date': '2024-01-01'}])
        where = build_chroma_where(RetrievalFilters(since='2024-01-01'),
                                    ['2023-01-01', '2024-01-01'])
        assert col.query(query_embeddings=[[1., 0.]], where=where, n_results=2)['ids'] == [['new']]
    finally:
        client.delete_collection('audit_date_filter')


def test_ablation_really_disables_guard_for_baselines():
    import query_pipeline
    from tests.test_adaptive_retry import FakeRetriever, FakeAnswerer, FakeNLI, CHUNKS
    for name, guarded in [('3.+MMR+reranker', False), ('4.full+guard', True)]:
        cfg = next(c for c in ablation.ABLATION_CONFIGS if c['name'] == name)
        nli = FakeNLI([False])
        result = ablation._result_for(query_pipeline, FakeRetriever([CHUNKS]),
            FakeAnswerer(['Unsupported [pr_1].']), nli, 'why?', '', '', cfg)
        assert nli.calls == int(guarded)
        assert getattr(result, 'refusal', False) == guarded
        if guarded:
            assert result.text == query_pipeline.REFUSAL_TEXT
        else:
            assert result.text == 'Unsupported [pr_1].'


def test_refusal_citation_metrics_do_not_score_rejected_draft():
    from eval.run import _cited_ids
    result = SimpleNamespace(refusal=True, ref_report=SimpleNamespace(
        valid_citations=['pr_1'], invalid_citations=[]))
    assert _cited_ids(result) == []


def test_ui_links_release_and_cjk_citations_without_touching_editorial_text():
    from app import linkify_citations
    chunks = [{'chunk_id': 'release_v1.2.0', 'github_url': 'https://github.com/a/b/releases/tag/v1.2.0'}]
    result = linkify_citations('Fix[es] it 【release_v1.2.0】.', chunks)
    assert 'Fix[es]' in result
    assert '[`release_v1.2.0`](https://' in result


def test_actual_judge_fallback_identity_is_recorded_and_cached(tmp_path, monkeypatch):
    import providers
    from eval.run import CachedJudge
    monkeypatch.setattr(providers, 'chat_chain', lambda *a, **kw: (
        '{"faithfulness":0.8,"answer_relevancy":0.9}', 'ollama:actual-fallback'))
    judge = CachedJudge(tmp_path / 'judge.json', 0)
    scored = metrics.judge_faithfulness_relevancy('why?', 'answer', ['evidence'], judge)
    assert scored['judge'] == 'ollama:actual-fallback'
    cached = CachedJudge(tmp_path / 'judge.json', 0)
    scored = metrics.judge_faithfulness_relevancy('why?', 'answer', ['evidence'], cached)
    assert scored['judge'] == 'ollama:actual-fallback'


def test_graph_neighbors_cannot_escape_source_filter():
    from retrieval.retriever import Retriever
    r = Retriever.__new__(Retriever)
    r._chunks = {
        'pr_1': {'chunk_id': 'pr_1', 'source_type': 'pr', 'date': '2024-01-01'},
        'issue_2': {'chunk_id': 'issue_2', 'source_type': 'issue', 'date': '2024-01-01'},
    }
    r.embedder = SimpleNamespace(embed_query=lambda q: [1., 0.])
    r.dense_search = lambda *args: ['pr_1']
    r.sparse_search = lambda *args: ['pr_1']
    r._neighbours = {'pr_1': ['issue_2']}
    r._by_base = {'issue_2': ['issue_2']}
    result = r.retrieve('q', filters=RetrievalFilters(source_types=('pr',)),
                         use_mmr=False, use_reranker=False)
    assert [c['chunk_id'] for c in result] == ['pr_1']


def test_index_stats_count_sources_and_actual_model(tmp_path):
    from index.vector_store import _update_manifest_after_build
    ctx = RepositoryContext.for_ref(parse_repo_url('acme/widgets'), tmp_path).ensure_dirs()
    chunks = [dict(chunk_id=f'pr_1#{i}', ref_id='1', source_type='pr', date='2024-01-01')
              for i in range(3)]
    _update_manifest_after_build(ctx, chunks, dict(chunks=3, contributors=1,
        embedding_dim=2, embedding_model='actual:test', index_bytes=100))
    m = manifest.read_manifest(ctx.manifest_path)
    assert m['coverage']['prs']['count'] == 1
    assert m['stats']['chunks'] == 3
    assert m['pipeline']['embedding_model'] == 'actual:test'


def test_ingestion_failure_updates_manifest_and_keeps_snapshot_window(tmp_path, monkeypatch):
    from jobs import runner
    from ingest.checkpoint import Checkpoint
    ctx = RepositoryContext.for_ref(parse_repo_url('acme/widgets'), tmp_path).ensure_dirs()
    m = manifest.new_manifest(ctx.ref)
    m['coverage'].update(since='2024-01-01T00:00:00Z', until='2024-03-01T00:00:00Z')
    manifest.write_manifest(ctx.manifest_path, m)
    Checkpoint(ctx.checkpoint_path).save()
    monkeypatch.setattr(runner, 'GitHubClient', lambda **kw: SimpleNamespace(get_repo=lambda *a: {}))
    def fail(client, context, ref, since, until, cp, progress):
        assert (since, until) == ('2024-01-01T00:00:00Z', '2024-03-01T00:00:00Z')
        raise RuntimeError('simulated failure')
    monkeypatch.setattr(runner, 'fetch_commits', fail)
    with pytest.raises(RuntimeError, match='simulated failure'):
        runner.run_ingestion('acme/widgets', repositories_dir=tmp_path)
    assert manifest.read_manifest(ctx.manifest_path)['status'] == 'failed'
    assert not ctx.lock_path.exists()
