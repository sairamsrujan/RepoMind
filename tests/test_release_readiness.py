"""Regressions found during the public-repository readiness audit."""
import json
from types import SimpleNamespace

import pytest

from core.context import RepositoryContext
from core.repo_url import parse_repo_url
from core.registry import DeleteError, delete_repository
from jobs.runner import RepoLock
from retrieval.filters import RetrievalFilters, make_predicate, build_chroma_where
from eval.provenance import bind_run
from eval.run import aggregate


def test_inclusive_date_only_upper_bound():
    filters = RetrievalFilters(until='2024-03-02')
    dates = ['2024-03-02T23:59:59Z', '2024-03-03T00:00:00Z']
    assert make_predicate(filters)({'date': dates[0]})
    assert not make_predicate(filters)({'date': dates[1]})
    assert build_chroma_where(filters, dates)['date']['$in'] == dates[:1]


def test_delete_cannot_remove_live_ingestion(tmp_path):
    ctx = RepositoryContext.for_ref(parse_repo_url('acme/widgets'), tmp_path).ensure_dirs()
    with RepoLock(ctx):
        with pytest.raises(DeleteError, match='active'):
            delete_repository(ctx.slug, tmp_path)
        assert ctx.lock_path.exists()
    assert ctx.base_dir.exists()


def test_delete_cannot_follow_sibling_symlink(tmp_path):
    target = tmp_path / 'keep'; target.mkdir()
    (tmp_path / 'alias').symlink_to(target, target_is_directory=True)
    with pytest.raises(DeleteError, match='symlink'):
        delete_repository('alias', tmp_path)
    assert target.exists()


def test_sparse_only_does_not_contact_embedding_server():
    from retrieval.retriever import Retriever
    r = object.__new__(Retriever)
    r.embedder = SimpleNamespace(embed_query=lambda _: pytest.fail('embedding called'))
    r._chunks = {'pr_1': {'chunk_id': 'pr_1', 'date': '2024-01-01'}}
    r._neighbours = {}
    r.sparse_search = lambda *args: ['pr_1']
    assert r.retrieve('query', use_dense=False, use_mmr=False,
                      use_reranker=False)[0]['chunk_id'] == 'pr_1'


def test_resume_requires_identical_inputs(tmp_path):
    path = tmp_path / 'run.json'
    first = bind_run(path, {'dataset': 'a'})
    assert bind_run(path, {'dataset': 'a'}) == first
    with pytest.raises(ValueError, match='fresh'):
        bind_run(path, {'dataset': 'b'})
    assert json.loads(path.read_text()) == first


def test_legacy_checkpoint_is_not_reused(tmp_path):
    checkpoint = tmp_path / 'rows_partial.jsonl'; checkpoint.write_text('{}\n')
    with pytest.raises(ValueError, match='historical'):
        bind_run(tmp_path / 'run.json', {}, [checkpoint])


def test_answer_yield_is_separate_from_refusal_accuracy():
    rows = [{'query_type': 'factual', 'abstained': v} for v in [False, True]]
    rows += [{'query_type': 'unanswerable', 'correct_abstention': True}]
    result = aggregate(rows)
    assert result['factual']['answer_rate'] == .5
    assert result['factual']['false_refusal_rate'] == .5
    assert result['unanswerable']['abstention_accuracy'] == 1


def test_new_empty_lock_cannot_be_stolen(tmp_path):
    from jobs.runner import LockError
    ctx = RepositoryContext.for_ref(parse_repo_url('acme/widgets'), tmp_path).ensure_dirs()
    ctx.lock_path.touch()
    with pytest.raises(LockError):
        RepoLock(ctx).acquire()
    assert ctx.lock_path.exists()


def test_unconfigured_hosted_model_uses_local_tag(monkeypatch):
    import providers
    monkeypatch.delenv('GROQ_API_KEY', raising=False)
    seen = []
    monkeypatch.setattr(providers, '_chat_ollama',
                        lambda prompt, model, *args: seen.append(model) or 'OK')
    text, label = providers.chat('groq', 'hello', model='cloud-only-model')
    assert seen == [providers.REGISTRY['ollama'].default_model]
    assert text == 'OK' and label.startswith('ollama:')
