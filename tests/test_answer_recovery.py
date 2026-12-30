"""Recovery must retain useful evidence without presenting a rejected draft."""
from types import SimpleNamespace

import pytest

import config
import providers
from generation.answerer import Answerer, GenerationError
from guard.nli_verifier import ClaimVerdict, NLIReport
from guard.reference_validator import validate_references
from query_pipeline import Attempt, finalize_attempt


def test_neutral_draft_returns_verbatim_sources_without_guard_credit():
    chunks = [dict(chunk_id='commit_abcdef123456', text='Add ascii_only option to StringConstraints (#12907)')]
    draft = 'The option is faster [commit_abcdef123456].'
    attempt = Attempt(chunks, draft, validate_references(draft, chunks),
                      NLIReport([ClaimVerdict(draft, ['commit_abcdef123456'], .01, .01, 'unverified')]),
                      False, 1, 1)
    result = finalize_attempt(attempt, 'Why add ascii_only?')
    assert result.evidence_only and not result.guard_pass and not result.refusal
    assert chunks[0]['text'] in result.text
    assert 'The option is faster' not in result.text
    from eval.run import _cited_ids, did_abstain
    assert did_abstain(result) and _cited_ids(result) == []


@pytest.mark.parametrize('status', ['contradicted', 'uncited'])
def test_unsafe_draft_is_refused_instead_of_recovered(status):
    chunks = [dict(chunk_id='pr_1', text='All tests passed.')]
    draft = 'All tests failed [pr_1].' if status == 'contradicted' else 'All tests failed.'
    report = NLIReport([ClaimVerdict(draft, ['pr_1'], 0, .98, status)])
    result = finalize_attempt(Attempt(chunks, draft, validate_references(draft, chunks), report, False, 1, 1))
    assert result.refusal and not result.evidence_only and draft not in result.text


def test_partial_citation_does_not_display_uncited_generated_sentence():
    chunks = [dict(chunk_id='pr_1', text='The benchmark tests were excluded to speed up coverage processing.')]
    draft = 'It is twice as fast. Benchmark tests were excluded [pr_1].'
    report = NLIReport([ClaimVerdict('It is twice as fast.', [], 0, 0, 'uncited'),
                        ClaimVerdict('Benchmark tests were excluded [pr_1].', ['pr_1'], .9, 0, 'entailed')])
    result = finalize_attempt(Attempt(chunks, draft, validate_references(draft, chunks), report, False, 1, 1))
    assert result.evidence_only and not result.guard_pass
    assert 'twice as fast' not in result.text and chunks[0]['text'] in result.text


def test_fabricated_citation_cannot_trigger_source_excerpts():
    chunks = [dict(chunk_id='pr_1', text='All tests passed.')]
    draft = 'All tests passed [pr_999].'
    report = NLIReport([ClaimVerdict(draft, ['pr_999'], 0, 0, 'unverified')])
    result = finalize_attempt(Attempt(chunks, draft, validate_references(draft, chunks), report, False, 1, 1))
    assert result.refusal and not result.evidence_only


def test_cloud_chain_skips_primary_and_runs_local_only_once(monkeypatch):
    monkeypatch.setattr(config, 'GENERATION_PROVIDER', 'api')
    monkeypatch.setattr(config, 'GENERATION_API_KEY', 'test')
    monkeypatch.setattr(config, 'GENERATION_API_BASE_URL', providers.REGISTRY['groq'].base_url)
    monkeypatch.setattr(config, 'GENERATION_API_MODEL', 'primary')
    monkeypatch.setattr(config, 'GENERATION_API_FALLBACK', True)
    monkeypatch.setattr(config, 'GENERATION_CHAIN', ['groq:primary', 'nvidia:backup', 'nvidia:backup', 'ollama:other'])
    monkeypatch.setattr(providers.Provider, 'api_key', property(lambda self: 'test'))
    seen = []
    def primary(self, messages):
        seen.append('primary')
        raise GenerationError('404 model retired')
    def cloud(p, prompt, model, temperature, timeout):
        seen.append(p.name + ':' + model)
        raise providers.ProviderError('down')
    def local(self, messages):
        seen.append('local')
        return 'Local answer [pr_1].'
    monkeypatch.setattr(Answerer, '_chat_api', primary)
    monkeypatch.setattr(providers, '_chat_openai_compatible', cloud)
    monkeypatch.setattr(providers, '_chat_ollama', lambda *args: pytest.fail('local must run through Answerer once'))
    monkeypatch.setattr(Answerer, '_chat_ollama', local)
    result = Answerer(use_chain=True).answer('q', [dict(chunk_id='pr_1', text='source')])
    assert seen == ['primary', 'nvidia:backup', 'local']
    assert result.fell_back and result.model == config.GENERATION_MODEL


def test_fallback_budget_does_not_repeat_timed_out_provider(monkeypatch):
    monkeypatch.setattr(providers.Provider, 'api_key', property(lambda self: 'test'))
    clock = [0.0]
    monkeypatch.setattr(providers.time, 'monotonic', lambda: clock[0])
    seen = []
    def timeout(p, prompt, model, temperature, timeout):
        seen.append((p.name, timeout))
        clock[0] += timeout
        raise providers.ProviderError('timed out')
    monkeypatch.setattr(providers, '_chat_openai_compatible', timeout)
    with pytest.raises(providers.ProviderError, match='time budget'):
        providers.chat_chain(['groq:a', 'nvidia:b'], 'q', include_local=False, timeout=20, max_elapsed=5)
    assert seen == [('groq', 5)]


def test_primary_retries_share_one_time_budget(monkeypatch):
    import requests
    import generation.answerer as module
    clock = [0.0]
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(config, 'GENERATION_API_MAX_RETRIES', 3)
    monkeypatch.setattr(config, 'GENERATION_API_BACKOFF_BASE', 2)
    seen = []
    def busy(*args, **kwargs):
        seen.append(kwargs['timeout'])
        clock[0] += 4
        return SimpleNamespace(status_code=503, text='service unavailable', headers={})
    monkeypatch.setattr(requests, 'post', busy)
    monkeypatch.setattr(module.time, 'sleep', lambda seconds: pytest.fail('cannot wait past the remaining budget'))
    with pytest.raises(GenerationError, match='503'):
        Answerer(api_timeout=5)._chat_api([dict(role='user',content='q')])
    assert seen == [5]
