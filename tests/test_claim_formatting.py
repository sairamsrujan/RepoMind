"""Sentence parsing must preserve citation scope without excusing false claims."""
import pytest
from guard.nli_verifier import NLIVerifier, split_claims

@pytest.mark.parametrize('text', [
    'The crash was fixed. [pr_1]',
    'The crash was fixed.\n[pr_1]',
    '**Answer:**\nThe crash was fixed [pr_1].',
    '## Summary\nThe crash was fixed. 【pr_1】',
])
def test_trailing_citations_stay_with_their_claim(text):
    assert split_claims(text) == ['The crash was fixed [pr_1].']


def test_each_sentence_keeps_its_own_citations():
    assert split_claims('Fixed config. [pr_1] Added caching. [pr_2]') == [
        'Fixed config [pr_1].', 'Added caching [pr_2].']


def test_uncited_assertion_is_not_dropped_or_given_another_claims_citation():
    assert split_claims('Everything is secure.\n\nFixed config [pr_1].') == [
        'Everything is secure.', 'Fixed config [pr_1].']
    assert split_claims('## Everything is secure\nFixed config [pr_1].')[0] == '## Everything is secure'


def test_formatting_cannot_make_a_contradiction_pass(monkeypatch):
    verifier = NLIVerifier()
    monkeypatch.setattr(verifier, 'predict_nli_batch', lambda pairs: [
        {'entailment': .01, 'contradiction': .98, 'neutral': .01} for _ in pairs])
    report = verifier.verify('**Answer:**\nThe tests failed. [pr_1]', [
        {'chunk_id': 'pr_1', 'text': 'All tests passed.'}])
    assert len(report.claims) == 1
    assert report.claims[0].status == 'contradicted'
    assert not report.is_grounded


def test_abbreviation_does_not_split_a_supported_cloud_answer():
    text = 'Validate pinned dependencies (e.g.\u202fpydantic-core) during builds. [pr_13037]'
    claims = split_claims(text)
    assert len(claims) == 1
    assert '[pr_13037]' in claims[0]
    assert 'e.g.' in claims[0]
