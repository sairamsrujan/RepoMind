"""Guard changes made after the 2026-12 benchmark run.

Each change lets the guard *see* support it used to miss; none lowers the bar.
An inherited citation still has to entail its sentence, a rewritten citation
must name a record that was retrieved, and a window must entail on its own.
"""
import pytest

import config
import query_pipeline
from guard.nli_verifier import NLIVerifier, premise_windows, split_claim_lines, split_claims
from guard.reference_validator import canonicalise_citations, validate_references

CHUNKS = [{'chunk_id': 'pr_14616', 'text': 'Handle extra Form parameters.'},
          {'chunk_id': 'issue_754#1', 'text': 'Session management idea.'},
          {'chunk_id': 'commit_da0ffab0b260', 'text': 'Use a class dependency.'}]


@pytest.mark.parametrize('raw, expected', [
    ('Fixed in PR [14616].', 'Fixed in PR [pr_14616].'),
    ('Fixed [#14616].', 'Fixed [pr_14616].'),
    ('Fixed [PR #14616].', 'Fixed [pr_14616].'),
    ('Discussed in [issue 754].', 'Discussed in [issue_754].'),
    ('Changed [da0ffab].', 'Changed [commit_da0ffab0b260].'),
])
def test_bare_citation_is_rewritten_to_the_retrieved_record(raw, expected):
    assert canonicalise_citations(raw, CHUNKS) == expected


@pytest.mark.parametrize('raw', [
    'Fixed in PR [99999].',          # never retrieved: no citation is invented
    'Fixed [issue 14616].',          # wrong type for the only match
    'Use items[0] here.',            # code, not a citation
    'Already cited [pr_14616].',     # canonical form is left alone
])
def test_citation_is_never_invented(raw):
    assert canonicalise_citations(raw, CHUNKS) == raw


def test_ambiguous_number_is_left_unresolved():
    chunks = [{'chunk_id': 'pr_7', 'text': 'a'}, {'chunk_id': 'issue_7', 'text': 'b'}]
    assert canonicalise_citations('See [7].', chunks) == 'See [7].'
    assert canonicalise_citations('See [PR 7].', chunks) == 'See [pr_7].'


def test_rewriting_is_idempotent():
    once = canonicalise_citations('Fixed in PR [14616].', CHUNKS)
    assert canonicalise_citations(once, CHUNKS) == once


def test_reference_validation_accepts_a_rewritten_citation():
    report = validate_references('Fixed in PR [14616].', CHUNKS)
    assert report.valid_citations == ['pr_14616'] and not report.uncited


def test_lines_keep_their_claims_and_split_claims_is_unchanged():
    text = 'A happened. B followed [pr_1].\n\nC is separate.'
    assert split_claim_lines(text) == [['A happened.', 'B followed [pr_1].'], ['C is separate.']]
    assert split_claims(text) == ['A happened.', 'B followed [pr_1].', 'C is separate.']


def _verifier(monkeypatch, entail):
    verifier = NLIVerifier()
    seen = []

    def fake(pairs):
        seen.extend(pairs)
        return [{'entailment': entail(p, h), 'contradiction': 0.0, 'neutral': 0.0}
                for p, h in pairs]
    monkeypatch.setattr(verifier, 'predict_nli_batch', fake)
    return verifier, seen


def test_uncited_sentence_inherits_and_must_still_be_entailed(monkeypatch):
    monkeypatch.setattr(config, 'NLI_INHERIT_LINE_CITATIONS', True)
    chunks = [{'chunk_id': 'pr_1', 'text': 'Benchmarks were excluded to speed up coverage.'}]
    verifier, _ = _verifier(monkeypatch, lambda p, h: 0.9 if 'excluded' in h else 0.1)
    report = verifier.verify('It is twice as fast. Benchmarks were excluded [pr_1].', chunks)
    first, second = report.claims
    assert first.inherited and first.citations == ['pr_1'] and first.status == 'unverified'
    assert second.status == 'entailed' and not second.inherited
    assert not report.is_grounded


def test_inheritance_prefers_the_next_citation_then_the_previous(monkeypatch):
    monkeypatch.setattr(config, 'NLI_INHERIT_LINE_CITATIONS', True)
    chunks = [{'chunk_id': 'pr_1', 'text': 'x'}, {'chunk_id': 'pr_2', 'text': 'y'}]
    verifier, _ = _verifier(monkeypatch, lambda p, h: 0.9)
    report = verifier.verify('Alpha [pr_1]. Beta. Gamma [pr_2]. Delta.', chunks)
    assert [c.citations for c in report.claims] == [['pr_1'], ['pr_2'], ['pr_2'], ['pr_2']]
    assert report.is_grounded


def test_no_inheritance_across_lines(monkeypatch):
    monkeypatch.setattr(config, 'NLI_INHERIT_LINE_CITATIONS', True)
    verifier, _ = _verifier(monkeypatch, lambda p, h: 0.9)
    report = verifier.verify('Everything is secure.\n\nFixed config [pr_1].',
                             [{'chunk_id': 'pr_1', 'text': 'x'}])
    assert report.claims[0].status == 'uncited' and not report.is_grounded


def test_inheritance_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(config, 'NLI_INHERIT_LINE_CITATIONS', False)
    verifier, _ = _verifier(monkeypatch, lambda p, h: 0.9)
    report = verifier.verify('Alpha. Beta [pr_1].', [{'chunk_id': 'pr_1', 'text': 'x'}])
    assert report.claims[0].status == 'uncited'


def test_windows_cover_the_end_of_a_long_passage():
    text = ' '.join(f'word{i}' for i in range(600)) + ' The fix landed in 2.0.'
    windows = premise_windows(text, 1000, 500)
    assert len(windows) > 1 and all(len(w) <= 1000 for w in windows)
    assert any('The fix landed in 2.0.' in w for w in windows)
    assert premise_windows('short', 1000, 500) == ['short']
    assert premise_windows(text, 0, 500) == [text]


def test_support_late_in_a_long_passage_is_found(monkeypatch):
    monkeypatch.setattr(config, 'NLI_WINDOW_CHARS', 1000)
    long_text = 'filler ' * 400 + 'The timeout default was restored.'
    # Pretend the model only "sees" the first 1000 characters of a premise.
    verifier, seen = _verifier(
        monkeypatch, lambda p, h: 0.9 if 'restored' in p[:1000] else 0.05)
    report = verifier.verify('The timeout default was restored [pr_9].',
                             [{'chunk_id': 'pr_9', 'text': long_text}])
    assert report.claims[0].status == 'entailed'
    monkeypatch.setattr(config, 'NLI_WINDOW_CHARS', 0)
    report = verifier.verify('The timeout default was restored [pr_9].',
                             [{'chunk_id': 'pr_9', 'text': long_text}])
    assert report.claims[0].status == 'unverified'


@pytest.mark.parametrize('phrasing', [
    'The evidence does not provide a direct explanation for this choice.',
    'The rationale is not explicitly stated in the provided evidence.',
    'The specific issue is not explicitly mentioned in the provided evidence.',
])
def test_new_declination_phrasings(phrasing):
    assert query_pipeline.looks_like_declination(phrasing)


@pytest.mark.parametrize('answer', [
    'The parser does not provide a hook for comments, so PR 12 added one [pr_12].',
    'Click does not specify a default encoding on Windows [issue_3].',
])
def test_code_behaviour_is_not_a_declination(answer):
    assert not query_pipeline.looks_like_declination(answer)


def test_windows_are_scored_only_when_needed(monkeypatch):
    monkeypatch.setattr(config, 'NLI_WINDOW_CHARS', 1000)
    long_text = 'filler ' * 400 + 'The timeout default was restored.'
    verifier, seen = _verifier(monkeypatch, lambda p, h: 0.9)   # whole passage entails
    report = verifier.verify('The timeout default was restored [pr_9].',
                             [{'chunk_id': 'pr_9', 'text': long_text}])
    assert report.claims[0].status == 'entailed'
    assert len(seen) == 2          # combined + the passage; no windows needed
    verifier, seen = _verifier(monkeypatch, lambda p, h: 0.9 if 'restored' in p[:1000] else 0.05)
    report = verifier.verify('The timeout default was restored [pr_9].',
                             [{'chunk_id': 'pr_9', 'text': long_text}])
    assert report.claims[0].status == 'entailed' and len(seen) > 2
