"""Phase B: the answer pipeline with an optional adaptive verification retry.

This is plain, deterministic Python — no orchestration framework. It ties
together the existing retriever, answerer, and hallucination guard, and adds one
feedback step: if the guard rejects the answer and
``config.ENABLE_ADAPTIVE_RETRY`` is on, it retries **exactly once** with a
widened retrieval strategy (bigger dense+BM25 pools, MMR skipped so the
highest-scoring evidence is kept, reranker still on) and claim-level feedback.
If the retry is still
rejected, it withholds the draft and returns source excerpts or a refusal.

With ``ENABLE_ADAPTIVE_RETRY = False`` there is one attempt; rejection still
withholds the draft. Retry controls recovery, never whether verification applies.

Import-safe for the live path: imports only ``config``, ``guard/``, and the
standard library. It never imports from ``eval/``.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

import config
from guard.reference_validator import (canonicalise_citations, resolve_citation_ids,
                                       validate_references)

REFUSAL_TEXT = (
    "I could not find sufficient evidence in the indexed history to answer this "
    "question with confidence. The retrieved material below did not support a "
    "verifiable answer, so rather than guess I'm declining to answer. You can "
    "see what was retrieved under “Evidence used”, try rephrasing the "
    "question, or widen the indexed date range."
)


@dataclass
class Attempt:
    chunks: list[dict[str, Any]]
    text: str
    ref_report: Any
    nli_report: Any
    guard_pass: bool
    generation_ms: float
    guard_ms: float
    empty: bool = False
    model: str = ""              # model that actually produced the text
    fell_back: bool = False      # cloud generation failed -> local answered
    fallback_reason: str = ""
    guard_applied: bool = True
    raw_text: str = ""           # the model's draft before citation clean-up


@dataclass
class PipelineResult:
    empty: bool
    chunks: list[dict[str, Any]]
    text: str                       # what to DISPLAY (answer or refusal)
    ref_report: Any                 # guard report for the model's final answer
    nli_report: Any
    guard_pass: bool
    generation_ms: float
    guard_ms: float
    model: str = ""              # model that actually produced the text
    fell_back: bool = False      # cloud generation failed -> local answered
    fallback_reason: str = ""
    retry_attempted: bool = False
    retry_reason: str = ""
    retry_succeeded: bool = False
    refusal: bool = False        # guard rejected; no verified answer is displayed
    declined: bool = False       # the model itself found nothing to answer with
    evidence_only: bool = False  # source excerpts, never a verified explanation


# A model that correctly finds nothing writes "there is no evidence…" and cites
# the chunks it looked at. Those citations are real and the statement is
# entailed, so the guard passes it — and the UI then showed green "verified"
# badges on what is actually a non-answer, which reads as success. Detecting
# this lets the interface say "nothing found" instead of implying it answered.
#
# Lives here, not in eval/, because the live app must not import from eval/
# (see the architectural rule in README). eval/run.py imports THIS.
_DECLINED_RE = re.compile(
    r"\b(do(?:es)?\s+not\s+(?:contain|cover|mention|include)|insufficient|"
    r"cannot\s+(?:answer|provide|find|determine)|not\s+covered|outside\s+the\s+"
    r"indexed|no\s+(?:information|evidence)|declin\w+\s+to\s+answer|"
    r"unable\s+to\s+answer|"
    # Phrasings seen in the 2026-12 benchmark run that the pattern above
    # missed. Each one names the evidence, so a description of code behaviour
    # ("the parser does not provide a hook") is not mistaken for a decline.
    r"(?:evidence|context|records?|sources?|documents?)\s+(?:\w+\s+){0,2}?"
    r"do(?:es)?\s+not\s+(?:provide|specify|state|explain|discuss|say|indicate)|"
    r"not\s+(?:explicitly\s+)?(?:stated|mentioned|described|explained|specified)"
    r"\s+in\s+the\s+(?:provided\s+|given\s+|retrieved\s+)?"
    r"(?:evidence|context|records?|sources?|documents?))\b", re.IGNORECASE)


def looks_like_declination(text: str) -> bool:
    """True when an answer is really a statement that nothing was found."""
    return bool(_DECLINED_RE.search(text or ""))


def guard_reason(ref_report, nli_report) -> str:
    """Short human-readable reason a guard verdict failed (or 'ok')."""
    parts = []
    if ref_report is not None and ref_report.invalid_citations:
        parts.append(f"fabricated_citations={len(ref_report.invalid_citations)}")
    if nli_report is not None and nli_report.contradicted:
        parts.append(f"contradicted_claims={len(nli_report.contradicted)}")
    if ref_report is not None and ref_report.uncited:
        parts.append("no_citations")
    if nli_report is not None and nli_report.unverified:
        parts.append(f"unverified_claims={len(nli_report.unverified)}")
    uncited = sum(c.status == "uncited" for c in getattr(nli_report, "claims", []))
    if uncited:
        parts.append(f"uncited_claims={uncited}")
    if nli_report is not None and hasattr(nli_report, "claims") and not nli_report.claims:
        parts.append("no_verifiable_claims")
    return "; ".join(parts) if parts else "ok"


def run_attempt(
    retriever, answerer, nli_verifier, question: str, since: str, until: str,
    *, use_mmr: bool | None = None, use_reranker: bool = True, use_dense: bool = True,
    use_sparse: bool = True, use_graph: bool = True, dense_k: int | None = None,
    sparse_k: int | None = None, trace: dict | None = None,
    use_guard: bool = True, feedback: str = "",
) -> Attempt:
    """One full retrieve → generate → guard pass. No retry logic here.

    The ``use_*`` flags let the offline ablation isolate retrieval channels /
    stages; all default to the live pipeline's values, so callers that omit them
    (e.g. :func:`answer_query`) behave exactly as before.
    """
    chunks = retriever.retrieve(
        question, use_mmr=use_mmr, use_reranker=use_reranker, use_dense=use_dense,
        use_sparse=use_sparse, use_graph=use_graph, dense_k=dense_k,
        sparse_k=sparse_k, trace=trace,
    )
    if not chunks:
        return Attempt(chunks=[], text="", ref_report=None, nli_report=None,
                       guard_pass=False, generation_ms=0.0, guard_ms=0.0,
                       empty=True)

    _g0 = time.perf_counter()
    correction = dict(feedback=feedback) if feedback else {}
    result = answerer.answer(question, chunks, since, until, **correction)
    generation_ms = (time.perf_counter() - _g0) * 1000.0
    # "[14616]" -> "[pr_14616]" when exactly one retrieved record matches, so the
    # guard checks, and the interface links, what the model meant to cite.
    text = canonicalise_citations(result.text, chunks)

    _guard0 = time.perf_counter()
    ref_report = validate_references(text, chunks)
    nli_report = nli_verifier.verify(text, chunks) if use_guard else None
    guard_ms = (time.perf_counter() - _guard0) * 1000.0

    # An answer that asserts things and cites nothing is unverifiable.
    # Refusal wording is not proof: a mixed answer can say "no evidence" and
    # then invent a factual claim. Rejected text is replaced by our own refusal.
    guard_pass = bool(use_guard and ref_report.is_valid
                      and nli_report.is_grounded and not ref_report.uncited)
    return Attempt(model=getattr(result, "model", ""),
                   fell_back=getattr(result, "fell_back", False),
                   fallback_reason=getattr(result, "fallback_reason", ""),
                   chunks=chunks, text=text, ref_report=ref_report,
                   nli_report=nli_report, guard_pass=guard_pass,
                   generation_ms=generation_ms, guard_ms=guard_ms,
                   guard_applied=use_guard, raw_text=result.text)


def source_excerpts(attempt: Attempt, question: str = "") -> str:
    """Quote retrieved sources when NLI cannot verify a cited explanation.

    No generated assertion survives this fallback. Paragraphs are selected for
    relevance, kept in source order, and copied verbatim into text code blocks.
    This is evidence for the user to inspect, not a successful guarded answer.
    """
    ignored = set('the a an of to in for and or was were is are this that it what why how added option problem intended solve'.split())
    terms = set(re.findall(r'[\w.-]+', (question + ' ' + attempt.text).lower())) - ignored
    chunks = {c['chunk_id']: c for c in attempt.chunks}
    selected, seen = [], set()
    for cid in attempt.ref_report.valid_citations:
        for resolved in resolve_citation_ids(cid, chunks):
            if resolved in seen or len(selected) >= 3:
                continue
            seen.add(resolved)
            text = chunks[resolved].get('text', '').strip()
            paragraphs = [(i, p.strip()) for i, p in enumerate(re.split(r'\n\s*\n', text))
                          if p.strip() and len(p.strip()) <= 1500]
            usable = [(i, p) for i, p in paragraphs
                      if not re.match(r'(?:Issue|Pull Request) #\d+:', p)
                      and '- [x]' not in p and '- [ ]' not in p
                      and not p.startswith('###')]
            if not usable:
                usable = paragraphs
            ranked = sorted(usable, key=lambda pair: (
                -len(terms & set(re.findall(r'[\w.-]+', pair[1].lower()))), pair[0]))[:2]
            excerpt = '\n\n'.join(p for _, p in sorted(ranked))
            if not excerpt:
                continue
            fence = '`' * max(3, 1 + max((len(m.group()) for m in re.finditer(r'`+', excerpt)), default=0))
            selected.append(f'[{resolved}]\n\n{fence}text\n{excerpt}\n{fence}')
    return ('The generated explanation could not be verified. These are excerpts '
            'from the cited sources:\n\n' + '\n\n'.join(selected)) if selected else ''


def finalize_attempt(attempt: Attempt, question: str = "") -> PipelineResult:
    """Apply the display policy to a single guarded attempt."""
    rejected = not attempt.empty and not attempt.guard_pass
    report = attempt.nli_report
    neutral_only = (rejected and attempt.ref_report.is_valid
                    and not attempt.ref_report.uncited and report is not None
                    and bool(report.claims)
                    and any(c.status in {'unverified', 'uncited'} for c in report.claims)
                    and all(c.status in {'entailed', 'unverified', 'uncited'} for c in report.claims)
                    and not looks_like_declination(attempt.text))
    excerpts = source_excerpts(attempt, question) if neutral_only else ''
    return PipelineResult(
        empty=attempt.empty, chunks=attempt.chunks,
        text=excerpts or (REFUSAL_TEXT if rejected else attempt.text),
        ref_report=attempt.ref_report, nli_report=attempt.nli_report,
        guard_pass=attempt.guard_pass, generation_ms=attempt.generation_ms,
        guard_ms=attempt.guard_ms, model=attempt.model,
        fell_back=attempt.fell_back, fallback_reason=attempt.fallback_reason,
        refusal=rejected and not excerpts, evidence_only=bool(excerpts),
        declined=not rejected and looks_like_declination(attempt.text))


def answer_query(
    retriever, answerer, nli_verifier, question: str, since: str, until: str,
    trace: dict | None = None,
) -> PipelineResult:
    """Answer ``question``, retrying once on guard rejection when enabled."""
    first = run_attempt(retriever, answerer, nli_verifier, question, since, until,
                        trace=trace)
    if first.empty:
        return PipelineResult(empty=True, chunks=[], text="", ref_report=None,
                              nli_report=None, guard_pass=False,
                              generation_ms=0.0, guard_ms=0.0)

    # Retry is optional; withholding rejected text is not.
    if first.guard_pass or not config.ENABLE_ADAPTIVE_RETRY:
        return finalize_attempt(first, question)

    # Guard rejected AND retry enabled -> exactly ONE widened retry.
    reason = guard_reason(first.ref_report, first.nli_report)
    feedback = reason + "\n" + "\n".join(
        f"{claim.status}: {claim.claim}" for claim in getattr(first.nli_report, "claims", [])
        if claim.status != "entailed")
    retry = run_attempt(
        retriever, answerer, nli_verifier, question, since, until,
        use_mmr=False,
        dense_k=config.DENSE_TOP_K * config.RETRY_POOL_MULTIPLIER,
        sparse_k=config.SPARSE_TOP_K * config.RETRY_POOL_MULTIPLIER,
        trace=trace, feedback=feedback,
    )

    gen_ms = first.generation_ms + retry.generation_ms
    guard_ms = first.guard_ms + retry.guard_ms

    if not retry.empty and retry.guard_pass:
        return PipelineResult(
            empty=False, chunks=retry.chunks, text=retry.text,
            ref_report=retry.ref_report, nli_report=retry.nli_report,
            guard_pass=True, generation_ms=gen_ms, guard_ms=guard_ms,
            retry_attempted=True, retry_reason=reason, retry_succeeded=True,
            model=retry.model, fell_back=retry.fell_back,
            fallback_reason=retry.fallback_reason,
            declined=looks_like_declination(retry.text))

    # Retry also failed (or produced nothing) -> honest refusal. We keep the
    # retry's guard reports (for metrics) but NEVER display its unverified text.
    final = finalize_attempt(retry if not retry.empty else first, question)
    final.generation_ms, final.guard_ms = gen_ms, guard_ms
    final.retry_attempted, final.retry_reason = True, reason
    return final


def answer_across_repos(question: str, repos, answerer, nli_verifier):
    """Phase F: answer one question independently against several repositories.

    ``repos`` is an iterable of ``(label, retriever, since, until)``. Each repo
    is retrieved from its own index (they are never merged) and answered +
    guarded independently. Returns a list of ``(label, PipelineResult)`` in the
    given order, so the UI can present the answers side by side with citations
    unambiguously attributed to their source repository.
    """
    results = []
    for label, retriever, since, until in repos:
        pr = answer_query(retriever, answerer, nli_verifier, question,
                          since, until)
        results.append((label, pr))
    return results
