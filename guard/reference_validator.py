"""Reference validation guard.

Every chunk_id cited inline in an answer must correspond to a chunk that was
actually retrieved and shown to the model. Any citation that does not is flagged
as a fabricated reference.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from generation.answerer import extract_citations


def _base_id(chunk_id: str) -> str:
    """Strip a split suffix: ``pr_101#2`` -> ``pr_101``."""
    return chunk_id.split("#", 1)[0]


_MIN_SHA_PREFIX = 7  # git short-sha length; safe against accidental collisions


def _citation_matches(cid: str, retrieved_ids: set[str],
                      retrieved_bases: set[str]) -> bool:
    """Whether a cited id resolves to a retrieved chunk.

    Exact or base-id match, plus commit-sha *prefix* tolerance so a citation
    like ``commit_feed3003`` still matches the chunk id ``commit_feed30030000``
    (the chunker keys commits on the 12-char sha, but models often abbreviate).
    """
    return bool(resolve_citation_ids(cid, retrieved_ids))


def resolve_citation_ids(cid: str, retrieved_ids) -> list[str]:
    """Resolve exact chunks, unsuffixed records, or unambiguous short SHAs.

    An explicit split suffix must exist; a fabricated sibling is not evidence.
    All consumers (validation, NLI, UI) use the same resolution rules.
    """
    ids = set(retrieved_ids)
    if cid in ids:
        return [cid]
    if "#" in cid:
        return []
    base = _base_id(cid)
    matches = sorted(i for i in ids if _base_id(i) == base)
    if matches:
        return matches
    if base.startswith("commit_"):
        sha = base[len("commit_"):]
        if len(sha) >= _MIN_SHA_PREFIX:
            bases = {_base_id(i) for i in ids
                     if i.startswith("commit_")
                     and _base_id(i)[len("commit_"):].startswith(sha)}
            if len(bases) == 1:
                return sorted(i for i in ids if _base_id(i) in bases)
    return []


_BARE_NUMBER_RE = re.compile(
    r"\[\s*(?:(pr|pull request|issue)\s*)?#?\s*(\d{1,7})\s*\]", re.IGNORECASE)
_BARE_SHA_RE = re.compile(r"\[\s*([0-9a-f]{7,40})\s*\]")


def canonicalise_citations(text: str, retrieved_chunks) -> str:
    """Rewrite bare citations such as ``[14616]`` to the retrieved record's id.

    A small model sometimes cites ``PR [14616]`` instead of ``[pr_14616]``. The
    bracket is rewritten only when exactly one retrieved PR or issue has that
    number (a ``PR``/``issue`` prefix inside the bracket narrows the choice), or
    exactly one retrieved commit starts with a bare SHA. Anything ambiguous or
    absent from the retrieved set is left unchanged, so a citation can never be
    created for a record the model was not shown. Idempotent.
    """
    if not text:
        return text or ""
    ids = [c["chunk_id"] if isinstance(c, dict) else str(c) for c in retrieved_chunks]
    bases = {_base_id(i) for i in ids}

    def number(match: re.Match) -> str:
        kind, num = (match.group(1) or "").lower(), match.group(2)
        kinds = (("pr",) if kind in {"pr", "pull request"} else
                 ("issue",) if kind == "issue" else ("pr", "issue"))
        found = [f"{k}_{num}" for k in kinds if f"{k}_{num}" in bases]
        return f"[{found[0]}]" if len(found) == 1 else match.group(0)

    def sha(match: re.Match) -> str:
        prefix = match.group(1).lower()
        found = sorted(b for b in bases if b.startswith("commit_")
                       and b[len("commit_"):].startswith(prefix))
        return f"[{found[0]}]" if len(found) == 1 else match.group(0)

    text = _BARE_NUMBER_RE.sub(number, text)
    return _BARE_SHA_RE.sub(sha, text)


@dataclass
class ReferenceReport:
    valid_citations: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    uncited: bool = False        # answer made claims but cited nothing

    @property
    def is_valid(self) -> bool:
        return not self.invalid_citations


def validate_references(
    answer_text: str, retrieved_chunks: list[dict[str, Any]]
) -> ReferenceReport:
    """Check that all inline citations resolve to retrieved chunks."""
    retrieved_ids = {c["chunk_id"] for c in retrieved_chunks}
    retrieved_bases = {_base_id(cid) for cid in retrieved_ids}

    cited = extract_citations(canonicalise_citations(answer_text, retrieved_chunks))
    valid, invalid = [], []
    for cid in cited:
        if _citation_matches(cid, retrieved_ids, retrieved_bases):
            valid.append(cid)
        else:
            invalid.append(cid)

    return ReferenceReport(
        valid_citations=valid,
        invalid_citations=invalid,
        uncited=(len(cited) == 0),
    )
