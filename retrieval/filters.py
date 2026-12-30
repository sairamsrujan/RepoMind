"""Date-range / source-type filters applied to the candidate pool.

Filters are applied *before* merging (they shrink the candidate pool), never
as a post-hoc filter on the final answer — so a date-scoped question retrieves
only in-scope evidence.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class RetrievalFilters:
    """Optional constraints on which chunks are retrievable."""

    source_types: tuple[str, ...] | None = None
    since: str | None = None          # ISO date lower bound (inclusive)
    until: str | None = None          # ISO date upper bound (inclusive)

    def is_empty(self) -> bool:
        return not (self.source_types or self.since or self.until)


def build_chroma_where(filters: RetrievalFilters | None,
                       available_dates=None) -> dict[str, Any] | None:
    """Translate filters into a Chroma ``where`` clause (or None)."""
    if filters is None or filters.is_empty():
        return None
    clauses: list[dict[str, Any]] = []
    if filters.source_types:
        clauses.append({"source_type": {"$in": list(filters.source_types)}})
    if filters.since or filters.until:
        # Chroma range operators accept numbers, not ISO date strings. Match
        # known in-window dates using $in, preserving existing on-disk indexes.
        if available_dates is None:
            raise ValueError("available_dates is required for date filtering")
        predicate = make_predicate(RetrievalFilters(since=filters.since, until=filters.until))
        dates = sorted({d for d in available_dates if predicate({"date": d})})
        clauses.append({"date": {"$in": dates or ["__no_matching_date__"]}})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def make_predicate(
    filters: RetrievalFilters | None,
) -> Callable[[dict[str, Any]], bool]:
    """A Python predicate mirroring the Chroma filter, for BM25 pre-filtering."""
    if filters is None or filters.is_empty():
        return lambda chunk: True

    def _pred(chunk: dict[str, Any]) -> bool:
        if filters.source_types and chunk.get("source_type") not in filters.source_types:
            return False
        date = chunk.get("date") or ""
        # Chunks lacking a date are only excluded when a bound is set.
        if filters.since:
            if not date or date < filters.since:
                return False
        if filters.until:
            # A date-only upper bound includes the entire calendar day.
            compared = date[:10] if len(filters.until) == 10 else date
            if not date or compared > filters.until:
                return False
        return True

    return _pred
