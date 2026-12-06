"""Core half-open window overlap detector, optimistic lock guard, and DAG/cache invalidation."""

from __future__ import annotations

import datetime as dt
from typing import Any

from clinical_rag_guard.core.guideline_wal_db import canonical_sha256, parse_utc_iso
from clinical_rag_guard.edition_revocation_hub.contracts import (
    EditionOverlapConflict,
    GuidelineEditionRecord,
    StageCacheKey,
)


def format_utc_iso(value: dt.datetime) -> str:
    """Format a timezone-aware datetime as canonical UTC ISO-8601 string."""
    return value.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_half_open_window(effective_from: str, effective_until: str) -> tuple[dt.datetime, dt.datetime]:
    """Validate that a guideline effective window [effective_from, effective_until) is strictly positive."""
    start_dt = parse_utc_iso(effective_from)
    end_dt = parse_utc_iso(effective_until)
    if end_dt <= start_dt:
        raise ValueError(
            f"Invalid half-open effective window: effective_until ({effective_until}) "
            f"must be strictly greater than effective_from ({effective_from})"
        )
    return start_dt, end_dt


def compute_half_open_overlap(
    start_a: dt.datetime,
    end_a: dt.datetime,
    start_b: dt.datetime,
    end_b: dt.datetime,
) -> tuple[dt.datetime, dt.datetime] | None:
    """Return overlap interval (lo, hi) iff half-open windows [start_a, end_a) and [start_b, end_b) intersect.

    Adjacent windows such as [2024-01-01, 2025-06-01) and [2025-06-01, 2027-01-01) have
    lo == hi and therefore do NOT overlap.
    """
    lo = max(start_a, start_b)
    hi = min(end_a, end_b)
    if lo < hi:
        return lo, hi
    return None


def find_overlapping_active_editions(
    candidate: GuidelineEditionRecord,
    existing_editions: list[GuidelineEditionRecord],
) -> tuple[EditionOverlapConflict, ...]:
    """Detect active edition window overlaps within the same guideline_code family."""
    if candidate.status != "ACTIVE":
        return ()
    cand_start, cand_end = validate_half_open_window(candidate.effective_from, candidate.effective_until)
    conflicts: list[EditionOverlapConflict] = []
    for existing in existing_editions:
        if existing.edition_id == candidate.edition_id:
            continue
        if existing.guideline_code != candidate.guideline_code:
            continue
        if existing.status != "ACTIVE":
            continue
        ex_start, ex_end = validate_half_open_window(existing.effective_from, existing.effective_until)
        overlap = compute_half_open_overlap(cand_start, cand_end, ex_start, ex_end)
        if overlap is not None:
            ov_start, ov_end = overlap
            conflict_id = canonical_sha256(
                {
                    "candidate": candidate.edition_id,
                    "existing": existing.edition_id,
                    "start": format_utc_iso(ov_start),
                    "end": format_utc_iso(ov_end),
                }
            )[:16]
            conflicts.append(
                EditionOverlapConflict(
                    conflict_id=f"OVL-{conflict_id}",
                    candidate_edition_id=candidate.edition_id,
                    guideline_code=candidate.guideline_code,
                    conflicting_edition_id=existing.edition_id,
                    overlap_start=format_utc_iso(ov_start),
                    overlap_end=format_utc_iso(ov_end),
                )
            )
    conflicts.sort(key=lambda item: (item.conflicting_edition_id, item.overlap_start))
    return tuple(conflicts)


def check_optimistic_lock_version(current_version: int, expected_version: int) -> bool:
    """Verify optimistic concurrency token before state mutation."""
    return int(current_version) == int(expected_version)


def classify_edition_at_timestamp(edition: GuidelineEditionRecord, query_dt: dt.datetime) -> str:
    """Classify an edition at query_dt using half-open [effective_from, effective_until) semantics.

    Lifecycle status rules:

    * ``REVOKED`` is a global safety kill and is never active at any timestamp.
    * ``QUARANTINED`` is held outside the official pool until explicit promotion.
    * ``SUPERSEDED`` marks a closed succession source whose validity was truncated to the
      adjudicated cutover. Its *truncated* half-open window still governs point-in-time
      questions at/before the cutover (so cross-shift follow-ups do not flip basis
      mid-window); after ``effective_until`` it classifies as ``OUT_OF_WINDOW``.
    * ``ACTIVE`` editions are classified purely by their window.
    """
    if edition.status == "REVOKED":
        return "REVOKED"
    if edition.status == "QUARANTINED":
        return "QUARANTINED"
    # ACTIVE editions and succession-closed SUPERSEDED sources are both governed by
    # their (possibly truncated) half-open window at the query timestamp.
    start_dt, end_dt = validate_half_open_window(edition.effective_from, edition.effective_until)
    if start_dt <= query_dt < end_dt:
        return "ACTIVE"
    return "OUT_OF_WINDOW"


def detect_stage_graph_cycles(stage_edges: dict[str, list[str] | tuple[str, ...]]) -> list[list[str]]:
    """Detect cycles in a multi-stage RAG feature/cache dependency graph via deterministic DFS."""
    state: dict[str, int] = {}
    stack: list[str] = []
    cycles: list[list[str]] = []

    def visit(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for neighbor in sorted(stage_edges.get(node, ())):
            st = state.get(neighbor, 0)
            if st == 1:
                idx = stack.index(neighbor)
                cycles.append(stack[idx:] + [neighbor])
            elif st == 0:
                visit(neighbor)
        stack.pop()
        state[node] = 2

    all_nodes = sorted(set(stage_edges.keys()) | {dst for dsts in stage_edges.values() for dst in dsts})
    for node in all_nodes:
        if state.get(node, 0) == 0:
            visit(node)
    return cycles


def build_invalidation_fingerprint(
    *,
    code_version: str,
    edition_digest: str,
    acl_digest: str,
    config_digest: str,
    scope_payload: dict[str, Any] | None = None,
) -> StageCacheKey:
    """Construct a composite cache key that invalidates whenever upstream editions, ACL, or config change."""
    key_material = {
        "code_version": code_version,
        "edition_digest": edition_digest,
        "acl_digest": acl_digest,
        "config_digest": config_digest,
        "scope": scope_payload or {},
    }
    digest = canonical_sha256(key_material)
    return StageCacheKey(
        code_version=code_version,
        edition_digest=edition_digest,
        acl_digest=acl_digest,
        config_digest=config_digest,
        cache_key=digest,
    )
