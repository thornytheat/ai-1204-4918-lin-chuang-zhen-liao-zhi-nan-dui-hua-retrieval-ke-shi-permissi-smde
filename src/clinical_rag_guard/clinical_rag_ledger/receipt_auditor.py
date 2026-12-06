"""Cross-module zero-leakage auditor, interception classifier, and receipt compiler."""

from __future__ import annotations

from collections import Counter
from typing import Any

from clinical_rag_guard.clinical_hybrid_search.contracts import HybridSearchResponse
from clinical_rag_guard.clinical_rag_ledger.contracts import (
    ClinicalQaReceipt,
    InterceptionAuditEvent,
    LeakageAssertionReport,
    LedgerPolicyConfig,
)
from clinical_rag_guard.core.guideline_wal_db import canonical_sha256, utc_now_iso
from clinical_rag_guard.dept_acl_prefilter.contracts import DoctorIdentity
from clinical_rag_guard.dialogue_coref_resolver.contracts import ResolvedClinicalQuery
from clinical_rag_guard.edition_revocation_hub.contracts import ActiveEditionSnapshot
from clinical_rag_guard.evidence_cross_reranker.contracts import RerankedAnswerBundle


class ClinicalLeakageViolationError(RuntimeError):
    """Raised when a revoked edition or unauthorized department clause leaks into final citations."""


def evaluate_zero_leakage(
    *,
    answer_bundle: RerankedAnswerBundle,
    search_response: HybridSearchResponse,
    snapshot: ActiveEditionSnapshot,
) -> LeakageAssertionReport:
    """Verify that every cited clause belongs to an active edition and was never ACL-denied."""
    active_editions = set(snapshot.active_edition_ids)
    revoked_editions = set(snapshot.revoked_edition_ids) | set(snapshot.out_of_window_edition_ids) | set(
        snapshot.quarantined_edition_ids
    )
    acl_denied_clauses = {
        s.clause_id
        for s in search_response.suppressed
        if s.suppression_stage == "DEPT_ACL_PREFILTER"
    }
    authorized_hit_clauses = {hit.clause.clause_id for hit in search_response.hits}

    revoked_violations: list[str] = []
    unauthorized_violations: list[str] = []

    for cit in answer_bundle.citations:
        if cit.edition_id in revoked_editions or cit.edition_id not in active_editions:
            revoked_violations.append(f"{cit.clause_id}@{cit.edition_id}")
        if cit.clause_id in acl_denied_clauses or cit.clause_id not in authorized_hit_clauses:
            unauthorized_violations.append(f"{cit.clause_id}@{cit.edition_id}")

    return LeakageAssertionReport(
        zero_revoked_verified=len(revoked_violations) == 0,
        zero_unauthorized_verified=len(unauthorized_violations) == 0,
        revoked_violations=tuple(revoked_violations),
        unauthorized_violations=tuple(unauthorized_violations),
    )


def classify_interception_events(
    receipt_id: str,
    search_response: HybridSearchResponse,
    recorded_at: str,
) -> tuple[tuple[InterceptionAuditEvent, ...], dict[str, int]]:
    """Transform M4 pre-filter suppression records into structured audit interception events."""
    events: list[InterceptionAuditEvent] = []
    counts: Counter[str] = Counter()

    for idx, sup in enumerate(search_response.suppressed, 1):
        if sup.suppression_stage == "DEPT_ACL_PREFILTER":
            kind = "ACL_DENIED"
        elif sup.reason_code == "EDITION_REVOKED_PREFILTER":
            kind = "REVOKED_EDITION_BLOCKED"
        elif sup.reason_code == "EDITION_QUARANTINED_PREFILTER":
            kind = "QUARANTINED_EDITION_BLOCKED"
        else:
            kind = "OUT_OF_WINDOW_BLOCKED"
        counts[kind] += 1
        event_id = f"AUD-{canonical_sha256({'receipt_id': receipt_id, 'idx': idx, 'clause': sup.clause_id})[:14]}"
        events.append(
            InterceptionAuditEvent(
                event_id=event_id,
                receipt_id=receipt_id,
                event_kind=kind,
                edition_id=sup.edition_id,
                clause_id=sup.clause_id,
                reason_code=sup.reason_code,
                detail=sup.detail,
                recorded_at=recorded_at,
            )
        )

    summary_counts = {
        "ACL_DENIED": counts.get("ACL_DENIED", 0),
        "REVOKED_EDITION_BLOCKED": counts.get("REVOKED_EDITION_BLOCKED", 0),
        "QUARANTINED_EDITION_BLOCKED": counts.get("QUARANTINED_EDITION_BLOCKED", 0),
        "OUT_OF_WINDOW_BLOCKED": counts.get("OUT_OF_WINDOW_BLOCKED", 0),
        "TOTAL_SUPPRESSED": len(events),
    }
    return tuple(events), summary_counts


def compile_clinical_qa_receipt(
    *,
    doctor: DoctorIdentity,
    resolved_query: ResolvedClinicalQuery,
    search_response: HybridSearchResponse,
    snapshot: ActiveEditionSnapshot,
    answer_bundle: RerankedAnswerBundle,
    policy: LedgerPolicyConfig,
    created_at: str | None = None,
) -> tuple[ClinicalQaReceipt, tuple[InterceptionAuditEvent, ...]]:
    """Compile a fully traceable ClinicalQaReceipt and enforce zero-leakage invariants."""
    timestamp = created_at or utc_now_iso()
    leakage = evaluate_zero_leakage(
        answer_bundle=answer_bundle,
        search_response=search_response,
        snapshot=snapshot,
    )
    if policy.require_zero_revoked_citations and not leakage.zero_revoked_verified:
        raise ClinicalLeakageViolationError(
            f"Revoked edition citation leak detected: {', '.join(leakage.revoked_violations)}"
        )
    if policy.require_zero_unauthorized_citations and not leakage.zero_unauthorized_verified:
        raise ClinicalLeakageViolationError(
            f"Unauthorized ACL citation leak detected: {', '.join(leakage.unauthorized_violations)}"
        )

    receipt_seed: dict[str, Any] = {
        "session_id": resolved_query.session_id,
        "doctor_id": doctor.doctor_id,
        "query": resolved_query.rewritten_query,
        "cache_key": search_response.cache_key,
        "decision_status": answer_bundle.decision_status,
        "created_at": timestamp,
    }
    receipt_id = f"RCP-{canonical_sha256(receipt_seed)[:16]}"
    events, counts = classify_interception_events(receipt_id, search_response, timestamp)

    receipt = ClinicalQaReceipt(
        receipt_id=receipt_id,
        session_id=resolved_query.session_id,
        doctor_id=doctor.doctor_id,
        doctor_department=doctor.department,
        doctor_rank=doctor.rank,
        query_timestamp=search_response.query_timestamp,
        raw_latest_turn=resolved_query.raw_latest_turn,
        resolved_query=resolved_query.rewritten_query,
        decision_status=answer_bundle.decision_status,
        abstained=answer_bundle.abstained,
        abstain_reason=answer_bundle.abstain_reason,
        answer_text=answer_bundle.answer_text,
        calibrated_confidence=answer_bundle.calibrated_confidence,
        ood_distance=answer_bundle.ood_distance,
        acl_digest=search_response.acl_digest,
        edition_digest=search_response.edition_digest,
        config_digest=search_response.config_digest,
        cache_key=search_response.cache_key,
        cache_hit=search_response.cache_hit,
        citations=tuple(c.to_dict() for c in answer_bundle.citations),
        coref_links=tuple(link.to_dict() for link in resolved_query.coref_links),
        leakage_report=leakage,
        interception_counts=counts,
        created_at=timestamp,
    )
    return receipt, events
