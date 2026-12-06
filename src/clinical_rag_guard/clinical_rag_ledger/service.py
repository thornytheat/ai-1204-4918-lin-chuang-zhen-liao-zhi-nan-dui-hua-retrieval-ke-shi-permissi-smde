"""Public SQLite WAL-backed service facade for M7 clinical RAG audit ledger and atomic JSON export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from clinical_rag_guard.clinical_hybrid_search.contracts import HybridSearchResponse
from clinical_rag_guard.clinical_rag_ledger.contracts import (
    ClinicalQaReceipt,
    InterceptionAuditEvent,
    LedgerExportSummary,
    LedgerPolicyConfig,
)
from clinical_rag_guard.clinical_rag_ledger.receipt_auditor import compile_clinical_qa_receipt
from clinical_rag_guard.core.guideline_wal_db import GuidelineWalDb, atomic_write_json, canonical_sha256
from clinical_rag_guard.dept_acl_prefilter.contracts import DoctorIdentity
from clinical_rag_guard.dialogue_coref_resolver.contracts import ResolvedClinicalQuery
from clinical_rag_guard.edition_revocation_hub.contracts import ActiveEditionSnapshot
from clinical_rag_guard.evidence_cross_reranker.contracts import RerankedAnswerBundle


class ClinicalRagLedgerService:
    """Persists traceable clinical Q&A evidence receipts and interception events in SQLite WAL."""

    def __init__(self, db: GuidelineWalDb, policy: LedgerPolicyConfig | None = None) -> None:
        self._db = db
        self._policy = policy or LedgerPolicyConfig()

    @property
    def policy(self) -> LedgerPolicyConfig:
        return self._policy

    def record_qa_receipt(
        self,
        *,
        doctor: DoctorIdentity,
        resolved_query: ResolvedClinicalQuery,
        search_response: HybridSearchResponse,
        snapshot: ActiveEditionSnapshot,
        answer_bundle: RerankedAnswerBundle,
        created_at: str | None = None,
    ) -> ClinicalQaReceipt:
        """Compile, verify zero leakage, and persist a Q&A evidence receipt + interceptions in WAL."""
        receipt, events = compile_clinical_qa_receipt(
            doctor=doctor,
            resolved_query=resolved_query,
            search_response=search_response,
            snapshot=snapshot,
            answer_bundle=answer_bundle,
            policy=self._policy,
            created_at=created_at,
        )
        payload_dict = receipt.to_dict()
        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO qa_evidence_receipts (
                    receipt_id, session_id, doctor_id, doctor_department, doctor_rank,
                    resolved_query, decision_status, calibrated_confidence,
                    acl_digest, edition_digest, zero_revoked_verified,
                    zero_unauthorized_verified, citations_json, receipt_payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(receipt_id) DO UPDATE SET
                    decision_status = excluded.decision_status,
                    calibrated_confidence = excluded.calibrated_confidence,
                    citations_json = excluded.citations_json,
                    receipt_payload_json = excluded.receipt_payload_json
                """,
                (
                    receipt.receipt_id,
                    receipt.session_id,
                    receipt.doctor_id,
                    receipt.doctor_department,
                    receipt.doctor_rank,
                    receipt.resolved_query,
                    receipt.decision_status,
                    receipt.calibrated_confidence,
                    receipt.acl_digest,
                    receipt.edition_digest,
                    1 if receipt.leakage_report.zero_revoked_verified else 0,
                    1 if receipt.leakage_report.zero_unauthorized_verified else 0,
                    json.dumps(list(receipt.citations), ensure_ascii=False),
                    json.dumps(payload_dict, ensure_ascii=False),
                    receipt.created_at,
                ),
            )
            for evt in events:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO audit_interception_events (
                        event_id, receipt_id, event_kind, edition_id,
                        clause_id, reason_code, detail, recorded_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        evt.event_id,
                        evt.receipt_id,
                        evt.event_kind,
                        evt.edition_id,
                        evt.clause_id,
                        evt.reason_code,
                        evt.detail,
                        evt.recorded_at,
                    ),
                )
        return receipt

    def list_receipts(self, limit: int = 50) -> list[dict[str, Any]]:
        """Retrieve most recent persisted Q&A evidence receipts from SQLite WAL."""
        with self._db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT receipt_payload_json
                FROM qa_evidence_receipts
                ORDER BY created_at DESC, receipt_id DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        return [json.loads(row["receipt_payload_json"]) for row in rows]

    def get_receipt(self, receipt_id: str) -> dict[str, Any] | None:
        """Retrieve a single persisted Q&A evidence receipt by receipt_id."""
        with self._db.transaction() as conn:
            row = conn.execute(
                "SELECT receipt_payload_json FROM qa_evidence_receipts WHERE receipt_id = ?",
                (receipt_id,),
            ).fetchone()
        return json.loads(row["receipt_payload_json"]) if row else None

    def list_interception_events(self, receipt_id: str | None = None, limit: int = 200) -> list[InterceptionAuditEvent]:
        """List recorded ACL denial and revoked-edition suppression events."""
        with self._db.transaction() as conn:
            if receipt_id:
                rows = conn.execute(
                    """
                    SELECT event_id, receipt_id, event_kind, edition_id, clause_id, reason_code, detail, recorded_at
                    FROM audit_interception_events
                    WHERE receipt_id = ?
                    ORDER BY recorded_at ASC, event_id ASC
                    LIMIT ?
                    """,
                    (receipt_id, max(1, int(limit))),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT event_id, receipt_id, event_kind, edition_id, clause_id, reason_code, detail, recorded_at
                    FROM audit_interception_events
                    ORDER BY recorded_at DESC, event_id ASC
                    LIMIT ?
                    """,
                    (max(1, int(limit)),),
                ).fetchall()
        return [
            InterceptionAuditEvent(
                event_id=row["event_id"],
                receipt_id=row["receipt_id"],
                event_kind=row["event_kind"],
                edition_id=row["edition_id"],
                clause_id=row["clause_id"],
                reason_code=row["reason_code"],
                detail=row["detail"],
                recorded_at=row["recorded_at"],
            )
            for row in rows
        ]

    def export_ledger_json(self, output_path: str | Path, limit: int = 200) -> LedgerExportSummary:
        """Atomically export persisted Q&A receipts and interception audit trail to JSON."""
        receipts = self.list_receipts(limit=limit)
        events = [evt.to_dict() for evt in self.list_interception_events(limit=limit * 10)]
        all_zero_leakage = all(
            bool(r.get("leakage_report", {}).get("passed", False))
            for r in receipts
        )
        bundle = {
            "receipt_count": len(receipts),
            "interception_event_count": len(events),
            "all_zero_leakage_verified": all_zero_leakage,
            "receipts": receipts,
            "interception_events": events,
        }
        written = atomic_write_json(
            output_path,
            bundle,
            indent=self._policy.atomic_export_indent,
        )
        return LedgerExportSummary(
            export_path=str(written),
            receipt_count=len(receipts),
            interception_event_count=len(events),
            all_zero_leakage_verified=all_zero_leakage,
            export_sha256=canonical_sha256(bundle),
        )
