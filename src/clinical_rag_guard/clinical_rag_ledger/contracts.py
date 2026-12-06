"""Data contracts for M7 traceable clinical Q&A evidence receipts and cross-module interception ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class LedgerPolicyConfig:
    """Integrity enforcement flags for persisted Q&A evidence receipts."""

    require_zero_revoked_citations: bool = True
    require_zero_unauthorized_citations: bool = True
    atomic_export_indent: int = 2

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "LedgerPolicyConfig":
        data = raw or {}
        return cls(
            require_zero_revoked_citations=bool(data.get("require_zero_revoked_citations", True)),
            require_zero_unauthorized_citations=bool(data.get("require_zero_unauthorized_citations", True)),
            atomic_export_indent=max(0, int(data.get("atomic_export_indent", 2))),
        )


@dataclass(frozen=True)
class LeakageAssertionReport:
    """Zero-leakage compliance proof verifying neither revoked nor unauthorized citations escaped."""

    zero_revoked_verified: bool
    zero_unauthorized_verified: bool
    revoked_violations: tuple[str, ...] = field(default_factory=tuple)
    unauthorized_violations: tuple[str, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return self.zero_revoked_verified and self.zero_unauthorized_verified

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "zero_revoked_verified": self.zero_revoked_verified,
            "zero_unauthorized_verified": self.zero_unauthorized_verified,
            "revoked_violations": list(self.revoked_violations),
            "unauthorized_violations": list(self.unauthorized_violations),
        }


@dataclass(frozen=True)
class InterceptionAuditEvent:
    """Structured audit row recording a blocked revoked edition or unauthorized department clause."""

    event_id: str
    receipt_id: str
    event_kind: str
    edition_id: str
    clause_id: str
    reason_code: str
    detail: str
    recorded_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ClinicalQaReceipt:
    """End-to-end traceable clinical Q&A evidence receipt persisted in SQLite WAL."""

    receipt_id: str
    session_id: str
    doctor_id: str
    doctor_department: str
    doctor_rank: str
    query_timestamp: str
    raw_latest_turn: str
    resolved_query: str
    decision_status: str
    abstained: bool
    abstain_reason: str
    answer_text: str
    calibrated_confidence: float
    ood_distance: float
    acl_digest: str
    edition_digest: str
    config_digest: str
    cache_key: str
    cache_hit: bool
    citations: tuple[dict[str, Any], ...]
    coref_links: tuple[dict[str, Any], ...]
    leakage_report: LeakageAssertionReport
    interception_counts: dict[str, int]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "session_id": self.session_id,
            "doctor_id": self.doctor_id,
            "doctor_department": self.doctor_department,
            "doctor_rank": self.doctor_rank,
            "query_timestamp": self.query_timestamp,
            "raw_latest_turn": self.raw_latest_turn,
            "resolved_query": self.resolved_query,
            "decision_status": self.decision_status,
            "abstained": self.abstained,
            "abstain_reason": self.abstain_reason,
            "answer_text": self.answer_text,
            "calibrated_confidence": round(self.calibrated_confidence, 6),
            "ood_distance": round(self.ood_distance, 6),
            "acl_digest": self.acl_digest,
            "edition_digest": self.edition_digest,
            "config_digest": self.config_digest,
            "cache_key": self.cache_key,
            "cache_hit": self.cache_hit,
            "citations": list(self.citations),
            "coref_links": list(self.coref_links),
            "leakage_report": self.leakage_report.to_dict(),
            "interception_counts": dict(self.interception_counts),
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class LedgerExportSummary:
    """Summary metadata emitted after atomic JSON export of clinical RAG receipts."""

    export_path: str
    receipt_count: int
    interception_event_count: int
    all_zero_leakage_verified: bool
    export_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
