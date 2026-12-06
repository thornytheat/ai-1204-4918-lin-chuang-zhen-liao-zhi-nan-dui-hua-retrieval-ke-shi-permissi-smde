"""Data contracts for M5 clinical guideline edition effective windows, optimistic locking, and cache invalidation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class GuidelineEditionRecord:
    """Versioned clinical guideline edition persisted in SQLite WAL."""

    edition_id: str
    guideline_code: str
    title: str
    department: str
    clearance_level: str
    effective_from: str
    effective_until: str
    status: str = "ACTIVE"
    revocation_reason: str = ""
    row_version: int = 1
    historical_exposure_rank: int = 5
    body: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "GuidelineEditionRecord":
        status = str(raw.get("status", "ACTIVE")).upper()
        if status not in {"ACTIVE", "REVOKED", "SUPERSEDED", "QUARANTINED"}:
            raise ValueError(f"Unsupported edition status: {status}")
        return cls(
            edition_id=str(raw["edition_id"]),
            guideline_code=str(raw["guideline_code"]),
            title=str(raw.get("title", raw["edition_id"])),
            department=str(raw["department"]).upper(),
            clearance_level=str(raw["clearance_level"]).upper(),
            effective_from=str(raw["effective_from"]),
            effective_until=str(raw["effective_until"]),
            status=status,
            revocation_reason=str(raw.get("revocation_reason", "")),
            row_version=int(raw.get("row_version", 1)),
            historical_exposure_rank=int(raw.get("historical_exposure_rank", 5)),
            body=str(raw.get("body", "")),
        )

    def fingerprint_fields(self) -> dict[str, Any]:
        return {
            "edition_id": self.edition_id,
            "guideline_code": self.guideline_code,
            "department": self.department,
            "clearance_level": self.clearance_level,
            "effective_from": self.effective_from,
            "effective_until": self.effective_until,
            "status": self.status,
            "row_version": self.row_version,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EditionOverlapConflict:
    """Quarantined conflict record when two active editions share a non-empty time overlap."""

    conflict_id: str
    candidate_edition_id: str
    guideline_code: str
    conflicting_edition_id: str
    overlap_start: str
    overlap_end: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EditionMutationResult:
    """Structured result of registering, revoking, or updating a guideline edition."""

    accepted: bool
    status_code: str
    edition_id: str
    row_version: int
    edition_digest: str
    conflicts: tuple[EditionOverlapConflict, ...] = field(default_factory=tuple)
    detail: str = ""
    receipt: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "status_code": self.status_code,
            "edition_id": self.edition_id,
            "row_version": self.row_version,
            "edition_digest": self.edition_digest,
            "conflicts": [c.to_dict() for c in self.conflicts],
            "detail": self.detail,
            "receipt": self.receipt,
        }


@dataclass(frozen=True)
class SuccessionResult:
    """Result of an atomic old->new edition takeover or quarantine-to-official promotion.

    A committed result carries the adjudicated ruling, the change receipt, and the
    refreshed old/successor records. A rejected/rolled-back result leaves the complete
    old edition intact and still carries a REJECTED/ROLLED_BACK change receipt.
    """

    accepted: bool
    status_code: str
    edition_id: str
    old_edition_id: str
    row_version: int
    old_row_version: int
    edition_digest: str
    detail: str = ""
    ruling: dict[str, Any] | None = None
    receipt: dict[str, Any] | None = None
    old_edition: dict[str, Any] | None = None
    successor_edition: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "status_code": self.status_code,
            "edition_id": self.edition_id,
            "old_edition_id": self.old_edition_id,
            "row_version": self.row_version,
            "old_row_version": self.old_row_version,
            "edition_digest": self.edition_digest,
            "detail": self.detail,
            "ruling": self.ruling,
            "receipt": self.receipt,
            "old_edition": self.old_edition,
            "successor_edition": self.successor_edition,
        }


@dataclass(frozen=True)
class ActiveEditionSnapshot:
    """Point-in-time classification of all guideline editions at a clinical query timestamp."""

    query_timestamp: str
    edition_digest: str
    active_edition_ids: tuple[str, ...]
    revoked_edition_ids: tuple[str, ...]
    out_of_window_edition_ids: tuple[str, ...]
    quarantined_edition_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_timestamp": self.query_timestamp,
            "edition_digest": self.edition_digest,
            "active_edition_ids": list(self.active_edition_ids),
            "revoked_edition_ids": list(self.revoked_edition_ids),
            "out_of_window_edition_ids": list(self.out_of_window_edition_ids),
            "quarantined_edition_ids": list(self.quarantined_edition_ids),
        }


@dataclass(frozen=True)
class StageCacheKey:
    """Composite cache invalidation fingerprint combining code, edition, ACL, and config digests."""

    code_version: str
    edition_digest: str
    acl_digest: str
    config_digest: str
    cache_key: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
