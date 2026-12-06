"""Data contracts for M3 clinical department/rank/clearance ACL pre-filtering."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

DOCTOR_RANK_ORDER: dict[str, int] = {
    "INTERN": 0,
    "RESIDENT": 1,
    "ATTENDING": 2,
    "ASSOCIATE_CHIEF": 3,
    "CHIEF": 4,
}


@dataclass(frozen=True)
class DoctorIdentity:
    """Authenticated clinician identity used for document ACL pre-filtering."""

    doctor_id: str
    department: str
    rank: str
    granted_clearances: tuple[str, ...] = ("PUBLIC",)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DoctorIdentity":
        clearances = tuple(str(c).upper() for c in raw.get("granted_clearances", ["PUBLIC"]))
        return cls(
            doctor_id=str(raw.get("doctor_id", "DOC-UNKNOWN")),
            department=str(raw.get("department", "GENERAL")).upper(),
            rank=str(raw.get("rank", "INTERN")).upper(),
            granted_clearances=clearances or ("PUBLIC",),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "doctor_id": self.doctor_id,
            "department": self.department,
            "rank": self.rank,
            "granted_clearances": list(self.granted_clearances),
        }


@dataclass(frozen=True)
class AclRule:
    """Explicit priority clinical ACL rule persisted in SQLite WAL."""

    rule_id: str
    priority_rank: int
    effect: str
    department_scope: str
    resource_department: str
    min_rank: str = "INTERN"
    max_rank: str = "CHIEF"
    clearance_levels: tuple[str, ...] = ("PUBLIC",)
    description: str = ""
    row_version: int = 1

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AclRule":
        effect = str(raw["effect"]).upper()
        if effect not in {"ALLOW", "DENY"}:
            raise ValueError(f"Unsupported ACL effect: {effect}")
        levels = tuple(sorted(str(lv).upper() for lv in raw.get("clearance_levels", ["PUBLIC"])))
        return cls(
            rule_id=str(raw["rule_id"]),
            priority_rank=int(raw["priority_rank"]),
            effect=effect,
            department_scope=str(raw.get("department_scope", "*")).upper(),
            resource_department=str(raw.get("resource_department", "*")).upper(),
            min_rank=str(raw.get("min_rank", "INTERN")).upper(),
            max_rank=str(raw.get("max_rank", "CHIEF")).upper(),
            clearance_levels=levels,
            description=str(raw.get("description", "")),
            row_version=int(raw.get("row_version", 1)),
        )

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "priority_rank": self.priority_rank,
            "effect": self.effect,
            "department_scope": self.department_scope,
            "resource_department": self.resource_department,
            "min_rank": self.min_rank,
            "max_rank": self.max_rank,
            "clearance_levels": list(self.clearance_levels),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AclResourceDescriptor:
    """Minimal guideline resource metadata evaluated prior to retrieval scoring."""

    resource_id: str
    edition_id: str
    department: str
    clearance_level: str


@dataclass(frozen=True)
class AclConflictRecord:
    """Audit detail when competing ALLOW and DENY rules match the same resource."""

    resource_id: str
    winning_rule_id: str
    winning_effect: str
    competing_rule_ids: tuple[str, ...]
    resolution_policy: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AclDecision:
    """Deterministic authorization decision for a single doctor-resource pair."""

    resource_id: str
    edition_id: str
    allowed: bool
    reason_code: str
    winning_rule_id: str
    matched_rule_ids: tuple[str, ...] = field(default_factory=tuple)
    conflict: AclConflictRecord | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "resource_id": self.resource_id,
            "edition_id": self.edition_id,
            "allowed": self.allowed,
            "reason_code": self.reason_code,
            "winning_rule_id": self.winning_rule_id,
            "matched_rule_ids": list(self.matched_rule_ids),
            "conflict": self.conflict.to_dict() if self.conflict else None,
        }


@dataclass(frozen=True)
class AclPrefilterResult:
    """Batch pre-filtering summary passed into hybrid search and audit ledger."""

    doctor_id: str
    acl_digest: str
    allowed_resource_ids: tuple[str, ...]
    denied_decisions: tuple[AclDecision, ...]
    all_decisions: tuple[AclDecision, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "doctor_id": self.doctor_id,
            "acl_digest": self.acl_digest,
            "allowed_count": len(self.allowed_resource_ids),
            "denied_count": len(self.denied_decisions),
            "allowed_resource_ids": list(self.allowed_resource_ids),
            "denied_decisions": [d.to_dict() for d in self.denied_decisions],
        }


@dataclass(frozen=True)
class AclPermissionChangeResult:
    """Result of a version-checked department permission entry change with its receipt."""

    accepted: bool
    status_code: str
    entry_id: str
    entry_version: int
    acl_digest: str
    detail: str = ""
    receipt: dict[str, Any] | None = None
    current_entry_version: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "status_code": self.status_code,
            "entry_id": self.entry_id,
            "entry_version": self.entry_version,
            "acl_digest": self.acl_digest,
            "detail": self.detail,
            "current_entry_version": self.current_entry_version,
            "receipt": self.receipt,
        }


@dataclass(frozen=True)
class AclRuleMutationResult:
    """Result of a single ACL rule optimistic-lock mutation (per-rule row_version)."""

    accepted: bool
    status_code: str
    rule_id: str
    row_version: int
    acl_digest: str
    detail: str = ""
    receipt: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "status_code": self.status_code,
            "rule_id": self.rule_id,
            "row_version": self.row_version,
            "acl_digest": self.acl_digest,
            "detail": self.detail,
            "receipt": self.receipt,
        }
