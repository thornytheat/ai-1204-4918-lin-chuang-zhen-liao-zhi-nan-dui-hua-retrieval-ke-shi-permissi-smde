"""M8 cross-cutting contracts: change result receipts and succession adjudication vocabulary."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

from clinical_rag_guard.core.guideline_wal_db import canonical_sha256, utc_now_iso

# ---------------------------------------------------------------------------
# Change kind vocabulary
# ---------------------------------------------------------------------------

CHANGE_KIND_EDITION_SUCCESSION = "EDITION_SUCCESSION"
CHANGE_KIND_QUARANTINE_PROMOTION = "QUARANTINE_PROMOTION"
CHANGE_KIND_QUARANTINE_INTAKE = "EDITION_QUARANTINED_INTAKE"
CHANGE_KIND_ACL_PERMISSION_CHANGE = "ACL_PERMISSION_CHANGE"
CHANGE_KIND_ACL_RULE_CHANGE = "ACL_RULE_CHANGE"

# ---------------------------------------------------------------------------
# Receipt verdict / adjudication mode vocabulary
# ---------------------------------------------------------------------------

VERDICT_COMMITTED = "COMMITTED"
VERDICT_REJECTED = "REJECTED"
VERDICT_ROLLED_BACK = "ROLLED_BACK"
VERDICT_QUARANTINED = "QUARANTINED"

MODE_AUTO = "AUTO"
MODE_EARLY_CUTOVER = "EARLY_CUTOVER"
MODE_SCHEDULED_EXPIRY = "SCHEDULED_EXPIRY"

#: System ruling for the cross-shift 口径 problem: every follow-up is evaluated at its
#: own query timestamp against the (possibly truncated) half-open windows. The cutover
#: instant is the single deterministic basis boundary.
CROSS_SHIFT_POINT_IN_TIME = "POINT_IN_TIME_HALF_OPEN_WINDOW"

#: Committed status codes emitted by the succession/promotion adjudication.
STATUS_SUCCESSION_COMMITTED = "EDITION_SUCCESSION_COMMITTED"
STATUS_SCHEDULED_SUCCESSION_COMMITTED = "EDITION_SCHEDULED_SUCCESSION_COMMITTED"
STATUS_PROMOTION_COMMITTED = "QUARANTINE_PROMOTION_COMMITTED"
STATUS_ACL_CHANGE_COMMITTED = "ACL_PERMISSION_CHANGE_COMMITTED"


@dataclass(frozen=True)
class ChangeReceipt:
    """Immutable change-result receipt persisted for every edition succession,
    quarantine promotion/intake, and version-checked department ACL change.

    The receipt records the adjudicated 口径 (mode/cutover/windows), the optimistic
    version tokens expected by the caller, and compact before/after state snapshots so
    that any committed or rejected switch can be audited and replayed.
    """

    receipt_id: str
    change_kind: str
    target_key: str
    verdict: str
    status_code: str
    created_at: str
    actor: str = "system"
    mode: str = ""
    reason: str = ""
    expected_versions: dict[str, int] = field(default_factory=dict)
    before_state: dict[str, Any] = field(default_factory=dict)
    after_state: dict[str, Any] = field(default_factory=dict)
    adjudication: dict[str, Any] = field(default_factory=dict)
    receipt_digest: str = ""

    @classmethod
    def build(
        cls,
        *,
        change_kind: str,
        target_key: str,
        verdict: str,
        status_code: str,
        created_at: str | None = None,
        actor: str = "system",
        mode: str = "",
        reason: str = "",
        expected_versions: dict[str, int] | None = None,
        before_state: dict[str, Any] | None = None,
        after_state: dict[str, Any] | None = None,
        adjudication: dict[str, Any] | None = None,
        receipt_id: str | None = None,
    ) -> "ChangeReceipt":
        """Construct a receipt with a unique id and a canonical SHA-256 content digest."""
        timestamp = created_at or utc_now_iso()
        content = {
            "change_kind": change_kind,
            "target_key": target_key,
            "verdict": verdict,
            "status_code": status_code,
            "created_at": timestamp,
            "actor": actor,
            "mode": mode,
            "reason": reason,
            "expected_versions": dict(expected_versions or {}),
            "before_state": before_state or {},
            "after_state": after_state or {},
            "adjudication": adjudication or {},
        }
        digest = canonical_sha256(content)
        final_id = receipt_id or f"CHG-{canonical_sha256({**content, 'nonce': uuid.uuid4().hex})[:16]}"
        return cls(
            receipt_id=final_id,
            change_kind=change_kind,
            target_key=target_key,
            verdict=verdict,
            status_code=status_code,
            created_at=timestamp,
            actor=actor,
            mode=mode,
            reason=reason,
            expected_versions=dict(expected_versions or {}),
            before_state=before_state or {},
            after_state=after_state or {},
            adjudication=adjudication or {},
            receipt_digest=digest,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Compatibility aliases for callers using the "change result receipt" /
# "version change receipt" vocabulary from the governance requirement.
ChangeResultReceipt = ChangeReceipt
VersionChangeReceipt = ChangeReceipt
