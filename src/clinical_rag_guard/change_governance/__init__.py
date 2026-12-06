"""Compatibility alias package for the change-governance surface.

The canonical implementation lives in :mod:`clinical_rag_guard.change_receipts`
(M8: change result receipts plus succession/quarantine adjudication). This package
re-exports the same public contracts so callers using the "change governance"
vocabulary have a stable import path.
"""

from clinical_rag_guard.change_receipts import (
    CHANGE_KIND_ACL_PERMISSION_CHANGE,
    CHANGE_KIND_ACL_RULE_CHANGE,
    CHANGE_KIND_EDITION_SUCCESSION,
    CHANGE_KIND_QUARANTINE_INTAKE,
    CHANGE_KIND_QUARANTINE_PROMOTION,
    CROSS_SHIFT_POINT_IN_TIME,
    MODE_AUTO,
    MODE_EARLY_CUTOVER,
    MODE_SCHEDULED_EXPIRY,
    STATUS_ACL_CHANGE_COMMITTED,
    STATUS_PROMOTION_COMMITTED,
    STATUS_SCHEDULED_SUCCESSION_COMMITTED,
    STATUS_SUCCESSION_COMMITTED,
    VERDICT_COMMITTED,
    VERDICT_QUARANTINED,
    VERDICT_REJECTED,
    VERDICT_ROLLED_BACK,
    ChangeReceipt,
    ChangeReceiptService,
    ChangeReceiptStore,
    ChangeResultReceipt,
    SuccessionAdjudicationError,
    SuccessionRuling,
    VersionChangeReceipt,
    adjudicate_succession_window,
)

__all__ = [
    "ChangeReceipt",
    "ChangeResultReceipt",
    "VersionChangeReceipt",
    "ChangeReceiptService",
    "ChangeReceiptStore",
    "SuccessionRuling",
    "SuccessionAdjudicationError",
    "adjudicate_succession_window",
    "CHANGE_KIND_ACL_PERMISSION_CHANGE",
    "CHANGE_KIND_ACL_RULE_CHANGE",
    "CHANGE_KIND_EDITION_SUCCESSION",
    "CHANGE_KIND_QUARANTINE_INTAKE",
    "CHANGE_KIND_QUARANTINE_PROMOTION",
    "CROSS_SHIFT_POINT_IN_TIME",
    "MODE_AUTO",
    "MODE_EARLY_CUTOVER",
    "MODE_SCHEDULED_EXPIRY",
    "STATUS_ACL_CHANGE_COMMITTED",
    "STATUS_PROMOTION_COMMITTED",
    "STATUS_SCHEDULED_SUCCESSION_COMMITTED",
    "STATUS_SUCCESSION_COMMITTED",
    "VERDICT_COMMITTED",
    "VERDICT_QUARANTINED",
    "VERDICT_REJECTED",
    "VERDICT_ROLLED_BACK",
]
