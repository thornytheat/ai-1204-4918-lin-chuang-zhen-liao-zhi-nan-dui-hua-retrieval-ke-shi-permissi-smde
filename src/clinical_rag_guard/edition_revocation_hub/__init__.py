"""Public facade for M5 clinical guideline edition lifecycle, overlap quarantine, and revocation hub."""

from clinical_rag_guard.change_receipts import ChangeReceipt
from clinical_rag_guard.edition_revocation_hub.contracts import (
    ActiveEditionSnapshot,
    EditionMutationResult,
    EditionOverlapConflict,
    GuidelineEditionRecord,
    StageCacheKey,
    SuccessionResult,
)
from clinical_rag_guard.edition_revocation_hub.service import EditionRevocationHubService

__all__ = [
    "ActiveEditionSnapshot",
    "ChangeReceipt",
    "EditionMutationResult",
    "EditionOverlapConflict",
    "EditionRevocationHubService",
    "GuidelineEditionRecord",
    "StageCacheKey",
    "SuccessionResult",
]
