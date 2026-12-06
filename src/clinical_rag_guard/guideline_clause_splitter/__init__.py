"""Public facade for M1 guideline clause splitter with verbatim character offsets."""

from clinical_rag_guard.guideline_clause_splitter.contracts import (
    ClauseSpan,
    ClauseSplitReport,
    DosageTokenSpan,
    SplitterConfig,
)
from clinical_rag_guard.guideline_clause_splitter.service import GuidelineClauseSplitterService

__all__ = [
    "ClauseSpan",
    "ClauseSplitReport",
    "DosageTokenSpan",
    "GuidelineClauseSplitterService",
    "SplitterConfig",
]
