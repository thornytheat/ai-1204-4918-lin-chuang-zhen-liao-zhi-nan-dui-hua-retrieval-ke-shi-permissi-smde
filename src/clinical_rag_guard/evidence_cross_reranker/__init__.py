"""Public facade for M6 temperature-calibrated evidence cross-reranker and OOD abstention gate."""

from clinical_rag_guard.evidence_cross_reranker.contracts import (
    CalibrationMetrics,
    RerankedAnswerBundle,
    RerankedEvidenceItem,
    RerankerConfig,
    SentenceCitation,
)
from clinical_rag_guard.evidence_cross_reranker.service import EvidenceCrossRerankerService

__all__ = [
    "CalibrationMetrics",
    "EvidenceCrossRerankerService",
    "RerankedAnswerBundle",
    "RerankedEvidenceItem",
    "RerankerConfig",
    "SentenceCitation",
]
