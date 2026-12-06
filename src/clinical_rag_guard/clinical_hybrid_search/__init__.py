"""Public facade for M4 ACL-prefiltered hybrid search with RRF+IPS fusion and LogSumExp normalization."""

from clinical_rag_guard.clinical_hybrid_search.contracts import (
    HybridSearchConfig,
    HybridSearchResponse,
    RetrievedClauseHit,
    SuppressedCandidate,
)
from clinical_rag_guard.clinical_hybrid_search.service import ClinicalHybridSearchService

__all__ = [
    "ClinicalHybridSearchService",
    "HybridSearchConfig",
    "HybridSearchResponse",
    "RetrievedClauseHit",
    "SuppressedCandidate",
]
