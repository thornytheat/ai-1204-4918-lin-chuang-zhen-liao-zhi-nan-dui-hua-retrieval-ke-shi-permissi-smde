"""Data contracts for M4 ACL-prefiltered hybrid BM25 + dense RRF search."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from clinical_rag_guard.guideline_clause_splitter.contracts import ClauseSpan


@dataclass(frozen=True)
class HybridSearchConfig:
    """Hyperparameters governing BM25, dense hashing, RRF+IPS fusion, and top-k cutoff."""

    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    rrf_k: int = 60
    lexical_weight: float = 0.55
    dense_weight: float = 0.45
    ips_decay_alpha: float = 0.65
    ips_min_propensity: float = 0.15
    dense_dim: int = 64
    top_k: int = 8

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "HybridSearchConfig":
        data = raw or {}
        return cls(
            bm25_k1=float(data.get("bm25_k1", 1.5)),
            bm25_b=float(data.get("bm25_b", 0.75)),
            rrf_k=max(1, int(data.get("rrf_k", 60))),
            lexical_weight=float(data.get("lexical_weight", 0.55)),
            dense_weight=float(data.get("dense_weight", 0.45)),
            ips_decay_alpha=float(data.get("ips_decay_alpha", 0.65)),
            ips_min_propensity=max(0.05, min(1.0, float(data.get("ips_min_propensity", 0.15)))),
            dense_dim=max(16, int(data.get("dense_dim", 64))),
            top_k=max(1, int(data.get("top_k", 8))),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SuppressedCandidate:
    """Record of a clause eliminated during pre-filtering (ACL denial or revoked/out-of-window edition)."""

    clause_id: str
    edition_id: str
    suppression_stage: str
    reason_code: str
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetrievedClauseHit:
    """Single authorized and active clause ranked by RRF+IPS and LogSumExp normalized relevance."""

    clause: ClauseSpan
    bm25_score: float
    dense_cosine: float
    lexical_rank: int
    dense_rank: int
    rrf_raw_score: float
    ips_weight: float
    fused_score: float
    normalized_relevance: float
    matched_terms: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "clause_id": self.clause.clause_id,
            "edition_id": self.clause.edition_id,
            "guideline_code": self.clause.guideline_code,
            "department": self.clause.department,
            "clearance_level": self.clause.clearance_level,
            "section_tag": self.clause.section_tag,
            "char_start": self.clause.char_start,
            "char_end": self.clause.char_end,
            "raw_text": self.clause.raw_text,
            "bm25_score": round(self.bm25_score, 6),
            "dense_cosine": round(self.dense_cosine, 6),
            "lexical_rank": self.lexical_rank,
            "dense_rank": self.dense_rank,
            "rrf_raw_score": round(self.rrf_raw_score, 6),
            "ips_weight": round(self.ips_weight, 4),
            "fused_score": round(self.fused_score, 6),
            "normalized_relevance": round(self.normalized_relevance, 6),
            "matched_terms": list(self.matched_terms),
        }


@dataclass(frozen=True)
class HybridSearchResponse:
    """Full ACL-prefiltered hybrid search response with cache lineage and suppression counts."""

    query_text: str
    doctor_id: str
    query_timestamp: str
    acl_digest: str
    edition_digest: str
    config_digest: str
    cache_key: str
    cache_hit: bool
    eligible_pool_size: int
    hits: tuple[RetrievedClauseHit, ...]
    suppressed: tuple[SuppressedCandidate, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_text": self.query_text,
            "doctor_id": self.doctor_id,
            "query_timestamp": self.query_timestamp,
            "acl_digest": self.acl_digest,
            "edition_digest": self.edition_digest,
            "config_digest": self.config_digest,
            "cache_key": self.cache_key,
            "cache_hit": self.cache_hit,
            "eligible_pool_size": self.eligible_pool_size,
            "hit_count": len(self.hits),
            "suppressed_count": len(self.suppressed),
            "hits": [h.to_dict() for h in self.hits],
            "suppressed": [s.to_dict() for s in self.suppressed],
        }
