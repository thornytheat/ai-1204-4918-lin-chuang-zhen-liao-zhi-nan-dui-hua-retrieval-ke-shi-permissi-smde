"""Data contracts for M6 cross-paragraph reranking, temperature calibration, and sentence citation verification."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class RerankerConfig:
    """Calibration temperature, OOD distance gate, and grounding thresholds."""

    initial_temperature: float = 1.45
    logit_shift: float = 0.25
    abstain_confidence_threshold: float = 0.56
    ood_distance_threshold: float = 0.82
    min_lexical_grounding_ratio: float = 0.16
    max_citations_per_answer: int = 4

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "RerankerConfig":
        data = raw or {}
        return cls(
            initial_temperature=max(0.1, float(data.get("initial_temperature", 1.45))),
            logit_shift=float(data.get("logit_shift", 0.25)),
            abstain_confidence_threshold=max(0.05, min(0.99, float(data.get("abstain_confidence_threshold", 0.56)))),
            ood_distance_threshold=max(0.1, min(1.0, float(data.get("ood_distance_threshold", 0.82)))),
            min_lexical_grounding_ratio=max(0.0, min(1.0, float(data.get("min_lexical_grounding_ratio", 0.16)))),
            max_citations_per_answer=max(1, int(data.get("max_citations_per_answer", 4))),
        )


@dataclass(frozen=True)
class CalibrationMetrics:
    """Before/after temperature-scaling ECE and NLL calibration report."""

    fitted_temperature: float
    uncalibrated_ece: float
    calibrated_ece: float
    uncalibrated_nll: float
    calibrated_nll: float
    sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "fitted_temperature": round(self.fitted_temperature, 4),
            "uncalibrated_ece": round(self.uncalibrated_ece, 6),
            "calibrated_ece": round(self.calibrated_ece, 6),
            "uncalibrated_nll": round(self.uncalibrated_nll, 6),
            "calibrated_nll": round(self.calibrated_nll, 6),
            "sample_count": self.sample_count,
        }


@dataclass(frozen=True)
class RerankedEvidenceItem:
    """Cross-reranked active clause carrying raw logit, calibrated probability, and grounding metrics."""

    clause_id: str
    edition_id: str
    guideline_code: str
    department: str
    section_tag: str
    char_start: int
    char_end: int
    raw_text: str
    raw_logit: float
    uncalibrated_prob: float
    calibrated_prob: float
    lexical_grounding_ratio: float
    dense_cosine: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "clause_id": self.clause_id,
            "edition_id": self.edition_id,
            "guideline_code": self.guideline_code,
            "department": self.department,
            "section_tag": self.section_tag,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "raw_text": self.raw_text,
            "raw_logit": round(self.raw_logit, 6),
            "uncalibrated_prob": round(self.uncalibrated_prob, 6),
            "calibrated_prob": round(self.calibrated_prob, 6),
            "lexical_grounding_ratio": round(self.lexical_grounding_ratio, 4),
            "dense_cosine": round(self.dense_cosine, 4),
        }


@dataclass(frozen=True)
class SentenceCitation:
    """Verified sentence-to-clause citation anchoring every clinical statement to an active span."""

    sentence_index: int
    sentence_text: str
    clause_id: str
    edition_id: str
    section_tag: str
    char_start: int
    char_end: int
    quoted_excerpt: str
    verified: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RerankedAnswerBundle:
    """Final grounded clinical answer or explicit calibrated abstention decision."""

    decision_status: str
    abstained: bool
    abstain_reason: str
    answer_text: str
    calibrated_confidence: float
    ood_distance: float
    temperature_used: float
    revoked_hits_stripped: int
    citations: tuple[SentenceCitation, ...] = field(default_factory=tuple)
    ranked_evidence: tuple[RerankedEvidenceItem, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_status": self.decision_status,
            "abstained": self.abstained,
            "abstain_reason": self.abstain_reason,
            "answer_text": self.answer_text,
            "calibrated_confidence": round(self.calibrated_confidence, 6),
            "ood_distance": round(self.ood_distance, 6),
            "temperature_used": round(self.temperature_used, 4),
            "revoked_hits_stripped": self.revoked_hits_stripped,
            "citations": [c.to_dict() for c in self.citations],
            "ranked_evidence": [e.to_dict() for e in self.ranked_evidence],
        }
