"""Data contracts for M1 clinical guideline clause splitting and character-offset alignment."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class SplitterConfig:
    """Configuration governing clause length bounds and medical token preservation."""

    max_clause_chars: int = 260
    min_clause_chars: int = 24
    preserve_dosage_spans: bool = True

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "SplitterConfig":
        data = raw or {}
        max_chars = max(60, int(data.get("max_clause_chars", 260)))
        min_chars = max(8, min(max_chars // 2, int(data.get("min_clause_chars", 24))))
        return cls(
            max_clause_chars=max_chars,
            min_clause_chars=min_chars,
            preserve_dosage_spans=bool(data.get("preserve_dosage_spans", True)),
        )


@dataclass(frozen=True)
class DosageTokenSpan:
    """Clinical dosage, lab threshold, or abbreviation token mapped to verbatim raw offsets."""

    token_kind: str
    normalized_value: str
    raw_text: str
    char_start: int
    char_end: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ClauseSpan:
    """Single guideline clause chunk carrying exact half-open [char_start, char_end) raw offsets."""

    clause_id: str
    edition_id: str
    guideline_code: str
    department: str
    clearance_level: str
    section_tag: str
    char_start: int
    char_end: int
    raw_text: str
    normalized_text: str
    dosage_tokens: tuple[DosageTokenSpan, ...] = field(default_factory=tuple)
    historical_exposure_rank: int = 5

    def to_dict(self) -> dict[str, Any]:
        return {
            "clause_id": self.clause_id,
            "edition_id": self.edition_id,
            "guideline_code": self.guideline_code,
            "department": self.department,
            "clearance_level": self.clearance_level,
            "section_tag": self.section_tag,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "raw_text": self.raw_text,
            "normalized_text": self.normalized_text,
            "dosage_tokens": [tok.to_dict() for tok in self.dosage_tokens],
            "historical_exposure_rank": self.historical_exposure_rank,
        }


@dataclass(frozen=True)
class ClauseSplitReport:
    """Audit output of splitting one clinical guideline edition."""

    edition_id: str
    guideline_code: str
    raw_char_length: int
    normalized_char_length: int
    clauses: tuple[ClauseSpan, ...]
    alignment_verified: bool
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "edition_id": self.edition_id,
            "guideline_code": self.guideline_code,
            "raw_char_length": self.raw_char_length,
            "normalized_char_length": self.normalized_char_length,
            "clause_count": len(self.clauses),
            "clauses": [c.to_dict() for c in self.clauses],
            "alignment_verified": self.alignment_verified,
            "warnings": list(self.warnings),
        }
