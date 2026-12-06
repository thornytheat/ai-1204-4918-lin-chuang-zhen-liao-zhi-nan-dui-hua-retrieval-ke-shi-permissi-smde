"""Public service facade for M1 clinical guideline clause splitting."""

from __future__ import annotations

from typing import Any

from clinical_rag_guard.guideline_clause_splitter.contracts import (
    ClauseSpan,
    ClauseSplitReport,
    SplitterConfig,
)
from clinical_rag_guard.guideline_clause_splitter.offset_segmenter import (
    normalize_with_alignment,
    segment_guideline_clauses,
)


class GuidelineClauseSplitterService:
    """Segments clinical guideline editions into offset-aligned ClauseSpan artifacts."""

    def __init__(self, config: SplitterConfig | None = None) -> None:
        self._config = config or SplitterConfig()

    @property
    def config(self) -> SplitterConfig:
        return self._config

    def split_guideline_edition(
        self,
        *,
        edition_id: str,
        guideline_code: str,
        department: str,
        clearance_level: str,
        raw_body: str,
        historical_exposure_rank: int = 5,
    ) -> ClauseSplitReport:
        """Split one guideline edition and verify every raw [start, end) character span."""
        aligned, clauses = segment_guideline_clauses(
            edition_id=edition_id,
            guideline_code=guideline_code,
            department=department,
            clearance_level=clearance_level,
            raw_body=raw_body,
            config=self._config,
            historical_exposure_rank=historical_exposure_rank,
        )
        warnings: list[str] = []
        verified = True
        if not clauses:
            warnings.append("EMPTY_GUIDELINE_BODY")
        for clause in clauses:
            if not self.verify_span_alignment(raw_body, clause):
                verified = False
                warnings.append(f"OFFSET_MISMATCH:{clause.clause_id}")
        return ClauseSplitReport(
            edition_id=edition_id,
            guideline_code=guideline_code,
            raw_char_length=len(raw_body),
            normalized_char_length=len(aligned.normalized_text),
            clauses=clauses,
            alignment_verified=verified,
            warnings=tuple(warnings),
        )

    def split_corpus(self, editions: list[dict[str, Any]]) -> dict[str, ClauseSplitReport]:
        """Batch-split a list of guideline edition dictionaries keyed by edition_id."""
        reports: dict[str, ClauseSplitReport] = {}
        for ed in editions:
            report = self.split_guideline_edition(
                edition_id=str(ed["edition_id"]),
                guideline_code=str(ed["guideline_code"]),
                department=str(ed["department"]),
                clearance_level=str(ed["clearance_level"]),
                raw_body=str(ed.get("body", "")),
                historical_exposure_rank=int(ed.get("historical_exposure_rank", 5)),
            )
            reports[report.edition_id] = report
        return reports

    def verify_span_alignment(self, raw_body: str, clause: ClauseSpan) -> bool:
        """Verify verbatim half-open [char_start, char_end) slicing for clause and dosage tokens."""
        if clause.char_start < 0 or clause.char_end > len(raw_body) or clause.char_start > clause.char_end:
            return False
        if raw_body[clause.char_start : clause.char_end] != clause.raw_text:
            return False
        for tok in clause.dosage_tokens:
            if tok.char_start < clause.char_start or tok.char_end > clause.char_end:
                return False
            if raw_body[tok.char_start : tok.char_end] != tok.raw_text:
                return False
        return True

    def preview_normalized_alignment(self, raw_text: str) -> dict[str, Any]:
        """Expose aligned normalization diagnostic output for Unicode offset auditing."""
        aligned = normalize_with_alignment(raw_text)
        return {
            "raw_length": len(raw_text),
            "normalized_length": len(aligned.normalized_text),
            "normalized_text": aligned.normalized_text,
            "span_count": len(aligned.norm_to_raw_spans),
        }
