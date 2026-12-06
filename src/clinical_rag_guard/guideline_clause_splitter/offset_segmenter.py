"""Offset-preserving Unicode normalizer and clinical guideline clause segmenter."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from clinical_rag_guard.guideline_clause_splitter.contracts import (
    ClauseSpan,
    DosageTokenSpan,
    SplitterConfig,
)

COMBINING_CATEGORIES = {"Mn", "Mc", "Me"}
VARIATION_SELECTORS = {"\ufe0e", "\ufe0f", "\u200d"}

SECTION_PREFIX_RE = re.compile(r"(?:^|\n)\s*(\d+(?:\.\d+){1,3})\s+")

DOSAGE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "dosage",
        re.compile(
            r"(?<![A-Za-z0-9.])\d+(?:\.\d+)?(?:\s*-\s*\d+(?:\.\d+)?)?\s*"
            r"(?:mg/kg/d|mg/kg|mg/d|mg/g|mg|ug|mcg|g|ml/kg|ml/min/1\.73m2|ml/min|mmhg|iu)"
            r"(?:\s+(?:qd|bid|tid|qid|q\d+h|iv|po|im|sc)){0,2}(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
    ),
    (
        "lab_threshold",
        re.compile(
            r"(?<![A-Za-z0-9])(?:egfr|crcl|hba1c|inr|map|uacr|cha2ds2-vasc|has-bled)"
            r"\s*(?:>=|<=|≥|≤|>|<|=)?\s*\d+(?:\.\d+)?(?:\s*-\s*\d+(?:\.\d+)?)?"
            r"(?:\s*(?:%|ml/min/1\.73m2|ml/min|mg/g|mmhg|分))?(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
    ),
    (
        "clinical_abbr",
        re.compile(
            r"(?<![A-Za-z0-9])(?:sglt2i|glp-1ra|noac|ascvd|ckd|car-t|crs|icans|af|t2dm)(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
    ),
)

SENTENCE_BREAK_CHARS = {"。", "；", ";", "\n", "！", "？"}


@dataclass(frozen=True)
class AlignedNormalization:
    """Normalized text paired with exact raw [start, end) span for every normalized character."""

    raw_text: str
    normalized_text: str
    norm_to_raw_spans: tuple[tuple[int, int], ...]

    def raw_span_for(self, norm_start: int, norm_end: int) -> tuple[int, int]:
        """Map a normalized half-open [norm_start, norm_end) interval back to raw offsets."""
        if not self.norm_to_raw_spans or norm_start >= norm_end:
            clamped = max(0, min(len(self.raw_text), norm_start))
            return clamped, clamped
        lo = max(0, min(norm_start, len(self.norm_to_raw_spans) - 1))
        hi = max(lo, min(norm_end - 1, len(self.norm_to_raw_spans) - 1))
        raw_start = self.norm_to_raw_spans[lo][0]
        raw_end = self.norm_to_raw_spans[hi][1]
        return raw_start, raw_end


def _cluster_raw_graphemes(raw_text: str) -> list[tuple[int, int, str]]:
    """Group base characters with trailing combining marks / variation selectors."""
    clusters: list[tuple[int, int, str]] = []
    idx = 0
    total = len(raw_text)
    while idx < total:
        start = idx
        idx += 1
        while idx < total:
            nxt = raw_text[idx]
            if unicodedata.category(nxt) in COMBINING_CATEGORIES or nxt in VARIATION_SELECTORS:
                idx += 1
                continue
            break
        clusters.append((start, idx, raw_text[start:idx]))
    return clusters


def normalize_with_alignment(raw_text: str) -> AlignedNormalization:
    """Run NFKC and accent stripping while tracking exact raw [start, end) per output char."""
    out_chars: list[str] = []
    spans: list[tuple[int, int]] = []
    for raw_start, raw_end, cluster in _cluster_raw_graphemes(raw_text):
        nfkc = unicodedata.normalize("NFKC", cluster)
        stripped = "".join(
            ch for ch in unicodedata.normalize("NFD", nfkc)
            if unicodedata.category(ch) not in COMBINING_CATEGORIES
        )
        effective = unicodedata.normalize("NFC", stripped)
        if not effective:
            effective = nfkc
        for ch in effective:
            out_chars.append(ch)
            spans.append((raw_start, raw_end))
    return AlignedNormalization(
        raw_text=raw_text,
        normalized_text="".join(out_chars),
        norm_to_raw_spans=tuple(spans),
    )


def extract_dosage_tokens(aligned: AlignedNormalization, norm_offset: int, norm_end: int) -> tuple[DosageTokenSpan, ...]:
    """Extract medical dosage/lab/abbreviation tokens with verbatim raw offsets."""
    sub_norm = aligned.normalized_text[norm_offset:norm_end]
    found: list[DosageTokenSpan] = []
    seen_spans: set[tuple[int, int]] = set()
    for kind, pattern in DOSAGE_PATTERNS:
        for match in pattern.finditer(sub_norm):
            g_start = norm_offset + match.start()
            g_end = norm_offset + match.end()
            raw_start, raw_end = aligned.raw_span_for(g_start, g_end)
            if (raw_start, raw_end) in seen_spans or raw_start >= raw_end:
                continue
            seen_spans.add((raw_start, raw_end))
            found.append(
                DosageTokenSpan(
                    token_kind=kind,
                    normalized_value=match.group(0).strip(),
                    raw_text=aligned.raw_text[raw_start:raw_end],
                    char_start=raw_start,
                    char_end=raw_end,
                )
            )
    found.sort(key=lambda item: (item.char_start, item.char_end))
    return tuple(found)


def _protected_norm_intervals(norm_text: str) -> list[tuple[int, int]]:
    """Compute normalized intervals that must not be split in half (dosages, lab units)."""
    intervals: list[tuple[int, int]] = []
    for _, pattern in DOSAGE_PATTERNS:
        for match in pattern.finditer(norm_text):
            intervals.append((match.start(), match.end()))
    intervals.sort()
    return intervals


def _inside_protected(pos: int, intervals: list[tuple[int, int]]) -> bool:
    for lo, hi in intervals:
        if lo < pos < hi:
            return True
    return False


def _trim_norm_window(norm_text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and norm_text[start].isspace():
        start += 1
    while end > start and norm_text[end - 1].isspace():
        end -= 1
    return start, end


def _split_long_window(
    norm_text: str,
    win_start: int,
    win_end: int,
    config: SplitterConfig,
    protected: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Split an oversized normalized clause window on safe sentence/comma boundaries."""
    chunks: list[tuple[int, int]] = []
    cursor = win_start
    while cursor < win_end:
        if win_end - cursor <= config.max_clause_chars:
            trimmed = _trim_norm_window(norm_text, cursor, win_end)
            if trimmed[0] < trimmed[1]:
                chunks.append(trimmed)
            break
        target_limit = min(win_end, cursor + config.max_clause_chars)
        split_at = -1
        for idx in range(target_limit - 1, cursor + config.min_clause_chars - 1, -1):
            ch = norm_text[idx]
            if ch in SENTENCE_BREAK_CHARS and not _inside_protected(idx + 1, protected):
                split_at = idx + 1
                break
        if split_at == -1:
            for idx in range(target_limit - 1, cursor + config.min_clause_chars - 1, -1):
                if norm_text[idx] in {"，", ",", "、", " "} and not _inside_protected(idx + 1, protected):
                    split_at = idx + 1
                    break
        if split_at == -1:
            split_at = target_limit
            if config.preserve_dosage_spans:
                for lo, hi in protected:
                    if lo < split_at < hi:
                        split_at = hi if (hi - cursor) <= config.max_clause_chars + 32 else lo
                        break
            if split_at <= cursor:
                split_at = target_limit
        trimmed = _trim_norm_window(norm_text, cursor, split_at)
        if trimmed[0] < trimmed[1]:
            chunks.append(trimmed)
        cursor = split_at
    return chunks


def segment_guideline_clauses(
    *,
    edition_id: str,
    guideline_code: str,
    department: str,
    clearance_level: str,
    raw_body: str,
    config: SplitterConfig,
    historical_exposure_rank: int = 5,
) -> tuple[AlignedNormalization, tuple[ClauseSpan, ...]]:
    """Segment a raw clinical guideline body into offset-verified ClauseSpan tuples."""
    aligned = normalize_with_alignment(raw_body)
    norm_text = aligned.normalized_text
    if not norm_text.strip():
        return aligned, ()

    protected = _protected_norm_intervals(norm_text) if config.preserve_dosage_spans else []
    section_starts: list[tuple[int, str]] = []
    for match in SECTION_PREFIX_RE.finditer(norm_text):
        sec_start = match.start(1)
        section_starts.append((sec_start, match.group(1)))

    windows: list[tuple[int, int, str]] = []
    if section_starts:
        if section_starts[0][0] > 0:
            pre_s, pre_e = _trim_norm_window(norm_text, 0, section_starts[0][0])
            if pre_s < pre_e:
                windows.append((pre_s, pre_e, "0.0"))
        for idx, (sec_pos, sec_tag) in enumerate(section_starts):
            nxt_pos = section_starts[idx + 1][0] if idx + 1 < len(section_starts) else len(norm_text)
            ws, we = _trim_norm_window(norm_text, sec_pos, nxt_pos)
            if ws < we:
                windows.append((ws, we, sec_tag))
    else:
        ws, we = _trim_norm_window(norm_text, 0, len(norm_text))
        if ws < we:
            windows.append((ws, we, "1.0"))

    clauses: list[ClauseSpan] = []
    seq = 1
    for ws, we, sec_tag in windows:
        sub_windows = _split_long_window(norm_text, ws, we, config, protected)
        for sub_s, sub_e in sub_windows:
            raw_s, raw_e = aligned.raw_span_for(sub_s, sub_e)
            raw_slice = raw_body[raw_s:raw_e]
            dosage_tokens = extract_dosage_tokens(aligned, sub_s, sub_e)
            clause_id = f"{edition_id}::C{seq:03d}"
            clauses.append(
                ClauseSpan(
                    clause_id=clause_id,
                    edition_id=edition_id,
                    guideline_code=guideline_code,
                    department=department,
                    clearance_level=clearance_level,
                    section_tag=sec_tag,
                    char_start=raw_s,
                    char_end=raw_e,
                    raw_text=raw_slice,
                    normalized_text=norm_text[sub_s:sub_e],
                    dosage_tokens=dosage_tokens,
                    historical_exposure_rank=historical_exposure_rank,
                )
            )
            seq += 1
    return aligned, tuple(clauses)
