"""Deterministic adjudication of edition takeover 口径 and quarantine promotion.

The clinical governance dilemma encoded here:

* Early takeover (``EARLY_CUTOVER``): the new approved edition replaces the old one
  ahead of the old window's natural end. The old half-open window is truncated to
  ``[old_from, cutover_at)`` and the successor window is normalized to start at the
  same instant, so the switch lands atomically and seamlessly for new questions. The
  cost is that cross-shift follow-ups can otherwise "suddenly change standard" -- the
  system ruling removes the ambiguity by making the cutover instant the single boundary
  and evaluating every follow-up at its own query timestamp against the half-open
  windows (a pre-cutover cross-shift turn still lands inside the truncated old window).
* Scheduled takeover (``SCHEDULED_EXPIRY``): wait for the old edition's
  ``effective_until``; the successor window abuts it exactly. This never truncates the
  old validity but delays the new standard.

``AUTO`` (the system-default ruling) chooses early cutover whenever the resolved
switch point (explicit ``cutover_at`` or the successor's ``effective_from``) lies
strictly inside the old window; otherwise it rules the abutting scheduled boundary.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass, field
from typing import Any

from clinical_rag_guard.core.guideline_wal_db import parse_utc_iso
from clinical_rag_guard.change_receipts.contracts import (
    CROSS_SHIFT_POINT_IN_TIME,
    MODE_AUTO,
    MODE_EARLY_CUTOVER,
    MODE_SCHEDULED_EXPIRY,
    STATUS_PROMOTION_COMMITTED,
    STATUS_SCHEDULED_SUCCESSION_COMMITTED,
    STATUS_SUCCESSION_COMMITTED,
)


class SuccessionAdjudicationError(ValueError):
    """Raised when a succession request cannot be adjudicated to a valid cutover."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def format_canonical_utc(value: dt.datetime) -> str:
    """Format a timezone-aware datetime as canonical UTC ISO-8601 with Z suffix."""
    return value.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_strict_window(label: str, start: str, end: str) -> tuple[dt.datetime, dt.datetime]:
    start_dt = parse_utc_iso(start)
    end_dt = parse_utc_iso(end)
    if end_dt <= start_dt:
        raise SuccessionAdjudicationError(
            "INVALID_EFFECTIVE_WINDOW",
            f"Invalid half-open window for {label}: effective_until ({end}) must be strictly "
            f"greater than effective_from ({start})",
        )
    return start_dt, end_dt


@dataclass(frozen=True)
class SuccessionRuling:
    """The system's deterministic ruling for one old->new takeover or quarantine promotion."""

    ruling_code: str
    status_code: str
    requested_mode: str
    mode: str
    cutover_at: str
    old_window_before: tuple[str, str]
    old_window_after: tuple[str, str]
    successor_window_after: tuple[str, str]
    truncates_old_validity: bool
    cross_shift_policy: str
    basis_notice: str
    rationale: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["rationale"] = list(self.rationale)
        payload["old_window_before"] = list(self.old_window_before)
        payload["old_window_after"] = list(self.old_window_after)
        payload["successor_window_after"] = list(self.successor_window_after)
        return payload


def adjudicate_succession_window(
    *,
    old_from: str,
    old_until: str,
    successor_from: str,
    successor_until: str,
    requested_cutover_at: str | None = None,
    mode: str = MODE_AUTO,
    promotion: bool = False,
) -> SuccessionRuling:
    """Rule the switch point and normalized windows for an atomic succession.

    Pure function (no DB/clock access) so the ruling is reproducible and testable.
    """
    old_start, old_end = _parse_strict_window("old edition", old_from, old_until)
    succ_start, succ_end = _parse_strict_window("successor edition", successor_from, successor_until)
    requested_mode = (mode or MODE_AUTO).strip().upper()
    if requested_mode not in {MODE_AUTO, MODE_EARLY_CUTOVER, MODE_SCHEDULED_EXPIRY}:
        raise SuccessionAdjudicationError(
            "UNSUPPORTED_TAKEOVER_MODE",
            f"Unsupported takeover mode {mode!r}; expected AUTO/EARLY_CUTOVER/SCHEDULED_EXPIRY",
        )

    explicit_cut = parse_utc_iso(requested_cutover_at) if requested_cutover_at else None
    wanted_cut = explicit_cut or succ_start
    rationale: list[str] = []

    if requested_mode == MODE_SCHEDULED_EXPIRY:
        cut_dt = old_end
        ruled_mode = MODE_SCHEDULED_EXPIRY
        rationale.append(
            "裁定口径=到期接替：不提前截断旧版，切换点对齐旧版 effective_until="
            f"{format_canonical_utc(old_end)}，接替版窗口首尾相接。"
        )
    elif wanted_cut < old_start:
        raise SuccessionAdjudicationError(
            "SUCCESSION_CUTOVER_BEFORE_OLD_EFFECTIVE_FROM",
            f"Cutover {format_canonical_utc(wanted_cut)} precedes old edition effective_from "
            f"{format_canonical_utc(old_start)}; cannot truncate a window before it opens.",
        )
    elif wanted_cut >= old_end:
        cut_dt = old_end
        ruled_mode = MODE_SCHEDULED_EXPIRY
        rationale.append(
            "请求切换点不早于旧版到期点，系统裁定按旧版自然到期首尾相接切换，避免无效截断。"
        )
    else:
        cut_dt = wanted_cut
        ruled_mode = MODE_EARLY_CUTOVER
        rationale.append(
            f"裁定口径=提前接替：在 {format_canonical_utc(cut_dt)} 截断旧版有效期为 "
            f"[{format_canonical_utc(old_start)}, {format_canonical_utc(cut_dt)})，"
            "接替版自同一时刻立切生效，新提问无缝落地新版规范。"
        )

    if succ_end <= cut_dt:
        raise SuccessionAdjudicationError(
            "INVALID_EFFECTIVE_WINDOW",
            f"Successor effective_until ({format_canonical_utc(succ_end)}) must be strictly after "
            f"the adjudicated cutover ({format_canonical_utc(cut_dt)}).",
        )

    truncates = cut_dt < old_end
    if truncates:
        rationale.append(
            "跨班次口径连续性：以 cutover 为唯一边界，按追问自身 query_timestamp 落入半开窗口判定；"
            "cutover 之前的跨班次追问仍沿用旧版截断窗口径，cutover 及之后的追问一律采用接替版，"
            "回执与证据单记录同一 edition_digest 链。"
        )
    else:
        rationale.append(
            "跨班次口径连续性：新旧窗口在切换点首尾相接（半开区间边界不重叠），"
            "跨班次追问按各自时间戳落窗即可获得唯一口径。"
        )

    cut_iso = format_canonical_utc(cut_dt)
    old_window_after = (format_canonical_utc(old_start), cut_iso)
    successor_window_after = (cut_iso, format_canonical_utc(succ_end))

    if promotion:
        ruling_code = (
            "QUARANTINE_PROMOTION_EARLY_CUTOVER"
            if ruled_mode == MODE_EARLY_CUTOVER
            else "QUARANTINE_PROMOTION_SCHEDULED"
        )
        status_code = STATUS_PROMOTION_COMMITTED
    elif ruled_mode == MODE_EARLY_CUTOVER:
        ruling_code = "EDITION_SUCCESSION_EARLY_CUTOVER"
        status_code = STATUS_SUCCESSION_COMMITTED
    else:
        ruling_code = "EDITION_SUCCESSION_SCHEDULED_EXPIRY"
        status_code = STATUS_SCHEDULED_SUCCESSION_COMMITTED

    basis_notice = (
        f"口径切换回执：{cut_iso} 为新旧指南唯一口径边界；"
        f"旧版窗口截断为 [{old_window_after[0]}, {old_window_after[1]}) 并标记 SUPERSEDED，"
        f"接替版窗口为 [{successor_window_after[0]}, {successor_window_after[1]}) 且 ACTIVE；"
        "跨班次追问按提问时间戳落窗，切换后不再引用旧口径。"
    )

    return SuccessionRuling(
        ruling_code=ruling_code,
        status_code=status_code,
        requested_mode=requested_mode,
        mode=ruled_mode,
        cutover_at=cut_iso,
        old_window_before=(format_canonical_utc(old_start), format_canonical_utc(old_end)),
        old_window_after=old_window_after,
        successor_window_after=successor_window_after,
        truncates_old_validity=truncates,
        cross_shift_policy=CROSS_SHIFT_POINT_IN_TIME,
        basis_notice=basis_notice,
        rationale=tuple(rationale),
    )
