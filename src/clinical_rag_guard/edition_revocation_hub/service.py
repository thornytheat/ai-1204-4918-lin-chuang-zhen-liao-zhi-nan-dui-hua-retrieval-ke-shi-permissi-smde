"""Public SQLite WAL-backed service facade for M5 clinical guideline edition revocation hub."""

from __future__ import annotations

import dataclasses
import sqlite3
from typing import Any

from clinical_rag_guard.change_receipts import (
    CHANGE_KIND_EDITION_SUCCESSION,
    CHANGE_KIND_QUARANTINE_INTAKE,
    CHANGE_KIND_QUARANTINE_PROMOTION,
    MODE_AUTO,
    VERDICT_COMMITTED,
    VERDICT_REJECTED,
    ChangeReceipt,
    ChangeReceiptService,
    SuccessionAdjudicationError,
    adjudicate_succession_window,
)
from clinical_rag_guard.core.guideline_wal_db import (
    GuidelineWalDb,
    canonical_sha256,
    parse_utc_iso,
    utc_now_iso,
)
from clinical_rag_guard.edition_revocation_hub.contracts import (
    ActiveEditionSnapshot,
    EditionMutationResult,
    EditionOverlapConflict,
    GuidelineEditionRecord,
    StageCacheKey,
    SuccessionResult,
)
from clinical_rag_guard.edition_revocation_hub.revocation_engine import (
    build_invalidation_fingerprint,
    check_optimistic_lock_version,
    classify_edition_at_timestamp,
    detect_stage_graph_cycles,
    find_overlapping_active_editions,
    validate_half_open_window,
)

EDITION_COLUMNS = (
    "edition_id, guideline_code, title, department, clearance_level, "
    "effective_from, effective_until, status, revocation_reason, "
    "row_version, historical_exposure_rank, body"
)

_INSERT_EDITION_SQL = """
INSERT INTO guideline_editions (
    edition_id, guideline_code, title, department, clearance_level,
    effective_from, effective_until, status, revocation_reason,
    row_version, historical_exposure_rank, body, updated_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(edition_id) DO UPDATE SET
    guideline_code = excluded.guideline_code,
    title = excluded.title,
    department = excluded.department,
    clearance_level = excluded.clearance_level,
    effective_from = excluded.effective_from,
    effective_until = excluded.effective_until,
    status = excluded.status,
    revocation_reason = excluded.revocation_reason,
    row_version = excluded.row_version,
    historical_exposure_rank = excluded.historical_exposure_rank,
    body = excluded.body,
    updated_at = excluded.updated_at
"""


def record_from_row(row: sqlite3.Row) -> GuidelineEditionRecord:
    """Map a guideline_editions row (EDITION_COLUMNS projection) to its domain record."""
    return GuidelineEditionRecord(
        edition_id=row["edition_id"],
        guideline_code=row["guideline_code"],
        title=row["title"],
        department=row["department"],
        clearance_level=row["clearance_level"],
        effective_from=row["effective_from"],
        effective_until=row["effective_until"],
        status=row["status"],
        revocation_reason=row["revocation_reason"],
        row_version=int(row["row_version"]),
        historical_exposure_rank=int(row["historical_exposure_rank"]),
        body=row["body"],
    )


class _RejectedSuccession(Exception):
    """Internal control-flow signal carrying a business rejection inside the atomic tx."""

    def __init__(self, status_code: str, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class EditionRevocationHubService:
    """Manages clinical guideline edition windows, optimistic locking, revocation digests.

    Additionally owns the atomic old->new succession and quarantine-to-official promotion
    flows; every committed/rejected switch emits a persisted ``ChangeReceipt``.
    """

    def __init__(
        self,
        db: GuidelineWalDb,
        *,
        code_version: str = "clinical-rag-guard-0.1.0",
        block_overlap_editions: bool = True,
        default_takeover_mode: str = MODE_AUTO,
    ) -> None:
        self._db = db
        self._code_version = code_version
        self._block_overlap_editions = block_overlap_editions
        self._default_takeover_mode = default_takeover_mode.upper()
        self._receipts = ChangeReceiptService(db)

    @property
    def code_version(self) -> str:
        return self._code_version

    @property
    def receipt_service(self) -> ChangeReceiptService:
        """Change-receipt persistence handle shared with the governance/API layer."""
        return self._receipts

    def list_editions(self) -> list[GuidelineEditionRecord]:
        """Load all persisted guideline editions ordered deterministically by edition_id."""
        with self._db.transaction() as conn:
            rows = conn.execute(
                f"""
                SELECT {EDITION_COLUMNS}
                FROM guideline_editions
                ORDER BY edition_id ASC
                """
            ).fetchall()
        return [record_from_row(row) for row in rows]

    def get_edition(self, edition_id: str) -> GuidelineEditionRecord | None:
        """Fetch a single guideline edition by edition_id."""
        for item in self.list_editions():
            if item.edition_id == edition_id:
                return item
        return None

    def compute_edition_digest(self) -> str:
        """Compute canonical SHA-256 digest of all edition states and row_versions."""
        editions = self.list_editions()
        canonical = [ed.fingerprint_fields() for ed in editions]
        return canonical_sha256({"code_version": self._code_version, "editions": canonical})

    def _insert_edition_conn(
        self,
        conn: sqlite3.Connection,
        record: GuidelineEditionRecord,
        now: str,
        *,
        status_override: str | None = None,
    ) -> None:
        """Upsert one edition row inside a caller-owned transaction."""
        conn.execute(
            _INSERT_EDITION_SQL,
            (
                record.edition_id,
                record.guideline_code,
                record.title,
                record.department,
                record.clearance_level,
                record.effective_from,
                record.effective_until,
                status_override or record.status,
                record.revocation_reason,
                record.row_version,
                record.historical_exposure_rank,
                record.body,
                now,
            ),
        )

    def register_edition(self, record: GuidelineEditionRecord) -> EditionMutationResult:
        """Register a guideline edition after verifying half-open window validity and overlap quarantine.

        Overlapping candidates are persisted as ``QUARANTINED`` rows together with the
        overlap conflict and a quarantine-intake change receipt, so they can later be
        promoted through the atomic succession flow with their full body intact.
        """
        try:
            validate_half_open_window(record.effective_from, record.effective_until)
        except ValueError as exc:
            return EditionMutationResult(
                accepted=False,
                status_code="INVALID_EFFECTIVE_WINDOW",
                edition_id=record.edition_id,
                row_version=record.row_version,
                edition_digest=self.compute_edition_digest(),
                detail=str(exc),
            )

        existing = self.list_editions()
        conflicts = find_overlapping_active_editions(record, existing)
        if conflicts and self._block_overlap_editions:
            now = utc_now_iso()
            quarantined_record = dataclasses.replace(record, status="QUARANTINED")
            with self._db.transaction() as conn:
                for conflict in conflicts:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO edition_overlap_quarantine (
                            conflict_id, candidate_edition_id, guideline_code,
                            conflicting_edition_id, overlap_start, overlap_end, recorded_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            conflict.conflict_id,
                            conflict.candidate_edition_id,
                            conflict.guideline_code,
                            conflict.conflicting_edition_id,
                            conflict.overlap_start,
                            conflict.overlap_end,
                            now,
                        ),
                    )
                # Persist the full candidate under QUARANTINED so promotion can re-activate it.
                self._insert_edition_conn(conn, quarantined_record, now, status_override="QUARANTINED")
                intake_receipt = ChangeReceipt.build(
                    change_kind=CHANGE_KIND_QUARANTINE_INTAKE,
                    target_key=record.guideline_code,
                    verdict="QUARANTINED",
                    status_code="EDITION_WINDOW_OVERLAP",
                    created_at=now,
                    actor="edition-registry",
                    mode="OVERLAP_QUARANTINE",
                    reason="Overlapping active edition window; candidate held in isolation",
                    expected_versions={"candidate_row_version": int(record.row_version)},
                    before_state={
                        "conflicting_edition_ids": [c.conflicting_edition_id for c in conflicts],
                    },
                    after_state={
                        "candidate_edition_id": record.edition_id,
                        "status": "QUARANTINED",
                        "row_version": int(record.row_version),
                        "conflict_ids": [c.conflict_id for c in conflicts],
                    },
                    adjudication={
                        "policy": "OVERLAP_WINDOW_ISOLATION",
                        "half_open_semantics": "[effective_from, effective_until)",
                        "conflicts": [c.to_dict() for c in conflicts],
                    },
                )
                self._receipts.insert_in_conn(conn, intake_receipt)
            return EditionMutationResult(
                accepted=False,
                status_code="EDITION_WINDOW_OVERLAP",
                edition_id=record.edition_id,
                row_version=record.row_version,
                edition_digest=self.compute_edition_digest(),
                conflicts=conflicts,
                detail=(
                    f"Edition {record.edition_id} overlaps active edition(s): "
                    + ", ".join(c.conflicting_edition_id for c in conflicts)
                    + "; candidate persisted as QUARANTINED with change receipt"
                ),
                receipt=intake_receipt.to_dict(),
            )

        now = utc_now_iso()
        with self._db.transaction() as conn:
            self._insert_edition_conn(conn, record, now)
        return EditionMutationResult(
            accepted=True,
            status_code="EDITION_REGISTERED",
            edition_id=record.edition_id,
            row_version=record.row_version,
            edition_digest=self.compute_edition_digest(),
            detail="Edition registered into WAL store",
        )

    def revoke_edition(
        self,
        edition_id: str,
        expected_row_version: int,
        reason: str,
    ) -> EditionMutationResult:
        """Atomically revoke an edition using optimistic locking and advance edition_digest."""
        current = self.get_edition(edition_id)
        if current is None:
            return EditionMutationResult(
                accepted=False,
                status_code="EDITION_NOT_FOUND",
                edition_id=edition_id,
                row_version=-1,
                edition_digest=self.compute_edition_digest(),
                detail=f"Edition {edition_id} not found",
            )
        if not check_optimistic_lock_version(current.row_version, expected_row_version):
            return EditionMutationResult(
                accepted=False,
                status_code="STALE_VERSION_CONFLICT",
                edition_id=edition_id,
                row_version=current.row_version,
                edition_digest=self.compute_edition_digest(),
                detail=(
                    f"Optimistic lock mismatch for {edition_id}: "
                    f"expected row_version={expected_row_version}, actual={current.row_version}"
                ),
            )

        now = utc_now_iso()
        with self._db.transaction() as conn:
            cursor = conn.execute(
                """
                UPDATE guideline_editions
                SET status = 'REVOKED',
                    revocation_reason = ?,
                    row_version = row_version + 1,
                    updated_at = ?
                WHERE edition_id = ? AND row_version = ?
                """,
                (reason, now, edition_id, expected_row_version),
            )
            updated_rows = cursor.rowcount
        if updated_rows == 0:
            latest = self.get_edition(edition_id)
            return EditionMutationResult(
                accepted=False,
                status_code="STALE_VERSION_CONFLICT",
                edition_id=edition_id,
                row_version=latest.row_version if latest else -1,
                edition_digest=self.compute_edition_digest(),
                detail=f"Concurrent modification detected on {edition_id}",
            )
        return EditionMutationResult(
            accepted=True,
            status_code="REVOKED_AND_CACHE_INVALIDATED",
            edition_id=edition_id,
            row_version=expected_row_version + 1,
            edition_digest=self.compute_edition_digest(),
            detail=reason,
        )

    # ------------------------------------------------------------------
    # Succession (新旧指南换代) and quarantine promotion (隔离转正)
    # ------------------------------------------------------------------

    def find_quarantine_conflict(
        self,
        conflict_id: str | None = None,
        candidate_edition_id: str | None = None,
    ) -> EditionOverlapConflict | None:
        """Locate a recorded overlap conflict by conflict id or candidate edition id."""
        conflicts = self.list_overlap_quarantine()
        for conflict in conflicts:
            if conflict_id and conflict.conflict_id == conflict_id:
                return conflict
            if candidate_edition_id and conflict.candidate_edition_id == candidate_edition_id:
                return conflict
        return None

    def succeed_edition(
        self,
        *,
        old_edition_id: str,
        expected_old_row_version: int,
        successor: GuidelineEditionRecord | None = None,
        successor_edition_id: str | None = None,
        expected_successor_row_version: int | None = None,
        cutover_at: str | None = None,
        mode: str | None = None,
        actor: str = "system",
        reason: str = "",
    ) -> SuccessionResult:
        """Atomically close the old edition and enable its successor (新旧指南换代).

        The adjudicated cutover truncates the old half-open window (early takeover) or
        aligns to the old expiry (scheduled takeover). Both state changes plus the change
        receipt commit in ONE WAL transaction: any failure rolls back every mutation and
        the complete old edition remains intact. Optimistic version tokens guard both
        sides; a stale submission is rejected with ``STALE_VERSION_CONFLICT``.
        """
        return self._execute_succession(
            change_kind=CHANGE_KIND_EDITION_SUCCESSION,
            conflict=None,
            old_edition_id=old_edition_id,
            expected_old_row_version=expected_old_row_version,
            successor=successor,
            successor_edition_id=successor_edition_id,
            expected_successor_row_version=expected_successor_row_version,
            cutover_at=cutover_at,
            mode=mode or self._default_takeover_mode,
            actor=actor,
            reason=reason,
        )

    #: Descriptive alias for the early-takeover operation.
    takeover_edition = succeed_edition

    def promote_quarantined_edition(
        self,
        *,
        expected_old_row_version: int,
        conflict_id: str | None = None,
        candidate_edition_id: str | None = None,
        old_edition_id: str | None = None,
        expected_candidate_row_version: int | None = None,
        successor: GuidelineEditionRecord | None = None,
        cutover_at: str | None = None,
        mode: str | None = None,
        actor: str = "governance-admin",
        reason: str = "隔离指南经裁定转正并接替冲突旧版",
    ) -> SuccessionResult:
        """Promote a quarantined candidate to ACTIVE while atomically closing the conflict old edition.

        The quarantine conflict identifies the conflicting active old edition unless an
        explicit ``old_edition_id`` is supplied. The candidate may be the persisted
        QUARANTINED row (``candidate_edition_id``) or a full successor payload. The same
        atomic dual-write + receipt guarantees as :meth:`succeed_edition` apply.
        """
        conflict = self.find_quarantine_conflict(conflict_id, candidate_edition_id)
        resolved_old_id = old_edition_id or (conflict.conflicting_edition_id if conflict else None)
        resolved_candidate_id = (
            (successor.edition_id if successor is not None else None)
            or candidate_edition_id
            or (conflict.candidate_edition_id if conflict else None)
        )
        if resolved_old_id is None:
            return self._rejected_succession_result(
                change_kind=CHANGE_KIND_QUARANTINE_PROMOTION,
                target_key=(resolved_candidate_id or candidate_edition_id or conflict_id or "UNKNOWN"),
                old_edition_id=old_edition_id or "",
                expected_old_row_version=expected_old_row_version,
                status_code="QUARANTINE_CONFLICT_NOT_FOUND",
                detail=(
                    "Cannot resolve the conflicting old edition for quarantine promotion: "
                    "provide conflict_id/candidate_edition_id (with a recorded overlap conflict) "
                    "or explicit old_edition_id."
                ),
                actor=actor,
                reason=reason,
            )
        if resolved_candidate_id is None and successor is None:
            return self._rejected_succession_result(
                change_kind=CHANGE_KIND_QUARANTINE_PROMOTION,
                target_key=resolved_old_id,
                old_edition_id=resolved_old_id,
                expected_old_row_version=expected_old_row_version,
                status_code="QUARANTINE_CANDIDATE_NOT_FOUND",
                detail="Quarantine promotion requires a candidate_edition_id or a full successor payload.",
                actor=actor,
                reason=reason,
            )
        return self._execute_succession(
            change_kind=CHANGE_KIND_QUARANTINE_PROMOTION,
            conflict=conflict,
            old_edition_id=resolved_old_id,
            expected_old_row_version=expected_old_row_version,
            successor=successor,
            successor_edition_id=resolved_candidate_id,
            expected_successor_row_version=expected_candidate_row_version,
            cutover_at=cutover_at,
            mode=mode or self._default_takeover_mode,
            actor=actor,
            reason=reason,
        )

    #: Short alias for the quarantine-to-official promotion entry point.
    promote_quarantine = promote_quarantined_edition
    promote_quarantined = promote_quarantined_edition

    def _rejected_succession_result(
        self,
        *,
        change_kind: str,
        target_key: str,
        old_edition_id: str,
        expected_old_row_version: int,
        status_code: str,
        detail: str,
        actor: str,
        reason: str,
        ruling: dict[str, Any] | None = None,
        expected_successor_row_version: int | None = None,
    ) -> SuccessionResult:
        """Persist a REJECTED change receipt and return a non-accepted SuccessionResult."""
        now = utc_now_iso()
        old_current = self.get_edition(old_edition_id) if old_edition_id else None
        receipt = ChangeReceipt.build(
            change_kind=change_kind,
            target_key=target_key,
            verdict=VERDICT_REJECTED,
            status_code=status_code,
            created_at=now,
            actor=actor,
            mode=(ruling or {}).get("mode", ""),
            reason=reason,
            expected_versions={
                "old_edition": int(expected_old_row_version),
                **(
                    {"successor_edition": int(expected_successor_row_version)}
                    if expected_successor_row_version is not None
                    else {}
                ),
            },
            before_state={
                "old_edition_intact": old_current.to_dict() if old_current else None,
            },
            after_state={},
            adjudication=ruling or {"rejection": detail},
        )
        self._receipts.record(receipt)
        return SuccessionResult(
            accepted=False,
            status_code=status_code,
            edition_id=target_key,
            old_edition_id=old_edition_id,
            row_version=old_current.row_version if old_current else -1,
            old_row_version=old_current.row_version if old_current else -1,
            edition_digest=self.compute_edition_digest(),
            detail=detail,
            ruling=ruling,
            receipt=receipt.to_dict(),
            old_edition=old_current.to_dict() if old_current else None,
        )

    def _execute_succession(
        self,
        *,
        change_kind: str,
        conflict: EditionOverlapConflict | None,
        old_edition_id: str,
        expected_old_row_version: int,
        successor: GuidelineEditionRecord | None,
        successor_edition_id: str | None,
        expected_successor_row_version: int | None,
        cutover_at: str | None,
        mode: str,
        actor: str,
        reason: str,
    ) -> SuccessionResult:
        if isinstance(successor, dict):
            successor = GuidelineEditionRecord.from_dict(successor)
        old_before = self.get_edition(old_edition_id)
        if old_before is None:
            return self._rejected_succession_result(
                change_kind=change_kind,
                target_key=successor_edition_id or old_edition_id,
                old_edition_id=old_edition_id,
                expected_old_row_version=expected_old_row_version,
                status_code="EDITION_NOT_FOUND",
                detail=f"Old edition {old_edition_id} not found; switch aborted before any mutation.",
                actor=actor,
                reason=reason,
            )

        successor_preview = successor
        if successor_preview is None and successor_edition_id:
            successor_preview = self.get_edition(successor_edition_id)
        if successor_preview is None:
            return self._rejected_succession_result(
                change_kind=change_kind,
                target_key=successor_edition_id or old_edition_id,
                old_edition_id=old_edition_id,
                expected_old_row_version=expected_old_row_version,
                status_code="SUCCESSION_SUCCESSOR_NOT_FOUND",
                detail=(
                    f"Successor edition {successor_edition_id} not found and no full successor "
                    "payload was supplied; switch aborted before any mutation."
                ),
                actor=actor,
                reason=reason,
            )
        if successor is not None and successor_edition_id is not None and successor.edition_id != successor_edition_id:
            return self._rejected_succession_result(
                change_kind=change_kind,
                target_key=successor.edition_id,
                old_edition_id=old_edition_id,
                expected_old_row_version=expected_old_row_version,
                status_code="SUCCESSION_TARGET_MISMATCH",
                detail=(
                    f"Successor payload id {successor.edition_id} does not match "
                    f"successor_edition_id {successor_edition_id}."
                ),
                actor=actor,
                reason=reason,
            )

        try:
            ruling = adjudicate_succession_window(
                old_from=old_before.effective_from,
                old_until=old_before.effective_until,
                successor_from=successor_preview.effective_from,
                successor_until=successor_preview.effective_until,
                requested_cutover_at=cutover_at,
                mode=mode,
                promotion=(change_kind == CHANGE_KIND_QUARANTINE_PROMOTION),
            )
        except SuccessionAdjudicationError as exc:
            return self._rejected_succession_result(
                change_kind=change_kind,
                target_key=successor_preview.edition_id,
                old_edition_id=old_edition_id,
                expected_old_row_version=expected_old_row_version,
                status_code=exc.code,
                detail=str(exc),
                actor=actor,
                reason=reason,
            )

        now = utc_now_iso()
        committed_receipt: ChangeReceipt | None = None
        try:
            with self._db.transaction() as conn:
                old_row = conn.execute(
                    f"SELECT {EDITION_COLUMNS} FROM guideline_editions WHERE edition_id = ?",
                    (old_edition_id,),
                ).fetchone()
                if old_row is None:
                    raise _RejectedSuccession(
                        "EDITION_NOT_FOUND", f"Old edition {old_edition_id} vanished inside transaction."
                    )
                old_current = record_from_row(old_row)
                if old_current.row_version != int(expected_old_row_version):
                    raise _RejectedSuccession(
                        "STALE_VERSION_CONFLICT",
                        (
                            f"Old edition {old_edition_id} optimistic lock mismatch: "
                            f"expected row_version={expected_old_row_version}, "
                            f"actual={old_current.row_version}."
                        ),
                    )

                succ_row = conn.execute(
                    f"SELECT {EDITION_COLUMNS} FROM guideline_editions WHERE edition_id = ?",
                    (successor_preview.edition_id,),
                ).fetchone()
                succ_exists = succ_row is not None
                succ_current = record_from_row(succ_row) if succ_exists else None
                if (
                    succ_exists
                    and expected_successor_row_version is not None
                    and succ_current.row_version != int(expected_successor_row_version)
                ):
                    raise _RejectedSuccession(
                        "STALE_VERSION_CONFLICT",
                        (
                            f"Successor edition {successor_preview.edition_id} optimistic lock mismatch: "
                            f"expected row_version={expected_successor_row_version}, "
                            f"actual={succ_current.row_version}."
                        ),
                    )

                cutover = ruling.cutover_at
                old_reason = reason or f"Superseded by successor {successor_preview.edition_id}"

                # Step 1 (same transaction): truncate/close the old edition with optimistic lock.
                old_cursor = conn.execute(
                    """
                    UPDATE guideline_editions
                    SET effective_until = ?,
                        status = 'SUPERSEDED',
                        revocation_reason = ?,
                        row_version = row_version + 1,
                        updated_at = ?
                    WHERE edition_id = ? AND row_version = ?
                    """,
                    (
                        ruling.old_window_after[1],
                        old_reason,
                        now,
                        old_edition_id,
                        int(expected_old_row_version),
                    ),
                )
                if old_cursor.rowcount != 1:
                    raise _RejectedSuccession(
                        "STALE_VERSION_CONFLICT",
                        f"Conditional close of old edition {old_edition_id} matched {old_cursor.rowcount} rows.",
                    )
                old_new_version = old_current.row_version + 1

                # Step 2 (same transaction): enable/normalize the successor.
                if not succ_exists:
                    new_successor = dataclasses.replace(
                        successor_preview,
                        effective_from=cutover,
                        effective_until=ruling.successor_window_after[1],
                        status="ACTIVE",
                    )
                    self._insert_edition_conn(conn, new_successor, now)
                    successor_new_version = int(new_successor.row_version)
                    successor_after_record = new_successor
                else:
                    base = successor if successor is not None else succ_current
                    assert base is not None
                    successor_lock_version = (
                        int(expected_successor_row_version)
                        if expected_successor_row_version is not None
                        else int(succ_current.row_version)
                    )
                    succ_cursor = conn.execute(
                        """
                        UPDATE guideline_editions SET
                            title = ?,
                            department = ?,
                            clearance_level = ?,
                            effective_from = ?,
                            effective_until = ?,
                            status = 'ACTIVE',
                            revocation_reason = '',
                            row_version = row_version + 1,
                            historical_exposure_rank = ?,
                            body = ?,
                            updated_at = ?
                        WHERE edition_id = ? AND row_version = ?
                        """,
                        (
                            base.title,
                            base.department,
                            base.clearance_level,
                            cutover,
                            ruling.successor_window_after[1],
                            base.historical_exposure_rank,
                            base.body,
                            now,
                            base.edition_id,
                            successor_lock_version,
                        ),
                    )
                    if succ_cursor.rowcount != 1:
                        # Raising here rolls back the old-edition close performed above,
                        # so the complete old edition is preserved on switch failure.
                        raise _RejectedSuccession(
                            "STALE_VERSION_CONFLICT",
                            (
                                f"Conditional enable of successor {base.edition_id} matched "
                                f"{succ_cursor.rowcount} rows at row_version={successor_lock_version}; "
                                "whole succession rolled back and old edition preserved."
                            ),
                        )
                    successor_new_version = successor_lock_version + 1
                    successor_after_record = dataclasses.replace(
                        base,
                        effective_from=cutover,
                        effective_until=ruling.successor_window_after[1],
                        status="ACTIVE",
                        row_version=successor_new_version,
                    )

                # Step 3 (same transaction): resolve the quarantine overlap records.
                resolved_conflict_ids: list[str] = []
                if conflict is not None:
                    conflict_rows = conn.execute(
                        """
                        SELECT conflict_id FROM edition_overlap_quarantine
                        WHERE conflict_id = ? OR candidate_edition_id = ?
                        """,
                        (conflict.conflict_id, successor_preview.edition_id),
                    ).fetchall()
                    resolved_conflict_ids = [row["conflict_id"] for row in conflict_rows]
                    conn.execute(
                        """
                        DELETE FROM edition_overlap_quarantine
                        WHERE conflict_id = ? OR candidate_edition_id = ?
                        """,
                        (conflict.conflict_id, successor_preview.edition_id),
                    )
                else:
                    conflict_rows = conn.execute(
                        "SELECT conflict_id FROM edition_overlap_quarantine WHERE candidate_edition_id = ?",
                        (successor_preview.edition_id,),
                    ).fetchall()
                    resolved_conflict_ids = [row["conflict_id"] for row in conflict_rows]
                    conn.execute(
                        "DELETE FROM edition_overlap_quarantine WHERE candidate_edition_id = ?",
                        (successor_preview.edition_id,),
                    )

                # Step 4 (same transaction): the change result receipt commits with the switch.
                committed_receipt = ChangeReceipt.build(
                    change_kind=change_kind,
                    target_key=old_before.guideline_code,
                    verdict=VERDICT_COMMITTED,
                    status_code=ruling.status_code,
                    created_at=now,
                    actor=actor,
                    mode=ruling.mode,
                    reason=reason,
                    expected_versions={
                        "old_edition": int(expected_old_row_version),
                        **(
                            {"successor_edition": int(expected_successor_row_version)}
                            if expected_successor_row_version is not None
                            else {}
                        ),
                    },
                    before_state={
                        "old_edition": old_before.to_dict(),
                        "successor_edition": (
                            succ_current.to_dict() if succ_current is not None else successor_preview.to_dict()
                        ),
                    },
                    after_state={
                        "old_edition_id": old_edition_id,
                        "old_status": "SUPERSEDED",
                        "old_row_version": old_new_version,
                        "old_effective_window": list(ruling.old_window_after),
                        "successor_edition_id": successor_preview.edition_id,
                        "successor_status": "ACTIVE",
                        "successor_row_version": successor_new_version,
                        "successor_effective_window": list(ruling.successor_window_after),
                        "resolved_conflict_ids": resolved_conflict_ids,
                        "atomic_dual_write": True,
                    },
                    adjudication=ruling.to_dict(),
                )
                self._receipts.insert_in_conn(conn, committed_receipt)
        except _RejectedSuccession as rej:
            # The transaction context has already rolled back every mutation.
            return self._rejected_succession_result(
                change_kind=change_kind,
                target_key=successor_preview.edition_id,
                old_edition_id=old_edition_id,
                expected_old_row_version=expected_old_row_version,
                status_code=rej.status_code,
                detail=rej.detail,
                actor=actor,
                reason=reason,
                ruling=ruling.to_dict(),
                expected_successor_row_version=expected_successor_row_version,
            )

        old_after = self.get_edition(old_edition_id)
        succ_after = self.get_edition(successor_preview.edition_id)
        return SuccessionResult(
            accepted=True,
            status_code=ruling.status_code,
            edition_id=successor_preview.edition_id,
            old_edition_id=old_edition_id,
            row_version=succ_after.row_version if succ_after is not None else successor_new_version,
            old_row_version=old_after.row_version if old_after is not None else old_new_version,
            edition_digest=self.compute_edition_digest(),
            detail=ruling.basis_notice,
            ruling=ruling.to_dict(),
            receipt=committed_receipt.to_dict() if committed_receipt is not None else None,
            old_edition=old_after.to_dict() if old_after is not None else None,
            successor_edition=succ_after.to_dict() if succ_after is not None else successor_after_record.to_dict(),
        )

    def snapshot_at(self, query_timestamp: str) -> ActiveEditionSnapshot:
        """Build an active/revoked/out-of-window edition snapshot at query_timestamp."""
        query_dt = parse_utc_iso(query_timestamp)
        active: list[str] = []
        revoked: list[str] = []
        out_of_window: list[str] = []
        quarantined: list[str] = []
        for ed in self.list_editions():
            bucket = classify_edition_at_timestamp(ed, query_dt)
            if bucket == "ACTIVE":
                active.append(ed.edition_id)
            elif bucket == "REVOKED":
                revoked.append(ed.edition_id)
            elif bucket == "QUARANTINED":
                quarantined.append(ed.edition_id)
            else:
                out_of_window.append(ed.edition_id)
        return ActiveEditionSnapshot(
            query_timestamp=query_timestamp,
            edition_digest=self.compute_edition_digest(),
            active_edition_ids=tuple(active),
            revoked_edition_ids=tuple(revoked),
            out_of_window_edition_ids=tuple(out_of_window),
            quarantined_edition_ids=tuple(quarantined),
        )

    def list_overlap_quarantine(self) -> list[EditionOverlapConflict]:
        """List all quarantined edition overlap conflicts recorded in SQLite WAL."""
        with self._db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT conflict_id, candidate_edition_id, guideline_code,
                       conflicting_edition_id, overlap_start, overlap_end
                FROM edition_overlap_quarantine
                ORDER BY recorded_at ASC, conflict_id ASC
                """
            ).fetchall()
        return [
            EditionOverlapConflict(
                conflict_id=row["conflict_id"],
                candidate_edition_id=row["candidate_edition_id"],
                guideline_code=row["guideline_code"],
                conflicting_edition_id=row["conflicting_edition_id"],
                overlap_start=row["overlap_start"],
                overlap_end=row["overlap_end"],
            )
            for row in rows
        ]

    def validate_pipeline_dag(self, stage_edges: dict[str, list[str] | tuple[str, ...]]) -> list[list[str]]:
        """Validate that retrieval/cache stage dependency graph is acyclic."""
        return detect_stage_graph_cycles(stage_edges)

    def compute_cache_key(
        self,
        *,
        acl_digest: str,
        config_digest: str,
        scope_payload: dict[str, Any] | None = None,
    ) -> StageCacheKey:
        """Compute upstream-sensitive cache invalidation key combining edition, ACL, and config digests."""
        return build_invalidation_fingerprint(
            code_version=self._code_version,
            edition_digest=self.compute_edition_digest(),
            acl_digest=acl_digest,
            config_digest=config_digest,
            scope_payload=scope_payload,
        )
