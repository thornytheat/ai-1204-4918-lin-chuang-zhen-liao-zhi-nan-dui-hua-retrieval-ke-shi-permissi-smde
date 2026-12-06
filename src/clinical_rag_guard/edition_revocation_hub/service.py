"""Public SQLite WAL-backed service facade for M5 clinical guideline edition revocation hub."""

from __future__ import annotations

from typing import Any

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
)
from clinical_rag_guard.edition_revocation_hub.revocation_engine import (
    build_invalidation_fingerprint,
    check_optimistic_lock_version,
    classify_edition_at_timestamp,
    detect_stage_graph_cycles,
    find_overlapping_active_editions,
    validate_half_open_window,
)


class EditionRevocationHubService:
    """Manages clinical guideline edition windows, optimistic locking, and revocation digests in SQLite WAL."""

    def __init__(
        self,
        db: GuidelineWalDb,
        *,
        code_version: str = "clinical-rag-guard-0.1.0",
        block_overlap_editions: bool = True,
    ) -> None:
        self._db = db
        self._code_version = code_version
        self._block_overlap_editions = block_overlap_editions

    @property
    def code_version(self) -> str:
        return self._code_version

    def list_editions(self) -> list[GuidelineEditionRecord]:
        """Load all persisted guideline editions ordered deterministically by edition_id."""
        with self._db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT edition_id, guideline_code, title, department, clearance_level,
                       effective_from, effective_until, status, revocation_reason,
                       row_version, historical_exposure_rank, body
                FROM guideline_editions
                ORDER BY edition_id ASC
                """
            ).fetchall()
        return [
            GuidelineEditionRecord(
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
            for row in rows
        ]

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

    def register_edition(self, record: GuidelineEditionRecord) -> EditionMutationResult:
        """Register a guideline edition after verifying half-open window validity and overlap quarantine."""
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
                ),
            )

        now = utc_now_iso()
        with self._db.transaction() as conn:
            conn.execute(
                """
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
                """,
                (
                    record.edition_id,
                    record.guideline_code,
                    record.title,
                    record.department,
                    record.clearance_level,
                    record.effective_from,
                    record.effective_until,
                    record.status,
                    record.revocation_reason,
                    record.row_version,
                    record.historical_exposure_rank,
                    record.body,
                    now,
                ),
            )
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
