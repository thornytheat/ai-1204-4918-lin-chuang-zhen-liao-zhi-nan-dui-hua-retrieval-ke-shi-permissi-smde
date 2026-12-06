"""SQLite WAL persistence and atomic JSON export for cross-cutting change receipts."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from clinical_rag_guard.core.guideline_wal_db import GuidelineWalDb, atomic_write_json, canonical_sha256
from clinical_rag_guard.change_receipts.contracts import ChangeReceipt


class ChangeReceiptService:
    """Persists edition succession / quarantine promotion / ACL version-change receipts.

    The service can either record a receipt in its own transaction or insert a receipt
    into a caller-owned connection so that the receipt and the state mutation commit
    atomically (同成同退).
    """

    def __init__(self, db: GuidelineWalDb) -> None:
        self._db = db

    @property
    def db(self) -> GuidelineWalDb:
        return self._db

    def insert_in_conn(self, conn: sqlite3.Connection, receipt: ChangeReceipt) -> None:
        """Insert a receipt row inside an already-open caller transaction."""
        payload = receipt.to_dict()
        conn.execute(
            """
            INSERT INTO version_change_receipts (
                receipt_id, change_kind, target_key, actor, mode, verdict, status_code,
                reason, expected_versions_json, before_state_json, after_state_json,
                adjudication_json, receipt_payload_json, receipt_digest, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                receipt.receipt_id,
                receipt.change_kind,
                receipt.target_key,
                receipt.actor,
                receipt.mode,
                receipt.verdict,
                receipt.status_code,
                receipt.reason,
                json.dumps(receipt.expected_versions, ensure_ascii=False, sort_keys=True),
                json.dumps(receipt.before_state, ensure_ascii=False, sort_keys=True),
                json.dumps(receipt.after_state, ensure_ascii=False, sort_keys=True),
                json.dumps(receipt.adjudication, ensure_ascii=False, sort_keys=True),
                json.dumps(payload, ensure_ascii=False),
                receipt.receipt_digest,
                receipt.created_at,
            ),
        )

    def record(self, receipt: ChangeReceipt) -> ChangeReceipt:
        """Persist a receipt in a dedicated WAL transaction."""
        with self._db.transaction() as conn:
            self.insert_in_conn(conn, receipt)
        return receipt

    def list_receipts(
        self,
        change_kind: str | None = None,
        limit: int = 50,
        *,
        verdict: str | None = None,
    ) -> list[dict[str, Any]]:
        """List change receipts newest-first, optionally filtered by kind/verdict."""
        clauses: list[str] = []
        params: list[Any] = []
        if change_kind:
            clauses.append("change_kind = ?")
            params.append(change_kind)
        if verdict:
            clauses.append("verdict = ?")
            params.append(verdict)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(max(1, int(limit)))
        with self._db.transaction() as conn:
            rows = conn.execute(
                f"""
                SELECT receipt_payload_json
                FROM version_change_receipts
                {where}
                ORDER BY created_at DESC, receipt_id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [json.loads(row["receipt_payload_json"]) for row in rows]

    def get_receipt(self, receipt_id: str) -> dict[str, Any] | None:
        """Fetch a single change receipt by id."""
        with self._db.transaction() as conn:
            row = conn.execute(
                "SELECT receipt_payload_json FROM version_change_receipts WHERE receipt_id = ?",
                (receipt_id,),
            ).fetchone()
        return json.loads(row["receipt_payload_json"]) if row else None

    def count(self, change_kind: str | None = None) -> int:
        """Count persisted change receipts, optionally for one change kind."""
        with self._db.transaction() as conn:
            if change_kind:
                row = conn.execute(
                    "SELECT COUNT(*) AS n FROM version_change_receipts WHERE change_kind = ?",
                    (change_kind,),
                ).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) AS n FROM version_change_receipts").fetchone()
        return int(row["n"]) if row else 0

    def export_receipts_json(
        self,
        output_path: str | Path,
        *,
        change_kind: str | None = None,
        limit: int = 200,
    ) -> dict[str, Any]:
        """Atomically export change receipts to JSON and return an export summary."""
        receipts = self.list_receipts(change_kind=change_kind, limit=limit)
        bundle = {
            "export_kind": "version_change_receipts",
            "change_kind_filter": change_kind,
            "receipt_count": len(receipts),
            "receipts": receipts,
        }
        written = atomic_write_json(output_path, bundle, indent=2)
        return {
            "export_path": str(written),
            "receipt_count": len(receipts),
            "change_kind": change_kind,
            "export_sha256": canonical_sha256(bundle),
        }


# Backwards-friendly alias for callers that prefer the "Store" naming.
ChangeReceiptStore = ChangeReceiptService
