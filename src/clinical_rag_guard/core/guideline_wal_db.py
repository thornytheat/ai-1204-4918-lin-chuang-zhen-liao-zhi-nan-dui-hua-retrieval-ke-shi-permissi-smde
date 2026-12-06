"""SQLite WAL persistence store, atomic JSON export, and policy configuration loader."""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import json
import os
import sqlite3
import tempfile
import threading
from pathlib import Path
from typing import Any, Iterator

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS dept_acl_rules (
    rule_id TEXT PRIMARY KEY,
    priority_rank INTEGER NOT NULL,
    effect TEXT NOT NULL CHECK (effect IN ('ALLOW', 'DENY')),
    department_scope TEXT NOT NULL,
    resource_department TEXT NOT NULL,
    min_rank TEXT NOT NULL DEFAULT 'INTERN',
    max_rank TEXT NOT NULL DEFAULT 'CHIEF',
    clearance_levels_json TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS guideline_editions (
    edition_id TEXT PRIMARY KEY,
    guideline_code TEXT NOT NULL,
    title TEXT NOT NULL,
    department TEXT NOT NULL,
    clearance_level TEXT NOT NULL,
    effective_from TEXT NOT NULL,
    effective_until TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('ACTIVE', 'REVOKED', 'SUPERSEDED', 'QUARANTINED')),
    revocation_reason TEXT NOT NULL DEFAULT '',
    row_version INTEGER NOT NULL DEFAULT 1,
    historical_exposure_rank INTEGER NOT NULL DEFAULT 5,
    body TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_editions_code_status
    ON guideline_editions (guideline_code, status);

CREATE TABLE IF NOT EXISTS edition_overlap_quarantine (
    conflict_id TEXT PRIMARY KEY,
    candidate_edition_id TEXT NOT NULL,
    guideline_code TEXT NOT NULL,
    conflicting_edition_id TEXT NOT NULL,
    overlap_start TEXT NOT NULL,
    overlap_end TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS qa_evidence_receipts (
    receipt_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    doctor_id TEXT NOT NULL,
    doctor_department TEXT NOT NULL,
    doctor_rank TEXT NOT NULL,
    resolved_query TEXT NOT NULL,
    decision_status TEXT NOT NULL,
    calibrated_confidence REAL NOT NULL,
    acl_digest TEXT NOT NULL,
    edition_digest TEXT NOT NULL,
    zero_revoked_verified INTEGER NOT NULL,
    zero_unauthorized_verified INTEGER NOT NULL,
    citations_json TEXT NOT NULL,
    receipt_payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_interception_events (
    event_id TEXT PRIMARY KEY,
    receipt_id TEXT NOT NULL,
    event_kind TEXT NOT NULL,
    edition_id TEXT NOT NULL,
    clause_id TEXT NOT NULL DEFAULT '',
    reason_code TEXT NOT NULL,
    detail TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS version_change_receipts (
    receipt_id TEXT PRIMARY KEY,
    change_kind TEXT NOT NULL,
    target_key TEXT NOT NULL,
    actor TEXT NOT NULL DEFAULT 'system',
    mode TEXT NOT NULL DEFAULT '',
    verdict TEXT NOT NULL,
    status_code TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    expected_versions_json TEXT NOT NULL DEFAULT '{}',
    before_state_json TEXT NOT NULL DEFAULT '{}',
    after_state_json TEXT NOT NULL DEFAULT '{}',
    adjudication_json TEXT NOT NULL DEFAULT '{}',
    receipt_payload_json TEXT NOT NULL,
    receipt_digest TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_change_receipts_kind_created
    ON version_change_receipts (change_kind, created_at);

CREATE TABLE IF NOT EXISTS dept_acl_entry_state (
    entry_id TEXT PRIMARY KEY,
    entry_version INTEGER NOT NULL DEFAULT 1,
    acl_digest TEXT NOT NULL DEFAULT '',
    updated_by TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);
"""


def canonical_sha256(payload: Any) -> str:
    """Compute a deterministic SHA-256 hex digest for any JSON-serializable structure."""
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def parse_utc_iso(ts: str) -> dt.datetime:
    """Parse an ISO-8601 timestamp string and normalize to timezone-aware UTC."""
    normalized = ts.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    parsed = dt.datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as ISO-8601 with Z suffix."""
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(target_path: str | Path, payload: Any, indent: int = 2) -> Path:
    """Atomically write JSON to disk using tempfile + fsync + os.replace."""
    dest = Path(target_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=indent, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_rag_", suffix=".json", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
    return dest


def load_clinical_policy(policy_path: str | Path | None = None) -> dict[str, Any]:
    """Load clinical RAG policy JSON, falling back to repository default config."""
    candidates: list[Path] = []
    if policy_path is not None:
        candidates.append(Path(policy_path))
    env_path = os.environ.get("CLINICAL_RAG_POLICY")
    if env_path:
        candidates.append(Path(env_path))
    repo_root = Path(__file__).resolve().parents[3]
    candidates.append(repo_root / "configs" / "clinical_rag_policy.json")

    for candidate in candidates:
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8"))

    return {
        "policy_version": "2026.12.1",
        "splitter": {"max_clause_chars": 260, "min_clause_chars": 24, "preserve_dosage_spans": True},
        "coref": {"max_history_turns": 6, "max_expanded_terms": 8},
        "acl": {
            "default_effect": "DENY",
            "deny_overrides_allow_at_same_priority": True,
            "clearance_order": ["PUBLIC", "DEPT_INTERNAL", "RESTRICTED_CLINICAL", "CONTROLLED_DRUG"],
        },
        "hybrid_search": {
            "bm25_k1": 1.5,
            "bm25_b": 0.75,
            "rrf_k": 60,
            "lexical_weight": 0.55,
            "dense_weight": 0.45,
            "ips_decay_alpha": 0.65,
            "ips_min_propensity": 0.15,
            "dense_dim": 64,
            "top_k": 8,
        },
        "revocation": {
            "enforce_half_open_windows": True,
            "block_overlap_editions": True,
            "code_version": "clinical-rag-guard-0.1.0",
        },
        "change_governance": {
            "default_takeover_mode": "AUTO",
            "cross_shift_basis_policy": "POINT_IN_TIME_HALF_OPEN_WINDOW",
            "emit_change_receipt": True,
            "acl_entry_id": "DEPT_ACL_DEFAULT",
        },
        "reranker": {
            "initial_temperature": 1.45,
            "logit_shift": 0.25,
            "abstain_confidence_threshold": 0.56,
            "ood_distance_threshold": 0.82,
            "min_lexical_grounding_ratio": 0.16,
            "max_citations_per_answer": 4,
        },
        "ledger": {
            "require_zero_revoked_citations": True,
            "require_zero_unauthorized_citations": True,
            "atomic_export_indent": 2,
        },
    }


class GuidelineWalDb:
    """Thread-safe SQLite WAL database wrapper shared by ACL, Edition Hub, and Audit Ledger."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._raw_path = str(db_path)
        self._is_memory = self._raw_path == ":memory:"
        self._lock = threading.RLock()
        self._memory_conn: sqlite3.Connection | None = None
        if not self._is_memory:
            Path(self._raw_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @property
    def db_path(self) -> str:
        return self._raw_path

    def _configure_connection(self, conn: sqlite3.Connection) -> sqlite3.Connection:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        if not self._is_memory:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self.transaction() as conn:
            conn.executescript(SCHEMA_SQL)
            self._migrate_schema(conn)

    @staticmethod
    def _migrate_schema(conn: sqlite3.Connection) -> None:
        """Apply additive schema migrations to databases created by earlier snapshots."""
        acl_columns = {row["name"] for row in conn.execute("PRAGMA table_info(dept_acl_rules)").fetchall()}
        if "row_version" not in acl_columns:
            conn.execute(
                "ALTER TABLE dept_acl_rules ADD COLUMN row_version INTEGER NOT NULL DEFAULT 1"
            )

    @contextlib.contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Yield a transactional SQLite connection protected by a re-entrant lock."""
        with self._lock:
            if self._is_memory:
                if self._memory_conn is None:
                    self._memory_conn = self._configure_connection(
                        sqlite3.connect(":memory:", check_same_thread=False)
                    )
                conn = self._memory_conn
                try:
                    yield conn
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise
            else:
                conn = self._configure_connection(
                    sqlite3.connect(self._raw_path, timeout=5.0, check_same_thread=False)
                )
                try:
                    yield conn
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise
                finally:
                    conn.close()

    def journal_mode(self) -> str:
        """Return active SQLite journal mode (wal for file-backed DBs, memory for in-memory)."""
        with self.transaction() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else "unknown"

    def close(self) -> None:
        """Close persistent in-memory connection if held."""
        with self._lock:
            if self._memory_conn is not None:
                self._memory_conn.close()
                self._memory_conn = None
