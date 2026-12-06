"""Public SQLite WAL-backed service facade for M3 department ACL pre-filtering."""

from __future__ import annotations

import json
from typing import Any

from clinical_rag_guard.change_receipts import (
    CHANGE_KIND_ACL_PERMISSION_CHANGE,
    CHANGE_KIND_ACL_RULE_CHANGE,
    STATUS_ACL_CHANGE_COMMITTED,
    VERDICT_COMMITTED,
    VERDICT_REJECTED,
    ChangeReceipt,
    ChangeReceiptService,
)
from clinical_rag_guard.core.guideline_wal_db import GuidelineWalDb, canonical_sha256, utc_now_iso
from clinical_rag_guard.dept_acl_prefilter.acl_adjudicator import adjudicate_acl_access
from clinical_rag_guard.dept_acl_prefilter.contracts import (
    AclDecision,
    AclPermissionChangeResult,
    AclPrefilterResult,
    AclResourceDescriptor,
    AclRule,
    AclRuleMutationResult,
    DoctorIdentity,
)

#: Default department permission entry (科室权限入口) carrying the optimistic entry version.
DEFAULT_ACL_ENTRY_ID = "DEPT_ACL_DEFAULT"


class DeptAclPrefilterService:
    """Persists hospital department ACL rules in SQLite WAL and pre-filters candidate resources."""

    def __init__(
        self,
        db: GuidelineWalDb,
        *,
        default_effect: str = "DENY",
        deny_overrides_allow: bool = True,
    ) -> None:
        self._db = db
        self._default_effect = default_effect.upper()
        self._deny_overrides_allow = deny_overrides_allow
        self._receipts = ChangeReceiptService(db)

    @property
    def receipt_service(self) -> ChangeReceiptService:
        """Shared change-receipt persistence handle."""
        return self._receipts

    def _digest_for_rules(self, rules: list[AclRule]) -> str:
        """Compute the canonical content digest of an in-memory rule set (version-free)."""
        canonical = [r.canonical_dict() for r in sorted(rules, key=lambda item: item.rule_id)]
        return canonical_sha256(
            {
                "default_effect": self._default_effect,
                "deny_overrides_allow": self._deny_overrides_allow,
                "rules": canonical,
            }
        )

    def upsert_rules(self, rules: list[AclRule]) -> str:
        """Persist or update ACL rules in SQLite WAL and return the new canonical ACL digest."""
        now = utc_now_iso()
        with self._db.transaction() as conn:
            for rule in rules:
                conn.execute(
                    """
                    INSERT INTO dept_acl_rules (
                        rule_id, priority_rank, effect, department_scope,
                        resource_department, min_rank, max_rank,
                        clearance_levels_json, description, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(rule_id) DO UPDATE SET
                        priority_rank = excluded.priority_rank,
                        effect = excluded.effect,
                        department_scope = excluded.department_scope,
                        resource_department = excluded.resource_department,
                        min_rank = excluded.min_rank,
                        max_rank = excluded.max_rank,
                        clearance_levels_json = excluded.clearance_levels_json,
                        description = excluded.description,
                        updated_at = excluded.updated_at
                    """,
                    (
                        rule.rule_id,
                        rule.priority_rank,
                        rule.effect,
                        rule.department_scope,
                        rule.resource_department,
                        rule.min_rank,
                        rule.max_rank,
                        json.dumps(list(rule.clearance_levels), ensure_ascii=False),
                        rule.description,
                        now,
                    ),
                )
        return self.compute_acl_digest()

    def replace_all_rules(self, rules: list[AclRule]) -> str:
        """Atomically replace the entire ACL rule table in a single WAL transaction."""
        with self._db.transaction() as conn:
            conn.execute("DELETE FROM dept_acl_rules")
        return self.upsert_rules(rules)

    def load_rules_from_dicts(self, raw_rules: list[dict[str, Any]]) -> str:
        """Parse rule dicts and persist them to SQLite WAL."""
        parsed = [AclRule.from_dict(item) for item in raw_rules]
        return self.upsert_rules(parsed)

    def list_rules(self) -> list[AclRule]:
        """Load all persisted ACL rules sorted deterministically by rule_id."""
        with self._db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT rule_id, priority_rank, effect, department_scope,
                       resource_department, min_rank, max_rank,
                       clearance_levels_json, description, row_version
                FROM dept_acl_rules
                ORDER BY rule_id ASC
                """
            ).fetchall()
        rules: list[AclRule] = []
        for row in rows:
            levels = tuple(json.loads(row["clearance_levels_json"]))
            rules.append(
                AclRule(
                    rule_id=row["rule_id"],
                    priority_rank=int(row["priority_rank"]),
                    effect=row["effect"],
                    department_scope=row["department_scope"],
                    resource_department=row["resource_department"],
                    min_rank=row["min_rank"],
                    max_rank=row["max_rank"],
                    clearance_levels=levels,
                    description=row["description"],
                    row_version=int(row["row_version"]) if "row_version" in row.keys() else 1,
                )
            )
        return rules

    def get_rule_version(self, rule_id: str) -> int | None:
        """Return the current optimistic row_version of a single ACL rule, or None."""
        with self._db.transaction() as conn:
            row = conn.execute(
                "SELECT row_version FROM dept_acl_rules WHERE rule_id = ?",
                (rule_id,),
            ).fetchone()
        return int(row["row_version"]) if row else None

    def compute_acl_digest(self) -> str:
        """Compute canonical SHA-256 digest of current ACL rule set for downstream cache invalidation."""
        return self._digest_for_rules(self.list_rules())

    def get_acl_entry(self, entry_id: str = DEFAULT_ACL_ENTRY_ID) -> dict[str, Any] | None:
        """Inspect the optimistic version state of a department permission entry."""
        with self._db.transaction() as conn:
            row = conn.execute(
                """
                SELECT entry_id, entry_version, acl_digest, updated_by, updated_at
                FROM dept_acl_entry_state
                WHERE entry_id = ?
                """,
                (entry_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "entry_id": row["entry_id"],
            "entry_version": int(row["entry_version"]),
            "acl_digest": row["acl_digest"],
            "updated_by": row["updated_by"],
            "updated_at": row["updated_at"],
        }

    def get_entry_version(self, entry_id: str = DEFAULT_ACL_ENTRY_ID) -> int:
        """Return the current entry version (0 when the entry has never been committed)."""
        entry = self.get_acl_entry(entry_id)
        return int(entry["entry_version"]) if entry else 0

    def change_department_permissions(
        self,
        rules: list[AclRule | dict[str, Any]],
        *,
        expected_entry_version: int,
        entry_id: str = DEFAULT_ACL_ENTRY_ID,
        actor: str = "system",
        reason: str = "",
    ) -> AclPermissionChangeResult:
        """Atomically replace a department permission entry with optimistic version guarding.

        Concurrent submissions carry ``expected_entry_version``; a stale token is rejected
        with ``STALE_VERSION_CONFLICT`` and the submitted rules are never applied. On
        success the rule table, entry version, and change receipt commit in one WAL
        transaction (同成同退); the new entry version is ``current + 1`` (first commit
        from absent state requires ``expected_entry_version=0`` and yields version 1).
        """
        parsed_rules = [
            rule if isinstance(rule, AclRule) else AclRule.from_dict(rule) for rule in rules
        ]
        expected = int(expected_entry_version)
        current_digest = self.compute_acl_digest()
        before_rule_count = len(self.list_rules())
        now = utc_now_iso()

        with self._db.transaction() as conn:
            state_row = conn.execute(
                "SELECT entry_version, acl_digest FROM dept_acl_entry_state WHERE entry_id = ?",
                (entry_id,),
            ).fetchone()
            current_version = int(state_row["entry_version"]) if state_row else 0
            old_entry_digest = state_row["acl_digest"] if state_row else ""

            if expected != current_version:
                receipt = ChangeReceipt.build(
                    change_kind=CHANGE_KIND_ACL_PERMISSION_CHANGE,
                    target_key=entry_id,
                    verdict=VERDICT_REJECTED,
                    status_code="STALE_VERSION_CONFLICT",
                    created_at=now,
                    actor=actor,
                    mode="ENTRY_OPTIMISTIC_LOCK",
                    reason=reason or "Stale department permission submission",
                    expected_versions={"entry_version": expected},
                    before_state={
                        "entry_version": current_version,
                        "acl_digest": old_entry_digest or current_digest,
                    },
                    after_state={},
                    adjudication={
                        "concurrency_control": "dept_acl_entry_state.entry_version",
                        "expected_entry_version": expected,
                        "current_entry_version": current_version,
                        "rule_ids_submitted": [r.rule_id for r in parsed_rules],
                    },
                )
                self._receipts.insert_in_conn(conn, receipt)
                return AclPermissionChangeResult(
                    accepted=False,
                    status_code="STALE_VERSION_CONFLICT",
                    entry_id=entry_id,
                    entry_version=current_version,
                    current_entry_version=current_version,
                    acl_digest=current_digest,
                    detail=(
                        f"Department permission entry {entry_id} optimistic lock mismatch: "
                        f"expected entry_version={expected}, actual={current_version}; "
                        "stale submission rejected and rules left unchanged."
                    ),
                    receipt=receipt.to_dict(),
                )

            new_digest = self._digest_for_rules(parsed_rules)
            conn.execute("DELETE FROM dept_acl_rules")
            for rule in parsed_rules:
                conn.execute(
                    """
                    INSERT INTO dept_acl_rules (
                        rule_id, priority_rank, effect, department_scope,
                        resource_department, min_rank, max_rank,
                        clearance_levels_json, description, updated_at, row_version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rule.rule_id,
                        rule.priority_rank,
                        rule.effect,
                        rule.department_scope,
                        rule.resource_department,
                        rule.min_rank,
                        rule.max_rank,
                        json.dumps(list(rule.clearance_levels), ensure_ascii=False),
                        rule.description,
                        now,
                        max(1, int(rule.row_version)),
                    ),
                )

            new_version = current_version + 1
            conn.execute(
                """
                INSERT INTO dept_acl_entry_state (
                    entry_id, entry_version, acl_digest, updated_by, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(entry_id) DO UPDATE SET
                    entry_version = excluded.entry_version,
                    acl_digest = excluded.acl_digest,
                    updated_by = excluded.updated_by,
                    updated_at = excluded.updated_at
                """,
                (entry_id, new_version, new_digest, actor, now),
            )
            receipt = ChangeReceipt.build(
                change_kind=CHANGE_KIND_ACL_PERMISSION_CHANGE,
                target_key=entry_id,
                verdict=VERDICT_COMMITTED,
                status_code=STATUS_ACL_CHANGE_COMMITTED,
                created_at=now,
                actor=actor,
                mode="ENTRY_VERSIONED_ATOMIC_REPLACE",
                reason=reason,
                expected_versions={"entry_version": expected},
                before_state={
                    "entry_version": current_version,
                    "acl_digest": old_entry_digest or current_digest,
                    "rule_count": before_rule_count,
                },
                after_state={
                    "entry_version": new_version,
                    "acl_digest": new_digest,
                    "rule_count": len(parsed_rules),
                    "rule_ids": [r.rule_id for r in sorted(parsed_rules, key=lambda x: x.rule_id)],
                },
                adjudication={
                    "concurrency_control": "dept_acl_entry_state.entry_version",
                    "same_transaction": True,
                    "atomic_replace": True,
                },
            )
            self._receipts.insert_in_conn(conn, receipt)

        committed_digest = self.compute_acl_digest()
        return AclPermissionChangeResult(
            accepted=True,
            status_code=STATUS_ACL_CHANGE_COMMITTED,
            entry_id=entry_id,
            entry_version=new_version,
            acl_digest=committed_digest,
            detail=f"Department permission entry {entry_id} committed at entry_version={new_version}.",
            receipt=receipt.to_dict(),
        )

    #: Descriptive alias used by governance/CLI surfaces.
    update_department_permissions = change_department_permissions

    def upsert_rule_versioned(
        self,
        rule: AclRule,
        expected_row_version: int,
        *,
        actor: str = "system",
        reason: str = "",
    ) -> AclRuleMutationResult:
        """Optimistic-lock update of a single ACL rule by its per-rule ``row_version``.

        New rules may be inserted with ``expected_row_version=0``; an existing rule is
        updated only when ``row_version`` matches and the version is advanced by one.
        """
        expected = int(expected_row_version)
        now = utc_now_iso()
        current_digest = self.compute_acl_digest()
        with self._db.transaction() as conn:
            row = conn.execute(
                "SELECT row_version FROM dept_acl_rules WHERE rule_id = ?",
                (rule.rule_id,),
            ).fetchone()
            current_version = int(row["row_version"]) if row else None

            if current_version is None and expected == 0:
                conn.execute(
                    """
                    INSERT INTO dept_acl_rules (
                        rule_id, priority_rank, effect, department_scope,
                        resource_department, min_rank, max_rank,
                        clearance_levels_json, description, updated_at, row_version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        rule.rule_id,
                        rule.priority_rank,
                        rule.effect,
                        rule.department_scope,
                        rule.resource_department,
                        rule.min_rank,
                        rule.max_rank,
                        json.dumps(list(rule.clearance_levels), ensure_ascii=False),
                        rule.description,
                        now,
                    ),
                )
                new_version = 1
                verdict = VERDICT_COMMITTED
                code = "ACL_RULE_REGISTERED"
            elif current_version is None:
                receipt = ChangeReceipt.build(
                    change_kind=CHANGE_KIND_ACL_RULE_CHANGE,
                    target_key=rule.rule_id,
                    verdict=VERDICT_REJECTED,
                    status_code="ACL_RULE_NOT_FOUND",
                    created_at=now,
                    actor=actor,
                    mode="RULE_OPTIMISTIC_LOCK",
                    reason=reason,
                    expected_versions={"row_version": expected},
                    before_state={},
                    after_state={},
                    adjudication={"rule_id": rule.rule_id},
                )
                self._receipts.insert_in_conn(conn, receipt)
                return AclRuleMutationResult(
                    accepted=False,
                    status_code="ACL_RULE_NOT_FOUND",
                    rule_id=rule.rule_id,
                    row_version=-1,
                    acl_digest=current_digest,
                    detail=f"ACL rule {rule.rule_id} does not exist; use expected_row_version=0 to create.",
                    receipt=receipt.to_dict(),
                )
            elif current_version != expected:
                receipt = ChangeReceipt.build(
                    change_kind=CHANGE_KIND_ACL_RULE_CHANGE,
                    target_key=rule.rule_id,
                    verdict=VERDICT_REJECTED,
                    status_code="STALE_VERSION_CONFLICT",
                    created_at=now,
                    actor=actor,
                    mode="RULE_OPTIMISTIC_LOCK",
                    reason=reason or "Stale ACL rule submission",
                    expected_versions={"row_version": expected},
                    before_state={"row_version": current_version},
                    after_state={},
                    adjudication={
                        "concurrency_control": "dept_acl_rules.row_version",
                        "expected_row_version": expected,
                        "current_row_version": current_version,
                    },
                )
                self._receipts.insert_in_conn(conn, receipt)
                return AclRuleMutationResult(
                    accepted=False,
                    status_code="STALE_VERSION_CONFLICT",
                    rule_id=rule.rule_id,
                    row_version=current_version,
                    acl_digest=current_digest,
                    detail=(
                        f"ACL rule {rule.rule_id} optimistic lock mismatch: "
                        f"expected row_version={expected}, actual={current_version}"
                    ),
                    receipt=receipt.to_dict(),
                )
            else:
                cursor = conn.execute(
                    """
                    UPDATE dept_acl_rules SET
                        priority_rank = ?, effect = ?, department_scope = ?,
                        resource_department = ?, min_rank = ?, max_rank = ?,
                        clearance_levels_json = ?, description = ?,
                        row_version = row_version + 1, updated_at = ?
                    WHERE rule_id = ? AND row_version = ?
                    """,
                    (
                        rule.priority_rank,
                        rule.effect,
                        rule.department_scope,
                        rule.resource_department,
                        rule.min_rank,
                        rule.max_rank,
                        json.dumps(list(rule.clearance_levels), ensure_ascii=False),
                        rule.description,
                        now,
                        rule.rule_id,
                        expected,
                    ),
                )
                if cursor.rowcount != 1:
                    raise RuntimeError(f"ACL rule {rule.rule_id} conditional update affected {cursor.rowcount} rows")
                new_version = expected + 1
                verdict = VERDICT_COMMITTED
                code = "ACL_RULE_UPDATED"

            receipt = ChangeReceipt.build(
                change_kind=CHANGE_KIND_ACL_RULE_CHANGE,
                target_key=rule.rule_id,
                verdict=verdict,
                status_code=code,
                created_at=now,
                actor=actor,
                mode="RULE_OPTIMISTIC_LOCK",
                reason=reason,
                expected_versions={"row_version": expected},
                before_state={"row_version": current_version if current_version is not None else 0},
                after_state={"row_version": new_version, "effect": rule.effect, "priority_rank": rule.priority_rank},
                adjudication={"concurrency_control": "dept_acl_rules.row_version", "same_transaction": True},
            )
            self._receipts.insert_in_conn(conn, receipt)

        return AclRuleMutationResult(
            accepted=True,
            status_code=code,
            rule_id=rule.rule_id,
            row_version=new_version,
            acl_digest=self.compute_acl_digest(),
            detail=f"ACL rule {rule.rule_id} committed at row_version={new_version}.",
            receipt=receipt.to_dict(),
        )

    def evaluate_access(
        self,
        doctor: DoctorIdentity,
        resource: AclResourceDescriptor,
        override_rules: list[AclRule] | None = None,
    ) -> AclDecision:
        """Evaluate access for a single resource using persisted or injected rules."""
        active_rules = override_rules if override_rules is not None else self.list_rules()
        return adjudicate_acl_access(
            doctor=doctor,
            resource=resource,
            rules=active_rules,
            default_effect=self._default_effect,
            deny_overrides_allow=self._deny_overrides_allow,
        )

    def prefilter_resources(
        self,
        doctor: DoctorIdentity,
        resources: list[AclResourceDescriptor],
    ) -> AclPrefilterResult:
        """Pre-filter a candidate batch before retrieval scoring and emit conflict diagnostics."""
        rules = self.list_rules()
        acl_digest = self.compute_acl_digest()
        allowed_ids: list[str] = []
        denied: list[AclDecision] = []
        all_decisions: list[AclDecision] = []
        for resource in resources:
            decision = adjudicate_acl_access(
                doctor=doctor,
                resource=resource,
                rules=rules,
                default_effect=self._default_effect,
                deny_overrides_allow=self._deny_overrides_allow,
            )
            all_decisions.append(decision)
            if decision.allowed:
                allowed_ids.append(resource.resource_id)
            else:
                denied.append(decision)
        return AclPrefilterResult(
            doctor_id=doctor.doctor_id,
            acl_digest=acl_digest,
            allowed_resource_ids=tuple(allowed_ids),
            denied_decisions=tuple(denied),
            all_decisions=tuple(all_decisions),
        )
