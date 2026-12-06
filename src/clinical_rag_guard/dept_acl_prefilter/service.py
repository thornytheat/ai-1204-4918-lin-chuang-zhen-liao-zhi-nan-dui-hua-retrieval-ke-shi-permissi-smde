"""Public SQLite WAL-backed service facade for M3 department ACL pre-filtering."""

from __future__ import annotations

import json
from typing import Any

from clinical_rag_guard.core.guideline_wal_db import GuidelineWalDb, canonical_sha256, utc_now_iso
from clinical_rag_guard.dept_acl_prefilter.acl_adjudicator import adjudicate_acl_access
from clinical_rag_guard.dept_acl_prefilter.contracts import (
    AclDecision,
    AclPrefilterResult,
    AclResourceDescriptor,
    AclRule,
    DoctorIdentity,
)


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
                       clearance_levels_json, description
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
                )
            )
        return rules

    def compute_acl_digest(self) -> str:
        """Compute canonical SHA-256 digest of current ACL rule set for downstream cache invalidation."""
        rules = self.list_rules()
        canonical = [r.canonical_dict() for r in sorted(rules, key=lambda item: item.rule_id)]
        return canonical_sha256(
            {
                "default_effect": self._default_effect,
                "deny_overrides_allow": self._deny_overrides_allow,
                "rules": canonical,
            }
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
