"""Order-independent ACL conflict adjudicator implementing explicit priority and DENY-overrides-ALLOW."""

from __future__ import annotations

from clinical_rag_guard.dept_acl_prefilter.contracts import (
    DOCTOR_RANK_ORDER,
    AclConflictRecord,
    AclDecision,
    AclResourceDescriptor,
    AclRule,
    DoctorIdentity,
)


def rank_ordinal(rank_name: str) -> int:
    """Map clinical rank label to monotonic integer order (unknown ranks default to -1)."""
    return DOCTOR_RANK_ORDER.get(rank_name.upper(), -1)


def _match_department_scope(rule: AclRule, doctor: DoctorIdentity, resource: AclResourceDescriptor) -> bool:
    scope = rule.department_scope.upper()
    doc_dept = doctor.department.upper()
    res_dept = resource.department.upper()
    if scope == "*":
        return True
    if scope == "SAME_AS_RESOURCE":
        return doc_dept == res_dept
    if scope.startswith("NOT_"):
        excluded = scope[4:]
        return doc_dept != excluded
    return doc_dept == scope


def _match_resource_department(rule: AclRule, resource: AclResourceDescriptor) -> bool:
    target = rule.resource_department.upper()
    return target == "*" or target == resource.department.upper()


def _match_rank_bounds(rule: AclRule, doctor: DoctorIdentity) -> bool:
    doc_ord = rank_ordinal(doctor.rank)
    min_ord = rank_ordinal(rule.min_rank)
    max_ord = rank_ordinal(rule.max_rank)
    if doc_ord < 0 or min_ord < 0 or max_ord < 0:
        return False
    return min_ord <= doc_ord <= max_ord


def rule_matches_request(rule: AclRule, doctor: DoctorIdentity, resource: AclResourceDescriptor) -> bool:
    """Return True iff every predicate of the ACL rule matches the doctor and clinical resource."""
    if resource.clearance_level.upper() not in rule.clearance_levels:
        return False
    if not _match_resource_department(rule, resource):
        return False
    if not _match_department_scope(rule, doctor, resource):
        return False
    if not _match_rank_bounds(rule, doctor):
        return False
    return True


def rule_specificity_score(rule: AclRule) -> int:
    """Compute deterministic specificity score used only after priority_rank and effect."""
    score = 0
    if rule.department_scope not in {"*", "SAME_AS_RESOURCE"}:
        score += 4
    elif rule.department_scope == "SAME_AS_RESOURCE":
        score += 2
    if rule.resource_department != "*":
        score += 3
    if rule.min_rank != "INTERN" or rule.max_rank != "CHIEF":
        score += 2
    if len(rule.clearance_levels) == 1:
        score += 1
    return score


def rule_precedence_key(rule: AclRule, deny_overrides_allow: bool = True) -> tuple[int, int, int, str]:
    """Deterministic total order independent of rule insertion sequence.

    Lower tuple sorts first (higher authority):
    1. Smaller priority_rank has higher precedence.
    2. At equal priority_rank, DENY strictly precedes ALLOW when deny_overrides_allow is True.
    3. Higher rule specificity precedes broader rules.
    4. Lexicographic rule_id guarantees total determinism.
    """
    if deny_overrides_allow:
        effect_rank = 0 if rule.effect == "DENY" else 1
    else:
        effect_rank = 0 if rule.effect == "ALLOW" else 1
    return (
        rule.priority_rank,
        effect_rank,
        -rule_specificity_score(rule),
        rule.rule_id,
    )


def adjudicate_acl_access(
    doctor: DoctorIdentity,
    resource: AclResourceDescriptor,
    rules: list[AclRule],
    *,
    default_effect: str = "DENY",
    deny_overrides_allow: bool = True,
) -> AclDecision:
    """Evaluate all ACL rules deterministically with explicit conflict reporting."""
    matched = [rule for rule in rules if rule_matches_request(rule, doctor, resource)]
    if not matched:
        allowed = default_effect.upper() == "ALLOW" and resource.clearance_level.upper() in doctor.granted_clearances
        return AclDecision(
            resource_id=resource.resource_id,
            edition_id=resource.edition_id,
            allowed=allowed,
            reason_code="DEFAULT_ALLOW" if allowed else "ACL_NO_MATCH_DEFAULT_DENY",
            winning_rule_id="DEFAULT_POLICY",
            matched_rule_ids=(),
            conflict=None,
        )

    ranked = sorted(matched, key=lambda r: rule_precedence_key(r, deny_overrides_allow=deny_overrides_allow))
    winner = ranked[0]
    matched_ids = tuple(r.rule_id for r in ranked)

    effects = {r.effect for r in ranked}
    conflict: AclConflictRecord | None = None
    if len(effects) > 1:
        competing = tuple(r.rule_id for r in ranked[1:] if r.effect != winner.effect)
        same_priority_conflict = any(
            r.priority_rank == winner.priority_rank and r.effect != winner.effect for r in ranked[1:]
        )
        policy_label = (
            "SAME_PRIORITY_DENY_OVERRIDES_ALLOW"
            if same_priority_conflict and winner.effect == "DENY"
            else "EXPLICIT_PRIORITY_RANK_PRECEDENCE"
        )
        conflict = AclConflictRecord(
            resource_id=resource.resource_id,
            winning_rule_id=winner.rule_id,
            winning_effect=winner.effect,
            competing_rule_ids=competing,
            resolution_policy=policy_label,
        )

    if winner.effect == "DENY":
        return AclDecision(
            resource_id=resource.resource_id,
            edition_id=resource.edition_id,
            allowed=False,
            reason_code="ACL_EXPLICIT_DENY",
            winning_rule_id=winner.rule_id,
            matched_rule_ids=matched_ids,
            conflict=conflict,
        )

    if resource.clearance_level.upper() not in {c.upper() for c in doctor.granted_clearances}:
        return AclDecision(
            resource_id=resource.resource_id,
            edition_id=resource.edition_id,
            allowed=False,
            reason_code="ACL_CLEARANCE_NOT_GRANTED",
            winning_rule_id=winner.rule_id,
            matched_rule_ids=matched_ids,
            conflict=conflict,
        )

    return AclDecision(
        resource_id=resource.resource_id,
        edition_id=resource.edition_id,
        allowed=True,
        reason_code="ACL_ALLOW_VERIFIED",
        winning_rule_id=winner.rule_id,
        matched_rule_ids=matched_ids,
        conflict=conflict,
    )
