"""Unit tests for M3 dept_acl_prefilter (including  order-independent conflict resolution & SQLite WAL)."""

from __future__ import annotations

import itertools
import tempfile
import unittest
from pathlib import Path

from clinical_rag_guard.core.guideline_wal_db import GuidelineWalDb
from clinical_rag_guard.dept_acl_prefilter import (
    AclResourceDescriptor,
    AclRule,
    DeptAclPrefilterService,
    DoctorIdentity,
)


class TestDeptAclPrefilter(unittest.TestCase):
    """Tests for clinical department/rank/clearance ACL pre-filtering and  rule ordering."""

    def setUp(self) -> None:
        self.db = GuidelineWalDb(":memory:")
        self.service = DeptAclPrefilterService(self.db, default_effect="DENY", deny_overrides_allow=True)

    def tearDown(self) -> None:
        self.db.close()

    def test_rule_order_permutations_produce_identical_deny_overrides_allow(self) -> None:
        """Reordering conflicting ALLOW/DENY rules at equal priority yields identical DENY + conflict audit."""
        base_rules = [
            AclRule(
                rule_id="R-BROAD-ALLOW",
                priority_rank=30,
                effect="ALLOW",
                department_scope="*",
                resource_department="ONCOLOGY",
                min_rank="RESIDENT",
                clearance_levels=("RESTRICTED_CLINICAL",),
            ),
            AclRule(
                rule_id="R-NON-ONCO-DENY",
                priority_rank=30,
                effect="DENY",
                department_scope="NOT_ONCOLOGY",
                resource_department="ONCOLOGY",
                min_rank="RESIDENT",
                clearance_levels=("RESTRICTED_CLINICAL",),
            ),
            AclRule(
                rule_id="R-LOW-PRIO-ALLOW",
                priority_rank=80,
                effect="ALLOW",
                department_scope="CARDIOLOGY",
                resource_department="ONCOLOGY",
                min_rank="RESIDENT",
                clearance_levels=("RESTRICTED_CLINICAL",),
            ),
        ]
        doctor = DoctorIdentity(
            doctor_id="DOC-CARD-01",
            department="CARDIOLOGY",
            rank="ATTENDING",
            granted_clearances=("PUBLIC", "DEPT_INTERNAL", "RESTRICTED_CLINICAL"),
        )
        resource = AclResourceDescriptor(
            resource_id="GL-ONCO-CAR-T-2025-V2::C001",
            edition_id="GL-ONCO-CAR-T-2025-V2",
            department="ONCOLOGY",
            clearance_level="RESTRICTED_CLINICAL",
        )
        decisions = [
            self.service.evaluate_access(doctor, resource, override_rules=list(perm))
            for perm in itertools.permutations(base_rules)
        ]
        first = decisions[0]
        self.assertFalse(first.allowed)
        self.assertEqual(first.winning_rule_id, "R-NON-ONCO-DENY")
        self.assertIsNotNone(first.conflict)
        assert first.conflict is not None
        self.assertEqual(first.conflict.resolution_policy, "SAME_PRIORITY_DENY_OVERRIDES_ALLOW")
        for decision in decisions[1:]:
            self.assertEqual(decision, first)

    def test_higher_priority_rank_wins_regardless_of_insertion_order(self) -> None:
        rules = [
            AclRule("R-LOW-ALLOW", 50, "ALLOW", "*", "*", "INTERN", "CHIEF", ("CONTROLLED_DRUG",)),
            AclRule("R-HIGH-DENY", 10, "DENY", "*", "*", "INTERN", "ATTENDING", ("CONTROLLED_DRUG",)),
        ]
        self.service.upsert_rules(rules)
        doctor = DoctorIdentity("DOC-ICU-RES", "ICU", "RESIDENT", ("PUBLIC", "CONTROLLED_DRUG"))
        res = AclResourceDescriptor("C1", "GL-ICU-1", "ICU", "CONTROLLED_DRUG")
        d1 = self.service.evaluate_access(doctor, res)
        self.service.replace_all_rules(list(reversed(rules)))
        d2 = self.service.evaluate_access(doctor, res)
        self.assertFalse(d1.allowed)
        self.assertEqual(d1, d2)
        self.assertEqual(d1.winning_rule_id, "R-HIGH-DENY")

    def test_same_department_internal_allow_and_cross_department_default_deny(self) -> None:
        self.service.upsert_rules(
            [
                AclRule("ACL-SAME", 50, "ALLOW", "SAME_AS_RESOURCE", "*", "RESIDENT", "CHIEF", ("DEPT_INTERNAL",)),
            ]
        )
        card_doc = DoctorIdentity("DOC-C1", "CARDIOLOGY", "ATTENDING", ("PUBLIC", "DEPT_INTERNAL"))
        card_res = AclResourceDescriptor("C-CARD", "ED-CARD", "CARDIOLOGY", "DEPT_INTERNAL")
        icu_res = AclResourceDescriptor("C-ICU", "ED-ICU", "ICU", "DEPT_INTERNAL")
        result = self.service.prefilter_resources(card_doc, [card_res, icu_res])
        self.assertEqual(result.allowed_resource_ids, ("C-CARD",))
        self.assertEqual(len(result.denied_decisions), 1)
        self.assertEqual(result.denied_decisions[0].reason_code, "ACL_NO_MATCH_DEFAULT_DENY")

    def test_missing_doctor_clearance_blocks_even_when_rule_allows(self) -> None:
        self.service.upsert_rules(
            [
                AclRule("ACL-ONCO", 30, "ALLOW", "ONCOLOGY", "ONCOLOGY", "ATTENDING", "CHIEF", ("RESTRICTED_CLINICAL",)),
            ]
        )
        doc_without_clearance = DoctorIdentity("DOC-O1", "ONCOLOGY", "CHIEF", ("PUBLIC", "DEPT_INTERNAL"))
        res = AclResourceDescriptor("C-ONCO", "ED-ONCO", "ONCOLOGY", "RESTRICTED_CLINICAL")
        decision = self.service.evaluate_access(doc_without_clearance, res)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason_code, "ACL_CLEARANCE_NOT_GRANTED")

    def test_sqlite_wal_persistence_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "acl_wal.sqlite3"
            db1 = GuidelineWalDb(db_file)
            svc1 = DeptAclPrefilterService(db1)
            digest1 = svc1.upsert_rules(
                [AclRule("ACL-PUB", 100, "ALLOW", "*", "*", "INTERN", "CHIEF", ("PUBLIC",))]
            )
            self.assertEqual(db1.journal_mode(), "wal")

            db2 = GuidelineWalDb(db_file)
            svc2 = DeptAclPrefilterService(db2)
            self.assertEqual(len(svc2.list_rules()), 1)
            self.assertEqual(svc2.compute_acl_digest(), digest1)

    def test_acl_digest_mutates_deterministically_on_policy_change(self) -> None:
        d_initial = self.service.upsert_rules(
            [AclRule("ACL-1", 50, "ALLOW", "*", "*", "RESIDENT", "CHIEF", ("PUBLIC",))]
        )
        d_same = self.service.upsert_rules(
            [AclRule("ACL-1", 50, "ALLOW", "*", "*", "RESIDENT", "CHIEF", ("PUBLIC",))]
        )
        self.assertEqual(d_initial, d_same)
        d_changed = self.service.upsert_rules(
            [AclRule("ACL-2", 10, "DENY", "*", "*", "INTERN", "INTERN", ("PUBLIC",))]
        )
        self.assertNotEqual(d_initial, d_changed)


if __name__ == "__main__":
    unittest.main()
