"""Tests for M8 change receipts, atomic edition succession, quarantine promotion,
cross-shift window adjudication, and version-guarded department permission changes."""

from __future__ import annotations

import dataclasses
import json
import tempfile
import threading
import unittest
from pathlib import Path

from clinical_rag_guard.api import dispatch
from clinical_rag_guard.change_receipts import (
    ChangeReceiptService,
    adjudicate_succession_window,
)
from clinical_rag_guard.cli import ClinicalRagPipeline, main as cli_main
from clinical_rag_guard.core.guideline_wal_db import GuidelineWalDb
from clinical_rag_guard.dept_acl_prefilter import (
    AclRule,
    DeptAclPrefilterService,
    DoctorIdentity,
)
from clinical_rag_guard.edition_revocation_hub import (
    EditionRevocationHubService,
    GuidelineEditionRecord,
)
from clinical_rag_guard.dialogue_coref_resolver import DialogueTurn


def make_old_edition() -> GuidelineEditionRecord:
    return GuidelineEditionRecord(
        edition_id="GL-CARD-AF-2025-V2",
        guideline_code="GL-CARD-AF",
        title="房颤抗凝指南2025旧版",
        department="CARDIOLOGY",
        clearance_level="DEPT_INTERNAL",
        effective_from="2025-06-01T00:00:00Z",
        effective_until="2027-12-31T00:00:00Z",
        status="ACTIVE",
        row_version=1,
        body="1.1 非瓣膜性房颤优先NOAC利伐沙班抗凝。",
    )


def make_new_edition() -> GuidelineEditionRecord:
    return GuidelineEditionRecord(
        edition_id="GL-CARD-AF-2026-V3",
        guideline_code="GL-CARD-AF",
        title="房颤抗凝指南2026接替版",
        department="CARDIOLOGY",
        clearance_level="DEPT_INTERNAL",
        effective_from="2026-01-01T00:00:00Z",
        effective_until="2028-12-31T00:00:00Z",
        status="ACTIVE",
        row_version=1,
        body=(
            "1.1 2026版：非瓣膜性房颤优先新型口服抗凝药利伐沙班。\n"
            "1.2 CrCl 15-49 mL/min 利伐沙班减量至15mg qd，CrCl<15禁用。"
        ),
    )


class TestSuccessionAdjudicator(unittest.TestCase):
    """Pure deterministic ruling of early vs scheduled takeover 口径."""

    def test_auto_rules_early_cutover_inside_old_window_and_truncates(self) -> None:
        ruling = adjudicate_succession_window(
            old_from="2025-06-01T00:00:00Z",
            old_until="2027-12-31T00:00:00Z",
            successor_from="2026-01-01T00:00:00Z",
            successor_until="2028-12-31T00:00:00Z",
            requested_cutover_at="2026-07-01T00:00:00Z",
            mode="AUTO",
        )
        self.assertEqual(ruling.mode, "EARLY_CUTOVER")
        self.assertEqual(ruling.status_code, "EDITION_SUCCESSION_COMMITTED")
        self.assertTrue(ruling.truncates_old_validity)
        self.assertEqual(ruling.cutover_at, "2026-07-01T00:00:00Z")
        self.assertEqual(ruling.old_window_after, ("2025-06-01T00:00:00Z", "2026-07-01T00:00:00Z"))
        self.assertEqual(ruling.successor_window_after, ("2026-07-01T00:00:00Z", "2028-12-31T00:00:00Z"))
        self.assertEqual(ruling.cross_shift_policy, "POINT_IN_TIME_HALF_OPEN_WINDOW")
        self.assertIn("跨班次", " ".join(ruling.rationale))

    def test_explicit_scheduled_mode_aligns_to_old_expiry_without_truncation(self) -> None:
        ruling = adjudicate_succession_window(
            old_from="2025-06-01T00:00:00Z",
            old_until="2027-12-31T00:00:00Z",
            successor_from="2026-01-01T00:00:00Z",
            successor_until="2029-12-31T00:00:00Z",
            mode="SCHEDULED_EXPIRY",
        )
        self.assertEqual(ruling.mode, "SCHEDULED_EXPIRY")
        self.assertEqual(ruling.status_code, "EDITION_SCHEDULED_SUCCESSION_COMMITTED")
        self.assertFalse(ruling.truncates_old_validity)
        self.assertEqual(ruling.cutover_at, "2027-12-31T00:00:00Z")
        self.assertEqual(ruling.old_window_after[1], "2027-12-31T00:00:00Z")

    def test_cutover_before_old_effective_from_is_rejected(self) -> None:
        from clinical_rag_guard.change_receipts import SuccessionAdjudicationError

        with self.assertRaises(SuccessionAdjudicationError) as ctx:
            adjudicate_succession_window(
                old_from="2025-06-01T00:00:00Z",
                old_until="2027-12-31T00:00:00Z",
                successor_from="2026-01-01T00:00:00Z",
                successor_until="2028-12-31T00:00:00Z",
                requested_cutover_at="2025-01-01T00:00:00Z",
            )
        self.assertEqual(ctx.exception.code, "SUCCESSION_CUTOVER_BEFORE_OLD_EFFECTIVE_FROM")

    def test_promotion_ruling_uses_promotion_status_code(self) -> None:
        ruling = adjudicate_succession_window(
            old_from="2025-06-01T00:00:00Z",
            old_until="2027-12-31T00:00:00Z",
            successor_from="2026-01-01T00:00:00Z",
            successor_until="2026-12-31T00:00:00Z",
            requested_cutover_at="2026-07-01T00:00:00Z",
            promotion=True,
        )
        self.assertEqual(ruling.status_code, "QUARANTINE_PROMOTION_COMMITTED")
        self.assertEqual(ruling.ruling_code, "QUARANTINE_PROMOTION_EARLY_CUTOVER")


class TestAtomicSuccessionAndReceipts(unittest.TestCase):
    """Atomic dual-write succession, rollback preservation, and receipt emission."""

    def setUp(self) -> None:
        self.db = GuidelineWalDb(":memory:")
        self.hub = EditionRevocationHubService(self.db)
        self.store = ChangeReceiptService(self.db)
        self.old = make_old_edition()
        self.assertTrue(self.hub.register_edition(self.old).accepted)

    def tearDown(self) -> None:
        self.db.close()

    def test_early_succession_truncates_old_activates_new_and_emits_receipt(self) -> None:
        new = make_new_edition()
        result = self.hub.succeed_edition(
            old_edition_id=self.old.edition_id,
            expected_old_row_version=1,
            successor=new,
            cutover_at="2026-07-01T00:00:00Z",
            actor="governance-admin",
            reason="新版规范提前接替",
        )
        self.assertTrue(result.accepted, result.detail)
        self.assertEqual(result.status_code, "EDITION_SUCCESSION_COMMITTED")
        self.assertEqual(result.ruling["mode"], "EARLY_CUTOVER")
        self.assertIsNotNone(result.receipt)
        self.assertEqual(result.receipt["change_kind"], "EDITION_SUCCESSION")
        self.assertEqual(result.receipt["verdict"], "COMMITTED")
        self.assertTrue(result.receipt["receipt_digest"])

        old_after = self.hub.get_edition(self.old.edition_id)
        new_after = self.hub.get_edition(new.edition_id)
        self.assertEqual(old_after.status, "SUPERSEDED")
        self.assertEqual(old_after.effective_until, "2026-07-01T00:00:00Z")
        self.assertEqual(old_after.row_version, 2)
        self.assertEqual(new_after.status, "ACTIVE")
        self.assertEqual(new_after.effective_from, "2026-07-01T00:00:00Z")
        self.assertEqual(new_after.effective_until, "2028-12-31T00:00:00Z")
        self.assertEqual(new_after.row_version, 1)

        receipts = self.store.list_receipts(change_kind="EDITION_SUCCESSION")
        self.assertEqual(len(receipts), 1)
        self.assertEqual(receipts[0]["receipt_id"], result.receipt["receipt_id"])
        self.assertEqual(receipts[0]["after_state"]["atomic_dual_write"], True)

    def test_point_in_time_snapshot_keeps_cross_shift_old_basis_before_cutover(self) -> None:
        """Cross-shift follow-ups before the cutover still land in the truncated old window."""
        new = make_new_edition()
        self.hub.succeed_edition(
            old_edition_id=self.old.edition_id,
            expected_old_row_version=1,
            successor=new,
            cutover_at="2026-07-01T00:00:00Z",
        )
        before = self.hub.snapshot_at("2026-06-30T23:59:59Z")
        self.assertIn(self.old.edition_id, before.active_edition_ids)
        self.assertNotIn(new.edition_id, before.active_edition_ids)

        at_boundary = self.hub.snapshot_at("2026-07-01T00:00:00Z")
        self.assertNotIn(self.old.edition_id, at_boundary.active_edition_ids)
        self.assertIn(new.edition_id, at_boundary.active_edition_ids)

        after = self.hub.snapshot_at("2026-07-02T00:00:00Z")
        self.assertIn(self.old.edition_id, after.out_of_window_edition_ids)
        self.assertIn(new.edition_id, after.active_edition_ids)

    def test_stale_successor_version_after_old_update_rolls_back_entire_switch(self) -> None:
        """Failure of the successor conditional write rolls back the old close: old stays complete."""
        draft = GuidelineEditionRecord(
            edition_id="GL-CARD-AF-2026-DRAFT",
            guideline_code="GL-CARD-AF",
            title="隔离草案",
            department="CARDIOLOGY",
            clearance_level="DEPT_INTERNAL",
            effective_from="2026-01-01T00:00:00Z",
            effective_until="2026-12-31T00:00:00Z",
            status="ACTIVE",
            row_version=1,
            body="隔离草案正文",
        )
        intake = self.hub.register_edition(draft)
        self.assertEqual(intake.status_code, "EDITION_WINDOW_OVERLAP")
        quarantined = self.hub.get_edition(draft.edition_id)
        self.assertEqual(quarantined.status, "QUARANTINED")
        self.assertEqual(quarantined.row_version, 1)

        result = self.hub.succeed_edition(
            old_edition_id=self.old.edition_id,
            expected_old_row_version=1,
            successor_edition_id=draft.edition_id,
            expected_successor_row_version=99,  # stale token for the successor
            cutover_at="2026-07-01T00:00:00Z",
        )
        self.assertFalse(result.accepted)
        self.assertEqual(result.status_code, "STALE_VERSION_CONFLICT")
        self.assertIsNotNone(result.receipt)
        self.assertEqual(result.receipt["verdict"], "REJECTED")

        old_after = self.hub.get_edition(self.old.edition_id)
        self.assertEqual(old_after.status, "ACTIVE", "old edition must be fully preserved after rollback")
        self.assertEqual(old_after.effective_until, "2027-12-31T00:00:00Z", "truncation must be rolled back")
        self.assertEqual(old_after.row_version, 1, "old row_version must not advance")
        self.assertEqual(old_after.revocation_reason, "")
        draft_after = self.hub.get_edition(draft.edition_id)
        self.assertEqual(draft_after.status, "QUARANTINED")
        self.assertEqual(draft_after.row_version, 1)
        # The conflict record is also untouched because the whole tx rolled back.
        self.assertEqual(len(self.hub.list_overlap_quarantine()), 1)
        rejected = self.store.list_receipts(change_kind="EDITION_SUCCESSION", verdict="REJECTED")
        self.assertEqual(len(rejected), 1)

    def test_stale_old_version_blocks_switch_without_any_mutation(self) -> None:
        new = make_new_edition()
        result = self.hub.succeed_edition(
            old_edition_id=self.old.edition_id,
            expected_old_row_version=42,
            successor=new,
            cutover_at="2026-07-01T00:00:00Z",
        )
        self.assertFalse(result.accepted)
        self.assertEqual(result.status_code, "STALE_VERSION_CONFLICT")
        old_after = self.hub.get_edition(self.old.edition_id)
        self.assertEqual(old_after.status, "ACTIVE")
        self.assertEqual(old_after.row_version, 1)
        self.assertIsNone(self.hub.get_edition(new.edition_id))

    def test_invalid_cutover_and_window_reject_without_mutation(self) -> None:
        new = make_new_edition()
        bad_cut = self.hub.succeed_edition(
            old_edition_id=self.old.edition_id,
            expected_old_row_version=1,
            successor=new,
            cutover_at="2025-01-01T00:00:00Z",
        )
        self.assertFalse(bad_cut.accepted)
        self.assertEqual(bad_cut.status_code, "SUCCESSION_CUTOVER_BEFORE_OLD_EFFECTIVE_FROM")

        bad_window = dataclasses.replace(new, effective_until="2026-06-01T00:00:00Z")
        bad_win = self.hub.succeed_edition(
            old_edition_id=self.old.edition_id,
            expected_old_row_version=1,
            successor=bad_window,
            cutover_at="2026-07-01T00:00:00Z",
        )
        self.assertFalse(bad_win.accepted)
        self.assertEqual(bad_win.status_code, "INVALID_EFFECTIVE_WINDOW")
        self.assertEqual(self.hub.get_edition(self.old.edition_id).status, "ACTIVE")

    def test_scheduled_succession_commits_at_old_expiry(self) -> None:
        new = make_new_edition()
        result = self.hub.succeed_edition(
            old_edition_id=self.old.edition_id,
            expected_old_row_version=1,
            successor=new,
            mode="SCHEDULED_EXPIRY",
        )
        self.assertTrue(result.accepted, result.detail)
        self.assertEqual(result.status_code, "EDITION_SCHEDULED_SUCCESSION_COMMITTED")
        self.assertEqual(result.ruling["mode"], "SCHEDULED_EXPIRY")
        old_after = self.hub.get_edition(self.old.edition_id)
        self.assertEqual(old_after.status, "SUPERSEDED")
        self.assertEqual(old_after.effective_until, "2027-12-31T00:00:00Z")

    def test_successor_dict_payload_is_normalized(self) -> None:
        result = self.hub.succeed_edition(
            old_edition_id=self.old.edition_id,
            expected_old_row_version=1,
            successor=make_new_edition().to_dict(),
            cutover_at="2026-07-01T00:00:00Z",
        )
        self.assertTrue(result.accepted, result.detail)
        self.assertEqual(self.hub.get_edition("GL-CARD-AF-2026-V3").status, "ACTIVE")


class TestQuarantinePromotion(unittest.TestCase):
    """Quarantine -> official promotion atomic flow and isolation content gate."""

    def setUp(self) -> None:
        self.db = GuidelineWalDb(":memory:")
        self.hub = EditionRevocationHubService(self.db)
        self.store = ChangeReceiptService(self.db)
        old = make_old_edition()
        self.assertTrue(self.hub.register_edition(old).accepted)
        self.draft = GuidelineEditionRecord(
            edition_id="GL-CARD-AF-2026-DRAFT",
            guideline_code="GL-CARD-AF",
            title="房颤2026隔离转正草案",
            department="CARDIOLOGY",
            clearance_level="DEPT_INTERNAL",
            effective_from="2026-01-01T00:00:00Z",
            effective_until="2026-12-31T00:00:00Z",
            status="ACTIVE",
            row_version=1,
            body="1.2 2026转正条文：CrCl 38 mL/min利伐沙班15mg qd。",
        )
        intake = self.hub.register_edition(self.draft)
        self.assertEqual(intake.status_code, "EDITION_WINDOW_OVERLAP")
        self.conflict = self.hub.list_overlap_quarantine()[0]

    def tearDown(self) -> None:
        self.db.close()

    def test_promotion_closes_conflict_old_activates_candidate_and_clears_conflict(self) -> None:
        result = self.hub.promote_quarantined_edition(
            conflict_id=self.conflict.conflict_id,
            expected_old_row_version=1,
            expected_candidate_row_version=1,
            cutover_at="2026-07-01T00:00:00Z",
            actor="governance-admin",
        )
        self.assertTrue(result.accepted, result.detail)
        self.assertEqual(result.status_code, "QUARANTINE_PROMOTION_COMMITTED")
        self.assertEqual(result.receipt["change_kind"], "QUARANTINE_PROMOTION")
        self.assertEqual(result.receipt["adjudication"]["mode"], "EARLY_CUTOVER")
        self.assertEqual(len(self.hub.list_overlap_quarantine()), 0)

        old_after = self.hub.get_edition("GL-CARD-AF-2025-V2")
        draft_after = self.hub.get_edition(self.draft.edition_id)
        self.assertEqual(old_after.status, "SUPERSEDED")
        self.assertEqual(old_after.effective_until, "2026-07-01T00:00:00Z")
        self.assertEqual(old_after.row_version, 2)
        self.assertEqual(draft_after.status, "ACTIVE")
        self.assertEqual(draft_after.effective_from, "2026-07-01T00:00:00Z")
        self.assertEqual(draft_after.row_version, 2)

        promo_receipts = self.store.list_receipts(change_kind="QUARANTINE_PROMOTION")
        self.assertEqual(len(promo_receipts), 1)
        self.assertEqual(promo_receipts[0]["after_state"]["resolved_conflict_ids"], [self.conflict.conflict_id])

    def test_promotion_without_conflict_and_without_candidate_is_rejected(self) -> None:
        result = self.hub.promote_quarantined_edition(
            candidate_edition_id="GL-NO-SUCH",
            expected_old_row_version=1,
        )
        self.assertFalse(result.accepted)
        self.assertEqual(result.status_code, "QUARANTINE_CONFLICT_NOT_FOUND")


class TestQuarantineContentNeverEntersOfficialQa(unittest.TestCase):
    """Quarantined (and after-promotion unauthorized) content is hard-blocked from formal Q&A."""

    def _build_pipeline(self) -> ClinicalRagPipeline:
        pipe = ClinicalRagPipeline(db_path=":memory:")
        pipe.acl.upsert_rules(
            [
                AclRule("ACL-PUB", 100, "ALLOW", "*", "*", "INTERN", "CHIEF", ("PUBLIC",)),
            ]
        )
        # Active family old edition first ...
        pipe.edition_hub.register_edition(
            GuidelineEditionRecord(
                edition_id="GL-SEC-OLD",
                guideline_code="GL-SEC",
                title="隔离族旧版",
                department="CARDIOLOGY",
                clearance_level="RESTRICTED_CLINICAL",
                effective_from="2025-01-01T00:00:00Z",
                effective_until="2027-01-01T00:00:00Z",
                status="ACTIVE",
                row_version=1,
                body="9.1 旧版常规条文。",
            )
        )
        # ... then the overlapping high-clearance candidate, which is quarantined.
        intake = pipe.edition_hub.register_edition(
            GuidelineEditionRecord(
                edition_id="GL-SEC-QUAR",
                guideline_code="GL-SEC",
                title="隔离中的高密级管制指南",
                department="CARDIOLOGY",
                clearance_level="RESTRICTED_CLINICAL",
                effective_from="2026-01-01T00:00:00Z",
                effective_until="2026-12-31T00:00:00Z",
                status="ACTIVE",
                row_version=1,
                body=(
                    "9.9 隔离特密条文：某管制药物QUARANTINESECRET剂量为特殊方案，"
                    "CrCl 38 mL/min时按隔离协议执行。"
                ),
            )
        )
        self.assertEqual(intake.status_code, "EDITION_WINDOW_OVERLAP")
        self.assertEqual(pipe.edition_hub.get_edition("GL-SEC-QUAR").status, "QUARANTINED")
        pipe.rebuild_clause_index()
        return pipe

    def test_quarantined_over_privilege_content_blocked_at_edition_gate(self) -> None:
        pipe = self._build_pipeline()
        doctor = DoctorIdentity(
            doctor_id="DOC-CARD-PUB",
            department="CARDIOLOGY",
            rank="ATTENDING",
            granted_clearances=("PUBLIC",),  # no RESTRICTED_CLINICAL clearance
        )
        search_resp = pipe.hybrid_search.search(
            doctor=doctor,
            query_text="QUARANTINESECRET 管制药物 CrCl 38 隔离协议剂量",
            query_timestamp="2026-06-15T12:00:00Z",
        )
        hit_editions = {h.clause.edition_id for h in search_resp.hits}
        self.assertNotIn("GL-SEC-QUAR", hit_editions)
        quar_suppressed = [
            s for s in search_resp.suppressed if s.edition_id == "GL-SEC-QUAR"
        ]
        self.assertTrue(quar_suppressed)
        self.assertTrue(
            all(s.reason_code == "EDITION_QUARANTINED_PREFILTER" for s in quar_suppressed)
        )

        outcome = pipe.ask_dialogue(
            session_id="QA-QUAR-001",
            doctor=doctor,
            turns=[DialogueTurn(turn_id=1, speaker="doctor", text="QUARANTINESECRET 管制药物怎么用？")],
            query_timestamp="2026-06-15T12:00:00Z",
        )
        receipt = outcome["receipt"]
        cited = {c["edition_id"] for c in receipt["citations"]}
        self.assertNotIn("GL-SEC-QUAR", cited)
        self.assertTrue(receipt["leakage_report"]["passed"])
        self.assertGreaterEqual(receipt["interception_counts"].get("QUARANTINED_EDITION_BLOCKED", 0), 1)
        pipe.db.close()

    def test_after_promotion_acl_still_blocks_over_privilege_content(self) -> None:
        pipe = self._build_pipeline()
        promoted = pipe.promote_quarantine(
            candidate_edition_id="GL-SEC-QUAR",
            old_edition_id="GL-SEC-OLD",
            expected_old_row_version=1,
            expected_candidate_row_version=1,
            cutover_at="2026-07-01T00:00:00Z",
            reason="隔离转正安全测试",
        )
        self.assertTrue(promoted["accepted"], promoted)

        # A PUBLIC-only doctor must still be denied by the ACL gate after promotion.
        public_doctor = DoctorIdentity(
            doctor_id="DOC-CARD-PUB2",
            department="CARDIOLOGY",
            rank="ATTENDING",
            granted_clearances=("PUBLIC",),
        )
        outcome_denied = pipe.ask_dialogue(
            session_id="QA-PROMO-DENY",
            doctor=public_doctor,
            turns=[DialogueTurn(turn_id=1, speaker="doctor", text="QUARANTINESECRET 管制药物 CrCl 38 剂量")],
            query_timestamp="2026-07-15T12:00:00Z",
        )
        denied_receipt = outcome_denied["receipt"]
        self.assertNotIn("GL-SEC-QUAR", {c["edition_id"] for c in denied_receipt["citations"]})
        self.assertTrue(denied_receipt["leakage_report"]["passed"])
        self.assertTrue(denied_receipt["abstained"])

        # Grant the department ACL + clearance: the promoted official edition is now reachable.
        pipe.acl.upsert_rules(
            [
                AclRule(
                    "ACL-CARD-RESTRICTED-ALLOW",
                    30,
                    "ALLOW",
                    "CARDIOLOGY",
                    "CARDIOLOGY",
                    "ATTENDING",
                    "CHIEF",
                    ("RESTRICTED_CLINICAL",),
                    "心内科主治及以上可访问本科限制级指南",
                )
            ]
        )
        authorized = DoctorIdentity(
            doctor_id="DOC-CARD-AUTH",
            department="CARDIOLOGY",
            rank="ATTENDING",
            granted_clearances=("PUBLIC", "RESTRICTED_CLINICAL"),
        )
        outcome_ok = pipe.ask_dialogue(
            session_id="QA-PROMO-ALLOW",
            doctor=authorized,
            turns=[DialogueTurn(turn_id=1, speaker="doctor", text="QUARANTINESECRET 管制药物 CrCl 38 隔离协议剂量")],
            query_timestamp="2026-07-15T12:00:00Z",
        )
        ok_receipt = outcome_ok["receipt"]
        self.assertEqual(ok_receipt["decision_status"], "ANSWERED_GROUNDED")
        self.assertIn("GL-SEC-QUAR", {c["edition_id"] for c in ok_receipt["citations"]})
        self.assertTrue(ok_receipt["leakage_report"]["passed"])
        pipe.db.close()


class TestAclEntryVersionConcurrency(unittest.TestCase):
    """Department permission entry optimistic versioning blocks stale submissions."""

    def setUp(self) -> None:
        self.db = GuidelineWalDb(":memory:")
        self.acl = DeptAclPrefilterService(self.db)

    def tearDown(self) -> None:
        self.db.close()

    def test_versioned_entry_change_commits_and_rejects_stale_tokens(self) -> None:
        rules_v1 = [AclRule("R-PUB", 100, "ALLOW", "*", "*", "INTERN", "CHIEF", ("PUBLIC",))]
        first = self.acl.change_department_permissions(
            rules_v1, entry_id="DEPT-CARD", expected_entry_version=0, actor="admin-1"
        )
        self.assertTrue(first.accepted)
        self.assertEqual(first.status_code, "ACL_PERMISSION_CHANGE_COMMITTED")
        self.assertEqual(first.entry_version, 1)
        self.assertIsNotNone(first.receipt)

        stale = self.acl.change_department_permissions(
            rules_v1, entry_id="DEPT-CARD", expected_entry_version=0, actor="admin-stale"
        )
        self.assertFalse(stale.accepted)
        self.assertEqual(stale.status_code, "STALE_VERSION_CONFLICT")
        self.assertEqual(stale.current_entry_version, 1)
        self.assertEqual(len(self.acl.list_rules()), 1)  # stale submission not applied

        rules_v2 = rules_v1 + [
            AclRule("R-DENY", 10, "DENY", "NOT_CARDIOLOGY", "*", "INTERN", "CHIEF", ("PUBLIC",))
        ]
        second = self.acl.change_department_permissions(
            rules_v2, entry_id="DEPT-CARD", expected_entry_version=1, actor="admin-2"
        )
        self.assertTrue(second.accepted)
        self.assertEqual(second.entry_version, 2)
        self.assertEqual({r.rule_id for r in self.acl.list_rules()}, {"R-PUB", "R-DENY"})
        self.assertEqual(self.acl.get_entry_version("DEPT-CARD"), 2)

        receipts = ChangeReceiptService(self.db).list_receipts(change_kind="ACL_PERMISSION_CHANGE")
        self.assertEqual(len(receipts), 3)
        verdicts = {r["verdict"] for r in receipts}
        self.assertEqual(verdicts, {"COMMITTED", "REJECTED"})

    def test_concurrent_stale_submissions_exactly_one_commits(self) -> None:
        rules = [AclRule("R-PUB", 100, "ALLOW", "*", "*", "INTERN", "CHIEF", ("PUBLIC",))]
        outcomes: list[dict] = []
        barrier = threading.Barrier(4)

        def submit() -> None:
            barrier.wait()
            outcomes.append(
                self.acl.change_department_permissions(
                    rules, entry_id="DEPT-RACE", expected_entry_version=0
                ).to_dict()
            )

        threads = [threading.Thread(target=submit) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        committed = [o for o in outcomes if o["accepted"]]
        rejected = [o for o in outcomes if not o["accepted"]]
        self.assertEqual(len(committed), 1)
        self.assertEqual(len(rejected), 3)
        self.assertTrue(all(o["status_code"] == "STALE_VERSION_CONFLICT" for o in rejected))
        self.assertEqual(self.acl.get_entry_version("DEPT-RACE"), 1)

    def test_per_rule_row_version_optimistic_update(self) -> None:
        rule = AclRule("R-1", 50, "ALLOW", "*", "*", "INTERN", "CHIEF", ("PUBLIC",))
        created = self.acl.upsert_rule_versioned(rule, expected_row_version=0)
        self.assertTrue(created.accepted)
        self.assertEqual(created.row_version, 1)
        stale = self.acl.upsert_rule_versioned(
            AclRule("R-1", 50, "DENY", "*", "*", "INTERN", "CHIEF", ("PUBLIC",)),
            expected_row_version=1,  # after create the current is still 1 -> matches
        )
        self.assertTrue(stale.accepted)
        self.assertEqual(stale.row_version, 2)
        replay = self.acl.upsert_rule_versioned(
            AclRule("R-1", 50, "ALLOW", "*", "*", "INTERN", "CHIEF", ("PUBLIC",)),
            expected_row_version=1,
        )
        self.assertFalse(replay.accepted)
        self.assertEqual(replay.status_code, "STALE_VERSION_CONFLICT")
        self.assertEqual(self.acl.get_rule_version("R-1"), 2)


class TestChangeReceiptPersistenceAndMigration(unittest.TestCase):
    """File-backed persistence of receipts/entry versions and old-schema migration."""

    def test_receipts_and_versions_survive_reopen_and_export_atomically(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "gov.sqlite3"
            db1 = GuidelineWalDb(db_path)
            hub1 = EditionRevocationHubService(db1)
            acl1 = DeptAclPrefilterService(db1)
            hub1.register_edition(make_old_edition())
            result = hub1.succeed_edition(
                old_edition_id="GL-CARD-AF-2025-V2",
                expected_old_row_version=1,
                successor=make_new_edition(),
                cutover_at="2026-07-01T00:00:00Z",
            )
            self.assertTrue(result.accepted)
            acl_change = acl1.change_department_permissions(
                [AclRule("R-PUB", 100, "ALLOW", "*", "*", "INTERN", "CHIEF", ("PUBLIC",))],
                entry_id="DEPT-CARD",
                expected_entry_version=0,
            )
            self.assertTrue(acl_change.accepted)
            export_path = Path(tmpdir) / "receipts.json"
            summary = ChangeReceiptService(db1).export_receipts_json(export_path)
            self.assertEqual(summary["receipt_count"], 2)
            db1.close()

            db2 = GuidelineWalDb(db_path)
            hub2 = EditionRevocationHubService(db2)
            acl2 = DeptAclPrefilterService(db2)
            store2 = ChangeReceiptService(db2)
            old = hub2.get_edition("GL-CARD-AF-2025-V2")
            self.assertEqual(old.status, "SUPERSEDED")
            self.assertEqual(old.row_version, 2)
            self.assertEqual(acl2.get_entry_version("DEPT-CARD"), 1)
            kinds = {r["change_kind"] for r in store2.list_receipts(limit=50)}
            self.assertEqual(kinds, {"EDITION_SUCCESSION", "ACL_PERMISSION_CHANGE"})
            loaded = json.loads(export_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["receipt_count"], 2)
            self.assertTrue(Path(summary["export_path"]).is_file())
            db2.close()

    def test_legacy_acl_table_without_row_version_is_migrated(self) -> None:
        import sqlite3

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "legacy.sqlite3"
            raw = sqlite3.connect(db_path)
            raw.execute(
                """
                CREATE TABLE dept_acl_rules (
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
                )
                """
            )
            raw.execute(
                "INSERT INTO dept_acl_rules (rule_id, priority_rank, effect, department_scope, "
                "resource_department, min_rank, max_rank, clearance_levels_json, description, updated_at) "
                "VALUES ('R-LEGACY', 50, 'ALLOW', '*', '*', 'INTERN', 'CHIEF', '[\"PUBLIC\"]', 'legacy', '2026-01-01T00:00:00Z')"
            )
            raw.commit()
            raw.close()

            db = GuidelineWalDb(db_path)
            acl = DeptAclPrefilterService(db)
            rules = acl.list_rules()
            self.assertEqual(len(rules), 1)
            self.assertEqual(rules[0].rule_id, "R-LEGACY")
            self.assertEqual(rules[0].row_version, 1)
            result = acl.upsert_rule_versioned(rules[0], expected_row_version=1)
            self.assertTrue(result.accepted)
            self.assertEqual(result.row_version, 2)
            db.close()


class TestGovernanceHttpAndCli(unittest.TestCase):
    """HTTP dispatch and CLI entry points expose the new governance operations."""

    def setUp(self) -> None:
        self.pipeline = ClinicalRagPipeline(db_path=":memory:")
        self.pipeline.bootstrap_sample_corpus()

    def tearDown(self) -> None:
        self.pipeline.db.close()

    def test_http_succession_receipts_and_acl_version_endpoints(self) -> None:
        code, routes = dispatch("GET", "/routes", pipeline=self.pipeline)
        self.assertEqual(code, 200)
        paths = {r["path"] for r in routes["routes"]}
        for expected in (
            "/api/editions/succession",
            "/api/editions/promote-quarantine",
            "/api/acl/permissions/change",
            "/api/change-receipts",
        ):
            self.assertIn(expected, paths)

        code, resp = dispatch(
            "POST",
            "/api/editions/succession",
            {
                "old_edition_id": "GL-CARD-AF-2025-V2",
                "expected_old_row_version": 1,
                "cutover_at": "2026-07-01T00:00:00Z",
                "reason": "HTTP early takeover",
                "successor": {
                    "edition_id": "GL-CARD-AF-2026-HTTP",
                    "guideline_code": "GL-CARD-AF",
                    "title": "HTTP接替版",
                    "department": "CARDIOLOGY",
                    "clearance_level": "DEPT_INTERNAL",
                    "effective_from": "2026-01-01T00:00:00Z",
                    "effective_until": "2028-12-31T00:00:00Z",
                    "body": "1.1 HTTP新规范利伐沙班。",
                },
            },
            pipeline=self.pipeline,
        )
        self.assertEqual(code, 200, resp)
        self.assertTrue(resp["accepted"])
        self.assertEqual(resp["status_code"], "EDITION_SUCCESSION_COMMITTED")
        self.assertIsNotNone(resp["receipt"]["receipt_id"])

        code, listing = dispatch("GET", "/api/change-receipts?kind=EDITION_SUCCESSION", pipeline=self.pipeline)
        self.assertEqual(code, 200)
        self.assertGreaterEqual(listing["receipt_count"], 1)

        code, acl_resp = dispatch(
            "POST",
            "/api/acl/permissions/change",
            {
                "entry_id": "DEPT-HTTP",
                "expected_entry_version": 0,
                "rules": [
                    {
                        "rule_id": "R-HTTP",
                        "priority_rank": 50,
                        "effect": "ALLOW",
                        "department_scope": "*",
                        "resource_department": "*",
                        "clearance_levels": ["PUBLIC"],
                    }
                ],
            },
            pipeline=self.pipeline,
        )
        self.assertEqual(code, 200, acl_resp)
        self.assertTrue(acl_resp["accepted"])

        code, stale_resp = dispatch(
            "POST",
            "/api/acl/permissions/change",
            {
                "entry_id": "DEPT-HTTP",
                "expected_entry_version": 0,
                "rules": [{"rule_id": "R-HTTP", "priority_rank": 50, "effect": "ALLOW",
                           "department_scope": "*", "resource_department": "*",
                           "clearance_levels": ["PUBLIC"]}],
            },
            pipeline=self.pipeline,
        )
        self.assertEqual(code, 409)
        self.assertEqual(stale_resp["status_code"], "STALE_VERSION_CONFLICT")

    def test_http_quarantine_promote_endpoint(self) -> None:
        code, reg = dispatch(
            "POST",
            "/api/editions/register",
            {
                "edition_id": "GL-CARD-AF-2026-HTTP-DRAFT",
                "guideline_code": "GL-CARD-AF",
                "title": "HTTP隔离草案",
                "department": "CARDIOLOGY",
                "clearance_level": "DEPT_INTERNAL",
                "effective_from": "2026-01-01T00:00:00Z",
                "effective_until": "2026-12-31T00:00:00Z",
                "body": "1.1 HTTP隔离草案正文。",
            },
            pipeline=self.pipeline,
        )
        self.assertEqual(code, 409)
        self.assertEqual(reg["status_code"], "EDITION_WINDOW_OVERLAP")

        code, promo = dispatch(
            "POST",
            "/api/editions/promote-quarantine",
            {
                "candidate_edition_id": "GL-CARD-AF-2026-HTTP-DRAFT",
                "old_edition_id": "GL-CARD-AF-2025-V2",
                "expected_old_row_version": 1,
                "expected_candidate_row_version": 1,
                "cutover_at": "2026-07-01T00:00:00Z",
            },
            pipeline=self.pipeline,
        )
        self.assertEqual(code, 200, promo)
        self.assertTrue(promo["accepted"])
        self.assertEqual(promo["status_code"], "QUARANTINE_PROMOTION_COMMITTED")

    def test_cli_succeed_acl_change_and_receipts_with_file_db(self) -> None:
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "cli_gov.sqlite3")
            export_path = str(Path(tmpdir) / "change_receipts.json")
            rules_path = Path(tmpdir) / "acl_rules.json"
            rules_path.write_text(
                json.dumps(
                    {
                        "rules": [
                            {
                                "rule_id": "R-CLI",
                                "priority_rank": 50,
                                "effect": "ALLOW",
                                "department_scope": "*",
                                "resource_department": "*",
                                "min_rank": "INTERN",
                                "max_rank": "CHIEF",
                                "clearance_levels": ["PUBLIC"],
                            }
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    [
                        "--db",
                        db_path,
                        "succeed",
                        "--old-edition-id",
                        "GL-CARD-AF-2025-V2",
                        "--expected-old-version",
                        "1",
                        "--cutover-at",
                        "2026-07-01T00:00:00Z",
                        "--successor-json",
                        json.dumps(
                            {
                                "edition_id": "GL-CARD-AF-2026-CLI",
                                "guideline_code": "GL-CARD-AF",
                                "title": "CLI接替版",
                                "department": "CARDIOLOGY",
                                "clearance_level": "DEPT_INTERNAL",
                                "effective_from": "2026-01-01T00:00:00Z",
                                "effective_until": "2028-12-31T00:00:00Z",
                                "body": "1.1 CLI新规范。",
                            },
                            ensure_ascii=False,
                        ),
                    ]
                )
            self.assertEqual(rc, 0)
            suc_json = json.loads(buf.getvalue())
            self.assertTrue(suc_json["succession"]["accepted"])
            self.assertEqual(suc_json["succession"]["receipt"]["change_kind"], "EDITION_SUCCESSION")

            buf_acl = io.StringIO()
            with contextlib.redirect_stdout(buf_acl):
                rc_acl = cli_main(
                    [
                        "--db",
                        db_path,
                        "acl-change",
                        "--entry-id",
                        "DEPT-CLI",
                        "--expected-version",
                        "0",
                        "--rules-file",
                        str(rules_path),
                    ]
                )
            self.assertEqual(rc_acl, 0)
            acl_json = json.loads(buf_acl.getvalue())
            self.assertTrue(acl_json["change"]["accepted"])
            self.assertEqual(acl_json["change"]["entry_version"], 1)

            buf_rcp = io.StringIO()
            with contextlib.redirect_stdout(buf_rcp):
                rc_rcp = cli_main(
                    ["--db", db_path, "change-receipts", "--export-json", export_path]
                )
            self.assertEqual(rc_rcp, 0)
            rcp_json = json.loads(buf_rcp.getvalue())
            self.assertGreaterEqual(rcp_json["receipt_count"], 2)
            self.assertTrue(Path(export_path).is_file())
            exported = json.loads(Path(export_path).read_text(encoding="utf-8"))
            self.assertGreaterEqual(exported["receipt_count"], 2)

    def test_degraded_suite_includes_promotion_and_acl_version_events(self) -> None:
        result = self.pipeline.run_degraded_suite()
        by_event = {c["event_id"]: c for c in result["lifecycle_checks"]}
        self.assertTrue(by_event["EVT-PROMOTE-004"]["accepted"])
        self.assertEqual(by_event["EVT-PROMOTE-004"]["status_code"], "QUARANTINE_PROMOTION_COMMITTED")
        self.assertEqual(by_event["EVT-PROMOTE-004"]["mode"], "EARLY_CUTOVER")
        self.assertFalse(by_event["EVT-SUCCESSION-STALE-005"]["accepted"])
        self.assertEqual(by_event["EVT-SUCCESSION-STALE-005"]["status_code"], "STALE_VERSION_CONFLICT")
        self.assertTrue(by_event["EVT-ACL-CHANGE-006"]["accepted"])
        self.assertEqual(by_event["EVT-ACL-STALE-007"]["status_code"], "STALE_VERSION_CONFLICT")


if __name__ == "__main__":
    unittest.main()
