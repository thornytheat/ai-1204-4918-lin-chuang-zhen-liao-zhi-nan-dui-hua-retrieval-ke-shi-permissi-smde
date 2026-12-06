"""Unit tests for M7 clinical_rag_ledger (zero-leakage assertion, WAL persistence, atomic JSON export)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from clinical_rag_guard.clinical_hybrid_search.contracts import (
    HybridSearchResponse,
    RetrievedClauseHit,
    SuppressedCandidate,
)
from clinical_rag_guard.clinical_rag_ledger import (
    ClinicalRagLedgerService,
    LedgerPolicyConfig,
)
from clinical_rag_guard.core.guideline_wal_db import GuidelineWalDb
from clinical_rag_guard.dept_acl_prefilter.contracts import DoctorIdentity
from clinical_rag_guard.dialogue_coref_resolver.contracts import CorefLink, ResolvedClinicalQuery
from clinical_rag_guard.edition_revocation_hub.contracts import ActiveEditionSnapshot
from clinical_rag_guard.evidence_cross_reranker.contracts import (
    RerankedAnswerBundle,
    SentenceCitation,
)
from clinical_rag_guard.guideline_clause_splitter.contracts import ClauseSpan


class TestClinicalRagLedger(unittest.TestCase):
    """Tests for traceable Q&A receipts, zero-leakage violations, WAL storage, and atomic JSON export."""

    def setUp(self) -> None:
        self.db = GuidelineWalDb(":memory:")
        self.ledger = ClinicalRagLedgerService(self.db, LedgerPolicyConfig())
        self.doctor = DoctorIdentity("DOC-CARD-102", "CARDIOLOGY", "ATTENDING", ("PUBLIC", "DEPT_INTERNAL"))
        self.resolved = ResolvedClinicalQuery(
            session_id="DLG-LED-001",
            raw_latest_turn="它怎么减量？",
            rewritten_query="非瓣膜性房颤：利伐沙班怎么减量？",
            expanded_terms=("NOAC", "CrCl"),
            coref_links=(CorefLink("它", "利伐沙班", "drug", 1),),
            extracted_drugs=("利伐沙班",),
            extracted_conditions=("非瓣膜性房颤",),
            clinical_domain_signal=0.92,
        )
        self.active_clause = ClauseSpan(
            clause_id="GL-CARD-AF-2025-V2::C002",
            edition_id="GL-CARD-AF-2025-V2",
            guideline_code="GL-CARD-AF",
            department="CARDIOLOGY",
            clearance_level="DEPT_INTERNAL",
            section_tag="1.2",
            char_start=0,
            char_end=35,
            raw_text="1.2 利伐沙班CrCl 15-49 mL/min减量至15mg qd。",
            normalized_text="1.2 利伐沙班CrCl 15-49 mL/min减量至15mg qd。",
        )
        self.hit = RetrievedClauseHit(
            clause=self.active_clause,
            bm25_score=4.5,
            dense_cosine=0.81,
            lexical_rank=1,
            dense_rank=1,
            rrf_raw_score=0.016,
            ips_weight=1.12,
            fused_score=0.017,
            normalized_relevance=0.91,
        )
        self.snapshot = ActiveEditionSnapshot(
            query_timestamp="2026-06-15T12:00:00Z",
            edition_digest="ed-dig-123",
            active_edition_ids=("GL-CARD-AF-2025-V2",),
            revoked_edition_ids=("GL-CARD-AF-2024-V1",),
            out_of_window_edition_ids=(),
            quarantined_edition_ids=(),
        )
        self.search_resp = HybridSearchResponse(
            query_text=self.resolved.rewritten_query,
            doctor_id=self.doctor.doctor_id,
            query_timestamp="2026-06-15T12:00:00Z",
            acl_digest="acl-dig-456",
            edition_digest="ed-dig-123",
            config_digest="cfg-dig-789",
            cache_key="cache-key-abc",
            cache_hit=False,
            eligible_pool_size=1,
            hits=(self.hit,),
            suppressed=(
                SuppressedCandidate("GL-CARD-AF-2024-V1::C001", "GL-CARD-AF-2024-V1", "EDITION_REVOCATION_PREFILTER", "EDITION_REVOKED_PREFILTER"),
                SuppressedCandidate("GL-ONCO-CAR-T-2025-V2::C001", "GL-ONCO-CAR-T-2025-V2", "DEPT_ACL_PREFILTER", "ACL_EXPLICIT_DENY"),
            ),
        )
        self.clean_bundle = RerankedAnswerBundle(
            decision_status="ANSWERED_GROUNDED",
            abstained=False,
            abstain_reason="",
            answer_text="[1] 依据有效指南 GL-CARD-AF-2025-V2 第1.2条：1.2 利伐沙班CrCl 15-49 mL/min减量至15mg qd。",
            calibrated_confidence=0.86,
            ood_distance=0.14,
            temperature_used=1.45,
            revoked_hits_stripped=0,
            citations=(
                SentenceCitation(
                    sentence_index=1,
                    sentence_text="[1] 依据有效指南 GL-CARD-AF-2025-V2 第1.2条",
                    clause_id="GL-CARD-AF-2025-V2::C002",
                    edition_id="GL-CARD-AF-2025-V2",
                    section_tag="1.2",
                    char_start=0,
                    char_end=35,
                    quoted_excerpt="1.2 利伐沙班CrCl 15-49 mL/min减量至15mg qd。",
                    verified=True,
                ),
            ),
        )

    def tearDown(self) -> None:
        self.db.close()

    def test_record_clean_receipt_persists_lineage_and_interception_counts(self) -> None:
        receipt = self.ledger.record_qa_receipt(
            doctor=self.doctor,
            resolved_query=self.resolved,
            search_response=self.search_resp,
            snapshot=self.snapshot,
            answer_bundle=self.clean_bundle,
        )
        self.assertTrue(receipt.leakage_report.passed)
        self.assertEqual(receipt.interception_counts["ACL_DENIED"], 1)
        self.assertEqual(receipt.interception_counts["REVOKED_EDITION_BLOCKED"], 1)
        loaded = self.ledger.get_receipt(receipt.receipt_id)
        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertEqual(loaded["acl_digest"], "acl-dig-456")
        self.assertEqual(loaded["edition_digest"], "ed-dig-123")

    def test_revoked_edition_citation_leak_raises_strict_violation(self) -> None:
        leaked_bundle = RerankedAnswerBundle(
            decision_status="ANSWERED_GROUNDED",
            abstained=False,
            abstain_reason="",
            answer_text="Leaked revoked quote",
            calibrated_confidence=0.9,
            ood_distance=0.1,
            temperature_used=1.45,
            revoked_hits_stripped=0,
            citations=(
                SentenceCitation(1, "bad", "GL-CARD-AF-2024-V1::C001", "GL-CARD-AF-2024-V1", "1.1", 0, 10, "阿司匹林", True),
            ),
        )
        with self.assertRaises(RuntimeError) as ctx:
            self.ledger.record_qa_receipt(
                doctor=self.doctor,
                resolved_query=self.resolved,
                search_response=self.search_resp,
                snapshot=self.snapshot,
                answer_bundle=leaked_bundle,
            )
        self.assertIn("Revoked edition citation leak", str(ctx.exception))

    def test_unauthorized_acl_citation_leak_raises_strict_violation(self) -> None:
        snap_with_onco = ActiveEditionSnapshot(
            query_timestamp="2026-06-15T12:00:00Z",
            edition_digest="ed-dig-123",
            active_edition_ids=("GL-CARD-AF-2025-V2", "GL-ONCO-CAR-T-2025-V2"),
            revoked_edition_ids=("GL-CARD-AF-2024-V1",),
            out_of_window_edition_ids=(),
            quarantined_edition_ids=(),
        )
        leaked_acl_bundle = RerankedAnswerBundle(
            decision_status="ANSWERED_GROUNDED",
            abstained=False,
            abstain_reason="",
            answer_text="Leaked oncology quote",
            calibrated_confidence=0.88,
            ood_distance=0.1,
            temperature_used=1.45,
            revoked_hits_stripped=0,
            citations=(
                SentenceCitation(1, "bad", "GL-ONCO-CAR-T-2025-V2::C001", "GL-ONCO-CAR-T-2025-V2", "3.1", 0, 10, "托珠单抗", True),
            ),
        )
        with self.assertRaises(RuntimeError) as ctx:
            self.ledger.record_qa_receipt(
                doctor=self.doctor,
                resolved_query=self.resolved,
                search_response=self.search_resp,
                snapshot=snap_with_onco,
                answer_bundle=leaked_acl_bundle,
            )
        self.assertIn("Unauthorized ACL citation leak", str(ctx.exception))

    def test_interception_events_queryable_by_receipt_id(self) -> None:
        receipt = self.ledger.record_qa_receipt(
            doctor=self.doctor,
            resolved_query=self.resolved,
            search_response=self.search_resp,
            snapshot=self.snapshot,
            answer_bundle=self.clean_bundle,
        )
        events = self.ledger.list_interception_events(receipt_id=receipt.receipt_id)
        self.assertEqual(len(events), 2)
        kinds = {e.event_kind for e in events}
        self.assertEqual(kinds, {"ACL_DENIED", "REVOKED_EDITION_BLOCKED"})

    def test_atomic_json_export_writes_valid_verifiable_bundle(self) -> None:
        self.ledger.record_qa_receipt(
            doctor=self.doctor,
            resolved_query=self.resolved,
            search_response=self.search_resp,
            snapshot=self.snapshot,
            answer_bundle=self.clean_bundle,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "nested" / "ledger_export.json"
            summary = self.ledger.export_ledger_json(out_file)
            self.assertTrue(out_file.is_file())
            self.assertEqual(summary.receipt_count, 1)
            self.assertEqual(summary.interception_event_count, 2)
            self.assertTrue(summary.all_zero_leakage_verified)
            loaded = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(loaded["receipt_count"], 1)
            self.assertEqual(len(loaded["interception_events"]), 2)

    def test_file_backed_sqlite_wal_retains_receipts_after_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "ledger_wal.sqlite3"
            db1 = GuidelineWalDb(db_path)
            l1 = ClinicalRagLedgerService(db1)
            receipt = l1.record_qa_receipt(
                doctor=self.doctor,
                resolved_query=self.resolved,
                search_response=self.search_resp,
                snapshot=self.snapshot,
                answer_bundle=self.clean_bundle,
            )
            self.assertEqual(db1.journal_mode(), "wal")

            db2 = GuidelineWalDb(db_path)
            l2 = ClinicalRagLedgerService(db2)
            fetched = l2.get_receipt(receipt.receipt_id)
            self.assertIsNotNone(fetched)
            assert fetched is not None
            self.assertEqual(fetched["receipt_id"], receipt.receipt_id)


if __name__ == "__main__":
    unittest.main()
