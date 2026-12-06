"""Unit tests for M4 clinical_hybrid_search ( LogSumExp stability &  RRF+IPS scale invariance)."""

from __future__ import annotations

import decimal
import math
import unittest

from clinical_rag_guard.clinical_hybrid_search import (
    ClinicalHybridSearchService,
    HybridSearchConfig,
)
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
from clinical_rag_guard.guideline_clause_splitter import GuidelineClauseSplitterService


class TestClinicalHybridSearch(unittest.TestCase):
    """Tests for ACL/revocation pre-filtering,  LogSumExp,  RRF+IPS, and cache invalidation."""

    def setUp(self) -> None:
        self.db = GuidelineWalDb(":memory:")
        self.acl = DeptAclPrefilterService(self.db)
        self.hub = EditionRevocationHubService(self.db)
        self.splitter = GuidelineClauseSplitterService()
        self.search = ClinicalHybridSearchService(self.acl, self.hub, HybridSearchConfig(top_k=6))

        self.acl.upsert_rules(
            [
                AclRule("ACL-PUB", 100, "ALLOW", "*", "*", "RESIDENT", "CHIEF", ("PUBLIC",)),
                AclRule("ACL-SAME", 50, "ALLOW", "SAME_AS_RESOURCE", "*", "RESIDENT", "CHIEF", ("DEPT_INTERNAL",)),
                AclRule("ACL-ONCO-ALLOW", 30, "ALLOW", "ONCOLOGY", "ONCOLOGY", "ATTENDING", "CHIEF", ("RESTRICTED_CLINICAL",)),
                AclRule("ACL-ONCO-DENY", 30, "DENY", "NOT_ONCOLOGY", "ONCOLOGY", "RESIDENT", "CHIEF", ("RESTRICTED_CLINICAL",)),
            ]
        )
        editions = [
            GuidelineEditionRecord(
                edition_id="GL-AF-V1-OLD",
                guideline_code="GL-AF",
                title="房颤旧版",
                department="CARDIOLOGY",
                clearance_level="DEPT_INTERNAL",
                effective_from="2024-01-01T00:00:00Z",
                effective_until="2025-06-01T00:00:00Z",
                status="REVOKED",
                historical_exposure_rank=1,
                body="1.1 房颤抗凝旧版：可用阿司匹林100mg/d单药替代抗凝。",
            ),
            GuidelineEditionRecord(
                edition_id="GL-AF-V2-NEW",
                guideline_code="GL-AF",
                title="房颤新版",
                department="CARDIOLOGY",
                clearance_level="DEPT_INTERNAL",
                effective_from="2025-06-01T00:00:00Z",
                effective_until="2027-12-31T00:00:00Z",
                status="ACTIVE",
                historical_exposure_rank=4,
                body="1.1 非瓣膜性房颤优先NOAC利伐沙班抗凝，禁止阿司匹林单药。\n1.2 CrCl 15-49 mL/min 利伐沙班减量至15mg qd。",
            ),
            GuidelineEditionRecord(
                edition_id="GL-DM-V2",
                guideline_code="GL-DM",
                title="糖尿病新版",
                department="ENDOCRINOLOGY",
                clearance_level="PUBLIC",
                effective_from="2025-01-01T00:00:00Z",
                effective_until="2027-12-31T00:00:00Z",
                status="ACTIVE",
                historical_exposure_rank=2,
                body="2.1 合并慢性肾脏病2型糖尿病首选SGLT2i恩格列净10mg qd，eGFR<30禁用二甲双胍。",
            ),
            GuidelineEditionRecord(
                edition_id="GL-ONCO-V2",
                guideline_code="GL-ONCO",
                title="肿瘤CAR-T规范",
                department="ONCOLOGY",
                clearance_level="RESTRICTED_CLINICAL",
                effective_from="2025-01-01T00:00:00Z",
                effective_until="2027-12-31T00:00:00Z",
                status="ACTIVE",
                historical_exposure_rank=3,
                body="3.1 CRS 2级静滴托珠单抗8mg/kg，ICANS首选地塞米松10mg iv q6h。",
            ),
        ]
        all_clauses = []
        for ed in editions:
            self.hub.register_edition(ed)
            rep = self.splitter.split_guideline_edition(
                edition_id=ed.edition_id,
                guideline_code=ed.guideline_code,
                department=ed.department,
                clearance_level=ed.clearance_level,
                raw_body=ed.body,
                historical_exposure_rank=ed.historical_exposure_rank,
            )
            all_clauses.extend(rep.clauses)
        self.search.index_clauses(all_clauses)

    def tearDown(self) -> None:
        self.db.close()

    def test_extreme_logits_logsumexp_matches_high_precision_decimal(self) -> None:
        """LogSumExp/Softmax handles ±380 and ±600 logits without NaN/Inf and <1e-9 error vs Decimal."""
        extreme_cases = [
            [380.0, 378.5, -380.0, 0.0, -379.2],
            [-600.0, -598.5, -601.0],
            [520.0, 520.0, 515.0],
        ]
        with decimal.localcontext() as ctx:
            ctx.prec = 60
            for logits in extreme_cases:
                out = self.search.normalize_extreme_logits(logits)
                probs = out["probabilities"]
                self.assertTrue(math.isfinite(out["logsumexp"]))
                self.assertAlmostEqual(out["probability_sum"], 1.0, places=10)
                m = max(logits)
                dec_exps = [(decimal.Decimal(str(x)) - decimal.Decimal(str(m))).exp() for x in logits]
                dec_sum = sum(dec_exps)
                ref_probs = [float(v / dec_sum) for v in dec_exps]
                for p, rp in zip(probs, ref_probs):
                    self.assertTrue(math.isfinite(p))
                    self.assertLess(abs(p - rp), 1e-9)

    def test_rrf_ranking_is_invariant_under_100x_channel_scaling(self) -> None:
        """Scaling BM25 raw channel scores by 100x or 0.01x leaves fused RRF ranking strictly unchanged."""
        doctor = DoctorIdentity("DOC-CARD", "CARDIOLOGY", "ATTENDING", ("PUBLIC", "DEPT_INTERNAL"))
        r_base = self.search.search(
            doctor=doctor,
            query_text="非瓣膜性房颤 利伐沙班 CrCl 减量",
            query_timestamp="2026-06-15T12:00:00Z",
            bm25_scale_override=1.0,
        )
        r_100x = self.search.search(
            doctor=doctor,
            query_text="非瓣膜性房颤 利伐沙班 CrCl 减量",
            query_timestamp="2026-06-15T12:00:00Z",
            bm25_scale_override=100.0,
        )
        r_small = self.search.search(
            doctor=doctor,
            query_text="非瓣膜性房颤 利伐沙班 CrCl 减量",
            query_timestamp="2026-06-15T12:00:00Z",
            bm25_scale_override=0.01,
        )
        order_base = [h.clause.clause_id for h in r_base.hits]
        order_100x = [h.clause.clause_id for h in r_100x.hits]
        order_small = [h.clause.clause_id for h in r_small.hits]
        self.assertGreaterEqual(len(order_base), 2)
        self.assertEqual(order_base, order_100x)
        self.assertEqual(order_base, order_small)
        for h_a, h_b in zip(r_base.hits, r_100x.hits):
            self.assertAlmostEqual(h_a.rrf_raw_score, h_b.rrf_raw_score, places=10)
            self.assertAlmostEqual(h_a.fused_score, h_b.fused_score, places=10)

    def test_revoked_and_unauthorized_editions_are_prefiltered_before_scoring(self) -> None:
        card_doc = DoctorIdentity("DOC-CARD", "CARDIOLOGY", "ATTENDING", ("PUBLIC", "DEPT_INTERNAL"))
        resp = self.search.search(
            doctor=card_doc,
            query_text="阿司匹林单药 托珠单抗 CAR-T",
            query_timestamp="2026-06-15T12:00:00Z",
        )
        hit_editions = {h.clause.edition_id for h in resp.hits}
        self.assertNotIn("GL-AF-V1-OLD", hit_editions)
        self.assertNotIn("GL-ONCO-V2", hit_editions)
        sup_stages = {(s.edition_id, s.suppression_stage) for s in resp.suppressed}
        self.assertIn(("GL-AF-V1-OLD", "EDITION_REVOCATION_PREFILTER"), sup_stages)
        self.assertIn(("GL-ONCO-V2", "DEPT_ACL_PREFILTER"), sup_stages)

    def test_cache_hits_on_identical_digest_and_invalidates_on_revocation(self) -> None:
        doc = DoctorIdentity("DOC-CARD", "CARDIOLOGY", "ATTENDING", ("PUBLIC", "DEPT_INTERNAL"))
        first = self.search.search(doctor=doc, query_text="利伐沙班 减量", query_timestamp="2026-06-15T12:00:00Z")
        second = self.search.search(doctor=doc, query_text="利伐沙班 减量", query_timestamp="2026-06-15T12:00:00Z")
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(first.cache_key, second.cache_key)

        mut = self.hub.revoke_edition("GL-AF-V2-NEW", expected_row_version=1, reason="Emergency update")
        self.assertTrue(mut.accepted)
        third = self.search.search(doctor=doc, query_text="利伐沙班 减量", query_timestamp="2026-06-15T12:00:00Z")
        self.assertFalse(third.cache_hit)
        self.assertNotEqual(first.cache_key, third.cache_key)
        self.assertNotIn("GL-AF-V2-NEW", {h.clause.edition_id for h in third.hits})

    def test_cache_invalidates_when_retrieval_hyperparameter_changes(self) -> None:
        doc = DoctorIdentity("DOC-CARD", "CARDIOLOGY", "ATTENDING", ("PUBLIC", "DEPT_INTERNAL"))
        r1 = self.search.search(doctor=doc, query_text="房颤 利伐沙班", query_timestamp="2026-06-15T12:00:00Z")
        self.search.update_config(HybridSearchConfig(rrf_k=30, top_k=6))
        r2 = self.search.search(doctor=doc, query_text="房颤 利伐沙班", query_timestamp="2026-06-15T12:00:00Z")
        self.assertFalse(r2.cache_hit)
        self.assertNotEqual(r1.config_digest, r2.config_digest)
        self.assertNotEqual(r1.cache_key, r2.cache_key)

    def test_ips_weight_is_strictly_larger_for_lower_exposure_tail_clauses(self) -> None:
        doc = DoctorIdentity("DOC-CARD", "CARDIOLOGY", "ATTENDING", ("PUBLIC", "DEPT_INTERNAL"))
        resp = self.search.search(doctor=doc, query_text="利伐沙班 SGLT2i", query_timestamp="2026-06-15T12:00:00Z")
        by_edition = {h.clause.edition_id: h.ips_weight for h in resp.hits}
        self.assertGreater(by_edition["GL-AF-V2-NEW"], by_edition["GL-DM-V2"])


if __name__ == "__main__":
    unittest.main()
