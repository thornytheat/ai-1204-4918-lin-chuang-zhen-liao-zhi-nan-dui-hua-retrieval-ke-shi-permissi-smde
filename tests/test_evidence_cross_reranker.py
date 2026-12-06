"""Unit tests for M6 evidence_cross_reranker ( temperature calibration ECE reduction & OOD abstention)."""

from __future__ import annotations

import unittest

from clinical_rag_guard.clinical_hybrid_search.contracts import RetrievedClauseHit
from clinical_rag_guard.edition_revocation_hub.contracts import ActiveEditionSnapshot
from clinical_rag_guard.evidence_cross_reranker import (
    EvidenceCrossRerankerService,
    RerankerConfig,
)
from clinical_rag_guard.guideline_clause_splitter.contracts import ClauseSpan, DosageTokenSpan


def _make_hit(
    clause_id: str,
    edition_id: str,
    text: str,
    *,
    bm25: float = 3.2,
    dense: float = 0.72,
    rel: float = 0.85,
) -> RetrievedClauseHit:
    clause = ClauseSpan(
        clause_id=clause_id,
        edition_id=edition_id,
        guideline_code="GL-CARD-AF",
        department="CARDIOLOGY",
        clearance_level="DEPT_INTERNAL",
        section_tag="1.2",
        char_start=0,
        char_end=len(text),
        raw_text=text,
        normalized_text=text,
        dosage_tokens=(
            DosageTokenSpan("dosage", "15mg qd", "15mg qd", max(0, text.find("15mg qd")), max(0, text.find("15mg qd")) + 7),
        )
        if "15mg qd" in text
        else (),
    )
    return RetrievedClauseHit(
        clause=clause,
        bm25_score=bm25,
        dense_cosine=dense,
        lexical_rank=1,
        dense_rank=1,
        rrf_raw_score=0.016,
        ips_weight=1.1,
        fused_score=0.017,
        normalized_relevance=rel,
        matched_terms=("利伐沙班", "crcl"),
    )


class TestEvidenceCrossReranker(unittest.TestCase):
    """Tests for  temperature calibration, OOD abstention, revoked stripping, and citation checks."""

    def setUp(self) -> None:
        self.service = EvidenceCrossRerankerService(
            RerankerConfig(
                initial_temperature=1.45,
                logit_shift=0.25,
                abstain_confidence_threshold=0.56,
                ood_distance_threshold=0.82,
                min_lexical_grounding_ratio=0.16,
            )
        )
        self.snapshot = ActiveEditionSnapshot(
            query_timestamp="2026-06-15T12:00:00Z",
            edition_digest="ed-digest-1",
            active_edition_ids=("GL-CARD-AF-2025-V2",),
            revoked_edition_ids=("GL-CARD-AF-2024-V1",),
            out_of_window_edition_ids=(),
            quarantined_edition_ids=(),
        )

    def test_temperature_scaling_reduces_ece_and_nll_on_overconfident_logits(self) -> None:
        """Post-hoc temperature scaling calibrates overconfident logits and strictly lowers ECE and NLL."""
        # Overconfident logits (scale ~3x too sharp relative to true empirical frequencies)
        val_logits = [
            4.2, 3.8, 3.5, 3.1, 2.9, 2.6, 2.4, 2.1, 1.8, 1.5,
            -1.5, -1.8, -2.1, -2.4, -2.6, -2.9, -3.1, -3.5, -3.8, -4.2,
        ]
        val_labels = [
            1, 1, 0, 1, 1, 0, 1, 0, 1, 0,
            1, 0, 1, 0, 0, 1, 0, 0, 0, 0,
        ]
        metrics = self.service.calibrate_temperature(val_logits, val_labels)
        self.assertGreater(metrics.fitted_temperature, 1.5)
        self.assertLess(metrics.calibrated_nll, metrics.uncalibrated_nll)
        self.assertLess(metrics.calibrated_ece, metrics.uncalibrated_ece)
        self.assertAlmostEqual(self.service.temperature, metrics.fitted_temperature, places=6)

    def test_synthetic_ood_query_triggers_explicit_abstain_ood(self) -> None:
        """Non-clinical OOD query with weak grounding triggers ABSTAIN_OOD instead of hallucinating."""
        weak_hit = _make_hit(
            "GL-CARD-AF-2025-V2::C001",
            "GL-CARD-AF-2025-V2",
            "1.2 利伐沙班剂量调整：CrCl 15-49 mL/min 减量至 15mg qd。",
            bm25=0.0,
            dense=0.02,
            rel=0.25,
        )
        bundle = self.service.rerank_and_answer(
            query_text="医院地下车库月卡续费折扣和周末食堂麻辣烫开放时间是多少？",
            hits=(weak_hit,),
            snapshot=self.snapshot,
            clinical_domain_signal=0.0,
        )
        self.assertTrue(bundle.abstained)
        self.assertEqual(bundle.decision_status, "ABSTAIN_OOD")
        self.assertGreaterEqual(bundle.ood_distance, self.service.config.ood_distance_threshold)
        self.assertEqual(len(bundle.citations), 0)

    def test_revoked_hit_injected_into_reranker_is_stripped_defense_in_depth(self) -> None:
        revoked_hit = _make_hit(
            "GL-CARD-AF-2024-V1::C001",
            "GL-CARD-AF-2024-V1",
            "1.1 旧版：可考虑阿司匹林100mg/d单药抗凝。",
            bm25=6.5,
            dense=0.95,
            rel=0.99,
        )
        bundle = self.service.rerank_and_answer(
            query_text="房颤阿司匹林100mg/d单药抗凝",
            hits=(revoked_hit,),
            snapshot=self.snapshot,
            clinical_domain_signal=0.8,
        )
        self.assertTrue(bundle.abstained)
        self.assertEqual(bundle.revoked_hits_stripped, 1)
        self.assertEqual(bundle.citations, ())

    def test_grounded_active_evidence_produces_verified_sentence_citations(self) -> None:
        good_hit = _make_hit(
            "GL-CARD-AF-2025-V2::C002",
            "GL-CARD-AF-2025-V2",
            "1.2 利伐沙班剂量调整：CrCl 15-49 mL/min 减量至 15mg qd；合并高出血风险每3个月复查肾功能。",
            bm25=5.1,
            dense=0.84,
            rel=0.92,
        )
        bundle = self.service.rerank_and_answer(
            query_text="利伐沙班 CrCl 15-49 mL/min 怎么减量 15mg qd",
            hits=(good_hit,),
            snapshot=self.snapshot,
            clinical_domain_signal=0.9,
        )
        self.assertFalse(bundle.abstained)
        self.assertEqual(bundle.decision_status, "ANSWERED_GROUNDED")
        self.assertEqual(len(bundle.citations), 1)
        cit = bundle.citations[0]
        self.assertTrue(cit.verified)
        self.assertEqual(cit.edition_id, "GL-CARD-AF-2025-V2")
        self.assertIn(cit.quoted_excerpt, good_hit.clause.raw_text)

    def test_insufficient_evidence_with_in_domain_query_abstains_cleanly(self) -> None:
        low_hit = _make_hit(
            "GL-CARD-AF-2025-V2::C003",
            "GL-CARD-AF-2025-V2",
            "1.3 急诊转复：血流动力学不稳定者立即同步直流电复律。",
            bm25=0.1,
            dense=0.10,
            rel=0.15,
        )
        bundle = self.service.rerank_and_answer(
            query_text="2型糖尿病患者妊娠期胰岛素泵基础率如何滴定",
            hits=(low_hit,),
            snapshot=self.snapshot,
            clinical_domain_signal=0.65,
        )
        self.assertTrue(bundle.abstained)
        self.assertEqual(bundle.decision_status, "ABSTAIN_INSUFFICIENT_EVIDENCE")
        self.assertEqual(bundle.citations, ())

    def test_predict_calibrated_confidence_and_ece_evaluator(self) -> None:
        p_hi = self.service.predict_calibrated_confidence(4.0)
        p_lo = self.service.predict_calibrated_confidence(-4.0)
        self.assertGreater(p_hi, 0.85)
        self.assertLess(p_lo, 0.15)
        ece_perfect = self.service.evaluate_ece([0.0, 1.0, 0.0, 1.0], [0, 1, 0, 1])
        self.assertAlmostEqual(ece_perfect, 0.0, places=9)


if __name__ == "__main__":
    unittest.main()
