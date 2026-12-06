"""Unit tests for M1 guideline_clause_splitter (including  Unicode character offset alignment)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from clinical_rag_guard.guideline_clause_splitter import (
    GuidelineClauseSplitterService,
    SplitterConfig,
)


class TestGuidelineClauseSplitter(unittest.TestCase):
    """Tests for clinical clause splitting, dosage extraction, and  offset preservation."""

    def setUp(self) -> None:
        self.service = GuidelineClauseSplitterService(
            SplitterConfig(max_clause_chars=180, min_clause_chars=24, preserve_dosage_spans=True)
        )
        self.sample_dir = Path(__file__).resolve().parents[1] / "sample_data"

    def test_unicode_fullwidth_combining_emoji_offset_alignment(self) -> None:
        """Mixed CJK/English, fullwidth digits, combining marks, and emoji preserve exact raw [start, end)."""
        raw_text = (
            "⚠️ 紧急警示：β\u0301-受体阻滞剂起始剂量２．５ｍｇ／ｄ，"
            "联合ｅＧＦＲ＜３０ｍＬ／ｍｉｎ／１．７３ｍ²时禁用二甲双胍５００ｍｇ 💉（参见Naïve患者队列）。"
        )
        report = self.service.split_guideline_edition(
            edition_id="GL-UNICODE-GUARD_45",
            guideline_code="GL-UNICODE",
            department="ENDOCRINOLOGY",
            clearance_level="PUBLIC",
            raw_body=raw_text,
        )
        self.assertTrue(report.alignment_verified)
        self.assertGreaterEqual(len(report.clauses), 1)
        for clause in report.clauses:
            self.assertEqual(raw_text[clause.char_start : clause.char_end], clause.raw_text)
            for tok in clause.dosage_tokens:
                self.assertEqual(raw_text[tok.char_start : tok.char_end], tok.raw_text)
        extracted_raws = [t.raw_text for c in report.clauses for t in c.dosage_tokens]
        self.assertTrue(any("２．５ｍｇ／ｄ" in r for r in extracted_raws))
        self.assertTrue(any("５００ｍｇ" in r for r in extracted_raws))

    def test_section_numbered_guideline_splits_preserve_section_tags(self) -> None:
        raw_body = (
            "1.1 非瓣膜性房颤抗凝推荐：CHA2DS2-VASc评分男性≥2分优先选择NOAC。\n"
            "1.2 利伐沙班剂量调整：CrCl 15-49 mL/min 减量至 15mg qd。\n"
            "1.3 急诊转复：血流动力学不稳定者立即同步直流电复律。"
        )
        report = self.service.split_guideline_edition(
            edition_id="GL-CARD-AF-2025-V2",
            guideline_code="GL-CARD-AF",
            department="CARDIOLOGY",
            clearance_level="DEPT_INTERNAL",
            raw_body=raw_body,
        )
        self.assertTrue(report.alignment_verified)
        tags = [c.section_tag for c in report.clauses]
        self.assertEqual(tags, ["1.1", "1.2", "1.3"])
        for clause in report.clauses:
            self.assertEqual(raw_body[clause.char_start : clause.char_end], clause.raw_text)

    def test_dosage_span_is_never_split_across_clause_boundary(self) -> None:
        narrow = GuidelineClauseSplitterService(
            SplitterConfig(max_clause_chars=70, min_clause_chars=20, preserve_dosage_spans=True)
        )
        raw_body = (
            "1.1 重症脓毒性休克患者早期抗菌药物与液体复苏管理规范提示在完成采样后"
            "立即静脉输注美罗培南 1g iv q8h 联合平衡晶体液 30 mL/kg 动态监测乳酸清除率。"
        )
        report = narrow.split_guideline_edition(
            edition_id="GL-ICU-SPLIT",
            guideline_code="GL-ICU-SEPSIS",
            department="ICU",
            clearance_level="CONTROLLED_DRUG",
            raw_body=raw_body,
        )
        self.assertTrue(report.alignment_verified)
        self.assertGreaterEqual(len(report.clauses), 2)
        combined_tokens = [tok.normalized_value.lower() for c in report.clauses for tok in c.dosage_tokens]
        self.assertTrue(any("1g iv q8h" in val for val in combined_tokens))
        self.assertTrue(any("30 ml/kg" in val for val in combined_tokens))

    def test_empty_body_returns_warning_without_crashing(self) -> None:
        report = self.service.split_guideline_edition(
            edition_id="GL-EMPTY",
            guideline_code="GL-EMPTY",
            department="GENERAL",
            clearance_level="PUBLIC",
            raw_body="   \n\t  ",
        )
        self.assertTrue(report.alignment_verified)
        self.assertEqual(len(report.clauses), 0)
        self.assertIn("EMPTY_GUIDELINE_BODY", report.warnings)

    def test_sample_corpus_all_editions_align_verbatim(self) -> None:
        corpus = json.loads((self.sample_dir / "guideline_editions_corpus.json").read_text(encoding="utf-8"))
        reports = self.service.split_corpus(corpus["editions"])
        self.assertEqual(len(reports), len(corpus["editions"]))
        for ed in corpus["editions"]:
            rep = reports[ed["edition_id"]]
            self.assertTrue(rep.alignment_verified)
            self.assertGreaterEqual(len(rep.clauses), 1)
            for clause in rep.clauses:
                self.assertEqual(ed["body"][clause.char_start : clause.char_end], clause.raw_text)

    def test_preview_normalized_alignment_reports_consistent_lengths(self) -> None:
        raw = "HbA1c≥７．０％ 且 eGFR<30 mL/min/1.73m²"
        preview = self.service.preview_normalized_alignment(raw)
        self.assertEqual(preview["raw_length"], len(raw))
        self.assertEqual(preview["normalized_length"], preview["span_count"])
        self.assertIn("7.0%", preview["normalized_text"])
        self.assertIn("1.73m2", preview["normalized_text"])


if __name__ == "__main__":
    unittest.main()
