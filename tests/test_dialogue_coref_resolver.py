"""Unit tests for M2 dialogue_coref_resolver."""

from __future__ import annotations

import unittest

from clinical_rag_guard.dialogue_coref_resolver import (
    CorefConfig,
    DialogueCorefResolverService,
    DialogueTurn,
)


class TestDialogueCorefResolver(unittest.TestCase):
    """Tests for multi-turn clinical coreference resolution, ellipsis carryover, and term expansion."""

    def setUp(self) -> None:
        self.service = DialogueCorefResolverService(
            CorefConfig(max_history_turns=6, max_expanded_terms=8)
        )

    def test_drug_and_patient_pronouns_resolve_to_prior_turn(self) -> None:
        turns = [
            DialogueTurn(1, "doctor", "患者78岁男性，非瓣膜性房颤，当前在用利伐沙班。"),
            DialogueTurn(2, "doctor", "如果他的CrCl降到38 mL/min，它应该怎么减量？"),
        ]
        resolved = self.service.resolve_dialogue("S-CARD-1", turns)
        self.assertIn("利伐沙班", resolved.rewritten_query)
        self.assertIn("非瓣膜性房颤", resolved.rewritten_query)
        self.assertNotIn("它", resolved.rewritten_query)
        self.assertGreaterEqual(len(resolved.coref_links), 2)
        self.assertIn("利伐沙班", resolved.extracted_drugs)

    def test_metformin_chinese_demonstrative_reference_resolution(self) -> None:
        turns = [
            DialogueTurn(1, "doctor", "2型糖尿病合并慢性肾脏病患者，目前口服二甲双胍。"),
            DialogueTurn(2, "doctor", "当eGFR降到28 mL/min/1.73m²时，该药还能继续用吗？优先加什么护肾药物？"),
        ]
        resolved = self.service.resolve_dialogue("S-ENDO-1", turns)
        self.assertIn("二甲双胍", resolved.rewritten_query)
        self.assertNotIn("该药", resolved.rewritten_query)
        self.assertIn("SGLT2i", resolved.expanded_terms)
        self.assertGreaterEqual(resolved.clinical_domain_signal, 0.7)

    def test_ellipsis_followup_carries_condition_and_drug_context(self) -> None:
        turns = [
            DialogueTurn(1, "doctor", "CAR-T回输后出现2级CRS，准备启用托珠单抗。"),
            DialogueTurn(2, "doctor", "上限是多少？若合并ICANS怎么办？"),
        ]
        resolved = self.service.resolve_dialogue("S-ONCO-1", turns)
        self.assertIn("托珠单抗", resolved.rewritten_query)
        self.assertIn("地塞米松", resolved.expanded_terms)
        link_mentions = {link.mention for link in resolved.coref_links}
        self.assertIn("<ellipsis_drug>", link_mentions)

    def test_non_clinical_ood_query_produces_zero_clinical_signal(self) -> None:
        turns = [
            DialogueTurn(1, "doctor", "医院地下车库月卡续费折扣和行政楼食堂周末麻辣烫开放时间是多少？"),
        ]
        resolved = self.service.resolve_dialogue("S-OOD-1", turns)
        self.assertEqual(resolved.clinical_domain_signal, 0.0)
        self.assertEqual(resolved.extracted_drugs, ())
        self.assertEqual(resolved.extracted_conditions, ())
        self.assertEqual(resolved.expanded_terms, ())

    def test_history_window_bound_drops_expired_older_turns(self) -> None:
        short_win = DialogueCorefResolverService(CorefConfig(max_history_turns=2, max_expanded_terms=4))
        turns = [
            DialogueTurn(1, "doctor", "患者既往服用华法林。"),
            DialogueTurn(2, "doctor", "现在改为脓毒性休克救治，启用去甲肾上腺素。"),
            DialogueTurn(3, "doctor", "该药目标MAP是多少？"),
        ]
        resolved = short_win.resolve_dialogue("S-WIN-1", turns)
        self.assertIn("去甲肾上腺素", resolved.rewritten_query)
        self.assertNotIn("华法林", resolved.extracted_drugs)

    def test_resolve_from_payload_and_compose_search_text(self) -> None:
        payload = {
            "session_id": "S-PAY-1",
            "turns": [
                {"turn_id": 1, "speaker": "doctor", "text": "患者确诊脓毒性休克。"},
                {"turn_id": 2, "speaker": "doctor", "text": "一线升压药怎么选？"},
            ],
        }
        resolved = self.service.resolve_from_payload(payload)
        composed = self.service.compose_search_text(resolved)
        self.assertIn("脓毒性休克", composed)
        self.assertIn("去甲肾上腺素", composed)
        entities = self.service.extract_clinical_entities("美罗培南治疗脓毒性休克")
        self.assertEqual(entities["drugs"], ["美罗培南"])
        self.assertEqual(entities["conditions"], ["脓毒性休克"])


if __name__ == "__main__":
    unittest.main()
