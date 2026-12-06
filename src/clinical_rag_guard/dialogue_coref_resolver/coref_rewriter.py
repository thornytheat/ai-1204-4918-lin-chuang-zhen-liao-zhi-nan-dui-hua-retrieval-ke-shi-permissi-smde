"""Clinical coreference resolver and domain-controlled query expander."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from clinical_rag_guard.dialogue_coref_resolver.contracts import (
    CorefConfig,
    CorefLink,
    DialogueTurn,
    ResolvedClinicalQuery,
)

DRUG_LEXICON: tuple[str, ...] = (
    "利伐沙班",
    "阿哌沙班",
    "达比加群",
    "华法林",
    "阿司匹林",
    "二甲双胍",
    "恩格列净",
    "达格列净",
    "托珠单抗",
    "地塞米松",
    "去甲肾上腺素",
    "美罗培南",
    "地尔硫䓬",
    "β受体阻滞剂",
    "SGLT2i",
    "GLP-1RA",
    "NOAC",
)

CONDITION_LEXICON: tuple[str, ...] = (
    "非瓣膜性房颤",
    "心房颤动",
    "房颤",
    "2型糖尿病",
    "慢性肾脏病",
    "乳酸酸中毒",
    "细胞因子释放综合征",
    "脓毒性休克",
    "血栓栓塞",
    "神经毒性",
    "CAR-T",
    "CRS",
    "ICANS",
    "ASCVD",
    "CKD",
)

CLINICAL_BIOMARKERS: tuple[str, ...] = (
    "CHA2DS2-VASc",
    "HAS-BLED",
    "CrCl",
    "eGFR",
    "HbA1c",
    "UACR",
    "INR",
    "MAP",
    "乳酸",
    "肾功能",
    "抗凝",
    "减量",
    "升压",
    "抗菌药物",
    "血培养",
    "剂量",
    "护肾",
    "禁用",
)

CLINICAL_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "利伐沙班": ("NOAC", "CrCl", "房颤抗凝"),
    "非瓣膜性房颤": ("CHA2DS2-VASc", "NOAC", "血栓栓塞"),
    "房颤": ("非瓣膜性房颤", "NOAC", "抗凝"),
    "阿司匹林": ("单药抗凝", "血栓栓塞"),
    "二甲双胍": ("eGFR", "乳酸酸中毒", "肾功能"),
    "2型糖尿病": ("SGLT2i", "HbA1c", "GLP-1RA"),
    "慢性肾脏病": ("eGFR", "SGLT2i", "UACR"),
    "护肾": ("SGLT2i", "恩格列净", "达格列净"),
    "CAR-T": ("CRS", "托珠单抗", "ICANS"),
    "CRS": ("托珠单抗", "低血压", "细胞因子释放综合征"),
    "ICANS": ("地塞米松", "神经毒性"),
    "脓毒性休克": ("去甲肾上腺素", "MAP", "广谱抗菌药物"),
    "美罗培南": ("碳青霉烯类", "抗菌药物"),
}

DRUG_PRONOUNS: tuple[str, ...] = ("该药", "这个药", "此药", "上述药物", "该方案", "它", "this drug", "it")
PATIENT_PRONOUNS: tuple[str, ...] = ("该患者", "这位患者", "病人", "他的", "她的", "他", "她")
ELLIPSIS_FOLLOWUP_RE = re.compile(r"(?:怎么减量|减量|还能继续用|能用吗|上限是多少|怎么办|怎么调整|如何处置)")


@dataclass(frozen=True)
class AntecedentRecord:
    """Tracked clinical entity mention from conversation history."""

    entity: str
    entity_type: str
    turn_id: int


def _normalize_query_text(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip()


def extract_turn_antecedents(turn: DialogueTurn) -> list[AntecedentRecord]:
    """Extract ordered drug and condition mentions, preferring longer specific clinical terms."""
    norm = _normalize_query_text(turn.text)
    lower = norm.lower()
    records: list[AntecedentRecord] = []
    matched_drugs: list[str] = []
    for drug in sorted(DRUG_LEXICON, key=len, reverse=True):
        d_low = drug.lower()
        if d_low in lower and not any(d_low in prev.lower() for prev in matched_drugs):
            matched_drugs.append(drug)
            records.append(AntecedentRecord(entity=drug, entity_type="drug", turn_id=turn.turn_id))
    matched_conds: list[str] = []
    for cond in sorted(CONDITION_LEXICON, key=len, reverse=True):
        c_low = cond.lower()
        if c_low in lower and not any(c_low in prev.lower() for prev in matched_conds):
            matched_conds.append(cond)
            records.append(AntecedentRecord(entity=cond, entity_type="condition", turn_id=turn.turn_id))
    return records


def _latest_antecedent(history_records: list[AntecedentRecord], entity_type: str) -> AntecedentRecord | None:
    for rec in reversed(history_records):
        if rec.entity_type == entity_type:
            return rec
    return None


def compute_clinical_domain_signal(text: str, drugs: tuple[str, ...], conditions: tuple[str, ...]) -> float:
    """Estimate clinical in-domain lexicon density in [0.0, 1.0]."""
    norm_lower = _normalize_query_text(text).lower()
    marker_hits = sum(1 for marker in CLINICAL_BIOMARKERS if marker.lower() in norm_lower)
    entity_hits = len(drugs) + len(conditions)
    raw_score = 0.28 * entity_hits + 0.14 * marker_hits
    return max(0.0, min(1.0, raw_score))


def rewrite_clinical_dialogue(
    session_id: str,
    turns: list[DialogueTurn],
    config: CorefConfig,
) -> ResolvedClinicalQuery:
    """Resolve multi-turn doctor coreferences and generate a standalone expanded query."""
    if not turns:
        return ResolvedClinicalQuery(
            session_id=session_id,
            raw_latest_turn="",
            rewritten_query="",
            clinical_domain_signal=0.0,
        )

    bounded_turns = turns[-config.max_history_turns :]
    history_turns = bounded_turns[:-1]
    latest_turn = bounded_turns[-1]

    history_records: list[AntecedentRecord] = []
    for turn in history_turns:
        history_records.extend(extract_turn_antecedents(turn))

    latest_records = extract_turn_antecedents(latest_turn)
    rewritten = _normalize_query_text(latest_turn.text)
    links: list[CorefLink] = []

    latest_drug = _latest_antecedent(history_records, "drug")
    latest_cond = _latest_antecedent(history_records, "condition")

    if latest_drug is not None:
        for pronoun in DRUG_PRONOUNS:
            if pronoun.isascii():
                pattern = re.compile(rf"\b{re.escape(pronoun)}\b", re.IGNORECASE)
                if pattern.search(rewritten):
                    rewritten = pattern.sub(latest_drug.entity, rewritten)
                    links.append(
                        CorefLink(
                            mention=pronoun,
                            resolved_entity=latest_drug.entity,
                            entity_type="drug",
                            source_turn_id=latest_drug.turn_id,
                        )
                    )
                    break
            elif pronoun in rewritten:
                rewritten = rewritten.replace(pronoun, latest_drug.entity)
                links.append(
                    CorefLink(
                        mention=pronoun,
                        resolved_entity=latest_drug.entity,
                        entity_type="drug",
                        source_turn_id=latest_drug.turn_id,
                    )
                )
                break

    if latest_cond is not None:
        for pronoun in PATIENT_PRONOUNS:
            if pronoun in rewritten:
                replacement = f"{latest_cond.entity}患者的" if pronoun.endswith("的") else f"{latest_cond.entity}患者"
                rewritten = rewritten.replace(pronoun, replacement, 1)
                links.append(
                    CorefLink(
                        mention=pronoun,
                        resolved_entity=latest_cond.entity,
                        entity_type="condition",
                        source_turn_id=latest_cond.turn_id,
                    )
                )
                break

    # Carry forward primary context if latest turn is a short elliptical follow-up
    context_prefixes: list[str] = []
    latest_drug_names = {rec.entity for rec in latest_records if rec.entity_type == "drug"}
    latest_cond_names = {rec.entity for rec in latest_records if rec.entity_type == "condition"}
    if latest_cond is not None and latest_cond.entity not in rewritten and not latest_cond_names:
        context_prefixes.append(latest_cond.entity)
        links.append(
            CorefLink(
                mention="<ellipsis_condition>",
                resolved_entity=latest_cond.entity,
                entity_type="condition",
                source_turn_id=latest_cond.turn_id,
            )
        )
    if (
        latest_drug is not None
        and latest_drug.entity not in rewritten
        and not latest_drug_names
        and ELLIPSIS_FOLLOWUP_RE.search(rewritten)
    ):
        context_prefixes.append(latest_drug.entity)
        links.append(
            CorefLink(
                mention="<ellipsis_drug>",
                resolved_entity=latest_drug.entity,
                entity_type="drug",
                source_turn_id=latest_drug.turn_id,
            )
        )

    if context_prefixes:
        rewritten = f"{' '.join(context_prefixes)}：{rewritten}"

    all_drugs: list[str] = []
    all_conditions: list[str] = []
    for rec in history_records + latest_records:
        if rec.entity_type == "drug" and rec.entity not in all_drugs:
            all_drugs.append(rec.entity)
        elif rec.entity_type == "condition" and rec.entity not in all_conditions:
            all_conditions.append(rec.entity)

    expanded: list[str] = []
    norm_lower = rewritten.lower()
    for trigger, additions in CLINICAL_EXPANSIONS.items():
        if trigger.lower() in norm_lower:
            for term in additions:
                if term.lower() not in norm_lower and term not in expanded:
                    expanded.append(term)
                    if len(expanded) >= config.max_expanded_terms:
                        break
        if len(expanded) >= config.max_expanded_terms:
            break

    signal = compute_clinical_domain_signal(
        rewritten + " " + " ".join(expanded),
        tuple(all_drugs),
        tuple(all_conditions),
    )

    return ResolvedClinicalQuery(
        session_id=session_id,
        raw_latest_turn=latest_turn.text,
        rewritten_query=rewritten,
        expanded_terms=tuple(expanded),
        coref_links=tuple(links),
        extracted_drugs=tuple(all_drugs),
        extracted_conditions=tuple(all_conditions),
        clinical_domain_signal=signal,
    )
