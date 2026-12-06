"""Cross-paragraph reranker with temperature calibration (ECE reduction), OOD abstention, and citation verification."""

from __future__ import annotations

import math
import re
import unicodedata

from clinical_rag_guard.clinical_hybrid_search.contracts import RetrievedClauseHit
from clinical_rag_guard.edition_revocation_hub.contracts import ActiveEditionSnapshot
from clinical_rag_guard.evidence_cross_reranker.contracts import (
    CalibrationMetrics,
    RerankedAnswerBundle,
    RerankedEvidenceItem,
    RerankerConfig,
    SentenceCitation,
)

ASCII_TERM_RE = re.compile(r"[a-z0-9]+(?:[-./][a-z0-9]+)*", re.IGNORECASE)
CJK_CHUNK_RE = re.compile(r"[\u4e00-\u9fff]+")


def safe_sigmoid(z: float) -> float:
    """Overflow-safe logistic sigmoid."""
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def calibrated_probability(raw_logit: float, *, temperature: float, shift: float = 0.0) -> float:
    """Map raw reranker logit to temperature-calibrated probability."""
    temp = max(0.05, float(temperature))
    return safe_sigmoid((raw_logit - shift) / temp)


def compute_binary_nll(probs: list[float], labels: list[int]) -> float:
    """Compute mean binary negative log-likelihood."""
    if not probs:
        return 0.0
    eps = 1e-12
    total = 0.0
    for p, y in zip(probs, labels):
        pc = max(eps, min(1.0 - eps, p))
        total += -(y * math.log(pc) + (1 - y) * math.log(1.0 - pc))
    return total / len(probs)


def compute_expected_calibration_error(
    probs: list[float],
    labels: list[int],
    *,
    num_bins: int = 10,
) -> float:
    """Compute binned Expected Calibration Error (ECE) over [0, 1]."""
    if not probs:
        return 0.0
    n = len(probs)
    ece = 0.0
    for bin_idx in range(num_bins):
        lo = bin_idx / num_bins
        hi = (bin_idx + 1) / num_bins
        members = [
            (p, y)
            for p, y in zip(probs, labels)
            if (lo <= p <= hi if bin_idx == num_bins - 1 else lo <= p < hi)
        ]
        if not members:
            continue
        avg_conf = sum(p for p, _ in members) / len(members)
        avg_acc = sum(y for _, y in members) / len(members)
        ece += (len(members) / n) * abs(avg_acc - avg_conf)
    return ece


def fit_temperature_scaler(logits: list[float], labels: list[int]) -> CalibrationMetrics:
    """Fit post-hoc temperature T > 0 minimizing validation NLL and measure ECE reduction."""
    if not logits or len(logits) != len(labels):
        return CalibrationMetrics(
            fitted_temperature=1.0,
            uncalibrated_ece=0.0,
            calibrated_ece=0.0,
            uncalibrated_nll=0.0,
            calibrated_nll=0.0,
            sample_count=0,
        )

    uncal_probs = [safe_sigmoid(x) for x in logits]
    uncal_nll = compute_binary_nll(uncal_probs, labels)
    uncal_ece = compute_expected_calibration_error(uncal_probs, labels)

    # Deterministic coarse-to-fine search over T in [0.25, 8.0]
    best_t = 1.0
    best_nll = uncal_nll
    for step in range(25, 801, 5):
        cand_t = step / 100.0
        probs = [safe_sigmoid(x / cand_t) for x in logits]
        nll = compute_binary_nll(probs, labels)
        if nll < best_nll:
            best_nll = nll
            best_t = cand_t

    lo_t = max(0.15, best_t - 0.08)
    hi_t = best_t + 0.08
    for idx in range(161):
        cand_t = lo_t + (hi_t - lo_t) * (idx / 160.0)
        probs = [safe_sigmoid(x / cand_t) for x in logits]
        nll = compute_binary_nll(probs, labels)
        if nll < best_nll:
            best_nll = nll
            best_t = cand_t

    cal_probs = [safe_sigmoid(x / best_t) for x in logits]
    cal_ece = compute_expected_calibration_error(cal_probs, labels)
    return CalibrationMetrics(
        fitted_temperature=best_t,
        uncalibrated_ece=uncal_ece,
        calibrated_ece=cal_ece,
        uncalibrated_nll=uncal_nll,
        calibrated_nll=best_nll,
        sample_count=len(logits),
    )


def _extract_grounding_terms(text: str) -> set[str]:
    norm = unicodedata.normalize("NFKC", text).lower()
    terms: set[str] = set()
    for match in ASCII_TERM_RE.finditer(norm):
        tok = match.group(0)
        if len(tok) >= 2:
            terms.add(tok)
    for match in CJK_CHUNK_RE.finditer(norm):
        run = match.group(0)
        if len(run) >= 2:
            for idx in range(len(run) - 1):
                terms.add(run[idx : idx + 2])
    return terms


def score_cross_evidence_hit(
    query_text: str,
    hit: RetrievedClauseHit,
    *,
    temperature: float,
    logit_shift: float,
) -> RerankedEvidenceItem:
    """Compute cross-attention style lexical+dense+dosage overlap logit and calibrated confidence."""
    q_terms = _extract_grounding_terms(query_text)
    c_terms = _extract_grounding_terms(hit.clause.normalized_text)
    overlap = len(q_terms & c_terms)
    grounding_ratio = overlap / max(1, len(q_terms)) if q_terms else 0.0

    dosage_bonus = 0.0
    q_norm_lower = unicodedata.normalize("NFKC", query_text).lower()
    for tok in hit.clause.dosage_tokens:
        if tok.normalized_value.lower() in q_norm_lower:
            dosage_bonus += 0.45
    dosage_bonus = min(1.35, dosage_bonus)

    bm25_term = math.log1p(max(0.0, hit.bm25_score))
    dense_term = max(0.0, hit.dense_cosine)
    raw_logit = (
        -2.25
        + 4.10 * grounding_ratio
        + 1.35 * bm25_term
        + 2.15 * dense_term
        + 1.10 * hit.normalized_relevance
        + dosage_bonus
    )
    uncal = safe_sigmoid(raw_logit)
    cal = calibrated_probability(raw_logit, temperature=temperature, shift=logit_shift)
    return RerankedEvidenceItem(
        clause_id=hit.clause.clause_id,
        edition_id=hit.clause.edition_id,
        guideline_code=hit.clause.guideline_code,
        department=hit.clause.department,
        section_tag=hit.clause.section_tag,
        char_start=hit.clause.char_start,
        char_end=hit.clause.char_end,
        raw_text=hit.clause.raw_text,
        raw_logit=raw_logit,
        uncalibrated_prob=uncal,
        calibrated_prob=cal,
        lexical_grounding_ratio=grounding_ratio,
        dense_cosine=hit.dense_cosine,
    )


def verify_sentence_citation(
    citation: SentenceCitation,
    clause_raw_text: str,
    active_edition_ids: set[str],
) -> bool:
    """Confirm sentence citation verbatim excerpt and active non-revoked edition membership."""
    if citation.edition_id not in active_edition_ids:
        return False
    if not citation.quoted_excerpt or citation.quoted_excerpt not in clause_raw_text:
        return False
    if citation.char_end <= citation.char_start:
        return False
    return True


def rerank_and_ground_answer(
    *,
    query_text: str,
    hits: tuple[RetrievedClauseHit, ...],
    snapshot: ActiveEditionSnapshot,
    clinical_domain_signal: float,
    temperature: float,
    config: RerankerConfig,
) -> RerankedAnswerBundle:
    """Rerank authorized active evidence, reject OOD/low-confidence queries, and verify citations."""
    active_set = set(snapshot.active_edition_ids)
    revoked_set = set(snapshot.revoked_edition_ids)

    safe_hits: list[RetrievedClauseHit] = []
    revoked_stripped = 0
    for hit in hits:
        if hit.clause.edition_id in revoked_set or hit.clause.edition_id not in active_set:
            revoked_stripped += 1
            continue
        safe_hits.append(hit)

    if not safe_hits:
        ood_dist = max(0.0, min(1.0, 1.0 - 0.55 * clinical_domain_signal))
        abstain_status = "ABSTAIN_OOD" if ood_dist >= config.ood_distance_threshold else "ABSTAIN_NO_AUTHORIZED_EVIDENCE"
        reason = (
            "Query is out-of-distribution for clinical guideline corpus"
            if abstain_status == "ABSTAIN_OOD"
            else "No active and ACL-authorized guideline clauses available for this query"
        )
        return RerankedAnswerBundle(
            decision_status=abstain_status,
            abstained=True,
            abstain_reason=reason,
            answer_text="当前无满足科室权限且在有效修订期内的临床指南证据，系统拒答。",
            calibrated_confidence=0.0,
            ood_distance=ood_dist,
            temperature_used=temperature,
            revoked_hits_stripped=revoked_stripped,
            citations=(),
            ranked_evidence=(),
        )

    reranked = [
        score_cross_evidence_hit(
            query_text,
            hit,
            temperature=temperature,
            logit_shift=config.logit_shift,
        )
        for hit in safe_hits
    ]
    reranked.sort(key=lambda item: (-item.calibrated_prob, -item.raw_logit, item.clause_id))
    best = reranked[0]

    # Compute combined OOD distance from clinical domain lexicon density and best clause grounding
    in_domain_strength = 0.50 * clinical_domain_signal + 0.50 * min(1.0, best.lexical_grounding_ratio * 2.6 + max(0.0, best.dense_cosine) * 0.45)
    ood_distance = max(0.0, min(1.0, 1.0 - in_domain_strength))

    if ood_distance >= config.ood_distance_threshold:
        return RerankedAnswerBundle(
            decision_status="ABSTAIN_OOD",
            abstained=True,
            abstain_reason=(
                f"OOD distance {ood_distance:.3f} reached threshold {config.ood_distance_threshold:.3f}; "
                "refusing non-clinical or unsupported specialty inquiry"
            ),
            answer_text="该问题超出当前有效临床指南覆盖范围（OOD拒识），系统拒绝作答。",
            calibrated_confidence=best.calibrated_prob,
            ood_distance=ood_distance,
            temperature_used=temperature,
            revoked_hits_stripped=revoked_stripped,
            citations=(),
            ranked_evidence=tuple(reranked),
        )

    if (
        best.calibrated_prob < config.abstain_confidence_threshold
        or best.lexical_grounding_ratio < config.min_lexical_grounding_ratio
    ):
        return RerankedAnswerBundle(
            decision_status="ABSTAIN_INSUFFICIENT_EVIDENCE",
            abstained=True,
            abstain_reason=(
                f"Calibrated confidence {best.calibrated_prob:.3f} or lexical grounding "
                f"{best.lexical_grounding_ratio:.3f} below safety threshold"
            ),
            answer_text="已检索到的授权有效指南条文证据充分度不足，系统拒答以避免临床误导。",
            calibrated_confidence=best.calibrated_prob,
            ood_distance=ood_distance,
            temperature_used=temperature,
            revoked_hits_stripped=revoked_stripped,
            citations=(),
            ranked_evidence=tuple(reranked),
        )

    selected = [
        item
        for item in reranked
        if item.calibrated_prob >= config.abstain_confidence_threshold * 0.85
        and item.lexical_grounding_ratio >= config.min_lexical_grounding_ratio * 0.6
    ][: config.max_citations_per_answer]
    if not selected:
        selected = [best]

    citations: list[SentenceCitation] = []
    answer_sentences: list[str] = []
    for idx, item in enumerate(selected, 1):
        excerpt = item.raw_text.strip()
        if len(excerpt) > 140:
            excerpt = excerpt[:140]
        sentence = f"[{idx}] 依据有效指南 {item.edition_id} 第{item.section_tag}条：{excerpt}"
        citation = SentenceCitation(
            sentence_index=idx,
            sentence_text=sentence,
            clause_id=item.clause_id,
            edition_id=item.edition_id,
            section_tag=item.section_tag,
            char_start=item.char_start,
            char_end=item.char_end,
            quoted_excerpt=excerpt,
            verified=False,
        )
        is_valid = verify_sentence_citation(citation, item.raw_text, active_set)
        if is_valid:
            citations.append(
                SentenceCitation(
                    sentence_index=citation.sentence_index,
                    sentence_text=citation.sentence_text,
                    clause_id=citation.clause_id,
                    edition_id=citation.edition_id,
                    section_tag=citation.section_tag,
                    char_start=citation.char_start,
                    char_end=citation.char_end,
                    quoted_excerpt=citation.quoted_excerpt,
                    verified=True,
                )
            )
            answer_sentences.append(sentence)

    if not citations:
        return RerankedAnswerBundle(
            decision_status="ABSTAIN_CITATION_VERIFICATION_FAILED",
            abstained=True,
            abstain_reason="No sentence citation passed verbatim offset and active-edition verification",
            answer_text="逐句引用核验未通过，系统拒答。",
            calibrated_confidence=best.calibrated_prob,
            ood_distance=ood_distance,
            temperature_used=temperature,
            revoked_hits_stripped=revoked_stripped,
            citations=(),
            ranked_evidence=tuple(reranked),
        )

    return RerankedAnswerBundle(
        decision_status="ANSWERED_GROUNDED",
        abstained=False,
        abstain_reason="",
        answer_text="\n".join(answer_sentences),
        calibrated_confidence=best.calibrated_prob,
        ood_distance=ood_distance,
        temperature_used=temperature,
        revoked_hits_stripped=revoked_stripped,
        citations=tuple(citations),
        ranked_evidence=tuple(reranked),
    )
