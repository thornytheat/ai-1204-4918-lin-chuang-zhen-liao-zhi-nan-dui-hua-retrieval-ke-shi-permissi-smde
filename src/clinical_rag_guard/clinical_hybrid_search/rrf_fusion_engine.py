"""BM25 + dense semantic projection, RRF+IPS rank fusion, and LogSumExp normalization."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter

from clinical_rag_guard.clinical_hybrid_search.contracts import (
    HybridSearchConfig,
    RetrievedClauseHit,
)
from clinical_rag_guard.guideline_clause_splitter.contracts import ClauseSpan

ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-./][a-z0-9]+)*", re.IGNORECASE)
CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")

CLINICAL_CONCEPT_CLUSTERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("anticoag", ("房颤", "抗凝", "血栓", "利伐沙班", "阿哌沙班", "达比加群", "华法林", "阿司匹林", "noac", "cha2ds2", "inr", "crcl")),
    ("diabetes_renal", ("糖尿病", "二甲双胍", "恩格列净", "达格列净", "护肾", "肾脏病", "乳酸", "egfr", "hba1c", "sglt2i", "glp-1ra", "uacr", "ckd")),
    ("cart_toxicity", ("托珠单抗", "地塞米松", "细胞因子", "神经毒性", "脑水肿", "car-t", "crs", "icans", "低血压", "低氧")),
    ("sepsis_icu", ("脓毒", "休克", "去甲肾上腺素", "升压", "抗菌药物", "美罗培南", "血培养", "晶体液", "乳酸清除", "map")),
    ("dosage_safety", ("减量", "禁用", "禁止", "上限", "随餐", "剂量", "复查", "监测", "出血", "has-bled")),
)


def tokenize_clinical_text(text: str) -> list[str]:
    """Tokenize mixed Chinese/English clinical text into ASCII terms plus CJK bigrams/unigrams."""
    norm = unicodedata.normalize("NFKC", text).lower()
    tokens: list[str] = []
    for match in ASCII_TOKEN_RE.finditer(norm):
        tok = match.group(0)
        if len(tok) >= 2 or tok.isdigit():
            tokens.append(tok)
    for run_match in CJK_RUN_RE.finditer(norm):
        run = run_match.group(0)
        if len(run) == 1:
            tokens.append(run)
        else:
            for idx in range(len(run) - 1):
                tokens.append(run[idx : idx + 2])
            if len(run) >= 3:
                for idx in range(len(run) - 2):
                    tokens.append(run[idx : idx + 3])
    return tokens


def compute_bm25_scores(
    query_tokens: list[str],
    clauses: list[ClauseSpan],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> tuple[dict[str, float], dict[str, tuple[str, ...]]]:
    """Compute Okapi BM25 scores strictly over the pre-filtered authorized/active candidate pool."""
    if not clauses or not query_tokens:
        return {c.clause_id: 0.0 for c in clauses}, {c.clause_id: () for c in clauses}

    doc_tokens: dict[str, list[str]] = {}
    doc_freq: Counter[str] = Counter()
    total_len = 0
    for clause in clauses:
        toks = tokenize_clinical_text(clause.normalized_text)
        doc_tokens[clause.clause_id] = toks
        total_len += len(toks)
        for unique_tok in set(toks):
            doc_freq[unique_tok] += 1

    num_docs = len(clauses)
    avgdl = max(1.0, total_len / num_docs)
    unique_query = list(dict.fromkeys(query_tokens))

    scores: dict[str, float] = {}
    matched_map: dict[str, tuple[str, ...]] = {}
    for clause in clauses:
        toks = doc_tokens[clause.clause_id]
        tf_map = Counter(toks)
        dl = len(toks)
        score = 0.0
        matched: list[str] = []
        for qt in unique_query:
            tf = tf_map.get(qt, 0)
            if tf <= 0:
                continue
            matched.append(qt)
            df = doc_freq.get(qt, 0)
            idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * (tf * (k1 + 1.0)) / max(1e-12, denom)
        scores[clause.clause_id] = score
        matched_map[clause.clause_id] = tuple(matched[:10])
    return scores, matched_map


def encode_clinical_dense_vector(text: str, dim: int = 64) -> list[float]:
    """Deterministic L2-normalized dense semantic vector combining clinical concept clusters and signed hashing."""
    vec = [0.0] * dim
    norm = unicodedata.normalize("NFKC", text).lower()
    tokens = tokenize_clinical_text(norm)

    for cluster_idx, (cluster_name, keywords) in enumerate(CLINICAL_CONCEPT_CLUSTERS):
        hits = sum(1 for kw in keywords if kw in norm)
        if hits > 0:
            slot_a = (cluster_idx * 3) % dim
            slot_b = (cluster_idx * 3 + 1) % dim
            weight = 1.6 * math.log1p(hits)
            vec[slot_a] += weight
            vec[slot_b] += weight * 0.5
            cluster_hash = hashlib.sha256(cluster_name.encode("utf-8")).digest()
            vec[cluster_hash[0] % dim] += weight * 0.4

    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx_primary = digest[0] % dim
        idx_secondary = digest[1] % dim
        sign_primary = 1.0 if (digest[2] & 1) == 0 else -1.0
        sign_secondary = 1.0 if (digest[3] & 1) == 0 else -1.0
        vec[idx_primary] += sign_primary * 0.85
        vec[idx_secondary] += sign_secondary * 0.35

    norm_sq = sum(v * v for v in vec)
    if norm_sq <= 1e-18:
        return vec
    inv_norm = 1.0 / math.sqrt(norm_sq)
    return [v * inv_norm for v in vec]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute bounded cosine similarity in [-1.0, 1.0]."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    return max(-1.0, min(1.0, dot))


def compute_dense_scores(query_text: str, clauses: list[ClauseSpan], *, dim: int = 64) -> dict[str, float]:
    """Compute dense semantic cosine scores for all pre-filtered candidate clauses."""
    q_vec = encode_clinical_dense_vector(query_text, dim=dim)
    return {
        clause.clause_id: cosine_similarity(q_vec, encode_clinical_dense_vector(clause.normalized_text, dim=dim))
        for clause in clauses
    }


def stable_logsumexp(logits: list[float]) -> float:
    """Compute numerically stable LogSumExp(logits) resilient to ±500 extreme inputs."""
    if not logits:
        return float("-inf")
    max_val = max(logits)
    if math.isinf(max_val):
        return max_val
    acc = sum(math.exp(x - max_val) for x in logits)
    return max_val + math.log(acc)


def stable_softmax_normalize(logits: list[float]) -> list[float]:
    """Compute overflow/underflow-safe Softmax probabilities via shifted LogSumExp."""
    if not logits:
        return []
    lse = stable_logsumexp(logits)
    probs = [math.exp(x - lse) for x in logits]
    total = sum(probs)
    if total <= 0.0 or not math.isfinite(total):
        return [1.0 / len(logits)] * len(logits)
    return [p / total for p in probs]


def compute_ips_exposure_weight(
    historical_exposure_rank: int,
    *,
    decay_alpha: float = 0.65,
    min_propensity: float = 0.15,
) -> float:
    """Compute bounded Inverse Propensity Scoring weight to counter historical position bias."""
    rank = max(1, int(historical_exposure_rank))
    propensity = max(min_propensity, 1.0 / (rank ** decay_alpha))
    return min(2.0, (1.0 / propensity) ** 0.35)


def rank_channel_scores(scores: dict[str, float]) -> dict[str, int]:
    """Convert raw channel scores to strict 1-based ranks invariant to positive scalar scaling."""
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return {cid: rank for rank, (cid, _) in enumerate(ordered, 1)}


def fuse_rrf_with_ips(
    clauses: list[ClauseSpan],
    bm25_scores: dict[str, float],
    dense_scores: dict[str, float],
    matched_terms_map: dict[str, tuple[str, ...]],
    config: HybridSearchConfig,
) -> tuple[RetrievedClauseHit, ...]:
    """Fuse heterogeneous BM25 and dense channels via scale-invariant RRF + IPS + LogSumExp."""
    if not clauses:
        return ()

    lex_ranks = rank_channel_scores(bm25_scores)
    dense_ranks = rank_channel_scores(dense_scores)

    scored_rows: list[tuple[ClauseSpan, float, float, int, int, float, float, float]] = []
    for clause in clauses:
        cid = clause.clause_id
        bm25_val = bm25_scores.get(cid, 0.0)
        dense_val = dense_scores.get(cid, 0.0)
        l_rank = lex_ranks[cid]
        d_rank = dense_ranks[cid]
        rrf_raw = (
            config.lexical_weight / (config.rrf_k + l_rank)
            + config.dense_weight / (config.rrf_k + d_rank)
        )
        ips_w = compute_ips_exposure_weight(
            clause.historical_exposure_rank,
            decay_alpha=config.ips_decay_alpha,
            min_propensity=config.ips_min_propensity,
        )
        # Apply IPS debiasing only to clauses with non-trivial query match so irrelevant tail clauses stay below
        relevance_gate = 1.0 if (bm25_val > 0.0 or dense_val > 0.12) else 0.5
        fused = rrf_raw * (1.0 + 0.12 * (ips_w - 1.0) * relevance_gate)
        scored_rows.append((clause, bm25_val, dense_val, l_rank, d_rank, rrf_raw, ips_w, fused))

    scored_rows.sort(key=lambda row: (-row[7], row[0].clause_id))
    top_rows = scored_rows[: config.top_k]

    # Temperature-scaled LogSumExp normalization over top fused scores
    logits = [row[7] * 60.0 for row in top_rows]
    norm_probs = stable_softmax_normalize(logits)

    hits: list[RetrievedClauseHit] = []
    for row, prob in zip(top_rows, norm_probs):
        clause, bm25_val, dense_val, l_rank, d_rank, rrf_raw, ips_w, fused = row
        hits.append(
            RetrievedClauseHit(
                clause=clause,
                bm25_score=bm25_val,
                dense_cosine=dense_val,
                lexical_rank=l_rank,
                dense_rank=d_rank,
                rrf_raw_score=rrf_raw,
                ips_weight=ips_w,
                fused_score=fused,
                normalized_relevance=prob,
                matched_terms=matched_terms_map.get(clause.clause_id, ()),
            )
        )
    return tuple(hits)
