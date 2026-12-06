"""Public service facade for M4 ACL-prefiltered hybrid search with digest-invalidated caching."""

from __future__ import annotations

from typing import Any

from clinical_rag_guard.clinical_hybrid_search.contracts import (
    HybridSearchConfig,
    HybridSearchResponse,
    RetrievedClauseHit,
    SuppressedCandidate,
)
from clinical_rag_guard.clinical_hybrid_search.rrf_fusion_engine import (
    compute_bm25_scores,
    compute_dense_scores,
    fuse_rrf_with_ips,
    stable_logsumexp,
    stable_softmax_normalize,
    tokenize_clinical_text,
)
from clinical_rag_guard.core.guideline_wal_db import canonical_sha256
from clinical_rag_guard.dept_acl_prefilter.contracts import AclResourceDescriptor, DoctorIdentity
from clinical_rag_guard.dept_acl_prefilter.service import DeptAclPrefilterService
from clinical_rag_guard.edition_revocation_hub.service import EditionRevocationHubService
from clinical_rag_guard.guideline_clause_splitter.contracts import ClauseSpan


class ClinicalHybridSearchService:
    """Executes ACL + active-edition pre-filtering before BM25+dense RRF fusion and digest-keyed caching."""

    def __init__(
        self,
        acl_service: DeptAclPrefilterService,
        edition_hub: EditionRevocationHubService,
        config: HybridSearchConfig | None = None,
    ) -> None:
        self._acl_service = acl_service
        self._edition_hub = edition_hub
        self._config = config or HybridSearchConfig()
        self._clauses: list[ClauseSpan] = []
        self._cache: dict[str, HybridSearchResponse] = {}
        self._last_state_pair: tuple[str, str, str] | None = None
        self._cache_hits_total = 0
        self._cache_invalidations_total = 0

    @property
    def config(self) -> HybridSearchConfig:
        return self._config

    def update_config(self, new_config: HybridSearchConfig) -> str:
        """Update retrieval hyperparameters and return new config_digest (triggers  cache invalidation)."""
        self._config = new_config
        return self.config_digest()

    def config_digest(self) -> str:
        """Compute deterministic SHA-256 digest of current retrieval hyperparameters."""
        return canonical_sha256(self._config.to_dict())

    def index_clauses(self, clauses: list[ClauseSpan]) -> int:
        """Replace indexed guideline clauses and invalidate stale cache entries."""
        self._clauses = list(clauses)
        if self._cache:
            self._cache.clear()
            self._cache_invalidations_total += 1
        return len(self._clauses)

    def cache_stats(self) -> dict[str, int]:
        """Return cache utilization and invalidation telemetry."""
        return {
            "entries": len(self._cache),
            "cache_hits_total": self._cache_hits_total,
            "cache_invalidations_total": self._cache_invalidations_total,
        }

    def search(
        self,
        *,
        doctor: DoctorIdentity,
        query_text: str,
        query_timestamp: str,
        bm25_scale_override: float = 1.0,
    ) -> HybridSearchResponse:
        """Run pre-filtered hybrid search; cache automatically invalidates on edition/ACL/config digest shift."""
        snapshot = self._edition_hub.snapshot_at(query_timestamp)
        acl_digest = self._acl_service.compute_acl_digest()
        cfg_digest = self.config_digest()

        current_state_pair = (snapshot.edition_digest, acl_digest, cfg_digest)
        if self._last_state_pair is not None and self._last_state_pair != current_state_pair:
            if self._cache:
                self._cache.clear()
                self._cache_invalidations_total += 1
        self._last_state_pair = current_state_pair

        stage_key = self._edition_hub.compute_cache_key(
            acl_digest=acl_digest,
            config_digest=cfg_digest,
            scope_payload={
                "doctor": doctor.to_dict(),
                "query_text": query_text,
                "query_timestamp": query_timestamp,
                "bm25_scale_override": bm25_scale_override,
            },
        )
        cached = self._cache.get(stage_key.cache_key)
        if cached is not None:
            self._cache_hits_total += 1
            return HybridSearchResponse(
                query_text=cached.query_text,
                doctor_id=cached.doctor_id,
                query_timestamp=cached.query_timestamp,
                acl_digest=cached.acl_digest,
                edition_digest=cached.edition_digest,
                config_digest=cached.config_digest,
                cache_key=cached.cache_key,
                cache_hit=True,
                eligible_pool_size=cached.eligible_pool_size,
                hits=cached.hits,
                suppressed=cached.suppressed,
            )

        active_set = set(snapshot.active_edition_ids)
        revoked_set = set(snapshot.revoked_edition_ids)
        quarantined_set = set(snapshot.quarantined_edition_ids)
        suppressed: list[SuppressedCandidate] = []
        active_clauses: list[ClauseSpan] = []

        # Step 1: Hard revocation & effective-window pre-filter BEFORE any scoring.
        # Quarantined editions are held by the version-governance isolation regardless of
        # ACL clearance: even content a doctor is authorized for never enters the pool.
        for clause in self._clauses:
            if clause.edition_id in active_set:
                active_clauses.append(clause)
            elif clause.edition_id in quarantined_set:
                reason = "EDITION_QUARANTINED_PREFILTER"
                suppressed.append(
                    SuppressedCandidate(
                        clause_id=clause.clause_id,
                        edition_id=clause.edition_id,
                        suppression_stage="EDITION_REVOCATION_PREFILTER",
                        reason_code=reason,
                        detail=f"Edition {clause.edition_id} is quarantined and excluded from official Q&A",
                    )
                )
            else:
                reason = "EDITION_REVOKED_PREFILTER" if clause.edition_id in revoked_set else "EDITION_OUT_OF_WINDOW"
                suppressed.append(
                    SuppressedCandidate(
                        clause_id=clause.clause_id,
                        edition_id=clause.edition_id,
                        suppression_stage="EDITION_REVOCATION_PREFILTER",
                        reason_code=reason,
                        detail=f"Edition {clause.edition_id} is not active at {query_timestamp}",
                    )
                )

        # Step 2: Hard department/rank/clearance ACL pre-filter BEFORE any scoring
        descriptors = [
            AclResourceDescriptor(
                resource_id=c.clause_id,
                edition_id=c.edition_id,
                department=c.department,
                clearance_level=c.clearance_level,
            )
            for c in active_clauses
        ]
        acl_result = self._acl_service.prefilter_resources(doctor, descriptors)
        allowed_id_set = set(acl_result.allowed_resource_ids)
        for denied in acl_result.denied_decisions:
            suppressed.append(
                SuppressedCandidate(
                    clause_id=denied.resource_id,
                    edition_id=denied.edition_id,
                    suppression_stage="DEPT_ACL_PREFILTER",
                    reason_code=denied.reason_code,
                    detail=f"Denied by rule {denied.winning_rule_id}",
                )
            )

        eligible_clauses = [c for c in active_clauses if c.clause_id in allowed_id_set]

        # Step 3: Dual-channel scoring strictly on eligible pool
        q_tokens = tokenize_clinical_text(query_text)
        bm25_scores, matched_map = compute_bm25_scores(
            q_tokens,
            eligible_clauses,
            k1=self._config.bm25_k1,
            b=self._config.bm25_b,
        )
        if bm25_scale_override != 1.0:
            bm25_scores = {cid: val * bm25_scale_override for cid, val in bm25_scores.items()}

        dense_scores = compute_dense_scores(query_text, eligible_clauses, dim=self._config.dense_dim)
        hits: tuple[RetrievedClauseHit, ...] = fuse_rrf_with_ips(
            eligible_clauses,
            bm25_scores,
            dense_scores,
            matched_map,
            self._config,
        )

        response = HybridSearchResponse(
            query_text=query_text,
            doctor_id=doctor.doctor_id,
            query_timestamp=query_timestamp,
            acl_digest=acl_digest,
            edition_digest=snapshot.edition_digest,
            config_digest=cfg_digest,
            cache_key=stage_key.cache_key,
            cache_hit=False,
            eligible_pool_size=len(eligible_clauses),
            hits=hits,
            suppressed=tuple(suppressed),
        )
        self._cache[stage_key.cache_key] = response
        return response

    def normalize_extreme_logits(self, logits: list[float]) -> dict[str, Any]:
        """Expose LogSumExp-stabilized normalization utility for numerical stability auditing."""
        lse = stable_logsumexp(logits)
        probs = stable_softmax_normalize(logits)
        return {"logsumexp": lse, "probabilities": probs, "probability_sum": sum(probs)}
