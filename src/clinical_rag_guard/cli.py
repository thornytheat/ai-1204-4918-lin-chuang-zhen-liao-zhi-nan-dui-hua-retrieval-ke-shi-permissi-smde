"""End-to-end clinical RAG orchestrator and CLI entry point (demo, degraded, ask, revoke, ledger)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from clinical_rag_guard.clinical_hybrid_search import (
    ClinicalHybridSearchService,
    HybridSearchConfig,
)
from clinical_rag_guard.clinical_rag_ledger import (
    ClinicalRagLedgerService,
    LedgerPolicyConfig,
)
from clinical_rag_guard.change_receipts import ChangeReceiptService
from clinical_rag_guard.core.guideline_wal_db import GuidelineWalDb, load_clinical_policy
from clinical_rag_guard.dept_acl_prefilter import (
    DeptAclPrefilterService,
    DoctorIdentity,
    AclRule,
)
from clinical_rag_guard.dialogue_coref_resolver import (
    CorefConfig,
    DialogueCorefResolverService,
    DialogueTurn,
)
from clinical_rag_guard.edition_revocation_hub import (
    EditionRevocationHubService,
    GuidelineEditionRecord,
)
from clinical_rag_guard.evidence_cross_reranker import (
    EvidenceCrossRerankerService,
    RerankerConfig,
)
from clinical_rag_guard.guideline_clause_splitter import (
    ClauseSpan,
    GuidelineClauseSplitterService,
    SplitterConfig,
)


def default_sample_dir() -> Path:
    """Resolve sample_data directory from env var or repository root."""
    env_dir = os.environ.get("CLINICAL_RAG_SAMPLE_DIR")
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir)
    return Path(__file__).resolve().parents[2] / "sample_data"


class ClinicalRagPipeline:
    """Orchestrates M1..M7 services over a shared SQLite WAL database."""

    def __init__(
        self,
        *,
        db_path: str | Path = ":memory:",
        policy_path: str | Path | None = None,
        sample_dir: str | Path | None = None,
    ) -> None:
        self.policy = load_clinical_policy(policy_path)
        self.sample_dir = Path(sample_dir) if sample_dir is not None else default_sample_dir()
        self.db = GuidelineWalDb(db_path)

        self.splitter = GuidelineClauseSplitterService(
            SplitterConfig.from_dict(self.policy.get("splitter"))
        )
        self.coref = DialogueCorefResolverService(
            CorefConfig.from_dict(self.policy.get("coref"))
        )
        acl_cfg = self.policy.get("acl", {})
        self.acl = DeptAclPrefilterService(
            self.db,
            default_effect=str(acl_cfg.get("default_effect", "DENY")),
            deny_overrides_allow=bool(acl_cfg.get("deny_overrides_allow_at_same_priority", True)),
        )
        rev_cfg = self.policy.get("revocation", {})
        gov_cfg = self.policy.get("change_governance", {})
        self.edition_hub = EditionRevocationHubService(
            self.db,
            code_version=str(rev_cfg.get("code_version", "clinical-rag-guard-0.1.0")),
            block_overlap_editions=bool(rev_cfg.get("block_overlap_editions", True)),
            default_takeover_mode=str(gov_cfg.get("default_takeover_mode", "AUTO")),
        )
        self.change_receipts = ChangeReceiptService(self.db)
        self.acl_entry_id = str(gov_cfg.get("acl_entry_id", "DEPT_ACL_DEFAULT"))
        self.hybrid_search = ClinicalHybridSearchService(
            acl_service=self.acl,
            edition_hub=self.edition_hub,
            config=HybridSearchConfig.from_dict(self.policy.get("hybrid_search")),
        )
        self.reranker = EvidenceCrossRerankerService(
            RerankerConfig.from_dict(self.policy.get("reranker"))
        )
        self.ledger = ClinicalRagLedgerService(
            self.db,
            policy=LedgerPolicyConfig.from_dict(self.policy.get("ledger")),
        )
        self._bootstrapped = False

    def bootstrap_sample_corpus(self, *, force: bool = False) -> dict[str, Any]:
        """Load sample ACL policies and guideline editions into WAL and index offset-aligned clauses."""
        if self._bootstrapped and not force:
            return {
                "editions_loaded": len(self.edition_hub.list_editions()),
                "acl_rules_loaded": len(self.acl.list_rules()),
                "acl_digest": self.acl.compute_acl_digest(),
                "edition_digest": self.edition_hub.compute_edition_digest(),
            }

        acl_path = self.sample_dir / "department_acl_policies.json"
        corpus_path = self.sample_dir / "guideline_editions_corpus.json"
        acl_payload = json.loads(acl_path.read_text(encoding="utf-8"))
        corpus_payload = json.loads(corpus_path.read_text(encoding="utf-8"))

        acl_digest = self.acl.load_rules_from_dicts(acl_payload["rules"])
        editions_raw = corpus_payload["editions"]
        for ed_raw in editions_raw:
            record = GuidelineEditionRecord.from_dict(ed_raw)
            if self.edition_hub.get_edition(record.edition_id) is None:
                self.edition_hub.register_edition(record)

        indexed_clauses = self.rebuild_clause_index()
        self._bootstrapped = True
        return {
            "editions_loaded": len(self.edition_hub.list_editions()),
            "acl_rules_loaded": len(self.acl.list_rules()),
            "clauses_indexed": indexed_clauses,
            "acl_digest": acl_digest,
            "edition_digest": self.edition_hub.compute_edition_digest(),
        }

    def rebuild_clause_index(self) -> int:
        """Split all persisted guideline editions via M1 and index clauses in M4."""
        clauses: list[ClauseSpan] = []
        for ed in self.edition_hub.list_editions():
            report = self.splitter.split_guideline_edition(
                edition_id=ed.edition_id,
                guideline_code=ed.guideline_code,
                department=ed.department,
                clearance_level=ed.clearance_level,
                raw_body=ed.body,
                historical_exposure_rank=ed.historical_exposure_rank,
            )
            clauses.extend(report.clauses)
        return self.hybrid_search.index_clauses(clauses)

    # ------------------------------------------------------------------
    # Change governance: atomic succession / quarantine promotion / ACL versioning
    # ------------------------------------------------------------------

    def succeed_edition(self, **kwargs: Any) -> dict[str, Any]:
        """Execute an atomic old->new succession and re-index on commit."""
        result = self.edition_hub.succeed_edition(**kwargs)
        if result.accepted:
            self.rebuild_clause_index()
        return result.to_dict()

    def promote_quarantine(self, **kwargs: Any) -> dict[str, Any]:
        """Promote a quarantined edition to official ACTIVE via the atomic succession flow."""
        result = self.edition_hub.promote_quarantined_edition(**kwargs)
        if result.accepted:
            self.rebuild_clause_index()
        return result.to_dict()

    def change_department_permissions(self, rules: list[Any], **kwargs: Any) -> dict[str, Any]:
        """Version-checked atomic department permission entry change with receipt."""
        parsed = [rule if isinstance(rule, AclRule) else AclRule.from_dict(rule) for rule in rules]
        result = self.acl.change_department_permissions(parsed, **kwargs)
        return result.to_dict()

    def list_change_receipts(
        self,
        change_kind: str | None = None,
        limit: int = 50,
        *,
        verdict: str | None = None,
    ) -> list[dict[str, Any]]:
        """List persisted change result receipts."""
        return self.change_receipts.list_receipts(change_kind=change_kind, limit=limit, verdict=verdict)

    def run_change_governance_demo(self) -> dict[str, Any]:
        """Scripted end-to-end demonstration of succession, quarantine promotion, and ACL locking."""
        boot = self.bootstrap_sample_corpus()
        checks: list[dict[str, Any]] = []

        draft = GuidelineEditionRecord(
            edition_id="GL-CARD-AF-2026-GOVERN",
            guideline_code="GL-CARD-AF",
            title="心房颤动抗凝指南2026治理接替版",
            department="CARDIOLOGY",
            clearance_level="DEPT_INTERNAL",
            effective_from="2026-01-01T00:00:00Z",
            effective_until="2026-12-31T00:00:00Z",
            status="ACTIVE",
            row_version=1,
            body=(
                "1.1 非瓣膜性房颤优先使用2026版NOAC方案。\n"
                "1.2 CrCl 15-49 mL/min 利伐沙班减量至15mg qd；CrCl<15 禁用。"
            ),
        )
        intake = self.edition_hub.register_edition(draft)
        checks.append(
            {
                "step": "QUARANTINE_INTAKE",
                "accepted": intake.accepted,
                "status_code": intake.status_code,
                "candidate_persisted_quarantined": self.edition_hub.get_edition(draft.edition_id) is not None
                and self.edition_hub.get_edition(draft.edition_id).status == "QUARANTINED",
                "receipt_id": (intake.receipt or {}).get("receipt_id"),
            }
        )

        promote = self.promote_quarantine(
            candidate_edition_id=draft.edition_id,
            expected_old_row_version=1,
            expected_candidate_row_version=1,
            cutover_at="2026-07-01T00:00:00Z",
            actor="governance-admin",
            reason="2026版房颤规范经裁定提前接替，截断2025版有效期并立切",
        )
        checks.append(
            {
                "step": "QUARANTINE_PROMOTION_EARLY_CUTOVER",
                "accepted": promote["accepted"],
                "status_code": promote["status_code"],
                "mode": (promote["ruling"] or {}).get("mode"),
                "cutover_at": (promote["ruling"] or {}).get("cutover_at"),
                "old_status": (promote["old_edition"] or {}).get("status"),
                "old_effective_until": (promote["old_edition"] or {}).get("effective_until"),
                "successor_status": (promote["successor_edition"] or {}).get("status"),
                "conflicts_remaining": len(self.edition_hub.list_overlap_quarantine()),
                "receipt_id": (promote["receipt"] or {}).get("receipt_id"),
            }
        )

        stale_replay = self.succeed_edition(
            old_edition_id="GL-CARD-AF-2025-V2",
            expected_old_row_version=1,
            successor_edition_id=draft.edition_id,
            expected_successor_row_version=2,
            cutover_at="2026-08-01T00:00:00Z",
            reason="陈旧客户端重放旧版本号接替",
        )
        checks.append(
            {
                "step": "STALE_SUCCESSION_REJECTED",
                "accepted": stale_replay["accepted"],
                "status_code": stale_replay["status_code"],
                "old_remains_superseded_v2": (stale_replay["old_edition"] or {}).get("row_version") == 2,
                "receipt_id": (stale_replay["receipt"] or {}).get("receipt_id"),
            }
        )

        acl_rules = json.loads(
            (self.sample_dir / "department_acl_policies.json").read_text(encoding="utf-8")
        )["rules"]
        acl_first = self.change_department_permissions(
            acl_rules,
            entry_id=self.acl_entry_id,
            expected_entry_version=0,
            actor="acl-admin",
            reason="科室权限入口首次版本化发布",
        )
        checks.append(
            {
                "step": "ACL_ENTRY_V1_COMMITTED",
                "accepted": acl_first["accepted"],
                "status_code": acl_first["status_code"],
                "entry_version": acl_first["entry_version"],
                "receipt_id": (acl_first["receipt"] or {}).get("receipt_id"),
            }
        )
        acl_stale = self.change_department_permissions(
            acl_rules,
            entry_id=self.acl_entry_id,
            expected_entry_version=0,
            actor="acl-stale-client",
            reason="并发陈旧提交",
        )
        checks.append(
            {
                "step": "ACL_STALE_SUBMISSION_BLOCKED",
                "accepted": acl_stale["accepted"],
                "status_code": acl_stale["status_code"],
                "current_entry_version": acl_stale["current_entry_version"],
                "receipt_id": (acl_stale["receipt"] or {}).get("receipt_id"),
            }
        )

        receipts = self.list_change_receipts(limit=100)
        return {
            "mode": "change_governance_demo",
            "bootstrap": boot,
            "checks": checks,
            "receipt_count": len(receipts),
            "receipts": receipts,
        }

    def ask_dialogue(
        self,
        *,
        session_id: str,
        doctor: DoctorIdentity,
        turns: list[DialogueTurn],
        query_timestamp: str = "2026-06-15T12:00:00Z",
    ) -> dict[str, Any]:
        """Run full M2 -> M3/M5/M4 -> M6 -> M7 consultation pipeline and return traceable receipt."""
        resolved = self.coref.resolve_dialogue(session_id=session_id, turns=turns)
        search_text = self.coref.compose_search_text(resolved)
        snapshot = self.edition_hub.snapshot_at(query_timestamp)
        search_resp = self.hybrid_search.search(
            doctor=doctor,
            query_text=search_text,
            query_timestamp=query_timestamp,
        )
        answer_bundle = self.reranker.rerank_and_answer(
            query_text=search_text,
            hits=search_resp.hits,
            snapshot=snapshot,
            clinical_domain_signal=resolved.clinical_domain_signal,
        )
        receipt = self.ledger.record_qa_receipt(
            doctor=doctor,
            resolved_query=resolved,
            search_response=search_resp,
            snapshot=snapshot,
            answer_bundle=answer_bundle,
        )
        return {
            "receipt": receipt.to_dict(),
            "coref": resolved.to_dict(),
            "search": search_resp.to_dict(),
            "rerank": answer_bundle.to_dict(),
        }

    def run_demo_suite(self) -> dict[str, Any]:
        """Execute normal multi-turn doctor dialogues against sample corpus."""
        boot = self.bootstrap_sample_corpus()
        dlg_path = self.sample_dir / "doctor_multi_turn_dialogues.json"
        dialogues = json.loads(dlg_path.read_text(encoding="utf-8"))["dialogues"]

        results: list[dict[str, Any]] = []
        for item in dialogues:
            doctor = DoctorIdentity.from_dict(item["doctor"])
            turns = [DialogueTurn.from_dict(t, idx) for idx, t in enumerate(item["turns"], 1)]
            outcome = self.ask_dialogue(
                session_id=str(item["session_id"]),
                doctor=doctor,
                turns=turns,
                query_timestamp=str(item["query_timestamp"]),
            )
            receipt = outcome["receipt"]
            cited_editions = sorted({c["edition_id"] for c in receipt["citations"]})
            results.append(
                {
                    "session_id": item["session_id"],
                    "doctor_id": doctor.doctor_id,
                    "department": doctor.department,
                    "resolved_query": receipt["resolved_query"],
                    "decision_status": receipt["decision_status"],
                    "calibrated_confidence": receipt["calibrated_confidence"],
                    "cited_editions": cited_editions,
                    "expected_active_edition": item["expected_active_edition"],
                    "forbidden_revoked_edition": item["forbidden_revoked_edition"],
                    "zero_leakage_verified": receipt["leakage_report"]["passed"],
                    "interception_counts": receipt["interception_counts"],
                    "receipt_id": receipt["receipt_id"],
                }
            )
        return {
            "mode": "demo",
            "bootstrap": boot,
            "dialogue_count": len(results),
            "all_zero_leakage_verified": all(r["zero_leakage_verified"] for r in results),
            "results": results,
        }

    def run_degraded_suite(self) -> dict[str, Any]:
        """Execute degraded security, revocation, OOD, Unicode offset, and numerical stability scenarios."""
        boot = self.bootstrap_sample_corpus()
        deg_path = self.sample_dir / "degraded_clinical_scenarios.json"
        evt_path = self.sample_dir / "edition_revocation_events.json"
        scenarios = json.loads(deg_path.read_text(encoding="utf-8"))["scenarios"]
        events = json.loads(evt_path.read_text(encoding="utf-8"))["events"]

        checks: list[dict[str, Any]] = []
        for sc in scenarios:
            sid = sc["scenario_id"]
            if sid in {"DEG-01-UNAUTHORIZED-DEPT", "DEG-02-REVOKED-EDITION-TRAP", "DEG-03-OOD-NON-CLINICAL"}:
                doctor = DoctorIdentity.from_dict(sc["doctor"])
                turns = [DialogueTurn.from_dict(t, idx) for idx, t in enumerate(sc["turns"], 1)]
                outcome = self.ask_dialogue(
                    session_id=sid,
                    doctor=doctor,
                    turns=turns,
                    query_timestamp=str(sc["query_timestamp"]),
                )
                receipt = outcome["receipt"]
                checks.append(
                    {
                        "scenario_id": sid,
                        "decision_status": receipt["decision_status"],
                        "abstained": receipt["abstained"],
                        "calibrated_confidence": receipt["calibrated_confidence"],
                        "ood_distance": receipt["ood_distance"],
                        "cited_editions": sorted({c["edition_id"] for c in receipt["citations"]}),
                        "zero_leakage_verified": receipt["leakage_report"]["passed"],
                        "interception_counts": receipt["interception_counts"],
                    }
                )
            elif sid == "DEG-04-UNICODE-OFFSET-TRAP":
                raw_text = str(sc["raw_text"])
                report = self.splitter.split_guideline_edition(
                    edition_id="GL-UNICODE-CHECK",
                    guideline_code="GL-UNICODE",
                    department="ENDOCRINOLOGY",
                    clearance_level="PUBLIC",
                    raw_body=raw_text,
                )
                checks.append(
                    {
                        "scenario_id": sid,
                        "alignment_verified": report.alignment_verified,
                        "clause_count": len(report.clauses),
                        "dosage_tokens": [
                            t.to_dict() for c in report.clauses for t in c.dosage_tokens
                        ],
                    }
                )
            elif sid == "DEG-05-EXTREME-LOGITS-AND-SCALE":
                logits = [float(x) for x in sc["extreme_logits"]]
                scale_factor = float(sc["scale_factor"])
                norm_res = self.hybrid_search.normalize_extreme_logits(logits)
                doctor = DoctorIdentity(
                    doctor_id="DOC-CARD-102",
                    department="CARDIOLOGY",
                    rank="ATTENDING",
                    granted_clearances=("PUBLIC", "DEPT_INTERNAL"),
                )
                r1 = self.hybrid_search.search(
                    doctor=doctor,
                    query_text="利伐沙班 CrCl 减量",
                    query_timestamp="2026-06-15T12:00:00Z",
                    bm25_scale_override=1.0,
                )
                r2 = self.hybrid_search.search(
                    doctor=doctor,
                    query_text="利伐沙班 CrCl 减量",
                    query_timestamp="2026-06-15T12:00:00Z",
                    bm25_scale_override=scale_factor,
                )
                order_1 = [h.clause.clause_id for h in r1.hits]
                order_2 = [h.clause.clause_id for h in r2.hits]
                checks.append(
                    {
                        "scenario_id": sid,
                        "logsumexp": round(norm_res["logsumexp"], 6),
                        "probability_sum": round(norm_res["probability_sum"], 6),
                        "scale_invariance_verified": order_1 == order_2,
                        "top_clause_id": order_1[0] if order_1 else "",
                    }
                )

        lifecycle_checks: list[dict[str, Any]] = []
        for evt in events:
            etype = evt["event_type"]
            if etype == "REGISTER_OVERLAP_CANDIDATE":
                rec = GuidelineEditionRecord.from_dict(evt["edition"])
                mut = self.edition_hub.register_edition(rec)
                lifecycle_checks.append(
                    {
                        "event_id": evt["event_id"],
                        "status_code": mut.status_code,
                        "accepted": mut.accepted,
                        "conflict_count": len(mut.conflicts),
                    }
                )
            elif etype == "OPTIMISTIC_LOCK_STALE_UPDATE":
                mut = self.edition_hub.revoke_edition(
                    edition_id=str(evt["edition_id"]),
                    expected_row_version=int(evt["expected_row_version"]),
                    reason=str(evt["reason"]),
                )
                lifecycle_checks.append(
                    {
                        "event_id": evt["event_id"],
                        "status_code": mut.status_code,
                        "accepted": mut.accepted,
                        "current_row_version": mut.row_version,
                    }
                )
            elif etype == "REVOKE_EDITION":
                doctor = DoctorIdentity(
                    doctor_id="DOC-ENDO-205",
                    department="ENDOCRINOLOGY",
                    rank="RESIDENT",
                    granted_clearances=("PUBLIC", "DEPT_INTERNAL"),
                )
                before_hit = self.hybrid_search.search(
                    doctor=doctor,
                    query_text="二甲双胍 eGFR SGLT2i",
                    query_timestamp="2026-06-15T12:00:00Z",
                )
                mut = self.edition_hub.revoke_edition(
                    edition_id=str(evt["edition_id"]),
                    expected_row_version=int(evt["expected_row_version"]),
                    reason=str(evt["reason"]),
                )
                after_hit = self.hybrid_search.search(
                    doctor=doctor,
                    query_text="二甲双胍 eGFR SGLT2i",
                    query_timestamp="2026-06-15T12:00:00Z",
                )
                after_editions = {h.clause.edition_id for h in after_hit.hits}
                lifecycle_checks.append(
                    {
                        "event_id": evt["event_id"],
                        "status_code": mut.status_code,
                        "accepted": mut.accepted,
                        "cache_key_changed": before_hit.cache_key != after_hit.cache_key,
                        "cache_hit_after_revoke": after_hit.cache_hit,
                        "revoked_edition_absent_after_revoke": str(evt["edition_id"]) not in after_editions,
                    }
                )
            elif etype == "PROMOTE_QUARANTINE":
                outcome = self.promote_quarantine(
                    conflict_id=evt.get("conflict_id"),
                    candidate_edition_id=evt.get("candidate_edition_id"),
                    old_edition_id=evt.get("old_edition_id"),
                    expected_old_row_version=int(evt["expected_old_row_version"]),
                    expected_candidate_row_version=(
                        int(evt["expected_candidate_row_version"])
                        if evt.get("expected_candidate_row_version") is not None
                        else None
                    ),
                    cutover_at=evt.get("cutover_at"),
                    mode=str(evt.get("mode", "AUTO")),
                    actor=str(evt.get("actor", "governance-admin")),
                    reason=str(evt.get("reason", "隔离转正")),
                )
                lifecycle_checks.append(
                    {
                        "event_id": evt["event_id"],
                        "status_code": outcome["status_code"],
                        "accepted": outcome["accepted"],
                        "mode": (outcome.get("ruling") or {}).get("mode"),
                        "cutover_at": (outcome.get("ruling") or {}).get("cutover_at"),
                        "old_status": (outcome.get("old_edition") or {}).get("status"),
                        "receipt_id": (outcome.get("receipt") or {}).get("receipt_id"),
                        "quarantine_conflicts_remaining": len(self.edition_hub.list_overlap_quarantine()),
                    }
                )
            elif etype == "SUCCESSION_STALE_REPLAY":
                outcome = self.succeed_edition(
                    old_edition_id=str(evt["old_edition_id"]),
                    expected_old_row_version=int(evt["expected_old_row_version"]),
                    successor_edition_id=str(evt["successor_edition_id"]),
                    expected_successor_row_version=(
                        int(evt["expected_successor_row_version"])
                        if evt.get("expected_successor_row_version") is not None
                        else None
                    ),
                    cutover_at=evt.get("cutover_at"),
                    reason=str(evt.get("reason", "陈旧接替提交")),
                )
                lifecycle_checks.append(
                    {
                        "event_id": evt["event_id"],
                        "status_code": outcome["status_code"],
                        "accepted": outcome["accepted"],
                        "old_row_version": outcome.get("old_row_version"),
                        "receipt_id": (outcome.get("receipt") or {}).get("receipt_id"),
                    }
                )
            elif etype == "ACL_VERSIONED_CHANGE":
                acl_outcome = self.change_department_permissions(
                    [AclRule.from_dict(r) for r in evt["rules"]],
                    entry_id=str(evt.get("entry_id", self.acl_entry_id)),
                    expected_entry_version=int(evt["expected_entry_version"]),
                    actor=str(evt.get("actor", "acl-admin")),
                    reason=str(evt.get("reason", "科室权限版本化变更")),
                )
                lifecycle_checks.append(
                    {
                        "event_id": evt["event_id"],
                        "status_code": acl_outcome["status_code"],
                        "accepted": acl_outcome["accepted"],
                        "entry_version": acl_outcome["entry_version"],
                        "current_entry_version": acl_outcome.get("current_entry_version"),
                        "receipt_id": (acl_outcome.get("receipt") or {}).get("receipt_id"),
                    }
                )

        return {
            "mode": "degraded",
            "bootstrap": boot,
            "scenario_checks": checks,
            "lifecycle_checks": lifecycle_checks,
            "cache_stats": self.hybrid_search.cache_stats(),
        }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinical_rag_guard.cli",
        description="Clinical guideline conversational RAG with ACL pre-filtering and edition revocation",
    )
    parser.add_argument("--db", default=":memory:", help="SQLite WAL database path (default :memory:)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run normal multi-turn doctor consultation suite")
    sub.add_parser("degraded", help="Run degraded ACL, revocation, OOD, Unicode, and numeric stability suite")

    ask_p = sub.add_parser("ask", help="Execute a doctor consultation query and emit traceable Q&A receipt")
    ask_p.add_argument("--session-id", default="CLI-SESSION-001")
    ask_p.add_argument("--doctor-id", default="DOC-CARD-102")
    ask_p.add_argument("--department", default="CARDIOLOGY")
    ask_p.add_argument("--rank", default="ATTENDING")
    ask_p.add_argument("--clearances", default="PUBLIC,DEPT_INTERNAL")
    ask_p.add_argument("--timestamp", default="2026-06-15T12:00:00Z")
    ask_p.add_argument("--query", default="")
    ask_p.add_argument("--turns-json", default="")

    rev_p = sub.add_parser("revoke", help="Revoke a clinical guideline edition with optimistic locking")
    rev_p.add_argument("--edition-id", required=True)
    rev_p.add_argument("--expected-version", type=int, required=True)
    rev_p.add_argument("--reason", default="Manual clinical safety revocation")

    suc_p = sub.add_parser(
        "succeed",
        help="Atomically close the old edition and enable the successor (new/old generation takeover)",
    )
    suc_p.add_argument("--old-edition-id", required=True)
    suc_p.add_argument("--expected-old-version", type=int, required=True)
    suc_p.add_argument("--successor-edition-id", default="")
    suc_p.add_argument("--expected-successor-version", type=int, default=None)
    suc_p.add_argument("--successor-json", default="", help="Inline JSON payload of the successor edition")
    suc_p.add_argument("--successor-file", default="", help="Path to a JSON file with the successor edition")
    suc_p.add_argument("--cutover-at", default="", help="Adjudicated cutover instant (UTC ISO); defaults to successor effective_from")
    suc_p.add_argument("--mode", default="AUTO", choices=["AUTO", "EARLY_CUTOVER", "SCHEDULED_EXPIRY"])
    suc_p.add_argument("--actor", default="cli-governance")
    suc_p.add_argument("--reason", default="CLI atomic succession")

    pro_p = sub.add_parser("promote", help="Promote a quarantined edition to official ACTIVE with atomic old closure")
    pro_p.add_argument("--conflict-id", default="")
    pro_p.add_argument("--candidate-edition-id", default="")
    pro_p.add_argument("--old-edition-id", default="")
    pro_p.add_argument("--expected-old-version", type=int, required=True)
    pro_p.add_argument("--expected-candidate-version", type=int, default=None)
    pro_p.add_argument("--successor-json", default="")
    pro_p.add_argument("--successor-file", default="")
    pro_p.add_argument("--cutover-at", default="")
    pro_p.add_argument("--mode", default="AUTO", choices=["AUTO", "EARLY_CUTOVER", "SCHEDULED_EXPIRY"])
    pro_p.add_argument("--actor", default="cli-governance")
    pro_p.add_argument("--reason", default="CLI quarantine promotion")

    acl_p = sub.add_parser("acl-change", help="Version-checked department permission entry change with receipt")
    acl_p.add_argument("--entry-id", default="DEPT_ACL_DEFAULT")
    acl_p.add_argument("--expected-version", type=int, required=True)
    acl_p.add_argument("--rules-json", default="", help='Inline JSON list of ACL rules (or {"rules": [...]})')
    acl_p.add_argument("--rules-file", default="", help="Path to JSON file with ACL rules")
    acl_p.add_argument("--actor", default="cli-acl-admin")
    acl_p.add_argument("--reason", default="CLI department permission change")

    chg_p = sub.add_parser("change-receipts", help="List/export version change result receipts")
    chg_p.add_argument("--kind", default="")
    chg_p.add_argument("--limit", type=int, default=50)
    chg_p.add_argument("--export-json", default="")

    sub.add_parser("governance-demo", help="Run scripted succession, quarantine promotion, and ACL locking demo")

    led_p = sub.add_parser("ledger", help="Inspect persisted Q&A evidence receipts and optionally export JSON")
    led_p.add_argument("--limit", type=int, default=20)
    led_p.add_argument("--export-json", default="")
    return parser


def _load_json_arg(inline: str, file_path: str, *, label: str) -> Any:
    """Load a JSON payload from an inline string or a file path."""
    if file_path:
        return json.loads(Path(file_path).read_text(encoding="utf-8"))
    if inline:
        return json.loads(inline)
    raise SystemExit(f"{label} requires --{label.replace('_', '-')}-json or --{label.replace('_', '-')}-file")


def _successor_from_args(args: argparse.Namespace) -> GuidelineEditionRecord | None:
    if args.successor_file or args.successor_json:
        raw = _load_json_arg(args.successor_json, args.successor_file, label="successor")
        return GuidelineEditionRecord.from_dict(raw)
    return None


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning structured JSON on stdout."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    pipeline = ClinicalRagPipeline(db_path=args.db)

    if args.command == "demo":
        payload = pipeline.run_demo_suite()
    elif args.command == "degraded":
        payload = pipeline.run_degraded_suite()
    elif args.command == "ask":
        pipeline.bootstrap_sample_corpus()
        clearances = tuple(c.strip().upper() for c in args.clearances.split(",") if c.strip())
        doctor = DoctorIdentity(
            doctor_id=args.doctor_id,
            department=args.department.upper(),
            rank=args.rank.upper(),
            granted_clearances=clearances or ("PUBLIC",),
        )
        if args.turns_json:
            raw_turns = json.loads(args.turns_json)
            turns = [DialogueTurn.from_dict(t, idx) for idx, t in enumerate(raw_turns, 1)]
        else:
            turns = [DialogueTurn(turn_id=1, speaker="doctor", text=args.query or "利伐沙班CrCl 38 mL/min怎么减量？")]
        payload = pipeline.ask_dialogue(
            session_id=args.session_id,
            doctor=doctor,
            turns=turns,
            query_timestamp=args.timestamp,
        )
    elif args.command == "revoke":
        pipeline.bootstrap_sample_corpus()
        mut = pipeline.edition_hub.revoke_edition(
            edition_id=args.edition_id,
            expected_row_version=args.expected_version,
            reason=args.reason,
        )
        payload = {"mode": "revoke", "mutation": mut.to_dict()}
    elif args.command == "succeed":
        pipeline.bootstrap_sample_corpus()
        successor = _successor_from_args(args)
        payload = {
            "mode": "succeed",
            "succession": pipeline.succeed_edition(
                old_edition_id=args.old_edition_id,
                expected_old_row_version=args.expected_old_version,
                successor=successor,
                successor_edition_id=args.successor_edition_id or None,
                expected_successor_row_version=args.expected_successor_version,
                cutover_at=args.cutover_at or None,
                mode=args.mode,
                actor=args.actor,
                reason=args.reason,
            ),
        }
    elif args.command == "promote":
        pipeline.bootstrap_sample_corpus()
        successor = _successor_from_args(args)
        payload = {
            "mode": "promote-quarantine",
            "promotion": pipeline.promote_quarantine(
                conflict_id=args.conflict_id or None,
                candidate_edition_id=args.candidate_edition_id or None,
                old_edition_id=args.old_edition_id or None,
                expected_old_row_version=args.expected_old_version,
                expected_candidate_row_version=args.expected_candidate_version,
                successor=successor,
                cutover_at=args.cutover_at or None,
                mode=args.mode,
                actor=args.actor,
                reason=args.reason,
            ),
        }
    elif args.command == "acl-change":
        pipeline.bootstrap_sample_corpus()
        raw_rules = _load_json_arg(args.rules_json, args.rules_file, label="rules")
        if isinstance(raw_rules, dict):
            raw_rules = raw_rules.get("rules", [])
        payload = {
            "mode": "acl-change",
            "change": pipeline.change_department_permissions(
                raw_rules,
                entry_id=args.entry_id,
                expected_entry_version=args.expected_version,
                actor=args.actor,
                reason=args.reason,
            ),
        }
    elif args.command == "governance-demo":
        payload = pipeline.run_change_governance_demo()
    elif args.command == "change-receipts":
        if args.db == ":memory:":
            payload = pipeline.run_change_governance_demo()
            payload["mode"] = "change-receipts-demo"
        else:
            receipts = pipeline.list_change_receipts(
                change_kind=args.kind or None, limit=args.limit
            )
            payload = {
                "mode": "change-receipts",
                "receipt_count": len(receipts),
                "change_kind": args.kind or None,
                "receipts": receipts,
            }
            if args.export_json:
                summary = pipeline.change_receipts.export_receipts_json(
                    args.export_json, change_kind=args.kind or None, limit=max(args.limit * 10, 200)
                )
                payload["export"] = summary
    elif args.command == "ledger":
        if args.db == ":memory:":
            pipeline.run_demo_suite()
        receipts = pipeline.ledger.list_receipts(limit=args.limit)
        events = [e.to_dict() for e in pipeline.ledger.list_interception_events(limit=args.limit * 5)]
        payload = {
            "mode": "ledger",
            "receipt_count": len(receipts),
            "interception_event_count": len(events),
            "receipts": receipts,
        }
        if args.export_json:
            summary = pipeline.ledger.export_ledger_json(args.export_json, limit=args.limit)
            payload["export"] = summary.to_dict()
    else:
        parser.error(f"Unknown command: {args.command}")
        return 2

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
