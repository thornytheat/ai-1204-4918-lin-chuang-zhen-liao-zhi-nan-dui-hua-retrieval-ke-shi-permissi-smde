"""Unit tests for M5 edition_revocation_hub ( window overlap,  optimistic lock,  DAG/cache invalidation)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from clinical_rag_guard.core.guideline_wal_db import GuidelineWalDb
from clinical_rag_guard.edition_revocation_hub import (
    EditionRevocationHubService,
    GuidelineEditionRecord,
)


class TestEditionRevocationHub(unittest.TestCase):
    """Tests for clinical guideline edition effective windows, optimistic locking, and cache invalidation."""

    def setUp(self) -> None:
        self.db = GuidelineWalDb(":memory:")
        self.hub = EditionRevocationHubService(self.db, code_version="clinical-rag-guard-0.1.0")
        self.base_v1 = GuidelineEditionRecord(
            edition_id="GL-CARD-AF-2025-V2",
            guideline_code="GL-CARD-AF",
            title="房颤抗凝指南2025",
            department="CARDIOLOGY",
            clearance_level="DEPT_INTERNAL",
            effective_from="2025-06-01T00:00:00Z",
            effective_until="2027-06-01T00:00:00Z",
            status="ACTIVE",
            row_version=1,
            body="1.1 优先NOAC抗凝。",
        )
        res = self.hub.register_edition(self.base_v1)
        self.assertTrue(res.accepted)

    def tearDown(self) -> None:
        self.db.close()

    def test_overlapping_active_edition_is_quarantined_while_abutting_is_allowed(self) -> None:
        """Overlapping half-open [start, end) active window is blocked; adjacent abutting window succeeds."""
        overlapping = GuidelineEditionRecord(
            edition_id="GL-CARD-AF-2026-CONFLICT",
            guideline_code="GL-CARD-AF",
            title="房颤冲突草案",
            department="CARDIOLOGY",
            clearance_level="DEPT_INTERNAL",
            effective_from="2026-01-01T00:00:00Z",
            effective_until="2026-12-31T00:00:00Z",
            status="ACTIVE",
            row_version=1,
        )
        res_overlap = self.hub.register_edition(overlapping)
        self.assertFalse(res_overlap.accepted)
        self.assertEqual(res_overlap.status_code, "EDITION_WINDOW_OVERLAP")
        self.assertEqual(len(res_overlap.conflicts), 1)
        self.assertEqual(res_overlap.conflicts[0].conflicting_edition_id, "GL-CARD-AF-2025-V2")
        self.assertEqual(len(self.hub.list_overlap_quarantine()), 1)

        abutting = GuidelineEditionRecord(
            edition_id="GL-CARD-AF-2027-V3",
            guideline_code="GL-CARD-AF",
            title="房颤2027衔接版",
            department="CARDIOLOGY",
            clearance_level="DEPT_INTERNAL",
            effective_from="2027-06-01T00:00:00Z",
            effective_until="2029-06-01T00:00:00Z",
            status="ACTIVE",
            row_version=1,
        )
        res_abut = self.hub.register_edition(abutting)
        self.assertTrue(res_abut.accepted)
        self.assertEqual(res_abut.status_code, "EDITION_REGISTERED")

    def test_optimistic_lock_rejects_stale_row_version_mutation(self) -> None:
        """Stale client attempting to overwrite newer row_version receives STALE_VERSION_CONFLICT."""
        stale = self.hub.revoke_edition(
            edition_id="GL-CARD-AF-2025-V2",
            expected_row_version=0,
            reason="Stale revocation attempt",
        )
        self.assertFalse(stale.accepted)
        self.assertEqual(stale.status_code, "STALE_VERSION_CONFLICT")
        self.assertEqual(self.hub.get_edition("GL-CARD-AF-2025-V2").status, "ACTIVE")

        fresh = self.hub.revoke_edition(
            edition_id="GL-CARD-AF-2025-V2",
            expected_row_version=1,
            reason="Verified regulatory update",
        )
        self.assertTrue(fresh.accepted)
        self.assertEqual(fresh.row_version, 2)
        self.assertEqual(self.hub.get_edition("GL-CARD-AF-2025-V2").status, "REVOKED")

        replay_old_v1 = self.hub.revoke_edition(
            edition_id="GL-CARD-AF-2025-V2",
            expected_row_version=1,
            reason="Duplicate stale submission",
        )
        self.assertFalse(replay_old_v1.accepted)
        self.assertEqual(replay_old_v1.status_code, "STALE_VERSION_CONFLICT")

    def test_stage_dag_cycle_detection_and_composite_cache_invalidation(self) -> None:
        """Cyclic dependency graph returns explicit cycle path; upstream digest shifts change cache key."""
        acyclic = {
            "guideline_clause_splitter": [],
            "dept_acl_prefilter": [],
            "edition_revocation_hub": [],
            "clinical_hybrid_search": ["guideline_clause_splitter", "dept_acl_prefilter", "edition_revocation_hub"],
            "evidence_cross_reranker": ["clinical_hybrid_search", "edition_revocation_hub"],
        }
        self.assertEqual(self.hub.validate_pipeline_dag(acyclic), [])

        cyclic = {
            "clinical_hybrid_search": ["edition_revocation_hub"],
            "edition_revocation_hub": ["evidence_cross_reranker"],
            "evidence_cross_reranker": ["clinical_hybrid_search"],
        }
        cycles = self.hub.validate_pipeline_dag(cyclic)
        self.assertGreaterEqual(len(cycles), 1)
        self.assertEqual(cycles[0][0], cycles[0][-1])

        k_before = self.hub.compute_cache_key(acl_digest="acl-v1", config_digest="cfg-v1", scope_payload={"q": "af"})
        k_cfg_changed = self.hub.compute_cache_key(acl_digest="acl-v1", config_digest="cfg-v2", scope_payload={"q": "af"})
        self.assertNotEqual(k_before.cache_key, k_cfg_changed.cache_key)

        self.hub.revoke_edition("GL-CARD-AF-2025-V2", expected_row_version=1, reason="Revoke invalidation")
        k_after_revoke = self.hub.compute_cache_key(acl_digest="acl-v1", config_digest="cfg-v1", scope_payload={"q": "af"})
        self.assertNotEqual(k_before.cache_key, k_after_revoke.cache_key)
        self.assertNotEqual(k_before.edition_digest, k_after_revoke.edition_digest)

    def test_half_open_boundary_timestamp_excludes_effective_until(self) -> None:
        at_start = self.hub.snapshot_at("2025-06-01T00:00:00Z")
        at_end = self.hub.snapshot_at("2027-06-01T00:00:00Z")
        self.assertIn("GL-CARD-AF-2025-V2", at_start.active_edition_ids)
        self.assertNotIn("GL-CARD-AF-2025-V2", at_end.active_edition_ids)
        self.assertIn("GL-CARD-AF-2025-V2", at_end.out_of_window_edition_ids)

    def test_invalid_reversed_window_is_rejected(self) -> None:
        bad = GuidelineEditionRecord(
            edition_id="GL-BAD-WIN",
            guideline_code="GL-BAD",
            title="反向窗口",
            department="CARDIOLOGY",
            clearance_level="PUBLIC",
            effective_from="2026-06-01T00:00:00Z",
            effective_until="2026-06-01T00:00:00Z",
            status="ACTIVE",
        )
        res = self.hub.register_edition(bad)
        self.assertFalse(res.accepted)
        self.assertEqual(res.status_code, "INVALID_EFFECTIVE_WINDOW")

    def test_sqlite_wal_edition_persistence_across_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "editions_wal.sqlite3"
            db1 = GuidelineWalDb(db_path)
            h1 = EditionRevocationHubService(db1)
            h1.register_edition(self.base_v1)
            mut = h1.revoke_edition("GL-CARD-AF-2025-V2", expected_row_version=1, reason="Persist test")
            self.assertTrue(mut.accepted)
            self.assertEqual(db1.journal_mode(), "wal")

            db2 = GuidelineWalDb(db_path)
            h2 = EditionRevocationHubService(db2)
            loaded = h2.get_edition("GL-CARD-AF-2025-V2")
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.status, "REVOKED")
            self.assertEqual(loaded.row_version, 2)


if __name__ == "__main__":
    unittest.main()
