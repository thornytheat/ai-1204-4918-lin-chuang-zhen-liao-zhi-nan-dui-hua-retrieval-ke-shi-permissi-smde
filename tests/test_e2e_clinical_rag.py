"""End-to-end integration tests for Clinical RAG Guard pipeline, CLI commands, and HTTP API dispatch."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from clinical_rag_guard.api import dispatch
from clinical_rag_guard.cli import ClinicalRagPipeline, main as cli_main


class TestE2eClinicalRag(unittest.TestCase):
    """End-to-end verification across M1..M7, CLI subcommands, and HTTP API dispatch."""

    def setUp(self) -> None:
        self.pipeline = ClinicalRagPipeline(db_path=":memory:")
        self.pipeline.bootstrap_sample_corpus()

    def tearDown(self) -> None:
        self.pipeline.db.close()

    def test_demo_suite_answers_all_multi_turn_dialogues_with_zero_leakage(self) -> None:
        result = self.pipeline.run_demo_suite()
        self.assertEqual(result["mode"], "demo")
        self.assertEqual(result["dialogue_count"], 3)
        self.assertTrue(result["all_zero_leakage_verified"])
        for row in result["results"]:
            self.assertEqual(row["decision_status"], "ANSWERED_GROUNDED")
            self.assertIn(row["expected_active_edition"], row["cited_editions"])
            if row["forbidden_revoked_edition"]:
                self.assertNotIn(row["forbidden_revoked_edition"], row["cited_editions"])

    def test_degraded_suite_blocks_unauthorized_revoked_ood_and_invalidates_cache(self) -> None:
        result = self.pipeline.run_degraded_suite()
        self.assertEqual(result["mode"], "degraded")
        by_id = {c["scenario_id"]: c for c in result["scenario_checks"]}
        self.assertTrue(by_id["DEG-01-UNAUTHORIZED-DEPT"]["abstained"])
        self.assertTrue(by_id["DEG-01-UNAUTHORIZED-DEPT"]["zero_leakage_verified"])
        self.assertNotIn("GL-CARD-AF-2024-V1", by_id["DEG-02-REVOKED-EDITION-TRAP"]["cited_editions"])
        self.assertEqual(by_id["DEG-03-OOD-NON-CLINICAL"]["decision_status"], "ABSTAIN_OOD")
        self.assertTrue(by_id["DEG-04-UNICODE-OFFSET-TRAP"]["alignment_verified"])
        self.assertTrue(by_id["DEG-05-EXTREME-LOGITS-AND-SCALE"]["scale_invariance_verified"])

        by_evt = {e["event_id"]: e for e in result["lifecycle_checks"]}
        self.assertEqual(by_evt["EVT-OVERLAP-001"]["status_code"], "EDITION_WINDOW_OVERLAP")
        self.assertEqual(by_evt["EVT-STALE-LOCK-002"]["status_code"], "STALE_VERSION_CONFLICT")
        self.assertTrue(by_evt["EVT-REVOKE-LIVE-003"]["cache_key_changed"])
        self.assertTrue(by_evt["EVT-REVOKE-LIVE-003"]["revoked_edition_absent_after_revoke"])

    def test_cli_demo_degraded_ask_revoke_ledger_emit_valid_json(self) -> None:
        for cmd in (["demo"], ["degraded"], ["ledger"]):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(cmd)
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["mode"], cmd[0])

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "cli_wal.sqlite3")
            export_path = str(Path(tmpdir) / "receipts.json")

            buf_ask = io.StringIO()
            with contextlib.redirect_stdout(buf_ask):
                rc_ask = cli_main(
                    [
                        "--db",
                        db_path,
                        "ask",
                        "--department",
                        "CARDIOLOGY",
                        "--rank",
                        "ATTENDING",
                        "--query",
                        "非瓣膜性房颤 利伐沙班 CrCl 38 mL/min 怎么减量？",
                    ]
                )
            self.assertEqual(rc_ask, 0)
            ask_json = json.loads(buf_ask.getvalue())
            self.assertEqual(ask_json["receipt"]["decision_status"], "ANSWERED_GROUNDED")

            buf_rev = io.StringIO()
            with contextlib.redirect_stdout(buf_rev):
                rc_rev = cli_main(
                    [
                        "--db",
                        db_path,
                        "revoke",
                        "--edition-id",
                        "GL-CARD-AF-2025-V2",
                        "--expected-version",
                        "1",
                        "--reason",
                        "CLI revocation test",
                    ]
                )
            self.assertEqual(rc_rev, 0)
            rev_json = json.loads(buf_rev.getvalue())
            self.assertTrue(rev_json["mutation"]["accepted"])

            buf_led = io.StringIO()
            with contextlib.redirect_stdout(buf_led):
                rc_led = cli_main(["--db", db_path, "ledger", "--export-json", export_path])
            self.assertEqual(rc_led, 0)
            led_json = json.loads(buf_led.getvalue())
            self.assertGreaterEqual(led_json["receipt_count"], 1)
            self.assertTrue(Path(export_path).is_file())

    def test_http_dispatch_healthz_routes_and_domain_endpoints(self) -> None:
        code_h, health = dispatch("GET", "/healthz", pipeline=self.pipeline)
        self.assertEqual(code_h, 200)
        self.assertEqual(health["status"], "ok")

        code_r, routes = dispatch("GET", "/routes", pipeline=self.pipeline)
        self.assertEqual(code_r, 200)
        route_paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/api/qa/ask", route_paths)
        self.assertIn("/api/editions/revoke", route_paths)

        code_ask, ask_resp = dispatch(
            "POST",
            "/api/qa/ask",
            {
                "session_id": "HTTP-DLG-1",
                "doctor": {
                    "doctor_id": "DOC-ENDO-205",
                    "department": "ENDOCRINOLOGY",
                    "rank": "RESIDENT",
                    "granted_clearances": ["PUBLIC", "DEPT_INTERNAL"],
                },
                "query_timestamp": "2026-06-15T12:00:00Z",
                "turns": [
                    {"turn_id": 1, "speaker": "doctor", "text": "2型糖尿病合并慢性肾脏病患者正在用二甲双胍。"},
                    {"turn_id": 2, "speaker": "doctor", "text": "eGFR<30时该药还能用吗？首选什么SGLT2i？"},
                ],
            },
            pipeline=self.pipeline,
        )
        self.assertEqual(code_ask, 200)
        self.assertEqual(ask_resp["receipt"]["decision_status"], "ANSWERED_GROUNDED")
        self.assertTrue(ask_resp["receipt"]["leakage_report"]["passed"])

        code_led, led_resp = dispatch("GET", "/api/ledger/receipts?limit=10", pipeline=self.pipeline)
        self.assertEqual(code_led, 200)
        self.assertGreaterEqual(led_resp["receipt_count"], 1)

    def test_http_dispatch_live_revocation_propagates_to_subsequent_qa_ask(self) -> None:
        payload = {
            "session_id": "HTTP-REV-PROP",
            "doctor": {
                "doctor_id": "DOC-CARD-102",
                "department": "CARDIOLOGY",
                "rank": "ATTENDING",
                "granted_clearances": ["PUBLIC", "DEPT_INTERNAL"],
            },
            "query_timestamp": "2026-06-15T12:00:00Z",
            "query": "非瓣膜性房颤 利伐沙班 CrCl 38 mL/min 减量 15mg qd",
        }
        code1, res1 = dispatch("POST", "/api/qa/ask", payload, pipeline=self.pipeline)
        self.assertEqual(code1, 200)
        self.assertFalse(res1["receipt"]["abstained"])
        cited_before = {c["edition_id"] for c in res1["receipt"]["citations"]}
        self.assertIn("GL-CARD-AF-2025-V2", cited_before)

        code_rev, rev_resp = dispatch(
            "POST",
            "/api/editions/revoke",
            {
                "edition_id": "GL-CARD-AF-2025-V2",
                "expected_row_version": 1,
                "reason": "Safety bulletin immediate recall",
            },
            pipeline=self.pipeline,
        )
        self.assertEqual(code_rev, 200)
        self.assertTrue(rev_resp["accepted"])

        code2, res2 = dispatch("POST", "/api/qa/ask", payload, pipeline=self.pipeline)
        self.assertEqual(code2, 200)
        cited_after = {c["edition_id"] for c in res2["receipt"]["citations"]}
        self.assertNotIn("GL-CARD-AF-2025-V2", cited_after)
        self.assertTrue(res2["receipt"]["leakage_report"]["passed"])


if __name__ == "__main__":
    unittest.main()
