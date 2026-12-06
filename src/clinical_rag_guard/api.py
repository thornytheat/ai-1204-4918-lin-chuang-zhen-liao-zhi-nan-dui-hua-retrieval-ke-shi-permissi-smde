"""Pure stdlib ThreadingHTTPServer HTTP API and in-process request dispatcher for Clinical RAG Guard."""

from __future__ import annotations

import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from clinical_rag_guard.cli import ClinicalRagPipeline
from clinical_rag_guard.dept_acl_prefilter import (
    AclResourceDescriptor,
    DoctorIdentity,
)
from clinical_rag_guard.dialogue_coref_resolver import DialogueTurn
from clinical_rag_guard.edition_revocation_hub import GuidelineEditionRecord

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service health, SQLite WAL mode, and active digests"},
    {"method": "GET", "path": "/routes", "description": "List all registered HTTP API endpoints"},
    {"method": "POST", "path": "/api/clauses/split", "description": "M1 split guideline body with verbatim [start, end) offsets"},
    {"method": "POST", "path": "/api/dialogue/resolve", "description": "M2 resolve multi-turn doctor coreference and expand query"},
    {"method": "POST", "path": "/api/acl/evaluate", "description": "M3 evaluate department/rank/clearance ACL access and conflicts"},
    {"method": "POST", "path": "/api/search/hybrid", "description": "M4 ACL+revocation pre-filtered BM25+dense RRF hybrid search"},
    {"method": "POST", "path": "/api/editions/register", "description": "M5 register guideline edition with overlap quarantine"},
    {"method": "POST", "path": "/api/editions/revoke", "description": "M5 revoke guideline edition with optimistic locking"},
    {"method": "POST", "path": "/api/editions/succession", "description": "M5 atomic old->new takeover: truncate old window, enable successor, emit change receipt"},
    {"method": "POST", "path": "/api/editions/promote-quarantine", "description": "M5 promote quarantined edition to official ACTIVE with atomic conflict-old closure and receipt"},
    {"method": "GET", "path": "/api/editions/snapshot", "description": "M5 inspect active/revoked editions at query timestamp"},
    {"method": "POST", "path": "/api/acl/permissions/change", "description": "M3 version-checked department permission entry change with stale-submission rejection and receipt"},
    {"method": "GET", "path": "/api/acl/entry", "description": "M3 inspect department permission entry optimistic version state"},
    {"method": "GET", "path": "/api/change-receipts", "description": "M8 list edition succession / quarantine promotion / ACL change result receipts"},
    {"method": "POST", "path": "/api/evidence/rerank", "description": "M6 calibrated cross-rerank with OOD abstention and citations"},
    {"method": "POST", "path": "/api/qa/ask", "description": "Full M1-M7 multi-turn doctor Q&A returning traceable receipt"},
    {"method": "GET", "path": "/api/ledger/receipts", "description": "M7 list persisted Q&A evidence receipts and interceptions"},
    {"method": "POST", "path": "/api/ledger/export", "description": "M7 atomic JSON export of clinical RAG ledger"},
)

_DEFAULT_PIPELINE: ClinicalRagPipeline | None = None


def get_default_pipeline() -> ClinicalRagPipeline:
    """Lazily initialize and bootstrap the process-wide ClinicalRagPipeline."""
    global _DEFAULT_PIPELINE
    if _DEFAULT_PIPELINE is None:
        db_path = os.environ.get("CLINICAL_RAG_DB", ":memory:")
        _DEFAULT_PIPELINE = ClinicalRagPipeline(db_path=db_path)
        _DEFAULT_PIPELINE.bootstrap_sample_corpus()
    return _DEFAULT_PIPELINE


def dispatch(
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    pipeline: ClinicalRagPipeline | None = None,
) -> tuple[int, dict[str, Any]]:
    """Pure HTTP request dispatcher usable both by ThreadingHTTPServer and direct unittest calls."""
    pipe = pipeline or get_default_pipeline()
    parsed = urlparse(path)
    route = parsed.path.rstrip("/") or "/"
    query_params = parse_qs(parsed.query)
    body = payload if isinstance(payload, dict) else {}
    verb = method.upper()

    if verb == "GET" and route == "/healthz":
        return (
            200,
            {
                "status": "ok",
                "service": "clinical_rag_guard",
                "journal_mode": pipe.db.journal_mode(),
                "acl_digest": pipe.acl.compute_acl_digest(),
                "edition_digest": pipe.edition_hub.compute_edition_digest(),
                "editions_total": len(pipe.edition_hub.list_editions()),
            },
        )

    if verb == "GET" and route == "/routes":
        return 200, {"service": "clinical_rag_guard", "routes": list(REGISTERED_ROUTES)}

    if verb == "POST" and route == "/api/clauses/split":
        raw_body = str(body.get("body", ""))
        report = pipe.splitter.split_guideline_edition(
            edition_id=str(body.get("edition_id", "GL-ADHOC-V1")),
            guideline_code=str(body.get("guideline_code", "GL-ADHOC")),
            department=str(body.get("department", "GENERAL")).upper(),
            clearance_level=str(body.get("clearance_level", "PUBLIC")).upper(),
            raw_body=raw_body,
        )
        return 200, report.to_dict()

    if verb == "POST" and route == "/api/dialogue/resolve":
        resolved = pipe.coref.resolve_from_payload(body)
        return 200, resolved.to_dict()

    if verb == "POST" and route == "/api/acl/evaluate":
        doctor = DoctorIdentity.from_dict(body.get("doctor") or {})
        res_raw = body.get("resource") or {}
        descriptor = AclResourceDescriptor(
            resource_id=str(res_raw.get("resource_id", "RES-001")),
            edition_id=str(res_raw.get("edition_id", "ED-001")),
            department=str(res_raw.get("department", "GENERAL")).upper(),
            clearance_level=str(res_raw.get("clearance_level", "PUBLIC")).upper(),
        )
        decision = pipe.acl.evaluate_access(doctor, descriptor)
        return 200, {"acl_digest": pipe.acl.compute_acl_digest(), "decision": decision.to_dict()}

    if verb == "POST" and route == "/api/search/hybrid":
        doctor = DoctorIdentity.from_dict(body.get("doctor") or {})
        query_text = str(body.get("query_text") or body.get("query") or "")
        query_ts = str(body.get("query_timestamp", "2026-06-15T12:00:00Z"))
        scale = float(body.get("bm25_scale_override", 1.0))
        resp = pipe.hybrid_search.search(
            doctor=doctor,
            query_text=query_text,
            query_timestamp=query_ts,
            bm25_scale_override=scale,
        )
        return 200, resp.to_dict()

    if verb == "POST" and route == "/api/editions/register":
        try:
            record = GuidelineEditionRecord.from_dict(body)
        except (KeyError, ValueError) as exc:
            return 400, {"error": f"Invalid edition payload: {exc}"}
        mut = pipe.edition_hub.register_edition(record)
        if mut.accepted:
            pipe.rebuild_clause_index()
        status_code = 200 if mut.accepted else 409
        return status_code, mut.to_dict()

    if verb == "POST" and route == "/api/editions/revoke":
        if "edition_id" not in body or "expected_row_version" not in body:
            return 400, {"error": "edition_id and expected_row_version are required"}
        mut = pipe.edition_hub.revoke_edition(
            edition_id=str(body["edition_id"]),
            expected_row_version=int(body["expected_row_version"]),
            reason=str(body.get("reason", "Clinical safety revocation")),
        )
        status_code = 200 if mut.accepted else (404 if mut.status_code == "EDITION_NOT_FOUND" else 409)
        return status_code, mut.to_dict()

    if verb == "POST" and route == "/api/editions/succession":
        if "old_edition_id" not in body or "expected_old_row_version" not in body:
            return 400, {"error": "old_edition_id and expected_old_row_version are required"}
        successor_record = None
        if isinstance(body.get("successor"), dict):
            try:
                successor_record = GuidelineEditionRecord.from_dict(body["successor"])
            except (KeyError, ValueError) as exc:
                return 400, {"error": f"Invalid successor edition payload: {exc}"}
        try:
            outcome = pipe.succeed_edition(
                old_edition_id=str(body["old_edition_id"]),
                expected_old_row_version=int(body["expected_old_row_version"]),
                successor=successor_record,
                successor_edition_id=(
                    str(body["successor_edition_id"]) if body.get("successor_edition_id") else None
                ),
                expected_successor_row_version=(
                    int(body["expected_successor_row_version"])
                    if body.get("expected_successor_row_version") is not None
                    else None
                ),
                cutover_at=(str(body["cutover_at"]) if body.get("cutover_at") else None),
                mode=str(body.get("mode", "AUTO")),
                actor=str(body.get("actor", "system")),
                reason=str(body.get("reason", "Atomic old->new edition succession")),
            )
        except (ValueError, TypeError) as exc:
            return 400, {"error": f"Invalid succession request: {exc}"}
        return (200 if outcome["accepted"] else 409), outcome

    if verb == "POST" and route == "/api/editions/promote-quarantine":
        if "expected_old_row_version" not in body:
            return 400, {"error": "expected_old_row_version is required"}
        successor_record = None
        if isinstance(body.get("successor"), dict):
            try:
                successor_record = GuidelineEditionRecord.from_dict(body["successor"])
            except (KeyError, ValueError) as exc:
                return 400, {"error": f"Invalid successor edition payload: {exc}"}
        try:
            outcome = pipe.promote_quarantine(
                conflict_id=(str(body["conflict_id"]) if body.get("conflict_id") else None),
                candidate_edition_id=(
                    str(body["candidate_edition_id"]) if body.get("candidate_edition_id") else None
                ),
                old_edition_id=(str(body["old_edition_id"]) if body.get("old_edition_id") else None),
                expected_old_row_version=int(body["expected_old_row_version"]),
                expected_candidate_row_version=(
                    int(body["expected_candidate_row_version"])
                    if body.get("expected_candidate_row_version") is not None
                    else None
                ),
                successor=successor_record,
                cutover_at=(str(body["cutover_at"]) if body.get("cutover_at") else None),
                mode=str(body.get("mode", "AUTO")),
                actor=str(body.get("actor", "governance-admin")),
                reason=str(body.get("reason", "Quarantined edition promoted to official")),
            )
        except (ValueError, TypeError) as exc:
            return 400, {"error": f"Invalid quarantine promotion request: {exc}"}
        return (200 if outcome["accepted"] else 409), outcome

    if verb == "GET" and route == "/api/editions/snapshot":
        ts = (query_params.get("timestamp") or ["2026-06-15T12:00:00Z"])[0]
        snap = pipe.edition_hub.snapshot_at(ts)
        return 200, snap.to_dict()

    if verb == "POST" and route == "/api/acl/permissions/change":
        if "expected_entry_version" not in body or not isinstance(body.get("rules"), list):
            return 400, {"error": "expected_entry_version and rules[] are required"}
        try:
            outcome = pipe.change_department_permissions(
                body["rules"],
                entry_id=str(body.get("entry_id", pipe.acl_entry_id)),
                expected_entry_version=int(body["expected_entry_version"]),
                actor=str(body.get("actor", "system")),
                reason=str(body.get("reason", "Department permission entry change")),
            )
        except (KeyError, ValueError) as exc:
            return 400, {"error": f"Invalid ACL permission change payload: {exc}"}
        return (200 if outcome["accepted"] else 409), outcome

    if verb == "GET" and route == "/api/acl/entry":
        entry_id = (query_params.get("entry_id") or [pipe.acl_entry_id])[0]
        entry = pipe.acl.get_acl_entry(entry_id)
        return 200, {"entry_id": entry_id, "entry": entry, "acl_digest": pipe.acl.compute_acl_digest()}

    if verb == "GET" and route == "/api/change-receipts":
        kind = (query_params.get("kind") or [None])[0]
        limit = int((query_params.get("limit") or ["50"])[0])
        receipts = pipe.list_change_receipts(change_kind=kind, limit=limit)
        return 200, {"receipt_count": len(receipts), "change_kind": kind, "receipts": receipts}

    if verb == "POST" and route == "/api/evidence/rerank":
        doctor = DoctorIdentity.from_dict(body.get("doctor") or {})
        resolved = pipe.coref.resolve_from_payload(body)
        query_ts = str(body.get("query_timestamp", "2026-06-15T12:00:00Z"))
        search_text = pipe.coref.compose_search_text(resolved)
        snap = pipe.edition_hub.snapshot_at(query_ts)
        search_resp = pipe.hybrid_search.search(
            doctor=doctor,
            query_text=search_text,
            query_timestamp=query_ts,
        )
        bundle = pipe.reranker.rerank_and_answer(
            query_text=search_text,
            hits=search_resp.hits,
            snapshot=snap,
            clinical_domain_signal=resolved.clinical_domain_signal,
        )
        return 200, bundle.to_dict()

    if verb == "POST" and route == "/api/qa/ask":
        doctor = DoctorIdentity.from_dict(body.get("doctor") or {})
        session_id = str(body.get("session_id", "API-SESSION-001"))
        query_ts = str(body.get("query_timestamp", "2026-06-15T12:00:00Z"))
        raw_turns = body.get("turns") or []
        turns: list[DialogueTurn] = []
        for idx, item in enumerate(raw_turns, 1):
            if isinstance(item, dict):
                turns.append(DialogueTurn.from_dict(item, default_turn_id=idx))
            elif isinstance(item, str):
                turns.append(DialogueTurn(turn_id=idx, speaker="doctor", text=item))
        if not turns and body.get("query"):
            turns.append(DialogueTurn(turn_id=1, speaker="doctor", text=str(body["query"])))
        outcome = pipe.ask_dialogue(
            session_id=session_id,
            doctor=doctor,
            turns=turns,
            query_timestamp=query_ts,
        )
        return 200, outcome

    if verb == "GET" and route == "/api/ledger/receipts":
        limit = int((query_params.get("limit") or ["50"])[0])
        receipts = pipe.ledger.list_receipts(limit=limit)
        events = [e.to_dict() for e in pipe.ledger.list_interception_events(limit=limit * 5)]
        return 200, {
            "receipt_count": len(receipts),
            "interception_event_count": len(events),
            "receipts": receipts,
        }

    if verb == "POST" and route == "/api/ledger/export":
        export_path = str(body.get("export_path", "./exports/clinical_rag_ledger.json"))
        limit = int(body.get("limit", 200))
        summary = pipe.ledger.export_ledger_json(export_path, limit=limit)
        return 200, summary.to_dict()

    return 404, {"error": f"Route not found: {verb} {route}"}


class ClinicalRagRequestHandler(BaseHTTPRequestHandler):
    """Stdlib HTTP request handler delegating cleanly to pure dispatch()."""

    pipeline: ClinicalRagPipeline | None = None

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        status, payload = dispatch("GET", self.path, None, pipeline=self.pipeline)
        self._send_json(status, payload)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8")) if raw else {}
        except json.JSONDecodeError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Malformed JSON: {exc}"})
            return
        status, payload = dispatch("POST", self.path, body, pipeline=self.pipeline)
        self._send_json(status, payload)

    def log_message(self, format: str, *args: Any) -> None:
        return


def create_http_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    pipeline: ClinicalRagPipeline | None = None,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer bound to host:port."""
    pipe = pipeline or get_default_pipeline()

    class BoundHandler(ClinicalRagRequestHandler):
        pass

    BoundHandler.pipeline = pipe
    return ThreadingHTTPServer((host, port), BoundHandler)


def main() -> None:
    """Start the HTTP API server using environment configuration."""
    host = os.environ.get("CLINICAL_RAG_HOST", "0.0.0.0")
    port = int(os.environ.get("CLINICAL_RAG_PORT", "8000"))
    server = create_http_server(host=host, port=port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
