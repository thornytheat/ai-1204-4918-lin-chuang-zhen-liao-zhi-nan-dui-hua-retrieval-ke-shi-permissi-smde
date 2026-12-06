"""Public service facade for M2 doctor multi-turn dialogue coreference resolution."""

from __future__ import annotations

from typing import Any

from clinical_rag_guard.dialogue_coref_resolver.contracts import (
    CorefConfig,
    DialogueTurn,
    ResolvedClinicalQuery,
)
from clinical_rag_guard.dialogue_coref_resolver.coref_rewriter import (
    extract_turn_antecedents,
    rewrite_clinical_dialogue,
)


class DialogueCorefResolverService:
    """Resolves doctor follow-up pronouns and expands clinical query terminology."""

    def __init__(self, config: CorefConfig | None = None) -> None:
        self._config = config or CorefConfig()

    @property
    def config(self) -> CorefConfig:
        return self._config

    def resolve_dialogue(self, session_id: str, turns: list[DialogueTurn]) -> ResolvedClinicalQuery:
        """Resolve an ordered list of DialogueTurn objects into a standalone clinical query."""
        return rewrite_clinical_dialogue(session_id=session_id, turns=turns, config=self._config)

    def resolve_from_payload(self, payload: dict[str, Any]) -> ResolvedClinicalQuery:
        """Resolve dialogue directly from a JSON/HTTP request dictionary."""
        session_id = str(payload.get("session_id", "session-anonymous"))
        raw_turns = payload.get("turns") or []
        turns: list[DialogueTurn] = []
        if isinstance(raw_turns, list):
            for idx, item in enumerate(raw_turns, 1):
                if isinstance(item, DialogueTurn):
                    turns.append(item)
                elif isinstance(item, dict):
                    turns.append(DialogueTurn.from_dict(item, default_turn_id=idx))
                elif isinstance(item, str):
                    turns.append(DialogueTurn(turn_id=idx, speaker="doctor", text=item))
        if not turns and payload.get("query"):
            turns.append(DialogueTurn(turn_id=1, speaker="doctor", text=str(payload["query"])))
        return self.resolve_dialogue(session_id=session_id, turns=turns)

    def extract_clinical_entities(self, text: str) -> dict[str, list[str]]:
        """Extract recognized drug and condition entities from an isolated clinical utterance."""
        turn = DialogueTurn(turn_id=1, speaker="doctor", text=text)
        records = extract_turn_antecedents(turn)
        drugs = [r.entity for r in records if r.entity_type == "drug"]
        conditions = [r.entity for r in records if r.entity_type == "condition"]
        return {"drugs": drugs, "conditions": conditions}

    def compose_search_text(self, resolved: ResolvedClinicalQuery) -> str:
        """Combine rewritten standalone query with bounded clinical expansion terms."""
        if not resolved.expanded_terms:
            return resolved.rewritten_query
        return f"{resolved.rewritten_query} {' '.join(resolved.expanded_terms)}"
