"""Data contracts for M2 doctor multi-turn dialogue coreference resolution."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class CorefConfig:
    """Bounds for conversational history window and medical term expansion."""

    max_history_turns: int = 6
    max_expanded_terms: int = 8

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "CorefConfig":
        data = raw or {}
        return cls(
            max_history_turns=max(1, int(data.get("max_history_turns", 6))),
            max_expanded_terms=max(0, int(data.get("max_expanded_terms", 8))),
        )


@dataclass(frozen=True)
class DialogueTurn:
    """Single conversational utterance in a clinical consultation session."""

    turn_id: int
    speaker: str
    text: str

    @classmethod
    def from_dict(cls, raw: dict[str, Any], default_turn_id: int = 1) -> "DialogueTurn":
        return cls(
            turn_id=int(raw.get("turn_id", default_turn_id)),
            speaker=str(raw.get("speaker", "doctor")),
            text=str(raw.get("text", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CorefLink:
    """Traceable binding from an ambiguous pronoun/reference to a clinical antecedent."""

    mention: str
    resolved_entity: str
    entity_type: str
    source_turn_id: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ResolvedClinicalQuery:
    """Rewritten standalone clinical query ready for ACL-prefiltered hybrid search."""

    session_id: str
    raw_latest_turn: str
    rewritten_query: str
    expanded_terms: tuple[str, ...] = field(default_factory=tuple)
    coref_links: tuple[CorefLink, ...] = field(default_factory=tuple)
    extracted_drugs: tuple[str, ...] = field(default_factory=tuple)
    extracted_conditions: tuple[str, ...] = field(default_factory=tuple)
    clinical_domain_signal: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "raw_latest_turn": self.raw_latest_turn,
            "rewritten_query": self.rewritten_query,
            "expanded_terms": list(self.expanded_terms),
            "coref_links": [link.to_dict() for link in self.coref_links],
            "extracted_drugs": list(self.extracted_drugs),
            "extracted_conditions": list(self.extracted_conditions),
            "clinical_domain_signal": round(self.clinical_domain_signal, 4),
        }
