"""Public facade for M2 multi-turn doctor dialogue coreference resolution and query expansion."""

from clinical_rag_guard.dialogue_coref_resolver.contracts import (
    CorefConfig,
    CorefLink,
    DialogueTurn,
    ResolvedClinicalQuery,
)
from clinical_rag_guard.dialogue_coref_resolver.service import DialogueCorefResolverService

__all__ = [
    "CorefConfig",
    "CorefLink",
    "DialogueCorefResolverService",
    "DialogueTurn",
    "ResolvedClinicalQuery",
]
