"""Public service facade for M6 temperature-calibrated evidence reranker."""

from __future__ import annotations

from clinical_rag_guard.clinical_hybrid_search.contracts import RetrievedClauseHit
from clinical_rag_guard.edition_revocation_hub.contracts import ActiveEditionSnapshot
from clinical_rag_guard.evidence_cross_reranker.calibrated_reranker import (
    calibrated_probability,
    compute_expected_calibration_error,
    fit_temperature_scaler,
    rerank_and_ground_answer,
)
from clinical_rag_guard.evidence_cross_reranker.contracts import (
    CalibrationMetrics,
    RerankedAnswerBundle,
    RerankerConfig,
)


class EvidenceCrossRerankerService:
    """Reranks active evidence, calibrates confidence via temperature scaling, and enforces OOD abstention."""

    def __init__(self, config: RerankerConfig | None = None) -> None:
        self._config = config or RerankerConfig()
        self._temperature = self._config.initial_temperature
        self._last_calibration: CalibrationMetrics | None = None

    @property
    def config(self) -> RerankerConfig:
        return self._config

    @property
    def temperature(self) -> float:
        return self._temperature

    @property
    def last_calibration(self) -> CalibrationMetrics | None:
        return self._last_calibration

    def calibrate_temperature(self, validation_logits: list[float], validation_labels: list[int]) -> CalibrationMetrics:
        """Fit temperature scaling parameter on labeled validation pairs and update active temperature."""
        metrics = fit_temperature_scaler(validation_logits, validation_labels)
        if metrics.sample_count > 0:
            self._temperature = metrics.fitted_temperature
            self._last_calibration = metrics
        return metrics

    def rerank_and_answer(
        self,
        *,
        query_text: str,
        hits: tuple[RetrievedClauseHit, ...],
        snapshot: ActiveEditionSnapshot,
        clinical_domain_signal: float,
    ) -> RerankedAnswerBundle:
        """Rerank retrieved hits with active-edition defense-in-depth, OOD rejection, and citation checks."""
        return rerank_and_ground_answer(
            query_text=query_text,
            hits=hits,
            snapshot=snapshot,
            clinical_domain_signal=clinical_domain_signal,
            temperature=self._temperature,
            config=self._config,
        )

    def predict_calibrated_confidence(self, raw_logit: float) -> float:
        """Convert a single raw reranker logit to calibrated probability."""
        return calibrated_probability(
            raw_logit,
            temperature=self._temperature,
            shift=self._config.logit_shift,
        )

    def evaluate_ece(self, probabilities: list[float], labels: list[int], num_bins: int = 10) -> float:
        """Evaluate binned Expected Calibration Error for diagnostic auditing."""
        return compute_expected_calibration_error(probabilities, labels, num_bins=num_bins)
