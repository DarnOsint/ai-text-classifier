"""
pipeline.py
===========
ClassificationPipeline — chain multiple classifiers, run them over text,
combine their results, and aggregate over a corpus.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Classifier protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class Classifiable(Protocol):
    """Duck-type protocol: any object with a callable that accepts a str."""

    def analyze(self, text: str) -> Any: ...


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class PipelineStepResult(BaseModel):
    """Result of a single classifier step inside the pipeline."""

    name: str = Field(..., description="Classifier name/key")
    label: str = Field(..., description="Top predicted label from this step")
    confidence: float = Field(..., ge=0.0, le=1.0)
    raw: dict[str, Any] = Field(default_factory=dict, description="Full raw output")


class PipelineResult(BaseModel):
    """Aggregated result from all classifiers for a single text."""

    text: str
    steps: list[PipelineStepResult] = Field(default_factory=list)
    combined_label: str = Field("unknown", description="Majority-vote combined label")
    combined_confidence: float = Field(0.0, ge=0.0, le=1.0)


class AggregateReport(BaseModel):
    """Summary statistics from running the pipeline over a list of texts."""

    total_texts: int
    label_counts: dict[str, int] = Field(default_factory=dict)
    label_percentages: dict[str, float] = Field(default_factory=dict)
    most_common_label: str = "unknown"
    avg_confidence: float = 0.0
    results: list[PipelineResult] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# ClassificationPipeline
# ---------------------------------------------------------------------------

class ClassificationPipeline:
    """
    A composable pipeline that runs multiple classifiers over text and
    combines their outputs into a single unified result.

    Usage::

        pipe = ClassificationPipeline()
        pipe.add_classifier("sentiment", SentimentAnalyzer())
        pipe.add_classifier("topic",     TopicClassifier())
        result   = pipe.run("Python makes me happy")
        combined = pipe.combine_results(result.steps)
        report   = pipe.aggregate(["I love Python", "Markets crashed"])

    Classifiers are called via ``analyze(text)`` if available, falling back
    to ``classify(text)``, then ``detect_topics(text)`` / ``classify_intent()``.
    """

    def __init__(self) -> None:
        self._classifiers: dict[str, Any] = {}
        self._order: list[str] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_classifier(self, name: str, classifier: Any) -> None:
        """
        Register a classifier under *name*.

        Parameters
        ----------
        name : str
            Unique key for this classifier step.
        classifier : Any
            An object exposing one of: ``analyze()``, ``classify()``,
            ``detect_topics()``, or ``classify_intent()``.
        """
        if not name:
            raise ValueError("Classifier name must not be empty.")
        self._classifiers[name] = classifier
        if name not in self._order:
            self._order.append(name)

    def run(self, text: str) -> PipelineResult:
        """
        Run all registered classifiers on *text* and return a
        :class:`PipelineResult`.

        Parameters
        ----------
        text : str

        Returns
        -------
        PipelineResult
        """
        text = text.strip()
        if not text:
            raise ValueError("Input text must not be empty.")

        steps: list[PipelineStepResult] = []

        for name in self._order:
            clf = self._classifiers[name]
            raw, label, confidence = self._call_classifier(clf, text)
            steps.append(
                PipelineStepResult(
                    name=name,
                    label=label,
                    confidence=confidence,
                    raw=raw,
                )
            )

        combined = self.combine_results(steps)
        return PipelineResult(
            text=text,
            steps=steps,
            combined_label=combined["label"],
            combined_confidence=combined["confidence"],
        )

    def combine_results(
        self, steps: list[PipelineStepResult]
    ) -> dict[str, Any]:
        """
        Combine a list of step results via confidence-weighted voting.

        Parameters
        ----------
        steps : list[PipelineStepResult]

        Returns
        -------
        dict with keys ``label`` and ``confidence``
        """
        if not steps:
            return {"label": "unknown", "confidence": 0.0}

        # Weighted vote: label -> total weight
        vote: dict[str, float] = {}
        for step in steps:
            vote[step.label] = vote.get(step.label, 0.0) + step.confidence

        total = sum(vote.values()) or 1.0
        best_label = max(vote, key=lambda k: vote[k])
        best_conf = round(vote[best_label] / total, 4)

        return {"label": best_label, "confidence": best_conf}

    def aggregate(self, texts: list[str]) -> AggregateReport:
        """
        Run the pipeline over a list of texts and produce summary statistics.

        Parameters
        ----------
        texts : list[str]

        Returns
        -------
        AggregateReport
        """
        if not texts:
            return AggregateReport(total_texts=0)

        results: list[PipelineResult] = []
        label_counts: dict[str, int] = {}
        conf_total = 0.0

        for text in texts:
            try:
                result = self.run(text)
                results.append(result)
                lbl = result.combined_label
                label_counts[lbl] = label_counts.get(lbl, 0) + 1
                conf_total += result.combined_confidence
            except ValueError:
                continue

        total = len(results)
        if total == 0:
            return AggregateReport(total_texts=0)

        label_percentages = {
            lbl: round(cnt / total * 100, 2)
            for lbl, cnt in label_counts.items()
        }
        most_common = max(label_counts, key=lambda k: label_counts[k])
        avg_conf = round(conf_total / total, 4)

        return AggregateReport(
            total_texts=total,
            label_counts=label_counts,
            label_percentages=label_percentages,
            most_common_label=most_common,
            avg_confidence=avg_conf,
            results=results,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _call_classifier(
        clf: Any, text: str
    ) -> tuple[dict[str, Any], str, float]:
        """
        Try known method names on *clf* in priority order and return
        ``(raw_dict, label, confidence)``.
        """
        raw: dict[str, Any] = {}
        label = "unknown"
        confidence = 0.0

        # 1. analyze() — SentimentAnalyzer, etc.
        if hasattr(clf, "analyze"):
            result = clf.analyze(text)
            raw = result.model_dump() if hasattr(result, "model_dump") else dict(result)
            label = raw.get("label", "unknown")
            confidence = float(raw.get("score", raw.get("confidence", 0.0)))
            if confidence < 0:
                confidence = abs(confidence)

        # 2. classify() — TextClassifier, CustomClassifier
        elif hasattr(clf, "classify"):
            result = clf.classify(text)
            raw = result.model_dump() if hasattr(result, "model_dump") else dict(result)
            label = raw.get("label", "unknown")
            confidence = float(raw.get("confidence", 0.0))

        # 3. detect_topics() — TopicClassifier
        elif hasattr(clf, "detect_topics"):
            result = clf.detect_topics(text)
            raw = result.model_dump() if hasattr(result, "model_dump") else dict(result)
            label = raw.get("top_topic", "unknown")
            confidence = float(raw.get("confidence", 0.0))

        # 4. classify_intent() — IntentClassifier
        elif hasattr(clf, "classify_intent"):
            result = clf.classify_intent(text)
            raw = result.model_dump() if hasattr(result, "model_dump") else dict(result)
            label = raw.get("intent", "unknown")
            confidence = float(raw.get("confidence", 0.0))

        # 5. predict() — CustomClassifier (trained)
        elif hasattr(clf, "predict"):
            result = clf.predict(text)
            raw = result.model_dump() if hasattr(result, "model_dump") else dict(result)
            label = raw.get("label", "unknown")
            confidence = float(raw.get("confidence", 0.0))

        confidence = round(min(max(confidence, 0.0), 1.0), 4)
        return raw, label, confidence

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return f"ClassificationPipeline(classifiers={self._order})"

    def __len__(self) -> int:
        return len(self._classifiers)
