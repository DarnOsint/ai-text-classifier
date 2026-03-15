"""
classifier.py
=============
General-purpose TextClassifier that wraps sentiment, intent, and topic
classification into a single unified interface.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from ai_text_classifier.sentiment import SentimentAnalyzer
from ai_text_classifier.topic import TopicClassifier


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class ClassificationResult(BaseModel):
    """Result returned by TextClassifier.classify()."""

    label: str = Field(..., description="Primary predicted label")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score [0, 1]")
    scores: dict[str, float] = Field(default_factory=dict, description="Per-label scores")
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExplanationResult(BaseModel):
    """Human-readable explanation of a classification."""

    label: str
    confidence: float
    reasoning: str
    top_features: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# TextClassifier
# ---------------------------------------------------------------------------

class TextClassifier:
    """
    Unified text classifier that combines sentiment and topic signals to
    produce a single top-level label with a confidence score.

    Parameters
    ----------
    mode : str
        One of ``"auto"``, ``"sentiment"``, or ``"topic"``.
        In ``"auto"`` mode the classifier uses both analyzers and picks the
        higher-confidence result.
    """

    _STOP_WORDS: frozenset[str] = frozenset(
        {
            "the", "a", "an", "is", "it", "in", "on", "at", "to", "of",
            "and", "or", "but", "for", "with", "this", "that", "was", "are",
            "be", "been", "being", "have", "has", "had", "do", "does", "did",
            "i", "you", "he", "she", "we", "they", "my", "your", "his",
            "her", "its", "our", "their", "me", "him", "us", "them",
        }
    )

    def __init__(self, mode: str = "auto") -> None:
        if mode not in {"auto", "sentiment", "topic"}:
            raise ValueError("mode must be 'auto', 'sentiment', or 'topic'")
        self.mode = mode
        self._sentiment = SentimentAnalyzer()
        self._topic = TopicClassifier()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify(self, text: str) -> ClassificationResult:
        """
        Classify a single piece of text.

        Parameters
        ----------
        text : str
            The input text to classify.

        Returns
        -------
        ClassificationResult
        """
        text = text.strip()
        if not text:
            raise ValueError("Input text must not be empty.")

        sentiment_result = self._sentiment.analyze(text)
        topic_result = self._topic.get_top_topic(text)

        sentiment_score = abs(sentiment_result.score)
        topic_score = topic_result.get("confidence", 0.0)

        scores: dict[str, float] = {}

        # Build unified scores dict
        scores[sentiment_result.label] = round(sentiment_score, 4)
        if topic_result.get("topic"):
            scores[topic_result["topic"]] = round(topic_score, 4)

        # Pick primary label based on mode
        if self.mode == "sentiment":
            label = sentiment_result.label
            confidence = min(sentiment_score, 1.0)
        elif self.mode == "topic":
            label = topic_result.get("topic", "unknown")
            confidence = topic_score
        else:  # auto
            if sentiment_score >= topic_score:
                label = sentiment_result.label
                confidence = sentiment_score
            else:
                label = topic_result.get("topic", "unknown")
                confidence = topic_score

        confidence = round(min(confidence, 1.0), 4)

        return ClassificationResult(
            label=label,
            confidence=confidence,
            scores=scores,
            metadata={
                "sentiment": sentiment_result.model_dump(),
                "topic": topic_result,
                "mode": self.mode,
            },
        )

    def classify_batch(self, texts: list[str]) -> list[ClassificationResult]:
        """
        Classify a list of texts.

        Parameters
        ----------
        texts : list[str]
            A list of input strings.

        Returns
        -------
        list[ClassificationResult]
        """
        if not texts:
            return []
        return [self.classify(t) for t in texts]

    def get_confidence(self, result: ClassificationResult) -> float:
        """
        Extract the confidence score from a ClassificationResult.

        Parameters
        ----------
        result : ClassificationResult

        Returns
        -------
        float
            Confidence in [0, 1].
        """
        return result.confidence

    def explain(self, text: str) -> ExplanationResult:
        """
        Return a human-readable explanation of the classification decision.

        Parameters
        ----------
        text : str

        Returns
        -------
        ExplanationResult
        """
        result = self.classify(text)
        tokens = re.findall(r"\b\w+\b", text.lower())
        features = [t for t in tokens if t not in self._STOP_WORDS][:5]

        sentiment_meta = result.metadata.get("sentiment", {})
        topic_meta = result.metadata.get("topic", {})

        parts: list[str] = []
        parts.append(
            f"The text was classified as '{result.label}' "
            f"with {result.confidence:.0%} confidence."
        )

        sentiment_label = sentiment_meta.get("label", "unknown")
        sentiment_score = sentiment_meta.get("score", 0.0)
        parts.append(
            f"Sentiment analysis detected '{sentiment_label}' "
            f"(score {sentiment_score:+.3f})."
        )

        if topic_meta.get("topic"):
            parts.append(
                f"Topic detection found '{topic_meta['topic']}' "
                f"(confidence {topic_meta.get('confidence', 0):.0%})."
            )

        reasoning = " ".join(parts)

        return ExplanationResult(
            label=result.label,
            confidence=result.confidence,
            reasoning=reasoning,
            top_features=features,
        )
