"""
intent.py
=========
IntentClassifier — zero-shot and few-shot intent detection using keyword
overlap and cosine-like similarity on token bags.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Built-in intent seed examples
# ---------------------------------------------------------------------------

_DEFAULT_INTENTS: dict[str, list[str]] = {
    "greeting":       ["hello", "hi", "hey", "good morning", "good evening", "howdy"],
    "farewell":       ["bye", "goodbye", "see you", "take care", "later", "farewell"],
    "help_request":   ["help me", "i need help", "can you help", "assist me", "support"],
    "complaint":      ["this is terrible", "i am unhappy", "this sucks", "worst experience", "i hate this"],
    "compliment":     ["great job", "well done", "you are awesome", "love this", "amazing work"],
    "question":       ["what is", "how do", "why is", "when does", "who is", "can you tell me"],
    "order_status":   ["where is my order", "track my package", "order status", "when will it arrive"],
    "cancel_order":   ["cancel my order", "i want to cancel", "stop my subscription", "refund"],
    "book_flight":    ["book a flight", "i want to fly", "flight to", "plane ticket", "book me a ticket"],
    "book_hotel":     ["book a hotel", "hotel reservation", "room booking", "find me a hotel"],
    "weather_query":  ["what is the weather", "will it rain", "temperature today", "weather forecast"],
    "product_info":   ["tell me about", "product details", "features of", "what does it do", "specifications"],
    "pricing":        ["how much does it cost", "price of", "how much is", "pricing", "subscription cost"],
}


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class IntentResult(BaseModel):
    """Result from classify_intent()."""

    intent: str = Field(..., description="Top predicted intent label")
    confidence: float = Field(..., ge=0.0, le=1.0)
    scores: dict[str, float] = Field(default_factory=dict)


class TopIntentsResult(BaseModel):
    """Result from get_top_intents()."""

    intents: list[IntentResult] = Field(default_factory=list)
    text: str = ""


# ---------------------------------------------------------------------------
# IntentClassifier
# ---------------------------------------------------------------------------

class IntentClassifier:
    """
    Keyword-bag intent classifier with support for custom intents and
    few-shot training via example sentences.

    Parameters
    ----------
    threshold : float
        Minimum similarity score to assign a label (default 0.05).
    """

    def __init__(self, threshold: float = 0.05) -> None:
        self.threshold = threshold
        # intent -> token bag (word -> count)
        self._intent_bags: dict[str, dict[str, float]] = {}
        self._intent_examples: dict[str, list[str]] = defaultdict(list)

        # Seed with defaults
        for intent, examples in _DEFAULT_INTENTS.items():
            for ex in examples:
                self.add_intent(intent, [ex])

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify_intent(self, text: str) -> IntentResult:
        """
        Classify the intent of a single text.

        Parameters
        ----------
        text : str

        Returns
        -------
        IntentResult
        """
        text = text.strip()
        if not text:
            raise ValueError("Input text must not be empty.")

        scores = self._score_all(text)
        if not scores:
            return IntentResult(intent="unknown", confidence=0.0, scores={})

        best_intent = max(scores, key=lambda k: scores[k])
        best_score = scores[best_intent]

        if best_score < self.threshold:
            return IntentResult(intent="unknown", confidence=best_score, scores=scores)

        return IntentResult(
            intent=best_intent,
            confidence=round(min(best_score, 1.0), 4),
            scores={k: round(v, 4) for k, v in scores.items()},
        )

    def get_top_intents(self, text: str, n: int = 3) -> TopIntentsResult:
        """
        Return the top *n* intents sorted by descending confidence.

        Parameters
        ----------
        text : str
        n : int
            Number of top intents to return (default 3).

        Returns
        -------
        TopIntentsResult
        """
        text = text.strip()
        if not text:
            raise ValueError("Input text must not be empty.")

        scores = self._score_all(text)
        sorted_intents = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n]

        results = [
            IntentResult(
                intent=intent,
                confidence=round(min(score, 1.0), 4),
                scores={},
            )
            for intent, score in sorted_intents
        ]

        return TopIntentsResult(intents=results, text=text)

    def add_intent(self, intent: str, examples: list[str]) -> None:
        """
        Add or extend an intent with new example phrases.

        Parameters
        ----------
        intent : str
            Label name.
        examples : list[str]
            List of example phrases to associate with this intent.
        """
        if not intent:
            raise ValueError("Intent label must not be empty.")

        self._intent_examples[intent].extend(examples)
        if intent not in self._intent_bags:
            self._intent_bags[intent] = defaultdict(float)

        for ex in examples:
            for token in self._tokenize(ex):
                self._intent_bags[intent][token] += 1.0

    def train_from_examples(self, examples: dict[str, list[str]]) -> None:
        """
        Bulk-load intents from a mapping of ``{intent: [examples]}``.

        Parameters
        ----------
        examples : dict[str, list[str]]
        """
        for intent, phrases in examples.items():
            self.add_intent(intent, phrases)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\b\w+\b", text.lower())

    def _score_all(self, text: str) -> dict[str, float]:
        """Compute similarity scores between *text* and all known intents."""
        query_tokens = set(self._tokenize(text))
        scores: dict[str, float] = {}

        for intent, bag in self._intent_bags.items():
            if not bag:
                continue
            overlap = sum(bag.get(t, 0.0) for t in query_tokens)
            norm = (len(query_tokens) ** 0.5) * (sum(v ** 2 for v in bag.values()) ** 0.5)
            scores[intent] = overlap / norm if norm > 0 else 0.0

        return scores
