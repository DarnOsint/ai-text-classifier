"""
sentiment.py
============
Rule-based SentimentAnalyzer providing polarity scoring, emotion detection,
and positivity checks — no external ML dependencies required.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Lexicons
# ---------------------------------------------------------------------------

_POSITIVE_WORDS: dict[str, float] = {
    "love": 0.9, "excellent": 0.9, "outstanding": 0.9, "amazing": 0.85,
    "awesome": 0.85, "fantastic": 0.85, "wonderful": 0.85, "brilliant": 0.85,
    "superb": 0.8, "great": 0.8, "good": 0.7, "nice": 0.65, "pleasant": 0.65,
    "happy": 0.75, "joy": 0.8, "joyful": 0.8, "glad": 0.7, "pleased": 0.65,
    "delighted": 0.8, "excited": 0.78, "thrilled": 0.82, "grateful": 0.75,
    "thankful": 0.72, "positive": 0.6, "helpful": 0.6, "useful": 0.55,
    "perfect": 0.88, "best": 0.82, "recommend": 0.65, "like": 0.55,
    "enjoy": 0.7, "fun": 0.65, "innovative": 0.65, "impressive": 0.75,
    "reliable": 0.6, "efficient": 0.6, "effective": 0.6, "beautiful": 0.75,
}

_NEGATIVE_WORDS: dict[str, float] = {
    "hate": -0.9, "terrible": -0.9, "horrible": -0.9, "awful": -0.88,
    "dreadful": -0.85, "disgusting": -0.9, "appalling": -0.88,
    "bad": -0.7, "poor": -0.65, "mediocre": -0.5, "disappointing": -0.72,
    "disappointed": -0.72, "sad": -0.7, "unhappy": -0.72, "angry": -0.75,
    "furious": -0.85, "frustrated": -0.7, "annoyed": -0.65, "irritated": -0.65,
    "boring": -0.6, "useless": -0.75, "waste": -0.7, "broken": -0.7,
    "worst": -0.88, "fail": -0.75, "failed": -0.75, "ugly": -0.7,
    "slow": -0.5, "laggy": -0.6, "buggy": -0.65, "expensive": -0.5,
    "overpriced": -0.65, "scam": -0.9, "fraud": -0.9, "lie": -0.8,
    "misleading": -0.75, "wrong": -0.6, "error": -0.55, "problem": -0.55,
}

_EMOTION_MAP: dict[str, list[str]] = {
    "joy":       ["happy", "joy", "joyful", "glad", "delighted", "excited", "thrilled", "love", "fun"],
    "anger":     ["angry", "furious", "hate", "annoyed", "irritated", "mad", "rage"],
    "sadness":   ["sad", "unhappy", "disappointed", "depressed", "miserable", "lonely", "cry"],
    "fear":      ["afraid", "scared", "terrified", "anxious", "nervous", "worried", "panic"],
    "surprise":  ["surprised", "shocked", "amazed", "astonished", "unexpected", "wow"],
    "disgust":   ["disgusting", "revolting", "appalling", "gross", "horrible", "awful"],
    "trust":     ["reliable", "trustworthy", "honest", "safe", "secure", "confident"],
    "anticipation": ["excited", "eager", "hopeful", "looking forward", "expect", "anticipate"],
}

_NEGATION_WORDS: frozenset[str] = frozenset(
    {"not", "no", "never", "neither", "nor", "nothing", "nobody", "nowhere",
     "cannot", "can't", "won't", "don't", "doesn't", "didn't", "isn't",
     "wasn't", "aren't", "weren't", "shouldn't", "couldn't", "wouldn't"}
)

_INTENSIFIERS: dict[str, float] = {
    "very": 1.3, "extremely": 1.5, "incredibly": 1.5, "absolutely": 1.4,
    "totally": 1.3, "utterly": 1.4, "really": 1.2, "so": 1.2, "quite": 1.1,
    "slightly": 0.8, "somewhat": 0.85, "barely": 0.7, "hardly": 0.6,
}


# ---------------------------------------------------------------------------
# Pydantic model
# ---------------------------------------------------------------------------

class SentimentResult(BaseModel):
    """Result returned by SentimentAnalyzer.analyze()."""

    label: Literal["positive", "negative", "neutral"] = Field(
        ..., description="Sentiment polarity label"
    )
    score: float = Field(..., ge=-1.0, le=1.0, description="Polarity score [-1, 1]")
    emotion: str = Field(..., description="Detected primary emotion")
    is_positive: bool = Field(..., description="True if sentiment is positive")
    word_scores: dict[str, float] = Field(
        default_factory=dict, description="Individual token scores"
    )


# ---------------------------------------------------------------------------
# SentimentAnalyzer
# ---------------------------------------------------------------------------

class SentimentAnalyzer:
    """
    Lexicon-based sentiment analyzer.

    Supports negation handling, intensity boosting, and primary emotion
    detection based on a keyword-to-emotion mapping.
    """

    _THRESHOLD_POSITIVE = 0.05
    _THRESHOLD_NEGATIVE = -0.05

    def analyze(self, text: str) -> SentimentResult:
        """
        Analyze the sentiment of the given text.

        Parameters
        ----------
        text : str

        Returns
        -------
        SentimentResult
        """
        text = text.strip()
        if not text:
            raise ValueError("Input text must not be empty.")

        score, word_scores = self._score_text(text)
        score = round(max(-1.0, min(1.0, score)), 4)

        if score >= self._THRESHOLD_POSITIVE:
            label: Literal["positive", "negative", "neutral"] = "positive"
        elif score <= self._THRESHOLD_NEGATIVE:
            label = "negative"
        else:
            label = "neutral"

        emotion = self._detect_emotion(text)

        return SentimentResult(
            label=label,
            score=score,
            emotion=emotion,
            is_positive=label == "positive",
            word_scores=word_scores,
        )

    def get_score(self, text: str) -> float:
        """
        Return the raw polarity score for *text* in the range [-1, 1].

        Parameters
        ----------
        text : str

        Returns
        -------
        float
        """
        return self.analyze(text).score

    def get_emotion(self, text: str) -> str:
        """
        Return the primary detected emotion for *text*.

        Possible values: joy, anger, sadness, fear, surprise, disgust,
        trust, anticipation, neutral.

        Parameters
        ----------
        text : str

        Returns
        -------
        str
        """
        return self._detect_emotion(text.strip())

    def is_positive(self, text: str) -> bool:
        """
        Return ``True`` if the text has a positive sentiment.

        Parameters
        ----------
        text : str

        Returns
        -------
        bool
        """
        return self.analyze(text).is_positive

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"\b\w+\b", text.lower())

    def _score_text(self, text: str) -> tuple[float, dict[str, float]]:
        tokens = self._tokenize(text)
        total = 0.0
        word_scores: dict[str, float] = {}
        negated = False
        intensifier = 1.0

        for i, token in enumerate(tokens):
            if token in _NEGATION_WORDS:
                negated = True
                continue
            if token in _INTENSIFIERS:
                intensifier = _INTENSIFIERS[token]
                continue

            val = 0.0
            if token in _POSITIVE_WORDS:
                val = _POSITIVE_WORDS[token]
            elif token in _NEGATIVE_WORDS:
                val = _NEGATIVE_WORDS[token]

            if val != 0.0:
                val *= intensifier
                if negated:
                    val = -val * 0.8  # flip with slight dampening
                word_scores[token] = round(val, 4)
                total += val

            # Reset modifiers after a sentiment word or after 3 tokens
            if val != 0.0 or (i > 0 and i % 3 == 0):
                negated = False
                intensifier = 1.0

        count = max(len([v for v in word_scores.values() if v != 0.0]), 1)
        return total / count, word_scores

    def _detect_emotion(self, text: str) -> str:
        tokens = set(re.findall(r"\b\w+\b", text.lower()))
        best_emotion = "neutral"
        best_count = 0

        for emotion, keywords in _EMOTION_MAP.items():
            count = sum(1 for kw in keywords if kw in tokens)
            if count > best_count:
                best_count = count
                best_emotion = emotion

        return best_emotion
