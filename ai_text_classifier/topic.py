"""
topic.py
========
TopicClassifier — keyword-bag multi-label topic detection with keyword
extraction using term frequency and stop-word filtering.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Topic lexicon
# ---------------------------------------------------------------------------

_TOPIC_KEYWORDS: dict[str, list[str]] = {
    "technology": [
        "software", "hardware", "code", "programming", "python", "javascript",
        "api", "cloud", "server", "database", "algorithm", "machine", "learning",
        "neural", "network", "deep", "artificial", "intelligence", "ai", "data",
        "model", "training", "inference", "framework", "library", "open", "source",
        "developer", "engineering", "system", "platform", "tech", "digital",
        "computing", "computer", "chip", "processor", "gpu", "cpu",
    ],
    "finance": [
        "stock", "market", "invest", "investment", "portfolio", "fund", "equity",
        "bond", "dividend", "crypto", "bitcoin", "blockchain", "currency", "forex",
        "bank", "loan", "interest", "rate", "inflation", "economy", "gdp",
        "revenue", "profit", "loss", "budget", "tax", "financial", "asset",
        "capital", "hedge", "trade", "trading", "exchange",
    ],
    "health": [
        "health", "medical", "medicine", "doctor", "hospital", "patient", "drug",
        "treatment", "therapy", "symptom", "disease", "virus", "vaccine",
        "exercise", "fitness", "nutrition", "diet", "mental", "wellness",
        "clinical", "surgery", "pharmacy", "diagnosis", "research", "study",
        "cancer", "heart", "brain", "blood", "body", "weight", "sleep",
    ],
    "sports": [
        "football", "soccer", "basketball", "tennis", "baseball", "cricket",
        "rugby", "golf", "swimming", "athletics", "olympic", "championship",
        "tournament", "league", "match", "game", "player", "team", "coach",
        "score", "goal", "win", "loss", "season", "trophy", "sport", "athlete",
        "training", "fitness", "race", "track",
    ],
    "politics": [
        "government", "president", "election", "vote", "congress", "senate",
        "policy", "law", "legislation", "democrat", "republican", "party",
        "political", "minister", "parliament", "campaign", "candidate",
        "democracy", "constitution", "rights", "freedom", "taxes", "war",
        "diplomacy", "international", "treaty", "sanctions",
    ],
    "entertainment": [
        "movie", "film", "music", "song", "album", "artist", "actor", "actress",
        "television", "tv", "show", "series", "streaming", "netflix", "spotify",
        "concert", "festival", "award", "oscar", "grammy", "celebrity",
        "entertainment", "media", "video", "game", "gaming", "esports",
        "youtube", "social", "influencer", "podcast",
    ],
    "science": [
        "research", "study", "experiment", "discovery", "physics", "chemistry",
        "biology", "astronomy", "space", "nasa", "planet", "universe", "quantum",
        "particle", "molecule", "gene", "dna", "evolution", "climate", "energy",
        "renewable", "solar", "nuclear", "laboratory", "scientist", "theory",
        "hypothesis", "data", "analysis", "publication",
    ],
    "education": [
        "school", "university", "college", "student", "teacher", "professor",
        "course", "curriculum", "degree", "graduation", "learning", "study",
        "exam", "test", "grade", "class", "lecture", "textbook", "education",
        "knowledge", "skill", "training", "certificate", "online", "elearning",
        "scholarship", "tuition", "campus", "academic",
    ],
    "travel": [
        "travel", "trip", "vacation", "holiday", "flight", "hotel", "resort",
        "destination", "tourism", "tourist", "passport", "visa", "airport",
        "cruise", "backpack", "adventure", "explore", "beach", "mountain",
        "city", "country", "culture", "food", "restaurant", "booking",
    ],
    "food": [
        "food", "recipe", "cooking", "restaurant", "cuisine", "meal", "dish",
        "ingredient", "flavor", "taste", "eat", "drink", "coffee", "tea",
        "wine", "beer", "breakfast", "lunch", "dinner", "snack", "vegetarian",
        "vegan", "organic", "nutrition", "chef", "bake", "grill", "fry",
    ],
}

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "is", "it", "in", "on", "at", "to", "of", "and",
        "or", "but", "for", "with", "this", "that", "was", "are", "be", "been",
        "being", "have", "has", "had", "do", "does", "did", "i", "you", "he",
        "she", "we", "they", "my", "your", "his", "her", "its", "our", "their",
        "me", "him", "us", "them", "will", "would", "could", "should", "may",
        "might", "shall", "can", "not", "no", "so", "if", "as", "by", "from",
        "up", "about", "into", "through", "during", "before", "after", "more",
        "very", "just", "also", "than", "then", "when", "where", "how",
    }
)


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class TopicResult(BaseModel):
    """Result returned by detect_topics() and get_top_topic()."""

    topics: list[str] = Field(default_factory=list, description="Detected topics")
    scores: dict[str, float] = Field(default_factory=dict)
    top_topic: str = Field("unknown", description="Highest-scoring topic")
    confidence: float = Field(0.0, ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# TopicClassifier
# ---------------------------------------------------------------------------

class TopicClassifier:
    """
    Keyword-overlap topic classifier supporting multi-label output and
    keyword extraction via term-frequency scoring.

    Parameters
    ----------
    threshold : float
        Minimum normalised overlap score to include a topic (default 0.02).
    max_topics : int
        Maximum number of labels returned by multi_label() (default 5).
    """

    def __init__(self, threshold: float = 0.02, max_topics: int = 5) -> None:
        self.threshold = threshold
        self.max_topics = max_topics

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_topics(self, text: str) -> TopicResult:
        """
        Detect all topics present in the text above the threshold.

        Parameters
        ----------
        text : str

        Returns
        -------
        TopicResult
        """
        text = text.strip()
        if not text:
            raise ValueError("Input text must not be empty.")

        scores = self._score_topics(text)
        above = {t: s for t, s in scores.items() if s >= self.threshold}
        sorted_topics = sorted(above, key=lambda k: above[k], reverse=True)

        top = sorted_topics[0] if sorted_topics else "unknown"
        conf = round(above.get(top, 0.0), 4)

        return TopicResult(
            topics=sorted_topics,
            scores={k: round(v, 4) for k, v in scores.items()},
            top_topic=top,
            confidence=conf,
        )

    def get_top_topic(self, text: str) -> dict[str, Any]:
        """
        Return the single highest-scoring topic as a plain dict.

        Parameters
        ----------
        text : str

        Returns
        -------
        dict with keys ``topic`` and ``confidence``
        """
        result = self.detect_topics(text)
        return {"topic": result.top_topic, "confidence": result.confidence}

    def multi_label(self, text: str) -> list[str]:
        """
        Return up to ``max_topics`` topic labels for the text.

        Parameters
        ----------
        text : str

        Returns
        -------
        list[str]
        """
        result = self.detect_topics(text)
        return result.topics[: self.max_topics]

    def get_keywords(self, text: str, n: int = 10) -> list[str]:
        """
        Extract the top *n* content keywords from the text.

        Keywords are ranked by normalised term frequency, with stop words
        and single-character tokens removed.

        Parameters
        ----------
        text : str
        n : int
            Number of keywords to return (default 10).

        Returns
        -------
        list[str]
        """
        text = text.strip()
        if not text:
            raise ValueError("Input text must not be empty.")

        tokens = re.findall(r"\b\w+\b", text.lower())
        filtered = [t for t in tokens if t not in _STOP_WORDS and len(t) > 2]
        counts = Counter(filtered)

        total = sum(counts.values()) or 1
        scored = {word: count / total for word, count in counts.items()}
        return [w for w, _ in sorted(scored.items(), key=lambda x: x[1], reverse=True)][:n]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\b\w+\b", text.lower())

    def _score_topics(self, text: str) -> dict[str, float]:
        tokens = self._tokenize(text)
        token_set = set(tokens)
        total_tokens = max(len(tokens), 1)
        scores: dict[str, float] = {}

        for topic, keywords in _TOPIC_KEYWORDS.items():
            kw_set = set(keywords)
            overlap = sum(1 for t in token_set if t in kw_set)
            # Normalise by sqrt of keyword list length to balance long lists
            norm = math.sqrt(len(kw_set))
            scores[topic] = overlap / norm if norm > 0 else 0.0

        return scores
