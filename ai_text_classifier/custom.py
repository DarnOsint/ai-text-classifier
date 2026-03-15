"""
custom.py
=========
CustomClassifier — build, train, predict, and export your own
label/example-based classifier without any external ML dependencies.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class CustomPrediction(BaseModel):
    """Prediction result from CustomClassifier.predict()."""

    label: str = Field(..., description="Predicted label")
    confidence: float = Field(..., ge=0.0, le=1.0)
    scores: dict[str, float] = Field(default_factory=dict)
    is_trained: bool = Field(False, description="Whether the model was trained before prediction")


class ExportedModel(BaseModel):
    """Serialisable representation of a trained CustomClassifier."""

    name: str
    labels: list[str]
    label_bags: dict[str, dict[str, float]]
    label_example_counts: dict[str, int]
    is_trained: bool
    version: str = "1.0.0"


# ---------------------------------------------------------------------------
# CustomClassifier
# ---------------------------------------------------------------------------

class CustomClassifier:
    """
    A simple, trainable text classifier you can configure entirely at runtime.

    Workflow::

        cc = CustomClassifier(name="spam_detector")
        cc.add_label("spam")
        cc.add_label("ham")
        cc.add_example("spam", "Win a free iPhone now!")
        cc.add_example("ham",  "Meeting at 3 pm tomorrow")
        cc.train()
        result = cc.predict("Congratulations, you won a prize!")
        serialised = cc.export()

    Parameters
    ----------
    name : str
        Human-readable name for the classifier.
    """

    def __init__(self, name: str = "custom_classifier") -> None:
        self.name = name
        self._labels: list[str] = []
        self._examples: dict[str, list[str]] = defaultdict(list)
        self._label_bags: dict[str, dict[str, float]] = {}
        self._is_trained: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_label(self, label: str) -> None:
        """
        Register a new classification label.

        Parameters
        ----------
        label : str
        """
        if not label:
            raise ValueError("Label must not be empty.")
        if label not in self._labels:
            self._labels.append(label)
        # Reset training state when schema changes
        self._is_trained = False

    def add_example(self, label: str, text: str) -> None:
        """
        Add a training example for the given label.

        The label must have been registered with :meth:`add_label` first.

        Parameters
        ----------
        label : str
        text : str
        """
        if label not in self._labels:
            raise ValueError(
                f"Label '{label}' is not registered. Call add_label() first."
            )
        if not text.strip():
            raise ValueError("Example text must not be empty.")
        self._examples[label].append(text.strip())
        self._is_trained = False

    def train(self) -> None:
        """
        Build token-frequency bags from all registered examples.

        Must be called before :meth:`predict`. Re-call after adding new
        examples or labels.
        """
        if not self._labels:
            raise RuntimeError("No labels registered. Call add_label() first.")

        self._label_bags = {}
        for label in self._labels:
            bag: dict[str, float] = defaultdict(float)
            for example in self._examples.get(label, []):
                for token in self._tokenize(example):
                    bag[token] += 1.0
            # Normalise by total token count per label
            total = sum(bag.values()) or 1.0
            self._label_bags[label] = {k: v / total for k, v in bag.items()}

        self._is_trained = True

    def predict(self, text: str) -> CustomPrediction:
        """
        Predict the label for the given text.

        :meth:`train` must be called at least once before predicting.

        Parameters
        ----------
        text : str

        Returns
        -------
        CustomPrediction
        """
        if not self._is_trained:
            raise RuntimeError("Model is not trained. Call train() first.")

        text = text.strip()
        if not text:
            raise ValueError("Input text must not be empty.")

        query_tokens = self._tokenize(text)
        scores: dict[str, float] = {}

        for label, bag in self._label_bags.items():
            score = sum(bag.get(t, 0.0) for t in query_tokens)
            scores[label] = score

        total_score = sum(scores.values())
        if total_score == 0:
            # Uniform distribution — no signal
            uniform = 1.0 / max(len(self._labels), 1)
            normalised = {lbl: round(uniform, 4) for lbl in self._labels}
            top_label = self._labels[0] if self._labels else "unknown"
            return CustomPrediction(
                label=top_label,
                confidence=uniform,
                scores=normalised,
                is_trained=self._is_trained,
            )

        normalised = {lbl: round(s / total_score, 4) for lbl, s in scores.items()}
        top_label = max(normalised, key=lambda k: normalised[k])

        return CustomPrediction(
            label=top_label,
            confidence=round(min(normalised[top_label], 1.0), 4),
            scores=normalised,
            is_trained=self._is_trained,
        )

    def export(self) -> dict[str, Any]:
        """
        Export the classifier state as a JSON-serialisable dictionary.

        The exported dict can be stored to disk, loaded later, or passed
        to another system. Use :meth:`from_export` to restore.

        Returns
        -------
        dict
        """
        model = ExportedModel(
            name=self.name,
            labels=self._labels,
            label_bags={lbl: dict(bag) for lbl, bag in self._label_bags.items()},
            label_example_counts={
                lbl: len(exs) for lbl, exs in self._examples.items()
            },
            is_trained=self._is_trained,
        )
        return model.model_dump()

    @classmethod
    def from_export(cls, data: dict[str, Any]) -> "CustomClassifier":
        """
        Restore a CustomClassifier from an exported dict.

        Parameters
        ----------
        data : dict
            A dict previously returned by :meth:`export`.

        Returns
        -------
        CustomClassifier
        """
        model = ExportedModel(**data)
        instance = cls(name=model.name)
        instance._labels = model.labels
        instance._label_bags = {
            lbl: defaultdict(float, bag) for lbl, bag in model.label_bags.items()
        }
        instance._is_trained = model.is_trained
        return instance

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\b\w+\b", text.lower())

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"CustomClassifier(name={self.name!r}, labels={self._labels}, "
            f"trained={self._is_trained})"
        )
