"""
ai-text-classifier
==================
A flexible text classification library for AI applications.

Modules:
    classifier  - General-purpose TextClassifier
    sentiment   - SentimentAnalyzer for polarity and emotion
    intent      - IntentClassifier for zero/few-shot intent detection
    topic       - TopicClassifier for multi-label topic detection
    custom      - CustomClassifier for user-defined label sets
    pipeline    - ClassificationPipeline for chaining classifiers
"""

from ai_text_classifier.classifier import TextClassifier
from ai_text_classifier.sentiment import SentimentAnalyzer
from ai_text_classifier.intent import IntentClassifier
from ai_text_classifier.topic import TopicClassifier
from ai_text_classifier.custom import CustomClassifier
from ai_text_classifier.pipeline import ClassificationPipeline

__all__ = [
    "TextClassifier",
    "SentimentAnalyzer",
    "IntentClassifier",
    "TopicClassifier",
    "CustomClassifier",
    "ClassificationPipeline",
]

__version__ = "1.0.0"
__author__ = "DarnOsint"
__license__ = "MIT"
