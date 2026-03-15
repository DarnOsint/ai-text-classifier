# ai-text-classifier

## 💖 Support This Project — Donations Keep It Free!
Built for the developer and AI agent community. If this saved you hours of work, please consider donating:
- **Bitcoin (BTC):** `bc1pzwa89e05x3ym25729tdduc0t77ktpe2xf24mwlw6ryamx3dz6v9q478eul`
- **Solana (SOL):** `DScse4Skd1JpW3sc7RrdMeJdZVkUpXw6X98B28Uv9Gmp`

Every contribution keeps this project free and actively maintained. Thank you! 🙏

---

A flexible text classification library for AI applications — sentiment, intent, topic, and custom multi-label classification.

## Features

- **Sentiment Analysis** — Polarity scoring, emotion detection, and positivity checks
- **Intent Classification** — Zero-shot and few-shot intent detection with custom intents
- **Topic Detection** — Multi-label topic classification with keyword extraction
- **Custom Classifiers** — Build and export your own label/example-based classifiers
- **Classification Pipeline** — Chain multiple classifiers, combine and aggregate results

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from ai_text_classifier import TextClassifier

clf = TextClassifier()
result = clf.classify("I absolutely love this new feature!")
print(result)
# {'label': 'positive', 'confidence': 0.94, 'scores': {...}}
```

## Modules

### TextClassifier (`classifier.py`)

```python
from ai_text_classifier.classifier import TextClassifier

clf = TextClassifier()
result    = clf.classify("Great product!")
batch     = clf.classify_batch(["Good", "Bad", "Neutral"])
conf      = clf.get_confidence(result)
explained = clf.explain("I love this")
```

### SentimentAnalyzer (`sentiment.py`)

```python
from ai_text_classifier.sentiment import SentimentAnalyzer

sa = SentimentAnalyzer()
result   = sa.analyze("This is wonderful!")
score    = sa.get_score("I hate Mondays")      # float in [-1, 1]
emotion  = sa.get_emotion("I am so excited!")  # e.g. 'joy'
positive = sa.is_positive("Pretty decent")     # bool
```

### IntentClassifier (`intent.py`)

```python
from ai_text_classifier.intent import IntentClassifier

ic = IntentClassifier()
ic.add_intent("book_flight", ["I want to fly to Paris", "Book me a ticket"])
ic.train_from_examples({"cancel_order": ["Cancel my order", "I want to cancel"]})
intent   = ic.classify_intent("I need to fly to London")
top      = ic.get_top_intents("Book a hotel", n=3)
```

### TopicClassifier (`topic.py`)

```python
from ai_text_classifier.topic import TopicClassifier

tc = TopicClassifier()
topics   = tc.detect_topics("Python is great for machine learning")
top      = tc.get_top_topic("The stock market crashed today")
labels   = tc.multi_label("AI and climate change are hot topics")
keywords = tc.get_keywords("Neural networks power modern AI", n=5)
```

### CustomClassifier (`custom.py`)

```python
from ai_text_classifier.custom import CustomClassifier

cc = CustomClassifier(name="spam_detector")
cc.add_label("spam")
cc.add_label("ham")
cc.add_example("spam", "Win a free iPhone now!")
cc.add_example("ham",  "Meeting at 3pm tomorrow")
cc.train()
pred   = cc.predict("Congratulations, you won!")
export = cc.export()
```

### ClassificationPipeline (`pipeline.py`)

```python
from ai_text_classifier.pipeline import ClassificationPipeline
from ai_text_classifier.sentiment import SentimentAnalyzer
from ai_text_classifier.topic import TopicClassifier

pipe = ClassificationPipeline()
pipe.add_classifier("sentiment", SentimentAnalyzer())
pipe.add_classifier("topic",     TopicClassifier())
results   = pipe.run("Python makes me happy")
combined  = pipe.combine_results(results)
aggregate = pipe.aggregate(["Python makes me happy", "I hate bugs"])
```

## Examples

See the `examples/` directory:
- `examples/classify_text.py` — Basic classification walkthrough
- `examples/custom_classifier.py` — Building a custom spam detector

## License

MIT License — see [LICENSE](LICENSE)
