"""Independent, synthetic illustration of multi-label product feedback."""
from collections import Counter
import re

TERMS = {"access": {"restricted", "unavailable"}, "trust": {"confidence", "unreliable"}}
FIXTURE = [
    ("Access became restricted and the explanation felt unreliable.", {"access", "trust"}),
    ("I have confidence in the updated notification settings.", {"trust"}),
    ("Restricted is the label of an unrelated settings tab.", set()),
    ("The interface opens more quickly.", set()),
]


def label(text):
    tokens = set(re.findall(r"[a-z]+", text.lower()))
    return {name for name, terms in TERMS.items() if tokens & terms}


def summarize(examples):
    estimates = Counter()
    correct = Counter()
    for sentence, annotation in examples:
        labels = label(sentence)
        estimates.update(labels)
        correct.update(labels & annotation)
    return {name: {"predicted_positive": count, "precision": correct[name] / count}
            for name, count in sorted(estimates.items())}


if __name__ == "__main__":
    print(summarize(FIXTURE))
