"""Simple check for summarizer output."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.summarizer import generate_summary


def main() -> None:
    """Generate a short summary using both methods."""
    text = (
        "Artificial intelligence is transforming industries. "
        "Machine learning is a subset of AI. "
        "The weather is sunny today. "
        "AI is being adopted worldwide."
    )

    frequency_summary = generate_summary(text, summary_ratio=0.3, method="frequency")
    tfidf_summary = generate_summary(text, summary_ratio=0.3, method="tfidf")

    assert frequency_summary
    assert tfidf_summary

    print("Summarizer test passed.")
    print("Frequency summary:", frequency_summary)
    print("TF-IDF summary:", tfidf_summary)


if __name__ == "__main__":
    main()
