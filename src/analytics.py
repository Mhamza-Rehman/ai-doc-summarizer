"""Analytics helpers for tracking and reporting summarization outputs.

This module provides small utility functions for inspecting document text.
It builds on the preprocessing and summarization modules to keep the logic
modular, readable, and easy for beginners to follow.
"""

from __future__ import annotations

from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocessing import preprocess_text, split_sentences
from src.summarizer import calculate_word_frequencies, score_sentences


def get_word_frequencies(text: str) -> dict[str, int]:
    """Return word frequencies sorted from highest to lowest.

    Args:
        text: Input document text.

    Returns:
        A dictionary of words mapped to their frequency counts. The items
        are ordered from highest frequency to lowest frequency. Empty input
        returns an empty dictionary.
    """
    words = preprocess_text(text)
    if not words:
        return {}

    counts = Counter(words)
    return dict(counts.most_common())


def extract_keywords(text: str, top_n: int = 10) -> list[str]:
    """Extract the most important keywords from a document.

    Args:
        text: Input document text.
        top_n: Number of keywords to return.

    Returns:
        A list of the top keywords in descending frequency order. Empty input
        returns an empty list.
    """
    if top_n <= 0:
        return []

    frequencies = get_word_frequencies(text)
    if not frequencies:
        return []

    return list(frequencies.keys())[:top_n]


def get_sentence_scores(text: str, method: str = "frequency") -> dict[str, float]:
    """Return sentence importance scores for a document.

    Supported methods:
    - ``frequency``
    - ``tfidf``

    Args:
        text: Input document text.
        method: Scoring method to use.

    Returns:
        A dictionary mapping sentences to their importance scores. Empty
        input returns an empty dictionary.

    Raises:
        ValueError: If an unsupported scoring method is requested.
    """
    sentences = split_sentences(text)
    if not sentences:
        return {}

    if method == "frequency":
        word_frequencies = calculate_word_frequencies(text)
        if not word_frequencies:
            return {}
        return score_sentences(sentences, word_frequencies)

    if method == "tfidf":
        if len(sentences) == 1:
            return {sentences[0]: 1.0}

        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(sentences)
        return {
            sentence: float(tfidf_matrix[index].sum())
            for index, sentence in enumerate(sentences)
        }

    raise ValueError(f"Unsupported scoring method: {method}")
