"""Summarization components for generating concise document summaries.

This module implements a simple frequency-based extractive summarizer.
It reuses preprocessing helpers to score sentences and build summaries
without introducing heavyweight dependencies or complex model logic.
"""

from __future__ import annotations

from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocessing import preprocess_text, split_sentences


def calculate_word_frequencies(text: str) -> dict[str, float]:
    """Calculate normalized word frequencies for a block of text.

    Args:
        text: Input text to analyze.

    Returns:
        A dictionary mapping each word to its normalized frequency.
        Empty input returns an empty dictionary.
    """
    words = preprocess_text(text)
    if not words:
        return {}

    counts = Counter(words)
    max_count = max(counts.values())
    if max_count == 0:
        return {}

    return {word: count / max_count for word, count in counts.items()}


def score_sentences(sentences: list[str], word_frequencies: dict[str, float]) -> dict[str, float]:
    """Score sentences using the provided word frequencies.

    Args:
        sentences: A list of sentences to score.
        word_frequencies: Normalized word frequencies from the full text.

    Returns:
        A dictionary mapping each sentence to its score.
    """
    if not sentences or not word_frequencies:
        return {}

    sentence_scores: dict[str, float] = {}
    for sentence in sentences:
        sentence_words = preprocess_text(sentence)
        if not sentence_words:
            continue

        score = sum(word_frequencies.get(word, 0.0) for word in sentence_words)
        score /= len(sentence_words)
        sentence_scores[sentence] = score

    return sentence_scores


def clean_summary(sentences: list[str]) -> str:
    """Join summary sentences into a readable paragraph.

    Args:
        sentences: Sentences selected for the final summary.

    Returns:
        A single cleaned summary string with normalized spacing.
    """
    cleaned_sentences = [sentence.strip() for sentence in sentences if sentence and sentence.strip()]
    return " ".join(cleaned_sentences)


def _select_top_sentences(sentences: list[str], scores: dict[int, float], summary_ratio: float) -> list[str]:
    """Select the highest-scoring sentences while preserving original order."""
    if not sentences:
        return []

    sentence_count = max(1, int(round(len(sentences) * summary_ratio)))
    sentence_count = min(sentence_count, len(sentences))

    ranked_indices = sorted(scores, key=scores.get, reverse=True)[:sentence_count]
    ordered_indices = sorted(ranked_indices)
    return [sentences[index] for index in ordered_indices]


def generate_tfidf_summary(text: str, summary_ratio: float = 0.3) -> str:
    """Generate an extractive summary using TF-IDF sentence scoring.

    Args:
        text: The text to summarize.
        summary_ratio: Fraction of sentences to keep in the summary.

    Returns:
        A summary string. Empty input returns an empty string.
    """
    sentences = split_sentences(text)
    if not sentences:
        return ""

    if len(sentences) == 1:
        return clean_summary(sentences)

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(sentences)
    scores = {index: float(tfidf_matrix[index].sum()) for index in range(len(sentences))}
    selected_sentences = _select_top_sentences(sentences, scores, summary_ratio)
    return clean_summary(selected_sentences)


def generate_summary(
    text: str,
    summary_ratio: float = 0.3,
    method: str = "frequency",
) -> str:
    """Generate an extractive summary from input text.

    Supported methods:
    - "frequency": Frequency-based sentence scoring.
    - "tfidf": TF-IDF based sentence scoring.

    Args:
        text: The text to summarize.
        summary_ratio: Fraction of sentences to keep in the summary.
        method: Summarization method to use.

    Returns:
        A summary string. Empty input returns an empty string.

    Raises:
        ValueError: If an unsupported summarization method is requested.
    """
    if method == "frequency":
        sentences = split_sentences(text)
        if not sentences:
            return ""

        word_frequencies = calculate_word_frequencies(text)
        if not word_frequencies:
            return clean_summary(sentences[:1])

        sentence_scores = score_sentences(sentences, word_frequencies)
        if not sentence_scores:
            return clean_summary(sentences[:1])

        indexed_scores = {
            index: sentence_scores.get(sentence, 0.0)
            for index, sentence in enumerate(sentences)
        }
        selected_sentences = _select_top_sentences(sentences, indexed_scores, summary_ratio)
        return clean_summary(selected_sentences)

    if method == "tfidf":
        return generate_tfidf_summary(text, summary_ratio)

    raise ValueError(f"Unsupported summarization method: {method}")
