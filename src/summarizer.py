"""Summarization components for generating concise document summaries.

This module implements a simple frequency-based extractive summarizer.
It reuses preprocessing helpers to score sentences and build summaries
without introducing heavyweight dependencies or complex model logic.
"""

from __future__ import annotations

from collections import Counter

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


def generate_summary(text: str, summary_ratio: float = 0.3) -> str:
    """Generate an extractive summary from input text.

    The function splits the text into sentences, computes word frequencies,
    scores each sentence, and returns the highest-scoring sentences in their
    original order.

    Args:
        text: The text to summarize.
        summary_ratio: Fraction of sentences to keep in the summary.

    Returns:
        A summary string. Empty input returns an empty string.
    """
    sentences = split_sentences(text)
    if not sentences:
        return ""

    word_frequencies = calculate_word_frequencies(text)
    if not word_frequencies:
        return clean_summary(sentences[:1])

    sentence_scores = score_sentences(sentences, word_frequencies)
    if not sentence_scores:
        return clean_summary(sentences[:1])

    sentence_count = max(1, int(round(len(sentences) * summary_ratio)))
    sentence_count = min(sentence_count, len(sentences))

    ranked_sentences = sorted(
        enumerate(sentences),
        key=lambda item: sentence_scores.get(item[1], 0.0),
        reverse=True,
    )
    top_indices = sorted(index for index, _ in ranked_sentences[:sentence_count])
    selected_sentences = [sentences[index] for index in top_indices]
    return clean_summary(selected_sentences)
