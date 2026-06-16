"""Text preprocessing helpers for normalizing document content.

This module provides small NLTK-based utilities for splitting text into
sentences, tokenizing words, and removing stopwords and punctuation.
The functions are designed to be simple, reusable, and easy to follow.
"""

from __future__ import annotations

import re
import string

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import sent_tokenize, word_tokenize
except ModuleNotFoundError:
    nltk = None
    stopwords = None
    sent_tokenize = None
    word_tokenize = None

_ENGLISH_STOPWORDS: set[str] | None = None
_FALLBACK_STOPWORDS: set[str] = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "for",
    "if",
    "in",
    "into",
    "is",
    "it",
    "no",
    "not",
    "of",
    "on",
    "or",
    "such",
    "that",
    "the",
    "their",
    "then",
    "there",
    "these",
    "they",
    "this",
    "to",
    "was",
    "will",
    "with",
}


def _ensure_nltk_resource(resource_path: str, download_name: str) -> bool:
    """Ensure an NLTK resource is available.

    Returns:
        True if the resource exists or was downloaded successfully, otherwise
        False.
    """
    if nltk is None:
        return False

    try:
        nltk.data.find(resource_path)
        return True
    except LookupError:
        try:
            return bool(nltk.download(download_name, quiet=True))
        except Exception:
            return False


def _safe_sent_tokenize(text: str) -> list[str]:
    """Tokenize sentences with an NLTK-backed fallback."""
    if nltk is not None and _ensure_nltk_resource("tokenizers/punkt", "punkt"):
        try:
            return sent_tokenize(text)
        except LookupError:
            pass

    return [sentence.strip() for sentence in re.split(r"[.!?]+", text) if sentence.strip()]


def _safe_word_tokenize(text: str) -> list[str]:
    """Tokenize words with an NLTK-backed fallback."""
    if nltk is not None and _ensure_nltk_resource("tokenizers/punkt", "punkt"):
        try:
            return word_tokenize(text)
        except LookupError:
            pass

    return re.findall(r"\b\w+\b", text)


def _get_english_stopwords() -> set[str]:
    """Return the cached English stopword set."""
    global _ENGLISH_STOPWORDS

    if _ENGLISH_STOPWORDS is None:
        if nltk is not None and _ensure_nltk_resource("corpora/stopwords", "stopwords"):
            try:
                _ENGLISH_STOPWORDS = set(stopwords.words("english"))
            except LookupError:
                _ENGLISH_STOPWORDS = _FALLBACK_STOPWORDS
        else:
            _ENGLISH_STOPWORDS = _FALLBACK_STOPWORDS

    return _ENGLISH_STOPWORDS


def _normalize_text(text: str) -> str:
    """Return a safe string for preprocessing operations."""
    return text.strip() if text else ""


def split_sentences(text: str) -> list[str]:
    """Split text into sentences using NLTK sentence tokenization.

    Args:
        text: Input text to split.

    Returns:
        A list of sentence strings. Empty input returns an empty list.

    Raises:
        LookupError: If the required NLTK tokenizer data is missing.
    """
    normalized_text = _normalize_text(text)
    if not normalized_text:
        return []

    return _safe_sent_tokenize(normalized_text)


def tokenize_words(text: str) -> list[str]:
    """Tokenize text into words using NLTK.

    Args:
        text: Input text to tokenize.

    Returns:
        A list of word tokens. Empty input returns an empty list.

    Raises:
        LookupError: If the required NLTK tokenizer data is missing.
    """
    normalized_text = _normalize_text(text)
    if not normalized_text:
        return []

    return _safe_word_tokenize(normalized_text)


def remove_stopwords(words: list[str]) -> list[str]:
    """Remove English stopwords from a list of words.

    Args:
        words: A list of tokens to filter.

    Returns:
        A filtered list with English stopwords removed.
    """
    if not words:
        return []

    english_stopwords = _get_english_stopwords()
    return [word for word in words if word and word.lower() not in english_stopwords]


def preprocess_text(text: str) -> list[str]:
    """Clean text for summarization by normalizing and filtering tokens.

    The processing steps are:
    1. Convert to lowercase.
    2. Tokenize words.
    3. Remove punctuation.
    4. Remove stopwords.
    5. Remove empty tokens.

    Args:
        text: Input text to preprocess.

    Returns:
        A cleaned list of word tokens. Empty input returns an empty list.

    Raises:
        LookupError: If the required NLTK data files are missing.
    """
    normalized_text = _normalize_text(text)
    if not normalized_text:
        return []

    tokens = tokenize_words(normalized_text.lower())
    tokens = [
        token.strip(string.punctuation)
        for token in tokens
        if token and token not in string.punctuation
    ]
    tokens = remove_stopwords(tokens)
    return [token for token in tokens if token.strip()]
