"""Simple check for preprocessing output."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.preprocessing import preprocess_text, split_sentences


def main() -> None:
    """Run a small preprocessing example and print the results."""
    text = "Artificial Intelligence is transforming industries. Machine learning is a subset of AI."

    sentences = split_sentences(text)
    tokens = preprocess_text(text)

    assert sentences
    assert tokens

    print("Preprocessing test passed.")
    print("Sentences:", sentences)
    print("Tokens:", tokens)


if __name__ == "__main__":
    main()
