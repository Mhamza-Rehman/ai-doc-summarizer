"""Simple check for loading plain text documents."""

from __future__ import annotations

import tempfile
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.file_handler import load_document


def main() -> None:
    """Create a temporary text file and verify it can be loaded."""
    sample_text = "Artificial intelligence is useful.\nIt can help with summarization."

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".txt", encoding="utf-8") as temp_file:
            temp_file.write(sample_text)
            temp_path = temp_file.name

        loaded_text = load_document(temp_path)
        assert loaded_text == sample_text
        print("File loading test passed.")
        print(loaded_text)
    finally:
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
