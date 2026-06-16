"""Utilities for loading document text from supported file formats.

This module provides a small, beginner-friendly interface for reading
plain text files and PDF documents. Each loader returns extracted text as
one string and raises clear exceptions for common file-related problems.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

PathLike = Union[str, Path]


def load_txt(file_path: PathLike) -> str:
    """Load and return text content from a `.txt` file.

    Args:
        file_path: Path to the text file.

    Returns:
        The file contents as a string.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is empty.
        UnicodeDecodeError: If the file cannot be decoded as text.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Text file not found: {path}")

    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"Text file is empty: {path}")

    return text


def load_pdf(file_path: PathLike) -> str:
    """Load and return text content from a `.pdf` file.

    Args:
        file_path: Path to the PDF file.

    Returns:
        The extracted PDF text as a string.

    Raises:
        FileNotFoundError: If the file does not exist.
        ModuleNotFoundError: If pdfplumber is not installed.
        ValueError: If the PDF is empty or contains no extractable text.
        RuntimeError: If PDF extraction fails.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    try:
        import pdfplumber

        with pdfplumber.open(path) as pdf:
            pages_text = [(page.extract_text() or "").strip() for page in pdf.pages]
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "pdfplumber is required to load PDF files. Install it with `pip install pdfplumber`."
        ) from exc
    except Exception as exc:  # pragma: no cover - re-raised with context
        raise RuntimeError(f"Failed to extract text from PDF: {path}") from exc

    text = "\n".join(part for part in pages_text if part)
    if not text.strip():
        raise ValueError(f"PDF file is empty or has no extractable text: {path}")

    return text


def load_document(file_path: PathLike) -> str:
    """Load text from a supported document file.

    The file type is detected from the file extension and the appropriate
    loader is called automatically.

    Args:
        file_path: Path to the document file.

    Returns:
        The extracted document text as a string.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file type is unsupported or the file is empty.
        RuntimeError: If PDF extraction fails.
    """
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".txt":
        return load_txt(path)
    if suffix == ".pdf":
        return load_pdf(path)

    raise ValueError(f"Unsupported file type: {suffix or 'no extension'}")
