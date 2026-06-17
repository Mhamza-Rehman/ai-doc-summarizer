"""Export helpers for saving document summaries to disk.

This module provides small utilities for writing summaries as plain text
or PDF files. It also ensures the exports directory exists before saving.
"""

from __future__ import annotations

from pathlib import Path


def ensure_export_directory() -> str:
    """Create the exports directory if needed and return its path.

    Returns:
        The absolute or workspace-relative path to the exports directory.

    Raises:
        OSError: If the directory cannot be created.
    """
    export_dir = Path("exports")
    export_dir.mkdir(parents=True, exist_ok=True)
    return str(export_dir)


def export_txt(summary: str, output_path: str) -> str:
    """Save a summary to a text file.

    Args:
        summary: The summary text to save.
        output_path: Destination file path for the text file.

    Returns:
        The file path where the summary was saved.

    Raises:
        ValueError: If the summary is empty.
        OSError: If the file cannot be written.
    """
    if not summary or not summary.strip():
        raise ValueError("Summary text cannot be empty.")

    path = Path(output_path)
    if path.suffix.lower() != ".txt":
        path = path.with_suffix(".txt")

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.write_text(summary.strip(), encoding="utf-8")
    except OSError as exc:
        raise OSError(f"Failed to write text export: {path}") from exc

    return str(path)


def export_pdf(summary: str, output_path: str) -> str:
    """Save a summary to a PDF file using reportlab.

    Args:
        summary: The summary text to save.
        output_path: Destination file path for the PDF file.

    Returns:
        The file path where the summary was saved.

    Raises:
        ValueError: If the summary is empty.
        ModuleNotFoundError: If reportlab is not installed.
        OSError: If the file cannot be written.
    """
    if not summary or not summary.strip():
        raise ValueError("Summary text cannot be empty.")

    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "reportlab is required to export PDFs. Install it with `pip install reportlab`."
        ) from exc

    path = Path(output_path)
    if path.suffix.lower() != ".pdf":
        path = path.with_suffix(".pdf")

    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        pdf = canvas.Canvas(str(path), pagesize=letter)
        page_width, page_height = letter
        left_margin = 72
        top_margin = page_height - 72
        line_height = 14

        pdf.setFont("Helvetica", 12)
        current_y = top_margin
        for paragraph in summary.strip().splitlines():
            wrapped_lines = _wrap_text(paragraph, max_chars=90)
            if not wrapped_lines:
                current_y -= line_height
                continue

            for line in wrapped_lines:
                if current_y < 72:
                    pdf.showPage()
                    pdf.setFont("Helvetica", 12)
                    current_y = top_margin
                pdf.drawString(left_margin, current_y, line)
                current_y -= line_height

            current_y -= line_height / 2

        pdf.save()
    except OSError as exc:
        raise OSError(f"Failed to write PDF export: {path}") from exc

    return str(path)


def _wrap_text(text: str, max_chars: int) -> list[str]:
    """Wrap text into lines that fit within a rough character width."""
    words = text.split()
    if not words:
        return []

    lines: list[str] = []
    current_line = words[0]

    for word in words[1:]:
        if len(current_line) + 1 + len(word) <= max_chars:
            current_line += f" {word}"
        else:
            lines.append(current_line)
            current_line = word

    lines.append(current_line)
    return lines
