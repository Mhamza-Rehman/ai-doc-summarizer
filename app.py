"""Streamlit user interface for the document summarization system.

This file acts only as the presentation layer. It gathers user input,
calls the existing project modules, and displays the resulting analysis
and exports in a clean, beginner-friendly layout.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st

from src.analytics import extract_keywords, get_sentence_scores, get_word_frequencies
from src.exporter import ensure_export_directory, export_pdf, export_txt
from src.file_handler import load_document
from src.summarizer import generate_summary


def read_uploaded_file(uploaded_file) -> str:
    """Read an uploaded TXT or PDF file using the existing file handler."""
    suffix = Path(uploaded_file.name).suffix or ".txt"
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(uploaded_file.getbuffer())
            temp_path = temp_file.name

        return load_document(temp_path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def format_word_frequencies(frequencies: dict[str, int]) -> str:
    """Format word frequency results for display."""
    if not frequencies:
        return "No word frequencies available."

    return "\n".join(f"- {word}: {count}" for word, count in frequencies.items())


def format_sentence_scores(scores: dict[str, float]) -> list[tuple[str, float]]:
    """Convert sentence score mappings into display-friendly rows."""
    return list(scores.items())


def main() -> None:
    """Render the Streamlit application."""
    st.set_page_config(page_title="AI Document Summarizer", page_icon="AI", layout="wide")
    st.title("AI-Powered Document Summarizer")
    st.write("Paste text or upload a TXT/PDF file to generate a summary and basic text analytics.")

    with st.sidebar:
        st.header("Summary Settings")
        summary_ratio = st.slider("Summary length", min_value=0.1, max_value=0.5, value=0.3, step=0.05)
        method = st.selectbox("Summarization method", ["frequency", "tfidf"], format_func=str.title)

    text_input = ""
    txt_uploaded_text = ""
    pdf_uploaded_text = ""

    tab_text, tab_txt, tab_pdf = st.tabs(["Direct Text", "TXT Upload", "PDF Upload"])

    with tab_text:
        text_input = st.text_area("Enter text to summarize", height=220, placeholder="Paste your document text here...")

    with tab_txt:
        txt_file = st.file_uploader("Upload a .txt file", type=["txt"], key="txt_uploader")
        if txt_file is not None:
            try:
                txt_uploaded_text = read_uploaded_file(txt_file)
            except Exception as exc:
                st.error(f"Could not read TXT file: {exc}")

    with tab_pdf:
        pdf_file = st.file_uploader("Upload a .pdf file", type=["pdf"], key="pdf_uploader")
        if pdf_file is not None:
            try:
                pdf_uploaded_text = read_uploaded_file(pdf_file)
            except Exception as exc:
                st.error(f"Could not read PDF file: {exc}")

    document_text = text_input.strip() or txt_uploaded_text.strip() or pdf_uploaded_text.strip()

    if not document_text:
        st.info("Add text or upload a document to begin.")
        return

    try:
        summary = generate_summary(document_text, summary_ratio=summary_ratio, method=method)
        keywords = extract_keywords(document_text, top_n=10)
        word_frequencies = get_word_frequencies(document_text)
        sentence_scores = get_sentence_scores(document_text, method=method)
    except ValueError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"Something went wrong while processing the document: {exc}")
        return

    st.subheader("Original Text")
    st.text_area("Document content", value=document_text, height=220)

    st.subheader("Generated Summary")
    st.text_area("Summary output", value=summary or "No summary could be generated.", height=180)

    col_keywords, col_words = st.columns(2)
    with col_keywords:
        st.subheader("Extracted Keywords")
        if keywords:
            st.write(", ".join(keywords))
        else:
            st.write("No keywords found.")

    with col_words:
        st.subheader("Word Frequencies")
        st.text(format_word_frequencies(word_frequencies))

    st.subheader("Sentence Importance Scores")
    sentence_rows = format_sentence_scores(sentence_scores)
    if sentence_rows:
        st.dataframe(
            [{"Sentence": sentence, "Score": score} for sentence, score in sentence_rows],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.write("No sentence scores available.")

    st.subheader("Export Summary")
    export_dir = ensure_export_directory()
    txt_path = Path(export_dir) / f"summary_{method}.txt"
    pdf_path = Path(export_dir) / f"summary_{method}.pdf"

    export_col_1, export_col_2 = st.columns(2)
    with export_col_1:
        if st.button("Export as TXT"):
            try:
                saved_path = export_txt(summary, str(txt_path))
                st.success(f"Summary exported to {saved_path}")
            except Exception as exc:
                st.error(f"TXT export failed: {exc}")

    with export_col_2:
        if st.button("Export as PDF"):
            try:
                saved_path = export_pdf(summary, str(pdf_path))
                st.success(f"Summary exported to {saved_path}")
            except Exception as exc:
                st.error(f"PDF export failed: {exc}")


if __name__ == "__main__":
    main()
