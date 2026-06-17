# AI Document Summarizer

This project is a small document summarization app built with Python and Streamlit. It can read text from pasted input, TXT files, and PDF files, then show a short summary and some basic text analysis.

## Features

- Paste text directly or upload a TXT/PDF file
- Pick between frequency-based or TF-IDF summarization
- See the original text, summary, keywords, word counts, and sentence scores
- Export the summary as a TXT file or a PDF file

## Technologies Used

- Python
- Streamlit
- NLTK
- scikit-learn
- pdfplumber
- reportlab

## Install Dependencies

```bash
pip install -r requirements.txt
```

## Run the Project

### Streamlit app

```bash
streamlit run app.py
```

### Simple Python scripts

You can also run the small test scripts from the `tests/` folder:

```bash
python tests/test_file_loading.py
python tests/test_preprocessing.py
python tests/test_summarizer.py
```

## Example Usage

1. Open the app with Streamlit.
2. Paste a short paragraph or upload a document.
3. Choose a summary length and method.
4. Click export if you want to save the summary.

## Project Structure

```text
ai-doc-summarizer/
|-- app.py
|-- exports/
|-- samples/
|-- src/
|   |-- analytics.py
|   |-- exporter.py
|   |-- file_handler.py
|   |-- preprocessing.py
|   |-- summarizer.py
|-- tests/
|   |-- test_file_loading.py
|   |-- test_preprocessing.py
|   |-- test_summarizer.py
|-- requirements.txt
|-- README.md
```
