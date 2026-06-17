from src.exporter import export_txt, export_pdf

summary = """
Artificial Intelligence is transforming industries.
Machine learning is a subset of AI.
"""

txt_file = export_txt(summary, "exports/summary.txt")
pdf_file = export_pdf(summary, "exports/summary.pdf")

print(txt_file)
print(pdf_file)