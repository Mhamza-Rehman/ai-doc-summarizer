from src.summarizer import generate_summary

text = """
Artificial Intelligence is transforming industries.
AI helps companies automate repetitive tasks.
Machine learning is a subset of AI.
The weather is sunny today.
AI is being adopted worldwide.
"""

print("Frequency:")
print(generate_summary(text, 0.4, method="frequency"))

print("\nTF-IDF:")
print(generate_summary(text, 0.4, method="tfidf"))