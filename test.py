from src.analytics import (
    get_word_frequencies,
    extract_keywords,
    get_sentence_scores
)

text = """
Artificial Intelligence is transforming industries.
AI helps companies automate repetitive tasks.
Machine learning is a subset of AI.
AI is being adopted worldwide.
"""

print("Keywords:")
print(extract_keywords(text))

print("\nWord Frequencies:")
print(get_word_frequencies(text))

print("\nSentence Scores:")
print(get_sentence_scores(text))