"""
preprocess.py — NLP preprocessing pipeline for Spam Email Detector
CSC 309 Mini Project #3 | Okoro-Enyi Reginald | FUTO
"""

import re
import string

# Common English stop words (built-in fallback — no NLTK required)
STOP_WORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
    "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
    "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
    "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
    "the", "and", "but", "if", "or", "because", "as", "until", "while", "of",
    "at", "by", "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not",
    "only", "own", "same", "so", "than", "too", "very", "s", "t", "can",
    "will", "just", "don", "should", "now", "d", "ll", "m", "o", "re", "ve",
    "y", "ain", "aren", "couldn", "didn", "doesn", "hadn", "hasn", "haven",
    "isn", "ma", "mightn", "mustn", "needn", "shan", "shouldn", "wasn",
    "weren", "won", "wouldn",
}

# Minimal Porter stemmer rules (handles most common suffixes)
def _stem(word: str) -> str:
    """Lightweight rule-based stemmer (Porter-inspired, no NLTK needed)."""
    if len(word) <= 3:
        return word
    # Step 1a
    if word.endswith("sses"):
        word = word[:-2]
    elif word.endswith("ies"):
        word = word[:-2]
    elif word.endswith("ss"):
        pass
    elif word.endswith("s") and len(word) > 4:
        word = word[:-1]
    # Step 1b
    for suffix, replacement in [("ational", "ate"), ("tional", "tion"),
                                  ("enci", "ence"), ("anci", "ance"),
                                  ("izing", "ize"), ("ising", "ise"),
                                  ("izing", "ize"), ("ated", "ate"),
                                  ("ating", "ate"), ("ation", "ate"),
                                  ("alize", "al"), ("alism", "al"),
                                  ("aliti", "al"), ("ously", "ous"),
                                  ("ousness", "ous"), ("iness", "i"),
                                  ("ement", ""), ("ments", ""),
                                  ("ment", ""), ("ness", ""),
                                  ("ings", ""), ("ing", ""),
                                  ("edly", ""), ("edly", ""),
                                  ("edly", ""), ("ed", ""),
                                  ("ers", "er"), ("ly", ""),
                                  ("ful", ""), ("er", "")]:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)] + replacement
            break
    return word if len(word) >= 2 else word


def preprocess(text: str, use_stemming: bool = True) -> str:
    """
    Full NLP preprocessing pipeline for a raw SMS/email message.

    Steps:
    1. Lowercase
    2. URL removal  → <url>
    3. Phone removal → <phone>
    4. Number removal
    5. Punctuation strip
    6. Tokenisation
    7. Stop-word removal
    8. Stemming (optional)
    9. Rejoin
    """
    text = str(text).lower()

    # URLs
    text = re.sub(r"https?://\S+|www\.\S+", " url ", text)
    # Phone numbers
    text = re.sub(r"\b(\+?\d[\d\s\-]{6,}\d)\b", " phone ", text)
    # Standalone numbers
    text = re.sub(r"\b\d+\b", " ", text)
    # Punctuation / special chars
    text = re.sub(r"[^a-z\s]", " ", text)

    tokens = text.split()
    if use_stemming:
        tokens = [_stem(t) for t in tokens if t not in STOP_WORDS and len(t) > 2]
    else:
        tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]

    return " ".join(tokens)


if __name__ == "__main__":
    samples = [
        "FREE entry! Win a £1000 prize. Call NOW 07001 123456",
        "Hey, are we still meeting for lunch tomorrow?",
        "URGENT: Your account has been compromised. Click http://bit.ly/scam now!",
        "Can you send me the lecture notes from today?",
    ]
    for s in samples:
        print(f"RAW : {s}")
        print(f"PROC: {preprocess(s)}")
        print()
