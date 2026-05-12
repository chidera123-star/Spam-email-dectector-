"""
predict.py — Load saved model and classify messages
CSC 309 Mini Project #3 | Okoro-Enyi Reginald | FUTO
"""

import os
import sys
import joblib
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from preprocess import preprocess

_THIS_DIR  = os.path.dirname(os.path.abspath(__file__))
BASE_DIR   = os.path.dirname(_THIS_DIR)
for _ in range(3):
    if os.path.isdir(os.path.join(BASE_DIR, "outputs")):
        break
    BASE_DIR = os.path.dirname(BASE_DIR)
MODEL_PATH = os.path.join(BASE_DIR, "outputs", "spam_model.pkl")

DEFAULT_THRESHOLD = 0.35   # Lower than 0.5 → higher spam recall


def load_model(path: str = MODEL_PATH):
    """Load the serialised sklearn Pipeline from disk."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found at {path}.\n"
            "Run  python spam_detector/train.py  first to train the model."
        )
    return joblib.load(path)


def predict_single(model, message: str, threshold: float = DEFAULT_THRESHOLD) -> dict:
    """
    Classify a single raw message.

    Returns:
        dict with keys: label, confidence, cleaned, threshold
    """
    cleaned   = preprocess(message)
    prob_spam = model.predict_proba([cleaned])[0][1]
    label     = "SPAM" if prob_spam >= threshold else "HAM"
    return {
        "label":      label,
        "confidence": float(prob_spam),
        "cleaned":    cleaned,
        "threshold":  threshold,
    }


def predict_batch(model, messages: list, threshold: float = DEFAULT_THRESHOLD) -> list[dict]:
    """
    Classify a list of raw messages.

    Returns:
        List of dicts with keys: message, label, confidence
    """
    cleaned = [preprocess(m) for m in messages]
    probs   = model.predict_proba(cleaned)[:, 1]
    return [
        {
            "message":    msg,
            "label":      "SPAM" if p >= threshold else "HAM",
            "confidence": float(p),
        }
        for msg, p in zip(messages, probs)
    ]


def predict_csv(model, csv_path: str,
                text_col: str = "message",
                threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    """
    Classify all messages in a CSV file.
    Expects a column named `text_col` (default: 'message').
    """
    df = pd.read_csv(csv_path, encoding="latin-1")
    if text_col not in df.columns:
        # Try the first column
        text_col = df.columns[0]
    results = predict_batch(model, df[text_col].astype(str).tolist(), threshold)
    result_df = pd.DataFrame(results)
    return result_df


# ── CLI Demo ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = load_model()

    test_messages = [
        "FREE entry! Win a £1000 prize. Call NOW 07001 123456",
        "Hey, are we still meeting for lunch tomorrow?",
        "URGENT: Your account has been compromised. Click http://bit.ly/scam",
        "Can you send me the lecture notes from today?",
        "Congratulations! You have been selected for a cash reward of $5000",
        "Mum, I'll be home late tonight. Don't wait up.",
        "WINNER!! As a valued network customer you have been selected to receive"
        " a £900 prize reward! Call 09061701461",
        "I'm on my way, traffic is bad. Be there in 20 mins.",
    ]

    print("\nSpam Email Detector — Demo Predictions")
    print("=" * 65)
    for result in predict_batch(model, test_messages):
        icon = "🚫" if result["label"] == "SPAM" else "✅"
        print(f"{icon} [{result['label']}] ({result['confidence']:.1%})  "
              f"{result['message'][:55]}...")
    print("=" * 65)
