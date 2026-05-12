"""
train.py — Full training pipeline for Spam Email Detector
CSC 309 Mini Project #3 | Okoro-Enyi Reginald | FUTO

Usage:
    python train.py                        # uses data/SMSSpamCollection
    python train.py --data path/to/file    # custom dataset path
"""

import os
import sys
import re
import json
import joblib
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay,
    roc_auc_score, roc_curve, f1_score,
    precision_score, recall_score,
)

# Ensure the spam_detector package is importable when running from project root
sys.path.insert(0, os.path.dirname(__file__))
from preprocess import preprocess

# ── Paths ──────────────────────────────────────────────────────────────────────
# Resolve the project root robustly.
# train.py lives at  <root>/spam_detector/train.py
# so BASE_DIR should be  <root>/
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))  # …/spam_detector
BASE_DIR  = os.path.dirname(_THIS_DIR)                  # project root

# Safety: if somehow we landed one level too deep (double-nested zip extract),
# walk up until we find a directory that has a "data" or "outputs" sibling,
# or stop at 3 levels.
for _ in range(3):
    if os.path.isdir(os.path.join(BASE_DIR, "data")) or \
       os.path.isdir(os.path.join(BASE_DIR, "outputs")):
        break
    BASE_DIR = os.path.dirname(BASE_DIR)

DATA_PATH  = os.path.join(BASE_DIR, "data", "SMSSpamCollection")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_PATH = os.path.join(OUTPUT_DIR, "spam_model.pkl")
META_PATH  = os.path.join(OUTPUT_DIR, "model_meta.json")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "data"), exist_ok=True)


# ── Auto-download dataset ──────────────────────────────────────────────────────
def download_dataset(dest: str) -> None:
    """Download SMS Spam Collection from UCI if not already present."""
    import urllib.request
    import zipfile

    zip_url  = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
    zip_path = dest + ".zip"

    print("      Dataset not found. Downloading from UCI repository …")
    try:
        urllib.request.urlretrieve(zip_url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            # The zip contains 'SMSSpamCollection' at the root
            names = zf.namelist()
            target = next((n for n in names if "SMSSpamCollection" in n and not n.endswith("/")), None)
            if target is None:
                raise FileNotFoundError(f"SMSSpamCollection not found inside zip. Contents: {names}")
            data_dir = os.path.dirname(dest)
            zf.extract(target, data_dir)
            extracted = os.path.join(data_dir, target)
            if extracted != dest:
                os.replace(extracted, dest)
        os.remove(zip_path)
        print(f"      Dataset downloaded → {dest}")
    except Exception as e:
        raise RuntimeError(
            f"\n{'='*60}\n"
            f"  Auto-download failed: {e}\n\n"
            f"  Please download the dataset manually:\n"
            f"  1. Go to: https://archive.ics.uci.edu/dataset/228/sms+spam+collection\n"
            f"  2. Click Download\n"
            f"  3. Extract 'SMSSpamCollection' into the  data/  folder\n"
            f"{'='*60}"
        ) from e


# ── 1. Load & Preprocess Data ──────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        download_dataset(path)
    print(f"[1/6] Loading dataset from: {path}")
    df = pd.read_csv(path, sep="\t", header=None,
                     names=["label", "message"], encoding="latin-1")
    df["label_enc"] = df["label"].map({"spam": 1, "ham": 0})
    df.dropna(subset=["label_enc"], inplace=True)
    df["label_enc"] = df["label_enc"].astype(int)
    print(f"      Total: {len(df):,}  |  Spam: {df.label_enc.sum():,}  |  "
          f"Ham: {(df.label_enc == 0).sum():,}")
    return df


# ── 2. Preprocess Text ─────────────────────────────────────────────────────────
def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    print("[2/6] Preprocessing text …")
    df = df.copy()
    df["cleaned"] = df["message"].apply(preprocess)
    return df


# ── 3. Train/Test Split ────────────────────────────────────────────────────────
def split_data(df: pd.DataFrame):
    print("[3/6] Splitting data (80/20 stratified) …")
    X_train, X_test, y_train, y_test = train_test_split(
        df["cleaned"], df["label_enc"],
        test_size=0.2, random_state=42, stratify=df["label_enc"],
    )
    print(f"      Train: {len(X_train):,}  |  Test: {len(X_test):,}")
    return X_train, X_test, y_train, y_test


# ── 4. Build Pipelines ─────────────────────────────────────────────────────────
def build_pipelines():
    tfidf_params = dict(
        max_features=10_000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        strip_accents="unicode",
    )
    return {
        "Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            ("clf",   MultinomialNB(alpha=0.1)),
        ]),
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            ("clf",   LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")),
        ]),
        "Linear SVM": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            ("clf",   CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=2000))),
        ]),
    }


# ── 5. Train & Evaluate All Models ────────────────────────────────────────────
def train_evaluate(pipelines, X_train, X_test, y_train, y_test, X_all, y_all):
    print("[4/6] Training and evaluating models …")
    results = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        acc   = accuracy_score(y_test, y_pred)
        f1    = f1_score(y_test, y_pred)
        prec  = precision_score(y_test, y_pred)
        rec   = recall_score(y_test, y_pred)
        auc   = roc_auc_score(y_test, y_prob)
        cv_f1 = cross_val_score(pipe, X_all, y_all, cv=cv, scoring="f1").mean()

        results[name] = {
            "accuracy": acc, "f1": f1, "precision": prec,
            "recall": rec, "roc_auc": auc, "cv_f1": cv_f1,
        }
        print(f"      {name:<24}  Acc={acc:.4f}  F1={f1:.4f}  "
              f"AUC={auc:.4f}  CV-F1={cv_f1:.4f}")

    return results


# ── 6. Save Best Model & Artifacts ────────────────────────────────────────────
def save_artifacts(pipelines, X_test, y_test, results):
    print("[5/6] Saving best model and evaluation artifacts …")
    best_name = max(results, key=lambda k: results[k]["f1"])
    best_pipe = pipelines[best_name]
    joblib.dump(best_pipe, MODEL_PATH)
    print(f"      Best model: {best_name}  →  {MODEL_PATH}")

    y_pred = best_pipe.predict(X_test)
    y_prob = best_pipe.predict_proba(X_test)[:, 1]

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["Ham", "Spam"]).plot(
        cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"Confusion Matrix — {best_name}")
    fig.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, lw=2, label=f"AUC={results[best_name]['roc_auc']:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {best_name}")
    ax.legend()
    fig.savefig(os.path.join(OUTPUT_DIR, "roc_curve.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Threshold sweep
    thresholds = np.arange(0.05, 1.0, 0.05)
    sweep = []
    for t in thresholds:
        yp = (y_prob >= t).astype(int)
        sweep.append({
            "threshold": round(float(t), 2),
            "precision": round(precision_score(y_test, yp, zero_division=0), 4),
            "recall":    round(recall_score(y_test, yp,    zero_division=0), 4),
            "f1":        round(f1_score(y_test, yp,        zero_division=0), 4),
        })

    # Save metadata
    meta = {
        "best_model": best_name,
        "metrics": {k: {m: round(v, 4) for m, v in v.items()}
                    for k, v in results.items()},
        "threshold_sweep": sweep,
        "classification_report": classification_report(
            y_test, y_pred, target_names=["Ham", "Spam"], output_dict=True),
    }
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"      Metadata saved → {META_PATH}")

    return best_name, results[best_name]


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Train Spam Email Detector")
    parser.add_argument("--data", default=DATA_PATH, help="Path to SMSSpamCollection")
    args = parser.parse_args()

    print("=" * 60)
    print("  Spam Email Detector — Training Pipeline")
    print("  CSC 309 AI | Okoro-Enyi Reginald | FUTO")
    print("=" * 60)

    df            = load_data(args.data)
    df            = clean_dataset(df)
    X_train, X_test, y_train, y_test = split_data(df)
    pipelines     = build_pipelines()
    results       = train_evaluate(pipelines, X_train, X_test, y_train, y_test,
                                   df["cleaned"], df["label_enc"])
    best_name, best_metrics = save_artifacts(pipelines, X_test, y_test, results)

    print("\n[6/6] Training complete!")
    print(f"      Best model : {best_name}")
    print(f"      Accuracy   : {best_metrics['accuracy']:.4f}")
    print(f"      F1 (Spam)  : {best_metrics['f1']:.4f}")
    print(f"      ROC AUC    : {best_metrics['roc_auc']:.4f}")
    print(f"\n  Run the app:  streamlit run app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
