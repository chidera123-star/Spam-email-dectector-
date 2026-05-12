# 🚫 Spam Email Detector
**CSC 309 — Artificial Intelligence · Mini Project #3**  
Okoro-Enyi Reginald · Federal University of Technology Owerri · May 2026

---

## Overview

A full ML pipeline for SMS/email spam detection using **Multinomial Naive Bayes + TF-IDF**.  
Deployed as an interactive **Streamlit** web app with single-message classification,
batch CSV upload, model analytics, and a live preprocessing demo.

| Task | Binary Classification (Spam / Ham) |
|------|-------------------------------------|
| Dataset | SMS Spam Collection — 5,574 messages |
| Primary Model | Multinomial Naive Bayes |
| Features | TF-IDF (unigrams + bigrams) |
| Target Accuracy | ≥ 97% |

---

## Project Structure

```
spam_detector/
├── app.py                        ← Streamlit web app (main entry point)
├── requirements.txt              ← Python dependencies
├── README.md
│
├── spam_detector/
│   ├── preprocess.py             ← 9-step NLP preprocessing pipeline
│   ├── train.py                  ← Full training script (Naive Bayes + LR + SVM)
│   └── predict.py                ← Inference helpers (single & batch)
│
├── data/
│   └── SMSSpamCollection         ← Dataset (tab-separated: label \t message)
│
└── outputs/
    ├── spam_model.pkl            ← Serialised sklearn Pipeline (auto-generated)
    ├── model_meta.json           ← Metrics & threshold sweep (auto-generated)
    ├── confusion_matrix.png      ← (auto-generated)
    └── roc_curve.png             ← (auto-generated)
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the dataset

Get the **SMS Spam Collection** from one of these sources:
- **UCI Repository:** https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- **Kaggle:** https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset

Place the raw file (tab-separated, no header) at:
```
data/SMSSpamCollection
```

The file format is:
```
ham	Go until jurong point, crazy.. Available only in bugis n great world la
spam	Free entry in 2 a wkly comp to win FA Cup final tkts 21st May
```

### 3. Train the model

```bash
python spam_detector/train.py
```

This will:
- Load and preprocess all 5,574 messages
- Train Naive Bayes, Logistic Regression, and Linear SVM
- Evaluate with accuracy, F1, ROC AUC, and 5-fold cross-validation
- Save the best model to `outputs/spam_model.pkl`
- Generate confusion matrix and ROC curve plots

### 4. Launch the Streamlit app

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`

---

## Features

### 🔍 Single Message Tab
- Paste any message and classify it instantly
- Adjustable decision threshold slider (default: 0.35)
- Confidence probability bar
- Preprocessed tokens viewer
- One-click spam/ham example loading

### 📂 Batch CSV Tab
- Upload a CSV with a `message` column
- Classify thousands of messages at once
- Download results CSV with labels and probabilities

### 📊 Model Analytics Tab
- Model comparison table (NB vs LR vs SVM)
- Confusion matrix and ROC curve charts
- Precision / Recall / F1 vs threshold sweep chart
- Top spam-discriminating TF-IDF features bar chart
- Full classification report

### 🧹 Preprocessing Demo Tab
- Step-by-step view of all 9 preprocessing stages
- Token frequency chart for any input text

---

## NLP Preprocessing Pipeline

| Step | Operation |
|------|-----------|
| 1. Lowercase | `'FREE Prize'` → `'free prize'` |
| 2. URL Removal | `http://bit.ly/x` → `url` |
| 3. Phone Removal | `07001 123456` → `phone` |
| 4. Number Removal | Strip standalone digits |
| 5. Punctuation Strip | Remove non-alphabetic chars |
| 6. Tokenisation | Split into word list |
| 7. Stop-word Removal | Remove 'the', 'is', 'a', etc. |
| 8. Porter Stemming | `'winning'` → `'win'` |
| 9. Rejoin | Merge tokens into model-input string |

> **No NLTK required** — the app uses a built-in stop-word list and a lightweight
> rule-based Porter stemmer. Zero extra downloads needed.

---

## Model Performance (Expected)

| Metric | Target | Typical Result |
|--------|--------|---------------|
| Accuracy | ≥ 97% | ~98–99% |
| Spam Recall | ≥ 95% | ~96–98% |
| Ham Precision | ≥ 99% | ~99%+ |
| ROC AUC | ≥ 0.98 | ~0.99 |
| Training Time | < 5s | < 2s |

---

## Document Reference

PDR-SPAM-CSC309-003 · Version 1.0  
Status: Implemented
