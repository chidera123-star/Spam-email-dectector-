"""
app.py — Streamlit Web Interface for Spam Email Detector
CSC 309 Mini Project #3 | Okoro-Enyi Reginald | FUTO
"""

import os
import sys
import json
import io
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import streamlit as st

# ── Make internal modules importable ──────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# If app.py is inside spam_detector/ subdir, walk up to project root
for _ in range(3):
    if os.path.isdir(os.path.join(BASE_DIR, "spam_detector")) or        os.path.isdir(os.path.join(BASE_DIR, "outputs")):
        break
    BASE_DIR = os.path.dirname(BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "spam_detector"))

from preprocess import preprocess

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_PATH = os.path.join(OUTPUT_DIR, "spam_model.pkl")
META_PATH  = os.path.join(OUTPUT_DIR, "model_meta.json")

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Spam Email Detector",
    page_icon="🚫",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main header */
    .main-title {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(135deg, #e63946, #457b9d);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .subtitle {
        color: #6c757d;
        font-size: 1rem;
        margin-top: 0;
    }
    /* Result cards */
    .spam-card {
        background: linear-gradient(135deg, #ff6b6b22, #ff6b6b11);
        border-left: 5px solid #e63946;
        border-radius: 10px;
        padding: 1.2rem 1.5rem;
        margin: 0.5rem 0;
    }
    .ham-card {
        background: linear-gradient(135deg, #51cf6622, #51cf6611);
        border-left: 5px solid #2d9e4e;
        border-radius: 10px;
        padding: 1.2rem 1.5rem;
        margin: 0.5rem 0;
    }
    .metric-label {
        font-size: 0.75rem;
        color: #6c757d;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
    }
    /* Confidence bar */
    .conf-bar-bg {
        background: #e9ecef;
        border-radius: 10px;
        height: 14px;
        width: 100%;
    }
    .conf-bar-fill {
        border-radius: 10px;
        height: 14px;
        transition: width 0.3s ease;
    }
    /* Section headers */
    .section-header {
        font-size: 1.2rem;
        font-weight: 600;
        color: #343a40;
        border-bottom: 2px solid #e9ecef;
        padding-bottom: 0.3rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ── Helper: load model ─────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    """Load the trained model (cached across reruns)."""
    import joblib
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_meta():
    if not os.path.exists(META_PATH):
        return None
    with open(META_PATH) as f:
        return json.load(f)


def predict_message(model, text: str, threshold: float):
    cleaned   = preprocess(text)
    prob_spam = model.predict_proba([cleaned])[0][1]
    label     = "SPAM" if prob_spam >= threshold else "HAM"
    return label, float(prob_spam), cleaned


def confidence_bar(prob: float, is_spam: bool) -> str:
    pct   = int(prob * 100)
    color = "#e63946" if is_spam else "#2d9e4e"
    return f"""
    <div class="conf-bar-bg">
      <div class="conf-bar-fill" style="width:{pct}%;background:{color};"></div>
    </div>
    <small style="color:{color};font-weight:600">{pct}% spam probability</small>
    """


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/spam.png", width=60)
    st.markdown("### ⚙️ Settings")

    threshold = st.slider(
        "Decision Threshold",
        min_value=0.10, max_value=0.90, value=0.35, step=0.05,
        help="Messages with spam probability ≥ threshold are classified as SPAM. "
             "Lower = higher recall (catch more spam). Higher = higher precision.",
    )

    st.markdown("---")
    st.markdown("### 📌 About")
    st.markdown("""
**Spam Email Detector**  
CSC 309 — Artificial Intelligence  
Mini Project #3

**Algorithm:** Multinomial Naive Bayes  
**Features:** TF-IDF (1-gram + 2-gram)  
**Dataset:** SMS Spam Collection (5,574 msgs)

---
*Federal University of Technology Owerri*  
*Okoro-Enyi Reginald · May 2026*
    """)

    st.markdown("---")
    st.markdown("### 🔧 Quick Setup")
    st.code("""
# Install dependencies
pip install scikit-learn pandas \\
  numpy matplotlib joblib streamlit

# Download dataset (UCI SMS Spam)
# Place in  data/SMSSpamCollection

# Train the model
python spam_detector/train.py

# Launch the app
streamlit run app.py
""", language="bash")


# ── Main Content ───────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">🚫 Spam Email Detector</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">CSC 309 AI · Mini Project #3 · Multinomial Naive Bayes + TF-IDF · FUTO</p>',
            unsafe_allow_html=True)

# Check model existence
model = load_model()
meta  = load_meta()

if model is None:
    st.error(
        "⚠️ **Model not found.**  \n"
        "Run the training script first:  \n"
        "```\npython spam_detector/train.py\n```"
    )
    st.stop()

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(
    ["🔍 Single Message", "📂 Batch CSV", "📊 Model Analytics", "🧹 Preprocessing Demo"]
)

# ═══════════════════════════════════════════════════════════════
# TAB 1 — Single Message Detection
# ═══════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">Classify a Single Message</div>',
                unsafe_allow_html=True)

    example_spam = [
        "FREE entry! Win a £1000 prize. Call NOW 07001 123456",
        "URGENT: Your account has been compromised. Click http://bit.ly/scam",
        "WINNER!! You have been selected for a £900 prize! Call 09061701461",
        "Congratulations! You've won a free vacation. Reply YES to claim.",
        "SIX chances to win CASH! Text VI to 87077. 150p/Msg",
    ]
    example_ham = [
        "Hey, are we still meeting for lunch tomorrow?",
        "Can you send me the lecture notes from today?",
        "Mum, I'll be home late tonight. Don't wait up.",
        "The meeting has been rescheduled to 3pm Thursday.",
        "What time does the football match start tonight?",
    ]

    col_ex1, col_ex2 = st.columns(2)
    with col_ex1:
        if st.button("📌 Load Spam Example", use_container_width=True):
            st.session_state["input_text"] = np.random.choice(example_spam)
    with col_ex2:
        if st.button("📌 Load Ham Example", use_container_width=True):
            st.session_state["input_text"] = np.random.choice(example_ham)

    user_input = st.text_area(
        "Enter message text:",
        value=st.session_state.get("input_text", ""),
        height=130,
        placeholder="Type or paste a message here…",
        key="user_input_area",
    )

    col_btn, col_clear = st.columns([3, 1])
    with col_btn:
        classify_btn = st.button("🔍 Classify Message", type="primary", use_container_width=True)
    with col_clear:
        if st.button("🗑 Clear", use_container_width=True):
            st.session_state["input_text"] = ""
            st.rerun()

    if classify_btn and user_input.strip():
        with st.spinner("Analysing…"):
            time.sleep(0.2)  # small delay for UX
            label, prob, cleaned = predict_message(model, user_input, threshold)
            is_spam = label == "SPAM"

        card_class = "spam-card" if is_spam else "ham-card"
        icon       = "🚫" if is_spam else "✅"

        st.markdown(f"""
        <div class="{card_class}">
          <div style="font-size:2.5rem;margin-bottom:0.3rem">{icon}</div>
          <div style="font-size:1.8rem;font-weight:800;color:{'#e63946' if is_spam else '#2d9e4e'}">
            {label}
          </div>
          <div style="color:#6c757d;margin-top:0.2rem">
            Classification result at threshold {threshold:.2f}
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(confidence_bar(prob, is_spam), unsafe_allow_html=True)

        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Spam Probability", f"{prob:.1%}")
        col_b.metric("Ham Probability",  f"{1 - prob:.1%}")
        col_c.metric("Threshold", f"{threshold:.2f}")

        with st.expander("🔬 See preprocessed tokens"):
            st.code(cleaned if cleaned else "(empty after preprocessing)")

    elif classify_btn:
        st.warning("Please enter a message to classify.")


# ═══════════════════════════════════════════════════════════════
# TAB 2 — Batch CSV Classification
# ═══════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">Batch CSV Classification</div>',
                unsafe_allow_html=True)

    st.info(
        "Upload a CSV file with a column named **message** (or the first column "
        "will be used). The app will classify every row and let you download the results."
    )

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file:
        try:
            df_up = pd.read_csv(uploaded_file, encoding="latin-1")
            st.write(f"**Loaded {len(df_up):,} rows.** Columns: {list(df_up.columns)}")

            text_col = "message" if "message" in df_up.columns else df_up.columns[0]
            st.write(f"Using column: **{text_col}**")

            if st.button("🚀 Run Batch Classification", type="primary"):
                with st.spinner(f"Classifying {len(df_up):,} messages…"):
                    messages = df_up[text_col].astype(str).tolist()
                    cleaned  = [preprocess(m) for m in messages]
                    probs    = model.predict_proba(cleaned)[:, 1]
                    labels   = ["SPAM" if p >= threshold else "HAM" for p in probs]

                df_up["prediction"]   = labels
                df_up["spam_prob"]    = probs.round(4)
                df_up["ham_prob"]     = (1 - probs).round(4)

                spam_count = (df_up["prediction"] == "SPAM").sum()
                ham_count  = len(df_up) - spam_count

                col1, col2, col3 = st.columns(3)
                col1.metric("Total Messages", f"{len(df_up):,}")
                col2.metric("🚫 Spam",        f"{spam_count:,}", f"{spam_count/len(df_up):.1%}")
                col3.metric("✅ Ham",          f"{ham_count:,}",  f"{ham_count/len(df_up):.1%}")

                # Pie chart
                fig, ax = plt.subplots(figsize=(4, 3))
                ax.pie([spam_count, ham_count], labels=["Spam", "Ham"],
                       autopct="%1.1f%%", colors=["#e63946", "#2d9e4e"],
                       startangle=90, textprops={"fontsize": 11})
                ax.set_title("Batch Classification Results")
                st.pyplot(fig)
                plt.close(fig)

                st.dataframe(df_up.head(100), use_container_width=True)

                csv_out = df_up.to_csv(index=False).encode()
                st.download_button(
                    "⬇️ Download Results CSV",
                    data=csv_out,
                    file_name="spam_results.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        except Exception as e:
            st.error(f"Error processing file: {e}")


# ═══════════════════════════════════════════════════════════════
# TAB 3 — Model Analytics
# ═══════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">Model Analytics & Evaluation</div>',
                unsafe_allow_html=True)

    if meta is None:
        st.warning("No model metadata found. Run training to generate analytics.")
    else:
        best = meta["best_model"]
        best_metrics = meta["metrics"][best]

        st.markdown(f"**Best Model:** `{best}`")

        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Accuracy",  f"{best_metrics['accuracy']:.2%}")
        col2.metric("F1 (Spam)", f"{best_metrics['f1']:.2%}")
        col3.metric("ROC AUC",   f"{best_metrics['roc_auc']:.4f}")
        col4.metric("CV F1",     f"{best_metrics['cv_f1']:.2%}")

        st.markdown("---")

        # Model comparison table
        st.markdown("#### Model Comparison")
        rows = []
        for name, m in meta["metrics"].items():
            rows.append({
                "Model":      name,
                "Accuracy":   f"{m['accuracy']:.4f}",
                "Precision":  f"{m['precision']:.4f}",
                "Recall":     f"{m['recall']:.4f}",
                "F1":         f"{m['f1']:.4f}",
                "ROC AUC":    f"{m['roc_auc']:.4f}",
                "CV F1":      f"{m['cv_f1']:.4f}",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        st.markdown("---")

        col_left, col_right = st.columns(2)

        # Confusion matrix
        cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
        if os.path.exists(cm_path):
            with col_left:
                st.markdown("#### Confusion Matrix")
                st.image(cm_path, use_container_width=True)

        # ROC curve
        roc_path = os.path.join(OUTPUT_DIR, "roc_curve.png")
        if os.path.exists(roc_path):
            with col_right:
                st.markdown("#### ROC Curve")
                st.image(roc_path, use_container_width=True)

        st.markdown("---")

        # Threshold sweep chart
        st.markdown("#### Threshold Sweep (Precision / Recall / F1)")
        sweep_df = pd.DataFrame(meta["threshold_sweep"])
        fig, ax  = plt.subplots(figsize=(8, 4))
        ax.plot(sweep_df["threshold"], sweep_df["precision"],
                marker="o", markersize=3, label="Precision", color="#457b9d")
        ax.plot(sweep_df["threshold"], sweep_df["recall"],
                marker="s", markersize=3, label="Recall",    color="#e63946")
        ax.plot(sweep_df["threshold"], sweep_df["f1"],
                marker="^", markersize=3, label="F1",        color="#f4a261")
        ax.axvline(x=threshold, color="grey", linestyle="--",
                   linewidth=1, label=f"Current ({threshold:.2f})")
        ax.set_xlabel("Decision Threshold")
        ax.set_ylabel("Score")
        ax.set_title("Precision / Recall / F1 vs Decision Threshold")
        ax.legend()
        ax.grid(alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)

        # Classification report
        st.markdown("---")
        st.markdown("#### Full Classification Report")
        cr = meta.get("classification_report", {})
        if cr:
            cr_rows = []
            for cls in ["Ham", "Spam"]:
                if cls in cr:
                    r = cr[cls]
                    cr_rows.append({
                        "Class":     cls,
                        "Precision": f"{r['precision']:.4f}",
                        "Recall":    f"{r['recall']:.4f}",
                        "F1":        f"{r['f1-score']:.4f}",
                        "Support":   int(r["support"]),
                    })
            if cr_rows:
                st.dataframe(pd.DataFrame(cr_rows), use_container_width=True)

        # Top spam features
        st.markdown("---")
        st.markdown("#### Top Spam-Discriminating Words (TF-IDF features)")
        try:
            tfidf_vec = model.named_steps["tfidf"]
            clf       = model.named_steps["clf"]
            if hasattr(clf, "coef_"):
                coefs   = clf.coef_[0] if clf.coef_.ndim > 1 else clf.coef_
            elif hasattr(clf, "feature_log_prob_"):
                coefs = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
            else:
                coefs = None

            if coefs is not None:
                features  = tfidf_vec.get_feature_names_out()
                top_n     = 20
                top_idx   = np.argsort(coefs)[-top_n:][::-1]
                top_words = [features[i] for i in top_idx]
                top_scores = [coefs[i] for i in top_idx]

                fig, ax = plt.subplots(figsize=(8, 5))
                bars = ax.barh(top_words[::-1], top_scores[::-1], color="#e63946", alpha=0.8)
                ax.set_xlabel("Log-probability Ratio (Spam − Ham)")
                ax.set_title(f"Top {top_n} Spam-Indicative Words")
                ax.grid(axis="x", alpha=0.3)
                st.pyplot(fig)
                plt.close(fig)
        except Exception as e:
            st.info(f"Feature analysis unavailable: {e}")


# ═══════════════════════════════════════════════════════════════
# TAB 4 — Preprocessing Demo
# ═══════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">NLP Preprocessing Pipeline Demo</div>',
                unsafe_allow_html=True)

    st.markdown("""
    See exactly how raw messages are transformed before being fed to the classifier.  
    Each of the 9 preprocessing steps is applied in sequence.
    """)

    raw_demo = st.text_area(
        "Enter raw text to preprocess:",
        value="FREE entry! Win a £1000 prize. Call NOW 07001 123456 or visit http://win.com",
        height=100,
    )

    if st.button("🧹 Run Preprocessing Pipeline", type="primary"):
        import re

        steps = []

        text = raw_demo
        steps.append(("Original", text))

        text = str(text).lower()
        steps.append(("1. Lowercase", text))

        text = re.sub(r"https?://\S+|www\.\S+", " url ", text)
        steps.append(("2. URL Removal → 'url'", text))

        text = re.sub(r"\b(\+?\d[\d\s\-]{6,}\d)\b", " phone ", text)
        steps.append(("3. Phone Removal → 'phone'", text))

        text = re.sub(r"\b\d+\b", " ", text)
        steps.append(("4. Number Removal", text))

        text = re.sub(r"[^a-z\s]", " ", text)
        steps.append(("5. Punctuation Strip", text))

        tokens_raw = text.split()
        steps.append(("6. Tokenisation", str(tokens_raw)))

        STOP_WORDS = {"i","me","my","we","our","you","your","he","him","she",
                      "her","it","its","they","them","what","which","who","this",
                      "that","these","those","am","is","are","was","were","be",
                      "been","have","has","had","do","does","did","a","an","the",
                      "and","but","if","or","as","of","at","by","for","with",
                      "to","from","in","on","not","no"}
        tokens_no_stop = [t for t in tokens_raw if t not in STOP_WORDS and len(t) > 2]
        steps.append(("7. Stop-word Removal", str(tokens_no_stop)))

        from preprocess import _stem
        tokens_stemmed = [_stem(t) for t in tokens_no_stop]
        steps.append(("8. Porter Stemming", str(tokens_stemmed)))

        final = " ".join(tokens_stemmed)
        steps.append(("9. Rejoined (model input)", final))

        for step_name, step_val in steps:
            col_a, col_b = st.columns([1, 3])
            col_a.markdown(f"**{step_name}**")
            col_b.code(step_val)

        st.success(f"✅ Final preprocessed string: **`{final}`**")

        # Show token frequency chart
        if tokens_stemmed:
            from collections import Counter
            freq = Counter(tokens_stemmed)
            words, counts = zip(*freq.most_common(15))
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.barh(words[::-1], counts[::-1], color="#457b9d", alpha=0.8)
            ax.set_xlabel("Frequency")
            ax.set_title("Token Frequency (after preprocessing)")
            ax.grid(axis="x", alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)


# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<center><small>Spam Email Detector · CSC 309 AI · "
    "Okoro-Enyi Reginald · FUTO · May 2026</small></center>",
    unsafe_allow_html=True,
)
