"""
app.py
Streamlit web app for the Fake News Detector.
"""

import os
import re
import string
import streamlit as st
import joblib
import nltk

# ──────────────────────────────────────────────
#  Paths
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")
TFIDF_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
RESULTS_PATH = os.path.join(MODEL_DIR, "results.pkl")


# ──────────────────────────────────────────────
#  Page config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="🔍",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
#  Custom CSS
# ──────────────────────────────────────────────
st.markdown("""
<style>
    /* ---- Global ---- */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    }

    /* ---- Title ---- */
    .main-title {
        text-align: center;
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00d2ff, #3a7bd5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .sub-title {
        text-align: center;
        color: #8892b0;
        font-size: 1.1rem;
        margin-top: 0;
        margin-bottom: 2rem;
    }

    /* ---- Result cards ---- */
    .result-card {
        padding: 1.5rem 2rem;
        border-radius: 16px;
        text-align: center;
        margin: 1.5rem 0;
        animation: fadeIn 0.6s ease;
    }
    .result-real {
        background: linear-gradient(135deg, #0d9488 0%, #065f46 100%);
        border: 1px solid #34d399;
    }
    .result-fake {
        background: linear-gradient(135deg, #dc2626 0%, #991b1b 100%);
        border: 1px solid #f87171;
    }
    .result-label {
        font-size: 2rem;
        font-weight: 800;
        color: #fff;
    }
    .result-confidence {
        font-size: 1.1rem;
        color: rgba(255,255,255,0.85);
        margin-top: 0.3rem;
    }

    /* ---- Metric card ---- */
    .metric-row {
        display: flex;
        gap: 1rem;
        justify-content: center;
        flex-wrap: wrap;
        margin: 1rem 0;
    }
    .metric-card {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px;
        padding: 1rem 1.6rem;
        text-align: center;
        min-width: 140px;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #00d2ff;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #8892b0;
        margin-top: 0.2rem;
    }

    /* ---- Animation ---- */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(12px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    /* ---- Sidebar ---- */
    section[data-testid="stSidebar"] {
        background: rgba(15, 12, 41, 0.95);
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
#  Helper functions
# ──────────────────────────────────────────────
def ensure_nltk():
    for res in ["stopwords", "wordnet", "omw-1.4"]:
        try:
            nltk.data.find(f"corpora/{res}")
        except LookupError:
            nltk.download(res, quiet=True)
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)


@st.cache_resource
def load_model():
    """Load the trained model and vectorizer."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(TFIDF_PATH):
        return None, None
    model = joblib.load(MODEL_PATH)
    tfidf = joblib.load(TFIDF_PATH)
    return model, tfidf


@st.cache_resource
def load_results():
    """Load training results for the comparison table."""
    if not os.path.exists(RESULTS_PATH):
        return None
    return joblib.load(RESULTS_PATH)


def preprocess(text: str) -> str:
    """Mirror the preprocessing from train.py."""
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(tokens)


# ──────────────────────────────────────────────
#  Sidebar
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 How It Works")
    st.markdown(
        """
        1. **Paste** a news article or headline
        2. The text is **cleaned** (lowercased, URLs/punctuation removed, lemmatized)
        3. Converted to numbers using **TF-IDF**
        4. Classified by the trained **ML model**
        5. You get a **REAL / FAKE** verdict with confidence
        """
    )

    st.divider()
    st.markdown("### 📊 Model Comparison")
    results = load_results()
    if results:
        for name, metrics in results.items():
            acc = metrics["accuracy"]
            f1 = metrics["f1_score"]
            st.markdown(f"**{name}**")
            col1, col2 = st.columns(2)
            col1.metric("Accuracy", f"{acc:.2%}")
            col2.metric("F1 Score", f"{f1:.2%}")
            st.markdown("---")

    st.divider()
    st.markdown(
        "<p style='text-align:center; color:#64748b; font-size:0.8rem;'>"
        "AI Course Project · 2026</p>",
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────
#  Main content
# ──────────────────────────────────────────────
st.markdown('<h1 class="main-title">🔍 Fake News Detector</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">Paste a news article below and let AI tell you if it\'s real or fake</p>',
    unsafe_allow_html=True,
)

ensure_nltk()
model, tfidf = load_model()

if model is None:
    st.error(
        "⚠️ No trained model found!  \n"
        "Run `python download_dataset.py` then `python train.py` first."
    )
    st.stop()

# ── Input ───────────────────────────────────
article_text = st.text_area(
    "📰 Paste News Article",
    height=220,
    placeholder="Enter or paste a news article / headline here …",
)

col_l, col_c, col_r = st.columns([1, 2, 1])
with col_c:
    analyse_btn = st.button("🔎  Analyse", use_container_width=True, type="primary")

# ── Prediction ──────────────────────────────
if analyse_btn:
    if not article_text.strip():
        st.warning("Please paste some text first.")
    else:
        with st.spinner("Analysing …"):
            clean = preprocess(article_text)
            vec = tfidf.transform([clean])

            prediction = model.predict(vec)[0]

            # Confidence via decision_function or predict_proba
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(vec)[0]
                confidence = max(proba) * 100
            elif hasattr(model, "decision_function"):
                import numpy as np
                decision = model.decision_function(vec)[0]
                # Sigmoid approximation for confidence
                confidence = 1 / (1 + np.exp(-abs(decision))) * 100
            else:
                confidence = 95.0  # fallback

            if prediction == 1:
                card_class = "result-real"
                label = "✅ REAL NEWS"
                emoji = "✅"
            else:
                card_class = "result-fake"
                label = "🚫 FAKE NEWS"
                emoji = "🚫"

            st.markdown(
                f"""
                <div class="result-card {card_class}">
                    <div class="result-label">{label}</div>
                    <div class="result-confidence">Confidence: {confidence:.1f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Quick metrics
            st.markdown(
                f"""
                <div class="metric-row">
                    <div class="metric-card">
                        <div class="metric-value">{len(article_text.split())}</div>
                        <div class="metric-label">Words</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-value">{len(article_text)}</div>
                        <div class="metric-label">Characters</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-value">{confidence:.1f}%</div>
                        <div class="metric-label">Confidence</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# ── Sample articles ─────────────────────────
with st.expander("📋 Try Sample Articles"):
    st.markdown("**Real news example** (copy & paste above):")
    st.code(
        "The Federal Reserve raised interest rates by 0.25 percentage points "
        "on Wednesday, as widely expected, bringing the benchmark rate to a "
        "range of 5.25% to 5.5%, the highest level in 22 years. Chair Jerome "
        "Powell said the central bank would continue to monitor economic data "
        "before making future decisions.",
        language=None,
    )

    st.markdown("**Fake news example** (copy & paste above):")
    st.code(
        "BREAKING: Scientists discover that drinking lemon juice every morning "
        "can completely cure cancer within 30 days! Big Pharma has been hiding "
        "this secret for decades. Share this before they delete it!!! The "
        "government does not want you to know this truth.",
        language=None,
    )
