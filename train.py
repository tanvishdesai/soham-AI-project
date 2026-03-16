"""
train.py
Training pipeline for the Fake News Detector.
Trains 3 classifiers and saves the best model.
"""

import os
import re
import string
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

import nltk

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────
#  Paths
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATASET_PATH = os.path.join(DATA_DIR, "news_dataset.csv")


def ensure_nltk_resources():
    """Download NLTK data files if they are missing."""
    for resource in ["stopwords", "wordnet", "omw-1.4"]:
        try:
            nltk.data.find(f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)


def preprocess_text(text: str, stop_words, lemmatizer) -> str:
    """Clean and normalize a single text string."""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)        # Remove URLs
    text = re.sub(r"<.*?>", "", text)                          # Remove HTML tags
    text = re.sub(r"\[.*?\]", "", text)                        # Remove brackets
    text = re.sub(r"\d+", "", text)                            # Remove digits
    text = text.translate(str.maketrans("", "", string.punctuation))  # Remove punctuation
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(tokens)


def plot_confusion_matrix(cm, model_name: str, save_path: str):
    """Save a confusion matrix heatmap."""
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Fake", "Real"],
        yticklabels=["Fake", "Real"],
    )
    plt.title(f"Confusion Matrix – {model_name}", fontsize=14, fontweight="bold")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"    [✓] Saved confusion matrix → {save_path}")


def train():
    """Main training pipeline."""
    # ── 0. Setup ────────────────────────────────
    os.makedirs(MODEL_DIR, exist_ok=True)
    ensure_nltk_resources()

    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    # ── 1. Load data ────────────────────────────
    if not os.path.exists(DATASET_PATH):
        print("[✗] Dataset not found! Run `python download_dataset.py` first.")
        return

    print("[*] Loading dataset ...")
    df = pd.read_csv(DATASET_PATH)
    print(f"    Total samples: {len(df)}")
    print(f"    Real: {(df['label'] == 1).sum()}  |  Fake: {(df['label'] == 0).sum()}")

    # ── 2. Preprocess ───────────────────────────
    print("[*] Preprocessing text (this may take a minute) ...")
    df["clean_text"] = df["text"].astype(str).apply(
        lambda x: preprocess_text(x, stop_words, lemmatizer)
    )

    # ── 3. TF-IDF ───────────────────────────────
    print("[*] Vectorizing with TF-IDF ...")
    tfidf = TfidfVectorizer(max_features=50_000, ngram_range=(1, 2), stop_words="english")

    X = tfidf.fit_transform(df["clean_text"])
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"    Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")

    # ── 4. Train models ────────────────────────
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Passive Aggressive": PassiveAggressiveClassifier(max_iter=1000, random_state=42),
        "Naive Bayes": MultinomialNB(),
    }

    results = {}
    best_score = 0
    best_name = ""

    for name, model in models.items():
        print(f"\n{'='*50}")
        print(f"  Training: {name}")
        print(f"{'='*50}")

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")
        cm = confusion_matrix(y_test, y_pred)

        results[name] = {"accuracy": acc, "f1_score": f1}

        print(f"    Accuracy : {acc:.4f}")
        print(f"    F1 Score : {f1:.4f}")
        print(f"\n{classification_report(y_test, y_pred, target_names=['Fake', 'Real'])}")

        # Confusion matrix plot
        cm_path = os.path.join(MODEL_DIR, f"cm_{name.lower().replace(' ', '_')}.png")
        plot_confusion_matrix(cm, name, cm_path)

        if acc > best_score:
            best_score = acc
            best_name = name

    # ── 5. Save best model ─────────────────────
    best_model = models[best_name]
    model_path = os.path.join(MODEL_DIR, "best_model.pkl")
    tfidf_path = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
    results_path = os.path.join(MODEL_DIR, "results.pkl")

    joblib.dump(best_model, model_path)
    joblib.dump(tfidf, tfidf_path)
    joblib.dump(results, results_path)

    print(f"\n{'='*50}")
    print(f"  🏆 Best model: {best_name} (Accuracy: {best_score:.4f})")
    print(f"{'='*50}")
    print(f"    [✓] Model saved  → {model_path}")
    print(f"    [✓] TF-IDF saved → {tfidf_path}")
    print(f"    [✓] Results saved → {results_path}")
    print("\n[✓] Training complete! Run `streamlit run app.py` to launch the web app.")


if __name__ == "__main__":
    train()
