"""
Recompute model_sentiment_stats.json with 3-class (Positive/Negative/Neutral) logic.
Applies the same neutral detection from inference.py to all records per model.
Neutral counts in the HISTORICAL dataset will be non-zero now for borderline records.

NOTE: The MARC dataset excluded 3-star reviews, so true "midpoint" reviews are absent,
      meaning Neutral counts in historical data will be very low (only prob-boundary cases).
      Live predictions can show Neutral freely.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import joblib
import pandas as pd
from src.preprocess import clean_text
from src.inference import detect_neutral_linguistic_indicator, NEUTRAL_PROB_DIFF_HARD, NEUTRAL_PROB_DIFF_WITH_CUE

MODELS_DIR = "models"
DATA_DIR   = "data"
CLEANED_CSV = os.path.join(DATA_DIR, "cleaned", "cleaned_multilingual_reviews.csv")
OUTPUT_PATH = os.path.join(DATA_DIR, "model_sentiment_stats.json")

print("Loading data and models...")
df = pd.read_csv(CLEANED_CSV)
vectorizer = joblib.load(os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib"))

MODEL_FILES = {
    "Ground Truth": None,
    "Logistic Regression": "logistic_regression.joblib",
    "Linear Support Vector Machine": "linear_support_vector_machine.joblib",
    "Multinomial Naive Bayes": "multinomial_naive_bayes.joblib",
    "Random Forest": "random_forest.joblib",
}

results = {}

for model_name, model_file in MODEL_FILES.items():
    print(f"  Processing: {model_name}")

    sentiments = []  # will hold "Positive", "Negative", or "Neutral" for each row

    if model_file is None:
        # Ground Truth: use the labeled sentiment from dataset (no Neutral in dataset)
        sentiments = df["sentiment"].tolist()
    else:
        clf = joblib.load(os.path.join(MODELS_DIR, model_file))
        texts = df["cleaned_text"].fillna("").tolist()
        raw_texts = df["review_text"].fillna("").tolist()
        languages = df["language"].tolist()

        X = vectorizer.transform(texts)
        preds = clf.predict(X)

        # Probabilities or decision function
        if hasattr(clf, "predict_proba"):
            proba_matrix = clf.predict_proba(X)
        else:
            proba_matrix = None

        if hasattr(clf, "decision_function"):
            df_vals = clf.decision_function(X)
        else:
            df_vals = None

        for i, (pred, raw_text, lang) in enumerate(zip(preds, raw_texts, languages)):
            pred_idx = int(pred)
            raw_label = "Positive" if pred_idx == 1 else "Negative"

            # Compute prob_diff
            prob_diff = None
            if proba_matrix is not None:
                probs = proba_matrix[i]
                pos_p = float(probs[1]) if len(probs) > 1 else float(probs[pred_idx])
                neg_p = float(probs[0]) if len(probs) > 1 else 1.0 - pos_p
                prob_diff = abs(pos_p - neg_p)
            elif df_vals is not None:
                prob_diff = abs(float(np.tanh(df_vals[i])))

            has_cue = detect_neutral_linguistic_indicator(raw_text, lang)

            is_neutral = False
            if prob_diff is not None:
                if prob_diff <= NEUTRAL_PROB_DIFF_HARD:
                    is_neutral = True
                elif has_cue and prob_diff <= NEUTRAL_PROB_DIFF_WITH_CUE:
                    is_neutral = True

            sentiments.append("Neutral" if is_neutral else raw_label)

    df_copy = df.copy()
    df_copy["predicted_sentiment"] = sentiments

    model_result = {}
    for lang_code, lang_label in [("ur", "Urdu (UR)"), ("fr", "French (FR)")]:
        lang_df = df_copy[df_copy["language"] == lang_code]
        total = len(lang_df)
        pos_count = int((lang_df["predicted_sentiment"] == "Positive").sum())
        neg_count = int((lang_df["predicted_sentiment"] == "Negative").sum())
        neu_count = int((lang_df["predicted_sentiment"] == "Neutral").sum())

        model_result[lang_label] = {
            "total": total,
            "positive": pos_count,
            "negative": neg_count,
            "neutral":  neu_count,
            "positive_pct": round(pos_count / total * 100, 2) if total else 0,
            "negative_pct": round(neg_count / total * 100, 2) if total else 0,
            "neutral_pct":  round(neu_count / total * 100, 2) if total else 0,
        }

    results[model_name] = model_result

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\nSaved: {OUTPUT_PATH}")
print("\nSummary (Logistic Regression):")
for lang, stats in results["Logistic Regression"].items():
    print(f"  {lang}: Pos={stats['positive']} ({stats['positive_pct']}%), "
          f"Neg={stats['negative']} ({stats['negative_pct']}%), "
          f"Neu={stats['neutral']} ({stats['neutral_pct']}%)")
