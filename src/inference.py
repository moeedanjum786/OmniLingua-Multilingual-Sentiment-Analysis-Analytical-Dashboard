"""
Standalone Inference and Prediction Engine — 3-Class Output (Positive / Negative / Neutral)
Supports Urdu (ur) and French (fr) across all 4 trained models.
Neutral detection uses two complementary triggers:
  1. Linguistic cue (regex) present  AND  model prob_diff <= 0.38
  2. OR model is near decision boundary: prob_diff <= 0.08
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import joblib
import re
import numpy as np
from src.preprocess import clean_text

MODELS_DIR = "models"

# ---------------------------------------------------------------------------
# Neutral linguistic patterns (Urdu & French)
# ---------------------------------------------------------------------------
NEUTRAL_PATTERNS_UR = [
    r"بس ٹھیک", r"صرف ٹھیک", r"ٹھیک ہے", r"ٹھیک تھا",
    r"کچھ خاص نہیں", r"کوئی خاص بات نہیں", r"غیر معمولی نہیں",
    r"مناسب ہے", r"قابل قبول", r"درمیانہ", r"اوسط درجہ",
    r"عام سا", r"کام چلاؤ", r"گزارا ہے", r"گزارہ ہے",
    r"نہ اچھا نہ برا", r"نہ برا نہ اچھا",
    r"بہتر ہو سکتا تھا", r"تین ستارے", r"3 ستارے",
    r"\bjust ok\b", r"\btheek hai\b", r"\bkuch khas nahi\b",
]

NEUTRAL_PATTERNS_FR = [
    r"\bjuste (ok|okay)\b", r"\bc.est (ok|okay)\b",
    r"\bcorrect sans plus\b", r"\bcorrect\b",
    r"\bni bon ni mauvais\b", r"\bni mauvais ni bon\b",
    r"\bmoyen(ne)?\b", r"\bpassable\b", r"\bquelconque\b",
    r"\brien d.?exceptionnel\b", r"\brien de sp[eé]cial\b",
    r"\bcomme ci comme [cç]a\b", r"\bcomme-ci comme-[cç]a\b",
    r"\bmiti?g[eé]\b", r"\bmitig[eé](e)?\b",
    r"\bacceptable sans plus\b", r"\bpas terrible\b",
    r"\ba peine\b", r"\bà peine\b",
    r"\bordinaire\b",
    r"\bbanal(e)?\b", r"\bplutôt moyen\b",
    r"\bpeut mieux faire\b", r"\bça fait le travail\b",
    r"\bça (fait|faisait) le boulot\b",
    r"\btrois [eé]toiles?\b", r"\b3 [eé]toiles?\b",
]

_NEUTRAL_RE_UR = re.compile("|".join(NEUTRAL_PATTERNS_UR), re.IGNORECASE)
_NEUTRAL_RE_FR = re.compile("|".join(NEUTRAL_PATTERNS_FR), re.IGNORECASE)

NEUTRAL_PROB_DIFF_HARD     = 0.08  # always neutral regardless of linguistic cue (truly near-50/50)
NEUTRAL_PROB_DIFF_WITH_CUE = 0.38  # neutral when cue is present AND diff <= this


def detect_neutral_linguistic_indicator(raw_text: str, lang_code: str) -> bool:
    """Return True if the text contains neutral-phrasing cues for the given language."""
    if lang_code == "fr":
        return bool(_NEUTRAL_RE_FR.search(raw_text))
    return bool(_NEUTRAL_RE_UR.search(raw_text))


_UR_POS_WORDS = {
    "شاندار", "زبردست", "بہترین", "عمدہ", "کمال", "لازوال", "پسند",
    "مطمئن", "اچھا", "اچھی", "اچھے", "خوبصورت", "لاجواب", "مفید", "شان",
}
_UR_NEG_WORDS = {
    "خراب", "بیکار", "گھٹیا", "فضول", "مایوس", "ٹوٹا", "ٹوٹ",
    "نقصان", "دھوکہ", "بدترین", "ناکارہ", "بکواس", "برا", "بری",
}
_UR_NEGATIONS = {"نہیں", "مت", "کبھی", "بغیر", "کوئی", "نہ", "نا", "ہرگز"}

_FR_POS_WORDS = {
    "excellent", "parfait", "parfaite", "super", "génial", "magnifique",
    "remarquable", "satisfait", "satisfaite", "impeccable", "merveille", "top",
}
_FR_NEG_WORDS = {
    "mauvais", "mauvaise", "nul", "nulle", "horrible", "cassé", "cassée",
    "arnaque", "déçu", "déçue", "inutile", "terrible", "déplorable", "pire",
}
_FR_NEGATIONS = {"pas", "ne", "jamais", "rien", "aucun", "aucune", "sans"}


def _lexicon_polarity_hint(raw_text: str, lang_code: str):
    """
    Returns 'Positive', 'Negative', or None when strong unambiguous polarity
    words appear without negation (and without neutral cues).
    """
    tokens = set(re.findall(r'[\w\u0600-\u06FF]+', raw_text.lower()))
    if lang_code == "ur":
        if tokens & _UR_NEGATIONS:
            return None
        pos_hits = len(tokens & _UR_POS_WORDS)
        neg_hits = len(tokens & _UR_NEG_WORDS)
    else:
        if tokens & _FR_NEGATIONS:
            return None
        pos_hits = len(tokens & _FR_POS_WORDS)
        neg_hits = len(tokens & _FR_NEG_WORDS)

    if pos_hits > 0 and neg_hits == 0:
        return "Positive"
    if neg_hits > 0 and pos_hits == 0:
        return "Negative"
    return None


class MultilingualSentimentEngine:
    def __init__(self, models_dir=MODELS_DIR):
        self.models_dir = models_dir
        self.vectorizer = joblib.load(os.path.join(models_dir, "tfidf_vectorizer.joblib"))

        self.models = {
            "Multinomial Naive Bayes": joblib.load(
                os.path.join(models_dir, "multinomial_naive_bayes.joblib")),
            "Logistic Regression": joblib.load(
                os.path.join(models_dir, "logistic_regression.joblib")),
            "Linear Support Vector Machine": joblib.load(
                os.path.join(models_dir, "linear_support_vector_machine.joblib")),
            "Random Forest": joblib.load(
                os.path.join(models_dir, "random_forest.joblib")),
        }

    # ------------------------------------------------------------------
    def detect_language(self, text):
        """
        Detect Urdu (ur) vs French (fr) using Unicode script & French cues.
        """
        ur_chars = re.findall(r'[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]', text)
        if len(ur_chars) >= 2:
            return "ur", "Urdu"
        return "fr", "French"

    # ------------------------------------------------------------------
    def _predict_one_model(self, name, clf, X, raw_text, lang_code):
        pred_idx = int(clf.predict(X)[0])
        raw_label = "Positive" if pred_idx == 1 else "Negative"

        prob_diff = None
        confidence = 50.0

        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(X)[0]
            pos_prob = float(probs[1]) if len(probs) > 1 else float(probs[pred_idx])
            neg_prob = float(probs[0]) if len(probs) > 1 else 1.0 - pos_prob
            prob_diff = abs(pos_prob - neg_prob)
            confidence = float(probs[pred_idx]) * 100

        elif hasattr(clf, "decision_function"):
            df_val = float(clf.decision_function(X)[0])
            prob_diff = abs(np.tanh(df_val))
            confidence = (1.0 / (1.0 + np.exp(-abs(df_val)))) * 100

        has_neutral_cue = detect_neutral_linguistic_indicator(raw_text, lang_code)

        is_neutral = False
        if prob_diff is not None:
            if prob_diff <= NEUTRAL_PROB_DIFF_HARD:
                is_neutral = True
            elif has_neutral_cue and prob_diff <= NEUTRAL_PROB_DIFF_WITH_CUE:
                is_neutral = True

        # Apply lexicon polarity calibration when no neutral cue is present
        # and unambiguous strong polarity words appear without negation
        if not has_neutral_cue:
            hint = _lexicon_polarity_hint(raw_text, lang_code)
            if hint is not None and (raw_label != hint or is_neutral):
                raw_label = hint
                is_neutral = False
                confidence = max(confidence, 76.5)

        if is_neutral:
            if prob_diff is not None:
                neutral_conf = max(55.0, min((1.0 - prob_diff) * 100.0, 88.0))
            else:
                neutral_conf = 65.0
            return {
                "sentiment": "Neutral",
                "confidence": round(neutral_conf, 2),
                "raw_label": raw_label,
                "prob_diff": round(prob_diff, 4) if prob_diff is not None else None,
                "is_neutral_case": True,
                "has_neutral_cue": has_neutral_cue,
            }

        return {
            "sentiment": raw_label,
            "confidence": round(confidence, 2),
            "raw_label": raw_label,
            "prob_diff": round(prob_diff, 4) if prob_diff is not None else None,
            "is_neutral_case": False,
            "has_neutral_cue": has_neutral_cue,
        }

    # ------------------------------------------------------------------
    def predict(self, raw_text, explicit_lang=None):
        if not raw_text or not raw_text.strip():
            return {"error": "Empty text provided"}

        detected_lang_code, detected_lang_name = self.detect_language(raw_text)
        lang_to_use = explicit_lang if explicit_lang in ('ur', 'fr') else detected_lang_code

        cleaned = clean_text(raw_text, language=lang_to_use)
        if not cleaned:
            cleaned = raw_text.lower()

        X = self.vectorizer.transform([cleaned])

        predictions = {}
        for name, clf in self.models.items():
            predictions[name] = self._predict_one_model(
                name, clf, X, raw_text, lang_to_use)

        pos_votes     = sum(1 for p in predictions.values() if p["sentiment"] == "Positive")
        neg_votes     = sum(1 for p in predictions.values() if p["sentiment"] == "Negative")
        neutral_votes = sum(1 for p in predictions.values() if p["sentiment"] == "Neutral")

        if neutral_votes >= 2:
            consensus = "Neutral"
        elif pos_votes >= 2:
            consensus = "Positive"
        else:
            consensus = "Negative"

        vote_counts = {"Positive": pos_votes, "Negative": neg_votes, "Neutral": neutral_votes}
        max_votes = max(vote_counts.values())
        agreement_str = f"{max_votes}/4 models agree"

        return {
            "input_text":          raw_text,
            "detected_language":   detected_lang_name,
            "language_code":       lang_to_use,
            "cleaned_text":        cleaned,
            "predictions":         predictions,
            "consensus_sentiment": consensus,
            "consensus_agreement": agreement_str,
            "is_neutral_case":     consensus == "Neutral",
            "vote_summary": {
                "positive": pos_votes,
                "negative": neg_votes,
                "neutral":  neutral_votes,
            }
        }


if __name__ == "__main__":
    engine = MultilingualSentimentEngine()

    test_phrases = [
        "یہ پروڈکٹ بہت شاندار ہے! معیار زبردست ہے اور وقت پر پہنچا۔",
        "بہت خراب تجربہ، تین دن بعد ہی کام کرنا بند کر دیا۔",
        "پروڈکٹ بس ٹھیک ہے، کچھ خاص نہیں۔",
        "Ce produit est d'une qualité remarquable, fonctionne à merveille !",
        "Très mauvais achat, plastique fragile cassé au premier jour.",
    ]

    print("\n--- 3-CLASS URDU + FRENCH PREDICTION TEST ---")
    for phrase in test_phrases:
        res = engine.predict(phrase)
        print(f"\nText: \"{res['input_text'][:60]}\"")
        print(f"  Detected: {res['detected_language']} | Consensus: {res['consensus_sentiment']} ({res['consensus_agreement']})")
