"""
Backend Server for Multilingual Sentiment Analysis Dashboard
Updated with:
- /api/model-sentiment-breakdown: Breakdown of Positive, Negative, Neutral counts and percentages per language and per model
- /api/cosine-similarity-custom: Real-time cosine similarity computation between any 2 selected review IDs or custom texts
- /api/curated-errors: Rich interactive error cases with explanations
- /api/confusion-matrix/<model_name>: Dynamic single-model confusion matrix metadata
"""

import os
import sys
import json
import pandas as pd
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from sklearn.metrics.pairwise import cosine_similarity

# Add root directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.inference import MultilingualSentimentEngine
from src.preprocess import clean_text

app = Flask(__name__, static_folder="../public", static_url_path="")
CORS(app)

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
EDA_PATH = os.path.join(DATA_DIR, "eda_analytics.json")
EVAL_PATH = os.path.join(DATA_DIR, "model_evaluation_results.json")
CLEANED_CSV = os.path.join(DATA_DIR, "cleaned", "cleaned_multilingual_reviews.csv")
MODEL_STATS_PATH = os.path.join(DATA_DIR, "model_sentiment_stats.json")
CURATED_ERRORS_PATH = os.path.join(DATA_DIR, "curated_error_analysis.json")

with open(EDA_PATH, "r", encoding="utf-8") as f:
    eda_data = json.load(f)

with open(EVAL_PATH, "r", encoding="utf-8") as f:
    eval_data = json.load(f)

with open(MODEL_STATS_PATH, "r", encoding="utf-8") as f:
    model_sentiment_stats = json.load(f)

with open(CURATED_ERRORS_PATH, "r", encoding="utf-8") as f:
    curated_errors = json.load(f)

df_clean = pd.read_csv(CLEANED_CSV)

# Initialize inference engine
engine = MultilingualSentimentEngine()

@app.route("/")
def serve_index():
    return send_from_directory(app.static_folder, "index.html")

@app.route("/api/summary", methods=["GET"])
def get_summary():
    return jsonify({
        "status": "success",
        "data": eda_data["dataset_summary"]
    })

@app.route("/api/model-sentiment-breakdown", methods=["GET"])
def get_model_sentiment_breakdown():
    """
    Returns sentiment counts & percentages (Positive, Negative, Neutral)
    for English and French across all 4 ML models + Ground Truth.
    """
    return jsonify({
        "status": "success",
        "models": list(model_sentiment_stats.keys()),
        "breakdown": model_sentiment_stats
    })

@app.route("/api/text-analytics", methods=["GET"])
def get_text_analytics():
    return jsonify({
        "status": "success",
        "length_statistics": eda_data["text_length_statistics"],
        "top_tfidf_terms": eda_data["top_tfidf_terms"],
        "similarity_comparisons": eda_data["similarity_comparisons"],
        "sample_similarity_docs": eda_data["sample_similarity_docs"],
        "cosine_matrix": eda_data["cosine_similarity_matrix"]
    })

@app.route("/api/review-options", methods=["GET"])
def get_review_options():
    """
    Returns a curated list of representative reviews from dataset for user selection
    in Cosine Similarity comparison.
    """
    lang = request.args.get("lang", "all")
    filtered = df_clean
    if lang != "all":
        filtered = filtered[filtered['language'] == lang]
        
    en_pos = df_clean[(df_clean['language']=='ur') & (df_clean['sentiment']=='Positive')].head(15)
    en_neg = df_clean[(df_clean['language']=='ur') & (df_clean['sentiment']=='Negative')].head(15)
    fr_pos = df_clean[(df_clean['language']=='fr') & (df_clean['sentiment']=='Positive')].head(15)
    fr_neg = df_clean[(df_clean['language']=='fr') & (df_clean['sentiment']=='Negative')].head(15)
    
    samples = pd.concat([en_pos, en_neg, fr_pos, fr_neg])
    records = []
    for idx, row in samples.iterrows():
        records.append({
            "id": int(idx),
            "language": row['language'],
            "sentiment": row['sentiment'],
            "stars": int(row['stars']),
            "preview": (row['review_text'][:85] + '...') if len(row['review_text']) > 85 else row['review_text'],
            "full_text": row['review_text'],
            "cleaned_text": row['cleaned_text']
        })
    return jsonify({"status": "success", "reviews": records})

@app.route("/api/cosine-similarity-custom", methods=["POST"])
def compute_custom_cosine():
    """
    Calculates cosine similarity between any 2 reviews chosen from dataset or custom text
    """
    payload = request.get_json() or {}
    text1 = payload.get("text1", "")
    text2 = payload.get("text2", "")
    id1 = payload.get("id1", None)
    id2 = payload.get("id2", None)
    
    if id1 is not None and int(id1) < len(df_clean):
        row1 = df_clean.iloc[int(id1)]
        text1 = row1['review_text']
        cleaned1 = row1['cleaned_text']
        lang1 = row1['language']
        sent1 = row1['sentiment']
    else:
        lang1, _ = engine.detect_language(text1)
        cleaned1 = clean_text(text1, language=lang1)
        sent1 = engine.predict(text1)['consensus_sentiment']
        
    if id2 is not None and int(id2) < len(df_clean):
        row2 = df_clean.iloc[int(id2)]
        text2 = row2['review_text']
        cleaned2 = row2['cleaned_text']
        lang2 = row2['language']
        sent2 = row2['sentiment']
    else:
        lang2, _ = engine.detect_language(text2)
        cleaned2 = clean_text(text2, language=lang2)
        sent2 = engine.predict(text2)['consensus_sentiment']
        
    vec1 = engine.vectorizer.transform([cleaned1])
    vec2 = engine.vectorizer.transform([cleaned2])
    
    score = float(cosine_similarity(vec1, vec2)[0][0])
    
    terms1 = set([w for w in cleaned1.split() if w in engine.vectorizer.vocabulary_])
    terms2 = set([w for w in cleaned2.split() if w in engine.vectorizer.vocabulary_])
    shared = list(terms1.intersection(terms2))
    
    return jsonify({
        "status": "success",
        "cosine_similarity": round(score, 4),
        "similarity_percentage": round(score * 100, 2),
        "shared_terms": shared,
        "doc1": {
            "text": text1,
            "cleaned": cleaned1,
            "language": lang1,
            "sentiment": sent1
        },
        "doc2": {
            "text": text2,
            "cleaned": cleaned2,
            "language": lang2,
            "sentiment": sent2
        }
    })

@app.route("/api/sentiment-analytics", methods=["GET"])
def get_sentiment_analytics():
    return jsonify({
        "status": "success",
        "sentiment_distribution": eda_data["dataset_summary"]["sentiment_distribution"],
        "translation_analysis": eda_data["translation_analysis"],
        "charts": {
            "sentiment_distribution": "/charts/sentiment_distribution.png",
            "word_length_distribution": "/charts/word_length_distribution.png",
            "top_tfidf_terms": "/charts/top_tfidf_terms.png",
            "model_comparison": "/charts/model_comparison.png"
        }
    })

@app.route("/api/models", methods=["GET"])
def get_models():
    return jsonify({
        "status": "success",
        "models": eval_data["models"],
        "selected_model": eval_data["selected_model"],
        "selection_rationale": eval_data["selection_rationale"],
        "surprising_predictions": eval_data["surprising_predictions"],
        "curated_errors": curated_errors,
        "split_summary": eval_data["split_summary"]
    })

@app.route("/api/predict", methods=["POST"])
def predict_sentiment():
    payload = request.get_json() or {}
    text = payload.get("text", "")
    explicit_lang = payload.get("language", None)
    
    if not text.strip():
        return jsonify({"status": "error", "message": "Text cannot be empty"}), 400
        
    result = engine.predict(text, explicit_lang=explicit_lang)
    return jsonify({
        "status": "success",
        "data": result
    })

@app.route("/api/dataset-sample", methods=["GET"])
def get_dataset_sample():
    lang = request.args.get("lang", "all")
    sentiment = request.args.get("sentiment", "all")
    limit = int(request.args.get("limit", 20))
    offset = int(request.args.get("offset", 0))
    
    filtered = df_clean
    if lang != "all":
        filtered = filtered[filtered['language'] == lang]
    if sentiment != "all":
        filtered = filtered[filtered['sentiment'] == sentiment]
        
    total_matches = len(filtered)
    subset = filtered.iloc[offset:offset+limit]
    
    records = []
    for idx, row in subset.iterrows():
        records.append({
            "id": int(idx),
            "language": row['language'],
            "review_text": row['review_text'],
            "cleaned_text": row['cleaned_text'],
            "sentiment": row['sentiment'],
            "stars": int(row['stars']),
            "word_count": int(row['word_count'])
        })
        
    return jsonify({
        "status": "success",
        "total": total_matches,
        "offset": offset,
        "limit": limit,
        "records": records
    })

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting OmniLingua Modern Dashboard Server on http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
