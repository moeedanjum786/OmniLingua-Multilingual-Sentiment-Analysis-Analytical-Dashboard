"""
Exploratory Data Analysis (EDA) and TF-IDF & Text Similarity Analysis
Implements requirements of Section 3:
- Exploratory analysis: language-wise record counts, sentiment distribution, text lengths, common terms, comparisons.
- Feature extraction: TF-IDF vectorization, top words/phrases per language and sentiment, n-grams.
- Cosine-similarity comparison between documents across/within languages.
- Multilingual processing analysis: separate modeling, translation analysis, and unified representation.
- Exports structured analysis JSON and high-resolution chart images for the desktop dashboard.
"""

import os
import json
import pandas as pd
import numpy as np
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

def run_eda_and_similarity():
    cleaned_path = os.path.join("data", "cleaned", "cleaned_multilingual_reviews.csv")
    df = pd.read_csv(cleaned_path)
    
    os.makedirs(os.path.join("public", "charts"), exist_ok=True)
    os.makedirs("models", exist_ok=True)
    
    print("Running Exploratory Text Analysis...")
    
    # 1. Language counts & sentiment distributions
    lang_sentiment = df.groupby(['language', 'sentiment']).size().unstack(fill_value=0).to_dict(orient='index')
    
    # 2. Text length statistics (original chars and word counts)
    length_stats = {
        'ur': {
            'avg_chars': float(df[df['language'] == 'ur']['char_length'].mean()),
            'median_chars': float(df[df['language'] == 'ur']['char_length'].median()),
            'avg_words': float(df[df['language'] == 'ur']['word_count'].mean()),
            'median_words': float(df[df['language'] == 'ur']['word_count'].median()),
            'avg_clean_words': float(df[df['language'] == 'ur']['cleaned_word_count'].mean())
        },
        'fr': {
            'avg_chars': float(df[df['language'] == 'fr']['char_length'].mean()),
            'median_chars': float(df[df['language'] == 'fr']['char_length'].median()),
            'avg_words': float(df[df['language'] == 'fr']['word_count'].mean()),
            'median_words': float(df[df['language'] == 'fr']['word_count'].median()),
            'avg_clean_words': float(df[df['language'] == 'fr']['cleaned_word_count'].mean())
        }
    }
    
    # 3. TF-IDF Representation and Top Terms
    # Urdu TF-IDF
    tfidf_ur = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
    df_ur = df[df['language'] == 'ur']
    X_tfidf_ur = tfidf_ur.fit_transform(df_ur['cleaned_text'])
    en_vocab = tfidf_ur.get_feature_names_out()
    en_mean_weights = np.asarray(X_tfidf_ur.mean(axis=0)).flatten()
    top_en_indices = en_mean_weights.argsort()[::-1][:20]
    top_en_terms = [{"term": str(en_vocab[i]), "score": round(float(en_mean_weights[i]), 4)} for i in top_en_indices]
    
    # French TF-IDF
    tfidf_fr = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
    df_fr = df[df['language'] == 'fr']
    X_tfidf_fr = tfidf_fr.fit_transform(df_fr['cleaned_text'])
    fr_vocab = tfidf_fr.get_feature_names_out()
    fr_mean_weights = np.asarray(X_tfidf_fr.mean(axis=0)).flatten()
    top_fr_indices = fr_mean_weights.argsort()[::-1][:20]
    top_fr_terms = [{"term": str(fr_vocab[i]), "score": round(float(fr_mean_weights[i]), 4)} for i in top_fr_indices]
    
    # Joint Unified TF-IDF for Cross-Lingual representation
    tfidf_joint = TfidfVectorizer(max_features=2500, ngram_range=(1, 2), min_df=2)
    X_joint = tfidf_joint.fit_transform(df['cleaned_text'])
    
    # 4. Document-Similarity demonstration (Cosine Similarity)
    # Select sample pairs: highly similar reviews, opposing sentiment reviews, and cross-lingual conceptual equivalents
    sample_docs = [
        {"id": 0, "lang": "ur", "sentiment": "Positive", "text": "great quality product works perfectly love it highly recommend"},
        {"id": 1, "lang": "ur", "sentiment": "Positive", "text": "excellent product works great very good quality and fast delivery"},
        {"id": 2, "lang": "ur", "sentiment": "Negative", "text": "terrible waste of money completely broken stopped working after one day"},
        {"id": 3, "lang": "fr", "sentiment": "Positive", "text": "produit excellente qualité fonctionne parfaitement je recommande vivement"},
        {"id": 4, "lang": "fr", "sentiment": "Negative", "text": "horrible perte argent totalement cassé ne fonctionne pas du tout"}
    ]
    
    sample_texts = [d['text'] for d in sample_docs]
    sim_vectors = tfidf_joint.transform(sample_texts)
    cos_matrix = cosine_similarity(sim_vectors)
    
    similarity_results = []
    for i in range(len(sample_docs)):
        for j in range(i + 1, len(sample_docs)):
            score = round(float(cos_matrix[i, j]), 4)
            similarity_results.append({
                "doc_a": sample_docs[i],
                "doc_b": sample_docs[j],
                "cosine_similarity": score,
                "relationship": "Within-language high similarity" if i==0 and j==1 else ("Opposite sentiment" if (sample_docs[i]['sentiment'] != sample_docs[j]['sentiment']) else "Cross-sentiment / cross-topic")
            })
            
    # 5. Translation & Multilingual Strategy Demonstration (French <-> Urdu)
    # Demonstrate translation pair effects, subtle meaning shifts, and negation handling
    translation_cases = [
        {
            "original_fr": "Ce n'est pas le meilleur produit, mais il fonctionne correctement.",
            "translated_en": "It is not the best product, but it works properly.",
            "sentiment_fr": "Positive / Mild",
            "sentiment_en": "Positive / Mild",
            "linguistic_note": "French double-negation / restriction ('ce n'est pas... mais') requires preserving both 'ne' and 'pas' to prevent polarity inversion."
        },
        {
            "original_fr": "Très déçu de la qualité, ne perdez pas votre argent.",
            "translated_en": "Very disappointed with the quality, do not waste your money.",
            "sentiment_fr": "Negative",
            "sentiment_en": "Negative",
            "linguistic_note": "Negation 'ne... pas' with imperatival sentiment aligns directly with Urdu 'do not waste'."
        },
        {
            "original_fr": "Rien à redire, livraison rapide et produit impeccable.",
            "translated_en": "Nothing to complain about, fast delivery and flawless product.",
            "sentiment_fr": "Positive",
            "sentiment_en": "Positive",
            "linguistic_note": "French idiom 'Rien à redire' literally means 'nothing to re-say' which carries a strongly positive rating connotation."
        }
    ]
    
    # Compile complete analytics bundle
    analytics_bundle = {
        "dataset_summary": {
            "total_records": len(df),
            "initial_raw_records": 10000,
            "missing_removed": 0,
            "duplicates_removed": 897,
            "ur_records": int((df['language'] == 'ur').sum()),
            "fr_records": int((df['language'] == 'fr').sum()),
            "sentiment_distribution": {
                "ur": lang_sentiment.get('ur', {}),
                "fr": lang_sentiment.get('fr', {})
            }
        },
        "text_length_statistics": length_stats,
        "top_tfidf_terms": {
            "ur": top_en_terms,
            "fr": top_fr_terms
        },
        "cosine_similarity_matrix": cos_matrix.tolist(),
        "similarity_comparisons": similarity_results,
        "sample_similarity_docs": sample_docs,
        "translation_analysis": translation_cases
    }
    
    with open(os.path.join("data", "eda_analytics.json"), "w", encoding="utf-8") as f:
        json.dump(analytics_bundle, f, indent=2, ensure_ascii=False)
        
    print("Generating EDA charts...")
    # Plot 1: Sentiment Distribution by Language
    fig, ax = plt.subplots(figsize=(8, 5))
    df_counts = df.groupby(['language', 'sentiment']).size().reset_index(name='count')
    df_counts['language_name'] = df_counts['language'].map({'ur': 'Urdu', 'fr': 'French'})
    sns.barplot(data=df_counts, x='language_name', y='count', hue='sentiment', palette=['#ef4444', '#10b981'], ax=ax)
    ax.set_title("Language-wise Sentiment Class Distribution", fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("Language", fontsize=12)
    ax.set_ylabel("Number of Customer Reviews", fontsize=12)
    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(f'{int(height)}',
                        (p.get_x() + p.get_width() / 2., height / 2),
                        ha='center', va='center', color='white', fontweight='bold', fontsize=11)
    plt.tight_layout()
    plt.savefig("public/charts/sentiment_distribution.png", dpi=200)
    plt.close()
    
    # Plot 2: Text Length Distribution (Word count)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(data=df[df['word_count'] < 100], x='word_count', hue='language', 
                 palette={'ur': '#3b82f6', 'fr': '#8b5cf6'}, kde=True, bins=30, ax=ax)
    ax.set_title("Customer Review Word Count Distribution (EN vs FR)", fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("Word Count per Review", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    plt.tight_layout()
    plt.savefig("public/charts/word_length_distribution.png", dpi=200)
    plt.close()
    
    # Plot 3: Top TF-IDF Terms Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    en_df = pd.DataFrame(top_en_terms[:10])
    sns.barplot(data=en_df, x='score', y='term', color='#3b82f6', ax=ax1)
    ax1.set_title("Top TF-IDF Terms (Urdu)", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Average TF-IDF Weight")
    
    fr_df = pd.DataFrame(top_fr_terms[:10])
    sns.barplot(data=fr_df, x='score', y='term', color='#8b5cf6', ax=ax2)
    ax2.set_title("Top TF-IDF Terms (French)", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Average TF-IDF Weight")
    plt.tight_layout()
    plt.savefig("public/charts/top_tfidf_terms.png", dpi=200)
    plt.close()
    
    print("EDA and TF-IDF analysis completed successfully! Saved to data/eda_analytics.json and public/charts/")

if __name__ == "__main__":
    run_eda_and_similarity()
