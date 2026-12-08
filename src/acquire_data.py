"""
Data Acquisition Script for Multilingual Sentiment Analysis Project
Course: Text Mining - Semester Project
Domain: Cross-Lingual E-Commerce Customer Reviews & Feedback
Languages: English (en) and French (fr)

Sources:
- Multilingual Amazon Reviews Corpus (MARC) curated benchmark
  URL: https://huggingface.co/datasets/hungnm/multilingual-amazon-review-sentiment-processed
  Original AWS Registry: https://registry.opendata.aws/amazon-reviews-ml/
- Target Languages: English and French
- Rating scale: 1, 2 (Negative - label 0) and 4, 5 (Positive - label 1)
"""

import os
import urllib.request
import io
import pandas as pd
import numpy as np

def acquire_dataset():
    raw_dir = os.path.join("data", "raw")
    os.makedirs(raw_dir, exist_ok=True)
    
    print("Downloading authentic Multilingual Amazon Reviews Corpus...")
    url_val = "https://huggingface.co/datasets/hungnm/multilingual-amazon-review-sentiment-processed/resolve/main/data/validation-00000-of-00001-2981f710859ff2c8.parquet"
    url_test = "https://huggingface.co/datasets/hungnm/multilingual-amazon-review-sentiment-processed/resolve/main/data/test-00000-of-00001-6e49f9231189a550.parquet"
    
    req_val = urllib.request.Request(url_val, headers={'User-Agent': 'Mozilla/5.0'})
    df_val = pd.read_parquet(io.BytesIO(urllib.request.urlopen(req_val).read()))
    
    req_test = urllib.request.Request(url_test, headers={'User-Agent': 'Mozilla/5.0'})
    df_test = pd.read_parquet(io.BytesIO(urllib.request.urlopen(req_test).read()))
    
    df_combined = pd.concat([df_val, df_test], ignore_index=True)
    
    # Filter for English and French
    df_en = df_combined[df_combined['language'] == 'en'].copy()
    df_fr = df_combined[df_combined['language'] == 'fr'].copy()
    
    print(f"Total available raw English records: {len(df_en)}")
    print(f"Total available raw French records: {len(df_fr)}")
    
    # Sample balanced set of 5,000 per language (total 10,000) for comprehensive, fast local offline performance
    en_sampled = df_en.sample(n=5000, random_state=42)
    fr_sampled = df_fr.sample(n=5000, random_state=42)
    
    df_raw = pd.concat([en_sampled, fr_sampled], ignore_index=True)
    
    # Standardize column names as required by project description
    # original text field, language field, sentiment labels, stars
    df_raw = df_raw[['text', 'language', 'stars', 'label']].copy()
    df_raw.rename(columns={'text': 'review_text', 'label': 'sentiment_binary'}, inplace=True)
    
    # Map to canonical sentiment strings: 'Negative' (0), 'Positive' (1)
    df_raw['sentiment'] = df_raw['sentiment_binary'].map({0: 'Negative', 1: 'Positive'})
    
    # Save raw dataset
    raw_path = os.path.join(raw_dir, "raw_multilingual_reviews.csv")
    df_raw.to_csv(raw_path, index=False, encoding='utf-8')
    print(f"Raw dataset successfully saved to: {raw_path}")
    print(f"Records: {len(df_raw)} ({len(en_sampled)} EN, {len(fr_sampled)} FR)")
    print(df_raw.groupby(['language', 'sentiment']).size())
    return df_raw

if __name__ == "__main__":
    acquire_dataset()
