"""
Data Preprocessing and Cleaning Module
Implements all requirements of Section 3:
- Data cleaning: identify and address missing text, duplicate records, irrelevant entries,
  inconsistent encoding, links, punctuation and noise.
- Meaningful negation preservation (e.g., "not good", "ne pas aimer", "jamais")
- Accounting for language-specific words, accents, contractions (e.g. j'ai, l'article, n'est, don't, won't)
- Tokenization, cleaning, and text normalization.
"""

import os
import re
import html
import unicodedata
import pandas as pd
import numpy as np

# French negation words & essential polarity carriers
FRENCH_NEGATIONS = {
    "pas", "ne", "n", "jamais", "rien", "personne", "aucun", "aucune", "plus", 
    "guere", "point", "ni", "sans"
}

# English negation words & contractions
ENGLISH_NEGATIONS = {
    "not", "no", "never", "none", "neither", "nor", "hardly", "barely", "scarcely",
    "cannot", "without"
}

EN_CONTRACTIONS = {
    r"won\'t": "will not",
    r"can\'t": "cannot",
    r"n\'t": " not",
    r"\'re": " are",
    r"\'s": " is",
    r"\'d": " would",
    r"\'ll": " will",
    r"\'t": " not",
    r"\'ve": " have",
    r"\'m": " am"
}

FR_ELISIONS = {
    r"\bc\'est\b": "ce est",
    r"\bj\'ai\b": "je ai",
    r"\bd\'un\b": "de un",
    r"\bd\'une\b": "de une",
    r"\bn\'est\b": "ne est",
    r"\bn\'a\b": "ne a",
    r"\bl\'": "le ",
    r"\bd\'": "de ",
    r"\bj\'": "je ",
    r"\bm\'": "me ",
    r"\bt\'": "te ",
    r"\bs\'": "se ",
    r"\bqu\'": "que "
}

# Urdu negation words & essential polarity carriers
URDU_NEGATIONS = {
    "نہیں", "مت", "کبھی", "بغیر", "کوئی", "نہ", "نا", "ہرگز"
}

DEFAULT_UR_STOPWORDS = {
    "کا", "کی", "کے", "کو", "سے", "میں", "پر", "ہے", "ہیں", "تھا", "تھی", "تھے",
    "ہو", "ہوا", "ہوئی", "ہوئے", "اور", "یا", "یہ", "وہ", "اس", "ان", "جو", "کہ",
    "بھی", "ہی", "تو", "ایک", "کر", "رہا", "رہی", "رہے", "گیا", "گئی", "گئے",
    "تک", "لیے", "لئے", "ساتھ", "بعد", "پہلے", "جب", "تب", "اب", "اپنا", "اپنی", "اپنے"
}

# Standard stop words without negations
DEFAULT_EN_STOPWORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've",
    "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his',
    'himself', 'she', "she's", 'her', 'hers', 'herself', 'it', "it's", 'its', 'itself',
    'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom',
    'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be',
    'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a',
    'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of', 'at',
    'by', 'for', 'with', 'about', 'against', 'between', 'into', 'through', 'during',
    'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on',
    'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when',
    'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other',
    'some', 'such', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'just', 'now'
}

DEFAULT_FR_STOPWORDS = {
    'au', 'aux', 'avec', 'ce', 'ces', 'dans', 'de', 'des', 'du', 'elle', 'en', 'et', 'eux',
    'il', 'ils', 'je', 'la', 'le', 'leur', 'lui', 'ma', 'mais', 'me', 'même', 'mes', 'moi',
    'mon', 'nos', 'notre', 'nous', 'on', 'ou', 'par', 'pour', 'qu', 'que', 'qui', 'sa', 'se',
    'ses', 'son', 'sur', 'ta', 'te', 'tes', 'toi', 'ton', 'tu', 'un', 'une', 'vos', 'votre',
    'vous', 'c', 'd', 'j', 'l', 'm', 't', 'y', 'été', 'étée', 'étées', 'étés', 'étant', 'suis',
    'es', 'est', 'sommes', 'êtes', 'sont', 'serai', 'seras', 'sera', 'serons', 'serez', 'seront',
    'ai', 'as', 'avons', 'avez', 'ont', 'aurai', 'auras', 'aura', 'aurons', 'aurez', 'auront'
}

def clean_text(text, language='en', preserve_negations=True):
    if not isinstance(text, str) or not text.strip():
        return ""
    
    # 1. Decode HTML entities and strip URLs/HTML tags
    text = html.unescape(text)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    text = re.sub(r'[\r\n\t]+', ' ', text)
    
    # 2. Lowercase
    text = text.lower()
    
    # 3. Handle contractions and elisions
    if language == 'en':
        for pattern, replacement in EN_CONTRACTIONS.items():
            text = re.sub(pattern, replacement, text)
    elif language == 'fr':
        for pattern, replacement in FR_ELISIONS.items():
            text = re.sub(pattern, replacement, text)
            
    # 4. Remove special symbols and digits while keeping Urdu script or French accents
    if language == 'ur':
        # Keep Urdu/Arabic Unicode script and basic latin chars
        text = re.sub(r'[^\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFFa-z\s]', ' ', text)
    elif language == 'en':
        text = re.sub(r'[^a-z\s]', ' ', text)
    else:
        # Keep accented french letters and latin chars
        text = re.sub(r'[^a-zàâäéèêëîïôöùûüçœæ\s]', ' ', text)
        
    # 5. Tokenize and filter stop words while strictly preserving negations
    tokens = text.split()
    cleaned_tokens = []
    
    if language == 'ur':
        stopwords = DEFAULT_UR_STOPWORDS
        negations = URDU_NEGATIONS
    elif language == 'en':
        stopwords = DEFAULT_EN_STOPWORDS
        negations = ENGLISH_NEGATIONS
    else:
        stopwords = DEFAULT_FR_STOPWORDS
        negations = FRENCH_NEGATIONS
    
    for tok in tokens:
        if len(tok) <= 1 and tok not in negations:
            continue
        if preserve_negations and tok in negations:
            cleaned_tokens.append(tok)
        elif tok not in stopwords:
            cleaned_tokens.append(tok)
            
    return ' '.join(cleaned_tokens)

def preprocess_multilingual_dataset():
    raw_path = os.path.join("data", "raw", "raw_multilingual_reviews.csv")
    cleaned_path = os.path.join("data", "cleaned", "cleaned_multilingual_reviews.csv")
    os.makedirs(os.path.join("data", "cleaned"), exist_ok=True)
    
    print("Reading raw dataset...")
    df = pd.read_csv(raw_path)
    initial_count = len(df)
    
    # 1. Missing text check
    df = df.dropna(subset=['review_text'])
    missing_removed = initial_count - len(df)
    
    # 2. Duplicate removal
    before_dup = len(df)
    df = df.drop_duplicates(subset=['review_text', 'language'])
    dup_removed = before_dup - len(df)
    
    # 3. Apply cleaning per language
    print("Applying text normalization, negation preservation, and token cleaning...")
    cleaned_texts = []
    for idx, row in df.iterrows():
        cleaned = clean_text(row['review_text'], language=row['language'])
        cleaned_texts.append(cleaned)
        
    df['cleaned_text'] = cleaned_texts
    
    # Filter empty texts after cleaning
    df = df[df['cleaned_text'].str.strip().str.len() > 3]
    
    # Compute metadata metrics
    df['char_length'] = df['review_text'].str.len()
    df['word_count'] = df['review_text'].apply(lambda x: len(str(x).split()))
    df['cleaned_word_count'] = df['cleaned_text'].apply(lambda x: len(str(x).split()))
    
    df.to_csv(cleaned_path, index=False, encoding='utf-8')
    print(f"\n--- DATA CLEANING SUMMARY ---")
    print(f"Initial raw records: {initial_count}")
    print(f"Missing records removed: {missing_removed}")
    print(f"Duplicate records removed: {dup_removed}")
    print(f"Final clean records: {len(df)}")
    print("\nRecords per language & sentiment:")
    print(df.groupby(['language', 'sentiment']).size())
    print(f"\nCleaned dataset saved successfully to: {cleaned_path}")
    return df

if __name__ == "__main__":
    preprocess_multilingual_dataset()
