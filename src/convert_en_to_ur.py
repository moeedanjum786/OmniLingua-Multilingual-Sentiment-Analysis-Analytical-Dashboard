"""
Convert English (en) reviews in data/raw/raw_multilingual_reviews.csv to Urdu (ur)
while preserving all French (fr) reviews, star ratings, and sentiment labels.
"""

import os
import time
import shutil
import requests
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

RAW_CSV = os.path.join("data", "raw", "raw_multilingual_reviews.csv")
BACKUP_CSV = os.path.join("data", "raw", "raw_en_fr_backup.csv")

def translate_en_to_ur(idx, text):
    if not isinstance(text, str) or not text.strip():
        return idx, ""
    url = "https://translate.googleapis.com/translate_a/single"
    # Truncate very long reviews to 1500 chars for fast reliable translation
    q = text[:1500]
    for attempt in range(3):
        try:
            r = requests.get(
                url,
                params={"client": "gtx", "sl": "en", "tl": "ur", "dt": "t", "q": q},
                timeout=12,
            )
            if r.status_code == 200:
                data = r.json()
                translated = "".join(seg[0] for seg in data[0] if seg and seg[0])
                if translated.strip():
                    return idx, translated.strip()
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return idx, text  # fallback if all retries fail

def main():
    if not os.path.exists(BACKUP_CSV):
        shutil.copy2(RAW_CSV, BACKUP_CSV)
        print(f"Backed up original raw dataset to {BACKUP_CSV}")

    df = pd.read_csv(RAW_CSV)
    en_mask = df["language"] == "en"
    en_indices = df[en_mask].index.tolist()
    print(f"Found {len(en_indices)} English reviews to convert to Urdu (ur)...")

    done = 0
    with ThreadPoolExecutor(max_workers=24) as executor:
        futures = {
            executor.submit(translate_en_to_ur, idx, df.at[idx, "review_text"]): idx
            for idx in en_indices
        }
        for fut in as_completed(futures):
            idx, ur_text = fut.result()
            df.at[idx, "review_text"] = ur_text
            df.at[idx, "language"] = "ur"
            done += 1
            if done % 500 == 0 or done == len(en_indices):
                print(f"  Translated {done}/{len(en_indices)} reviews...")

    df.to_csv(RAW_CSV, index=False, encoding="utf-8")
    print(f"Saved Urdu + French raw dataset to {RAW_CSV}")
    print(df["language"].value_counts().to_dict())

if __name__ == "__main__":
    main()
