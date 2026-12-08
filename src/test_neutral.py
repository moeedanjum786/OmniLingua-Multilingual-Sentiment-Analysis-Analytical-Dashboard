import sys
sys.path.insert(0, '.')
import os, json, joblib, pandas as pd, numpy as np

from src.inference import MultilingualSentimentEngine

engine = MultilingualSentimentEngine()

test_statements = [
    "the product was just ok",
    "it is okay, nothing special",
    "average quality, does the job but nothing extraordinary",
    "it is acceptable but neither good nor bad",
    "le produit est correct sans plus",
    "moyen, ni bon ni mauvais",
    "c est passable, rien d exceptionnel"
]

print("Current predictions on lukewarm / neutral sentences:")
for s in test_statements:
    r = engine.predict(s)
    print(f"\nText: \"{s}\"")
    print(f"Consensus: {r['consensus_sentiment']}")
    for m, p in r['predictions'].items():
        print(f"  {m}: {p['sentiment']} (conf: {p['confidence']}%)")
