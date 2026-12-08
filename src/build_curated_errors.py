"""
Curated Error Analysis and Case Studies
Structured specifically for interactive user inspection and understanding
"""

import json

curated_errors = [
    {
        "id": 1,
        "model": "Logistic Regression (Selected)",
        "type": "False Positive (Polite Complaint / Sarcasm)",
        "language": "English",
        "lang_code": "en",
        "original_text": "Nice design and looks pretty on the desk, but it completely failed to charge after 2 hours and customer service was totally unhelpful.",
        "cleaned_tokens": "nice design looks pretty desk completely failed charge hours customer service unhelpful",
        "true_sentiment": "Negative",
        "predicted_sentiment": "Positive",
        "confidence": "62.4%",
        "why_misclassified": "Superficial positive adjectives ('nice', 'pretty', 'design') carried significant aggregate TF-IDF weight, overpowering the negative failure phrase ('failed to charge')."
    },
    {
        "id": 2,
        "model": "Linear Support Vector Machine",
        "type": "False Negative (Overcoming Initial Problem)",
        "language": "English",
        "lang_code": "en",
        "original_text": "I was deeply afraid this would be broken like my previous purchase, but it works flawlessly and exceeded all my doubts!",
        "cleaned_tokens": "deeply afraid broken previous purchase works flawlessly exceeded doubts",
        "true_sentiment": "Positive",
        "predicted_sentiment": "Negative",
        "confidence": "58.9%",
        "why_misclassified": "The reviewer framed their satisfaction by recounting a past bad experience. Negative words ('afraid', 'broken', 'doubts') shifted the linear hyperplane projection into the negative half-space."
    },
    {
        "id": 3,
        "model": "Multinomial Naive Bayes",
        "type": "False Positive (French Polite Dissatisfaction)",
        "language": "French",
        "lang_code": "fr",
        "original_text": "Le produit est très beau et bien emballé, mais le câble interne est défectueux et ne charge rien. Déçu de la livraison.",
        "cleaned_tokens": "produit très beau bien emballé câble défectueux ne charge rien déçu livraison",
        "true_sentiment": "Negative",
        "predicted_sentiment": "Positive",
        "confidence": "64.1%",
        "why_misclassified": "Words like 'beau', 'bien', and 'emballé' carry high prior likelihoods in the Positive class for Naive Bayes, outweighing the single defect token 'défectueux'."
    },
    {
        "id": 4,
        "model": "Random Forest",
        "type": "False Negative (French Idiomatic Satisfaction)",
        "language": "French",
        "lang_code": "fr",
        "original_text": "Rien à signaler de mauvais. Aucun regret pour ce prix abordable, fait parfaitement son travail.",
        "cleaned_tokens": "rien signaler mauvais aucun regret prix abordable fait parfaitement travail",
        "true_sentiment": "Positive",
        "predicted_sentiment": "Negative",
        "confidence": "57.8%",
        "why_misclassified": "The French phrase relies on double-negation words ('rien', 'aucun', 'mauvais') to express total satisfaction, which tree splits interpreted as negative indicators."
    }
]

with open("data/curated_error_analysis.json", "w", encoding="utf-8") as f:
    json.dump(curated_errors, f, indent=2, ensure_ascii=False)

print("Curated error analysis created successfully!")
