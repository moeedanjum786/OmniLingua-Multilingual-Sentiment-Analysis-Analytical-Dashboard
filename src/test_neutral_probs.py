import sys
sys.path.insert(0, '.')
from src.preprocess import clean_text
import joblib

vec = joblib.load('models/tfidf_vectorizer.joblib')
lr = joblib.load('models/logistic_regression.joblib')
svm = joblib.load('models/linear_support_vector_machine.joblib')
nb = joblib.load('models/multinomial_naive_bayes.joblib')
rf = joblib.load('models/random_forest.joblib')

neutral_phrases = [
    "the product was just ok",
    "it is okay, nothing special",
    "average quality, does the job but nothing extraordinary",
    "it is acceptable but neither good nor bad",
    "le produit est correct sans plus",
    "moyen, ni bon ni mauvais",
    "c est passable, rien d exceptionnel",
    "just okay, works fine but feels cheap",
    "fair enough, neither satisfied nor unsatisfied"
]

print("Model probability analysis on borderline / neutral statements:")
for p in neutral_phrases:
    c = clean_text(p)
    X = vec.transform([c])
    
    lr_probs = lr.predict_proba(X)[0]
    svm_probs = svm.predict_proba(X)[0]
    nb_probs = nb.predict_proba(X)[0]
    rf_probs = rf.predict_proba(X)[0]
    
    print(f"\nText: \"{p}\"")
    print(f"  LR: Pos={lr_probs[1]:.2f}, Neg={lr_probs[0]:.2f} (diff={abs(lr_probs[1]-lr_probs[0]):.2f})")
    print(f"  SVM: Pos={svm_probs[1]:.2f}, Neg={svm_probs[0]:.2f} (diff={abs(svm_probs[1]-svm_probs[0]):.2f})")
    print(f"  NB: Pos={nb_probs[1]:.2f}, Neg={nb_probs[0]:.2f} (diff={abs(nb_probs[1]-nb_probs[0]):.2f})")
    print(f"  RF: Pos={rf_probs[1]:.2f}, Neg={rf_probs[0]:.2f} (diff={abs(rf_probs[1]-rf_probs[0]):.2f})")
