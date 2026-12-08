# OmniLingua - Multilingual Sentiment Analysis & Analytical Dashboard
**Text Mining Semester Project** | Languages: **English (EN)** & **French (FR)**

---

## 📌 Project Overview
This project is an end-to-end multilingual text analytics and sentiment classification system built for cross-lingual e-commerce customer feedback. It features:
- **Authentic Dataset**: 9,014 cleaned reviews from the Multilingual Amazon Reviews Corpus (MARC), balanced across English and French.
- **NLP Pipeline**: Negation-preserving text sanitization, elision & contraction normalization, TF-IDF vectorization (1-2 ngrams), and cosine document similarity.
- **Four Trained ML Models**:
  1. **Multinomial Naive Bayes** (Test Acc: 79.45%, Macro F1: 79.42%)
  2. **Logistic Regression** (Test Acc: 80.27%, Macro F1: 80.22% - *Selected Optimal Model*)
  3. **Linear Support Vector Machine** (Test Acc: 80.04%, Macro F1: 80.00%)
  4. **Random Forest Classifier** (Test Acc: 77.61%, Macro F1: 77.50%)
- **Offline Desktop Analytical Dashboard**: A modern, interactive dark-themed UI that works **100% offline without internet connection** during presentations and viva defenses.
- **Formal Project Report (PDF)**: Complete PDF documentation adhering strictly to the rubric cover sheet and sections 1-8.

---

## 🚀 How to Run the Offline Desktop Application

### Option A: One-Click Run (Windows Batch File)
Double click on:
```cmd
run_app.bat
```

### Option B: From Command Prompt / PowerShell
Run the Python launcher directly:
```powershell
"C:\Users\moeed\AppData\Local\Programs\Python311Embed\python.exe" launch_app.py
```
This will launch the desktop window and provide a local URL: `http://127.0.0.1:5000`.

---

## 📂 Project Directory Structure
```text
Text Mining fp/
├── data/
│   ├── raw/
│   │   └── raw_multilingual_reviews.csv      # Raw acquired dataset (10,000 records)
│   ├── cleaned/
│   │   └── cleaned_multilingual_reviews.csv  # Cleaned, deduplicated dataset (9,014 records)
│   ├── test_split.csv                        # Held-out unseen test split (1,353 records)
│   ├── eda_analytics.json                    # TF-IDF, vocabulary, similarities, length metrics
│   └── model_evaluation_results.json        # 4-model evaluation metrics & error analysis
├── models/
│   ├── tfidf_vectorizer.joblib               # Zero-leakage fitted TF-IDF vectorizer
│   ├── multinomial_naive_bayes.joblib        # Model 1 artifact
│   ├── logistic_regression.joblib            # Model 2 artifact (Selected Model)
│   ├── linear_support_vector_machine.joblib  # Model 3 artifact
│   └── random_forest.joblib                  # Model 4 artifact
├── public/
│   ├── index.html                            # Modern dashboard frontend
│   ├── tailwind.js                           # Offline CSS styling
│   ├── chart.min.js                          # Offline Chart.js engine
│   ├── font-awesome.min.css                  # Offline vector icons
│   ├── charts/                               # High-res confusion matrices & comparative charts
│   └── reports/                              # Downloadable PDF report in dashboard
├── reports/
│   └── Text_Mining_Project_Report.pdf        # Formal Project Report PDF (with Cover Sheet)
├── src/
│   ├── acquire_data.py                       # Data collection & documentation script
│   ├── preprocess.py                         # Text cleaning & negation preservation pipeline
│   ├── eda_and_similarity.py                 # EDA, TF-IDF salient terms & cosine similarity
│   ├── train_and_evaluate.py                 # 4-model training, zero-leakage evaluation & metrics
│   ├── inference.py                          # Live multi-model prediction engine with confidence scores
│   ├── server.py                             # Local Flask REST API server for offline dashboard
│   └── generate_report.py                    # ReportLab PDF report generation
├── launch_app.py                             # Desktop application launcher (pywebview / browser)
├── run_app.bat                               # Windows 1-click launcher script
├── Text_Mining_Semester_Project.pdf          # Course Project Guidelines PDF
└── README.md                                 # Complete documentation
```

---

## 🎯 Verification & Model Testing
To test the inference engine in the console across all 4 models:
```powershell
"C:\Users\moeed\AppData\Local\Programs\Python311Embed\python.exe" src/inference.py
```
Outputs:
- Detected Language (English / French)
- Consensus Sentiment (e.g. 4/4 agree)
- Individual predictions and confidence percentages for:
  - Multinomial Naive Bayes
  - Logistic Regression
  - Linear SVM
  - Random Forest
