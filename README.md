# DJIA Stock Market Sentiment Analysis & Movement Prediction

An end-to-end Natural Language Processing (NLP) and Machine Learning pipeline that predicts daily Dow Jones Industrial Average (DJIA) stock market movements (`Up` vs. `Down / Same`) from top daily news headlines, complete with an interactive **Gradio presentation dashboard** for live inference, feature explainability, model benchmarking, and batch CSV evaluation.

---

## Overview

Financial markets react rapidly to global macroeconomic, geopolitical, and corporate news. This project treats daily market direction forecasting as a binary text classification task:

- **Input:** Top 25 daily world and financial news headlines (`Top1` through `Top25`) aggregated per trading day.
- **Target (`Label`):**
  - `1` — DJIA Adjusted Close price rose (`Up`) compared to the previous trading day.
  - `0` — DJIA Adjusted Close price stayed the same or fell (`Down / Same`).
- **Interface:** An interactive, minimalistic **Gradio web dashboard** launched directly from the notebook for live headline testing, bigram feature attribution, model comparison, and batch CSV scoring.

---

## Dataset & Split

- **File:** `Stock Headlines.csv` (loaded with fallback encoding support for `cp1252` / `ISO-8859-1` alongside `utf-8`).
- **Scale:** `4,101` trading days across `27` columns (`Date`, `Label`, and `Top1`–`Top25`).
- **Train / Test Split:** Chronological split preventing data leakage across future dates:
  - **Training Set:** `3,972` trading days (historical period prior to `2015-01-01`).
  - **Testing Set:** `378` held-out trading days (`2015-01-01` onward).

---

## NLP & Machine Learning Pipeline

1. **Text Cleaning & Normalization:**
   - Concatenates all 25 daily headlines (`Top1`–`Top25`) per trading day into a single document.
   - Strips non-alphabetic characters (`[^a-zA-Z]`) and converts all tokens to lowercase.
2. **Stopword Filtering & Stemming:**
   - Removes English stopwords using `nltk.corpus.stopwords`.
   - Applies `PorterStemmer` (with `functools.lru_cache` memoization for fast corpus generation across thousands of documents).
3. **Feature Engineering (`CountVectorizer`):**
   - Extracts bigram Bag-of-Words representations using `CountVectorizer(max_features=10000, ngram_range=(2, 2))`.
4. **Supervised Classification:**
   - **Logistic Regression** (`LogisticRegression`)
   - **Multinomial Naive Bayes** (`MultinomialNB`)
   - **Random Forest Classifier** (`RandomForestClassifier`)

---

## Model Benchmark Results

Evaluated on the held-out test set (`378` trading days):

| Classifier | Accuracy | Precision | Recall | Behavioral Profile |
| :--- | :---: | :---: | :---: | :--- |
| **Logistic Regression** | **85.98%** | **0.87** | **0.85** | Best overall linear separator and highest accuracy across sparse bigram features |
| **Multinomial Naive Bayes** | **82.80%** | **0.84** | **0.81** | Fast, well-balanced probabilistic baseline across precision and recall |
| **Random Forest** | **76.72%** | **0.70** | **0.95** | High-recall (`0.95`) bullish-leaning detector that captures nearly all upward days |

---

## Interactive Presentation Dashboard (Gradio)

The final cell of `Stock Sentiment Analysis.ipynb` launches a light, minimalistic Gradio web application (`http://127.0.0.1:7860`) featuring three tabs:

1. **Predict (Live Inference & Explainability):**
   - Test custom news headlines or load random samples from the test set.
   - Switch between **Logistic Regression**, **Multinomial Naive Bayes**, and **Random Forest** in real time.
   - View class probability distributions, a **3-model consensus table**, a **matched bigram weight bar chart**, and a step-by-step NLP pipeline trace explaining why the prediction was made.
2. **Results & Graphs:**
   - Displays the live evaluation metrics table alongside comparative bar charts for Accuracy, Precision, Recall, and F1-Score.
3. **Batch CSV Evaluation:**
   - Upload any custom `.csv` file (supporting `Top1`–`Top25` columns or single-column headlines, handling `utf-8` and `cp1252` encodings) to generate row-by-row predictions and automatic accuracy if a `Label` column is present.

---

## Project Structure

```text
NLP-Project/
├── Stock Sentiment Analysis.ipynb   # Complete NLP pipeline, model training, evaluation & Gradio UI
├── Stock Headlines.csv              # Daily DJIA labels and Top 25 news headlines dataset
└── README.md                        # Project documentation

```

---

## Setup & Installation

### 1. Clone the Repository

```bash
git clone [https://github.com/LelouchelawlietLIEBERT/NLP-Project.git](https://github.com/LelouchelawlietLIEBERT/NLP-Project.git)
cd NLP-Project

```

### 2. Install Dependencies

```bash
pip install numpy pandas scikit-learn nltk matplotlib gradio jupyterlab

```

### 3. Download NLTK Stopwords (First Run)

```python
import nltk
nltk.download("stopwords")

```

### 4. Run the Notebook & Launch the Dashboard

1. Open `Stock Sentiment Analysis.ipynb` in JupyterLab or VS Code.
2. Run all cells sequentially from top to bottom.
3. The final cell launches the Gradio server locally and opens the dashboard automatically at `http://127.0.0.1:7860`.

---

## Tech Stack

* **Language:** Python 3
* **Data Processing:** Pandas, NumPy
* **NLP:** NLTK (`PorterStemmer`, `stopwords`), Regular Expressions (`re`)
* **Machine Learning:** Scikit-learn (`CountVectorizer`, `LogisticRegression`, `MultinomialNB`, `RandomForestClassifier`)
* **Frontend & Visualization:** Gradio, Matplotlib

```

```
