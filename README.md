# IMDB Sentiment Classifier with DistilBERT

A **BERT-based sentiment classification pipeline** fine-tuned on the IMDB movie reviews dataset. The project demonstrates **baseline modeling**, **preprocessing/tokenization**, **fine-tuning a transformer model**, and **deployment via Streamlit**.

---

## Table of Contents

* [Project Overview](#project-overview)
* [Baseline Model](#baseline-model)
* [Fine-Tuning DistilBERT](#fine-tuning-distilbert)
* [Results](#results)
* [Deployment](#deployment)
* [Usage](#usage)

---

## Project Overview

This project builds a sentiment classifier that predicts **positive** or **negative** sentiment from IMDB movie reviews. Key highlights:

* Implements a **baseline model** using **TF-IDF + Logistic Regression**.
* Fine-tunes **DistilBERT** for sequence classification.
* Evaluates model performance using **accuracy, precision, recall, and F1-score**.
* Deploys the model for real-time inference using **Streamlit**.

---

## Baseline Model

Before fine-tuning, a baseline model was trained:

* **Model:** Logistic Regression
* **Features:** TF-IDF vectors (max 5000 features)
* **Train size:** 5000 samples
* **Validation size:** 5000 samples

**Baseline Performance:**

| Metric    | Score  |
| --------- | ------ |
| Accuracy  | 0.8496 |
| Precision | 0.85   |
| Recall    | 0.85   |
| F1-score  | 0.85   |

**Classification Report:**

```
               precision    recall  f1-score   support

           0       0.86      0.83      0.85      2494
           1       0.84      0.87      0.85      2506

    accuracy                           0.85      5000
   macro avg       0.85      0.85      0.85      5000
weighted avg       0.85      0.85      0.85      5000
```

---

## Fine-Tuning DistilBERT

* **Tokenizer:** `DistilBertTokenizerFast`
* **Model:** `DistilBertForSequenceClassification` (num_labels=2)
* **Dataset:** IMDB, tokenized with `padding='max_length'` and `truncation=True`
* **Training parameters:**

  * Epochs: 2
  * Batch size: 16
  * Learning rate: 2e-5
  * Weight decay: 0.01
* **Evaluation metrics:** Accuracy, Precision, Recall, F1-score

**Evaluation Metrics (Fine-Tuned DistilBERT):**

| Metric    | Score |
| --------- | ----- |
| Accuracy  | 0.891 |
| Precision | 0.868 |
| Recall    | 0.923 |
| F1-score  | 0.895 |

---

## Baseline vs Fine-Tuned Model Comparison

| Model                 | Accuracy | Precision | Recall | F1-score |
| --------------------- | -------- | --------- | ------ | -------- |
| TF-IDF + Logistic Reg | 0.850    | 0.85      | 0.85   | 0.85     |
| DistilBERT Fine-Tuned | 0.891    | 0.868     | 0.923  | 0.895    |

> Fine-tuning DistilBERT improves accuracy by **~4%** over the baseline and significantly boosts recall and F1-score.

---

## Deployment

The fine-tuned model is deployed via **Streamlit**:

* Users can input a movie review.
* Model outputs **Positive** or **Negative** sentiment.
* Model files are saved locally in `distilbert_sentiment_model`.

**Sample Streamlit interface:**

```python
user_input = st.text_area("Enter a movie review:")
if st.button("Predict Sentiment"):
    # Output: Predicted Sentiment: Positive / Negative
```

---

## Usage

### Clone Repository

```bash
git clone <repo-url>
cd IMDB-Bert-Fine-Tuning
```

### Install Dependencies

```bash
pip install -r requirements.txt
# or manually
pip install torch transformers datasets scikit-learn streamlit
```

### Run Jupyter Notebook

```bash
jupyter notebook main.ipynb
```

### Run Streamlit App

```bash
streamlit run app.py
```
