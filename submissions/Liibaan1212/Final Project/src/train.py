"""Train, compare, evaluate, and save the best SMS spam classifier."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from src.data_processing import load_and_clean

RANDOM_STATE = 42
TEST_SIZE = 0.20
Path("results").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)


def make_models(stop_words=None):
    # Keep negation words such as "not" by using sklearn's standard English
    # stop-word list only for the explicit preprocessing comparison below.
    return {
        "TF-IDF + Logistic Regression": Pipeline([
            ("vectorizer", TfidfVectorizer(
                ngram_range=(1, 2), min_df=2, max_features=20000,
                stop_words=stop_words, sublinear_tf=True)),
            ("classifier", LogisticRegression(
                max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE))
        ]),
        "TF-IDF + Multinomial Naive Bayes": Pipeline([
            ("vectorizer", TfidfVectorizer(
                ngram_range=(1, 2), min_df=2, max_features=20000,
                stop_words=stop_words)),
            ("classifier", MultinomialNB(alpha=0.5))
        ]),
        "Count + Linear SVM": Pipeline([
            ("vectorizer", CountVectorizer(
                ngram_range=(1, 2), min_df=2, max_features=20000,
                stop_words=stop_words, binary=True)),
            ("classifier", LinearSVC(class_weight="balanced", random_state=RANDOM_STATE))
        ])
    }


def score_model(name, model, X_test, y_test):
    pred = model.predict(X_test)
    return {
        "approach": name,
        "accuracy": accuracy_score(y_test, pred),
        "spam_precision": precision_score(y_test, pred, pos_label="spam", zero_division=0),
        "spam_recall": recall_score(y_test, pred, pos_label="spam", zero_division=0),
        "spam_f1": f1_score(y_test, pred, pos_label="spam", zero_division=0),
        "macro_f1": f1_score(y_test, pred, average="macro", zero_division=0),
        "predictions": pred
    }


def main():
    df = load_and_clean()
    X, y = df["text"], df["label"]

    # One fixed, stratified split is reused by every model and comparison.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train documents: {len(X_train)} | Test documents: {len(X_test)}")
    print("Vectorizers are fitted inside each Pipeline using training data only.")

    results = []
    fitted = {}
    for name, model in make_models().items():
        print(f"\\nTraining: {name}")
        model.fit(X_train, y_train)
        row = score_model(name, model, X_test, y_test)
        results.append({k: v for k, v in row.items() if k != "predictions"})
        fitted[name] = (model, row["predictions"])
        print(classification_report(y_test, row["predictions"], zero_division=0))

    comparison = pd.DataFrame(results).sort_values("spam_f1", ascending=False)
    comparison.to_csv("results/model_comparison.csv", index=False)
    print("\\n--- Model comparison ---")
    print(comparison.to_string(index=False))

    # Selection rule: highest spam-class F1, because missing spam is costly
    # and accuracy alone can hide poor minority-class detection.
    winner_name = comparison.iloc[0]["approach"]
    best_model, best_pred = fitted[winner_name]
    print(f"\\nSelected best model by spam F1: {winner_name}")

    report = classification_report(y_test, best_pred, output_dict=True, zero_division=0)
    with open("results/best_model_classification_report.json", "w") as f:
        json.dump(report, f, indent=2)

    cm = confusion_matrix(y_test, best_pred, labels=["ham", "spam"])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["ham", "spam"], yticklabels=["ham", "spam"])
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title(f"Confusion Matrix — {winner_name}")
    plt.tight_layout()
    plt.savefig("results/confusion_matrix.png", dpi=160)
    plt.close()

    error_frame = pd.DataFrame({
        "text": X_test.reset_index(drop=True),
        "true_label": y_test.reset_index(drop=True),
        "predicted_label": pd.Series(best_pred)
    })
    errors = error_frame[error_frame["true_label"] != error_frame["predicted_label"]]
    errors.head(50).to_csv("results/best_model_errors.csv", index=False)
    print("\\n--- First 10 errors (inspect at least 5 in your paper) ---")
    if errors.empty:
        print("No errors on this test split.")
    else:
        print(errors.head(10).to_string(index=False))

    # Preprocessing comparison: same split, same model, stopwords off vs on.
    # The default stopword list may remove negation; we explicitly preserve
    # common negators by filtering them out of the stopword set.
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    negations = {"no", "not", "nor", "never", "n't"}
    safe_stop_words = sorted(set(ENGLISH_STOP_WORDS) - negations)
    prep_rows = []
    for label, stops in [("No stopword removal", None),
                         ("Stopword removal (negations retained)", safe_stop_words)]:
        candidate = Pipeline([
            ("vectorizer", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                           max_features=20000, stop_words=stops)),
            ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced",
                                              random_state=RANDOM_STATE))
        ])
        candidate.fit(X_train, y_train)
        pred = candidate.predict(X_test)
        prep_rows.append({
            "preprocessing": label,
            "accuracy": accuracy_score(y_test, pred),
            "spam_precision": precision_score(y_test, pred, pos_label="spam", zero_division=0),
            "spam_recall": recall_score(y_test, pred, pos_label="spam", zero_division=0),
            "spam_f1": f1_score(y_test, pred, pos_label="spam", zero_division=0)
        })
    pd.DataFrame(prep_rows).to_csv("results/preprocessing_comparison.csv", index=False)
    print("\\n--- Preprocessing comparison ---")
    print(pd.DataFrame(prep_rows).to_string(index=False))

    # Save only the winner and its fitted vectorizer (inside the pipeline).
    joblib.dump({"model": best_model, "model_name": winner_name},
                "models/best_model.joblib")
    with open("results/experiment_summary.json", "w") as f:
        json.dump({
            "selection_rule": "Highest spam-class F1 on the held-out test set",
            "winner": winner_name,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "random_state": RANDOM_STATE,
            "test_size_fraction": TEST_SIZE,
            "comparison": results,
            "preprocessing_comparison": prep_rows
        }, f, indent=2)
    print("\\nSaved models/best_model.joblib and results/.")
    print("Run: python -m src.predict")


if __name__ == "__main__":
    main()
