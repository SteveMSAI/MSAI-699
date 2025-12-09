
import os
import sys

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# -----------------
# Basic configuration (same as Week6_Script1)
# -----------------

BASE_DIR = "."
EVENT_NAME = "canada_wildfires_2016"
EVENT_DIR = os.path.join(BASE_DIR, "events_set1", EVENT_NAME)

TRAIN_FILENAME = f"{EVENT_NAME}_train.tsv"
TEST_FILENAME = f"{EVENT_NAME}_test.tsv"

TRAIN_PATH = os.path.join(EVENT_DIR, TRAIN_FILENAME)
TEST_PATH = os.path.join(EVENT_DIR, TEST_FILENAME)

TEXT_COLUMN = "tweet_text"
LABEL_COLUMN = "class_label"

RANDOM_SEED = 42

# Tuned hyperparameters from Week 4
BEST_C = 1.0
BEST_CLASS_WEIGHT = "balanced"

# Output file for misclassified examples
MISCLASSIFIED_CSV = f"week6_misclassified_examples_best_{EVENT_NAME}.csv"


# -----------------
# Helper functions (copied from Week6_Script1)
# -----------------

def check_data_files_exist():
    """
    Make sure the expected train/test TSV files exist.
    Exit with an error message if not.
    """
    missing = []
    if not os.path.exists(TRAIN_PATH):
        missing.append(TRAIN_PATH)
    if not os.path.exists(TEST_PATH):
        missing.append(TEST_PATH)

    if missing:
        print("ERROR: missing data files:")
        for p in missing:
            print("  ", p)
        sys.exit(1)


def load_data(path, text_col=TEXT_COLUMN, label_col=LABEL_COLUMN):
    """
    Load a TSV file and return:
    - texts: list of tweet texts
    - labels: list of class labels (as strings)
    - df: the full pandas DataFrame (for any extra analysis later)
    """
    df = pd.read_csv(path, sep="\t")

    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(
            f"Expected columns '{text_col}' and '{label_col}' not both found in {path}."
        )

    texts = df[text_col].fillna("").astype(str).tolist()
    labels = df[label_col].astype(str).tolist()
    return texts, labels, df


def build_model(ngram_range=(1, 2), C=None, class_weight=None):
    """
    Build a TF–IDF + Logistic Regression pipeline.

    If C or class_weight are None, we leave them as sklearn defaults (baseline).
    """
    np.random.seed(RANDOM_SEED)

    logreg_kwargs = dict(
        max_iter=1000,
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )
    if C is not None:
        logreg_kwargs["C"] = C
    if class_weight is not None:
        logreg_kwargs["class_weight"] = class_weight

    model = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=ngram_range,
                    max_features=50000,
                    lowercase=True,
                ),
            ),
            ("logreg", LogisticRegression(**logreg_kwargs)),
        ]
    )
    return model


def build_best_model():
    """
    Tuned "best" model from Week 4:

    - TF–IDF with uni+bi-grams
    - LogisticRegression with:
        * C = BEST_C (1.0)
        * class_weight = BEST_CLASS_WEIGHT ("balanced")
    """
    return build_model(
        ngram_range=(1, 2),
        C=BEST_C,
        class_weight=BEST_CLASS_WEIGHT,
    )


# -----------------
# Main: error analysis
# -----------------

def main():
    print("Week 6 - Error Analysis (Best model)")
    print("Checking data files...")
    check_data_files_exist()
    print("Data files found.\n")

    # 1) Load data
    print("Loading training and test data...")
    X_train, y_train, df_train = load_data(TRAIN_PATH)
    X_test, y_test, df_test = load_data(TEST_PATH)
    print(f"Loaded {len(X_train)} training examples and {len(X_test)} test examples.\n")

    # 2) Build and train best model on full training data
    print("Building tuned 'Best' model...")
    best_model = build_best_model()
    print("Fitting Best model on full training data...")
    best_model.fit(X_train, y_train)

    # 3) Predict on test set
    print("Predicting on test set...")
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)
    classes = best_model.named_steps["logreg"].classes_

    # 4) Basic metrics (for sanity check)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    print(f"\nBest model - Test Accuracy: {acc:.4f}")
    print(f"Best model - Test Macro F1: {macro_f1:.4f}")

    # 5) Top-2 accuracy (soft reliability metric)
    correct_top1 = 0
    correct_top2 = 0

    for true, probs in zip(y_test, y_proba):
        top_indices = np.argsort(probs)[-2:]  # two largest indices
        top_labels = classes[top_indices]

        # top-1 is just the argmax
        top1_label = top_labels[-1]  # last in sorted order is highest prob
        if true == top1_label:
            correct_top1 += 1

        if true in top_labels:
            correct_top2 += 1

    top1_acc = correct_top1 / len(y_test)
    top2_acc = correct_top2 / len(y_test)

    print(f"\nTop-1 Accuracy (should match regular accuracy): {top1_acc:.4f}")
    print(f"Top-2 Accuracy: {top2_acc:.4f}")

    # 6) Collect misclassified examples
    print("\nCollecting misclassified examples...")
    mis_rows = []

    # Try to grab tweet_id if it exists in the test DataFrame
    has_tweet_id = "tweet_id" in df_test.columns

    for idx, (text, true, pred, probs) in enumerate(zip(X_test, y_test, y_pred, y_proba)):
        if true != pred:
            # indices of top-2 predicted classes (sorted highest to lowest)
            top2_idx = np.argsort(probs)[-2:][::-1]
            top2_labels = classes[top2_idx]
            top2_probs = probs[top2_idx]

            row = {
                "test_index": idx,
                "tweet_text": text,
                "true_label": true,
                "pred_label": pred,
                "top1_label": top2_labels[0],
                "top1_prob": float(top2_probs[0]),
                "top2_label": top2_labels[1],
                "top2_prob": float(top2_probs[1]),
            }

            if has_tweet_id:
                row["tweet_id"] = df_test.iloc[idx]["tweet_id"]

            mis_rows.append(row)

    df_mis = pd.DataFrame(mis_rows)
    df_mis.to_csv(MISCLASSIFIED_CSV, index=False)
    print(f"Saved {len(df_mis)} misclassified examples to {MISCLASSIFIED_CSV}")

    print("\nError analysis helper complete.")
    print("Use the CSV to look for patterns (e.g., specific classes that are confused,")
    print("ambiguous wording, very short tweets, multiple topics in one tweet, etc.)")


if __name__ == "__main__":
    main()
