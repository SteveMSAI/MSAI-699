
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
# Basic configuration (same as other Week 6 scripts)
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

# Outputs
RELIABILITY_CSV = f"week6_reliability_thresholds_best_{EVENT_NAME}.csv"
PREDICTIONS_CSV = f"week6_test_predictions_with_confidence_best_{EVENT_NAME}.csv"

# Thresholds to explore
THRESHOLDS = [0.5, 0.6, 0.7, 0.8]


# -----------------
# Helper functions (copied from earlier scripts)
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


def apply_confidence_threshold(y_true, y_pred_labels, y_proba, classes, threshold):
    """
    Apply a confidence threshold:

    - For each example, get max probability across classes.
    - If max_prob < threshold, prediction is marked as "REVIEW".
    - Otherwise, use the predicted label (y_pred_labels).

    Returns:
        kept_indices: indices where prediction is not REVIEW
        review_indices: indices sent to REVIEW
        kept_true: list of true labels for kept examples
        kept_pred: list of predicted labels for kept examples
    """
    kept_indices = []
    review_indices = []

    kept_true = []
    kept_pred = []

    for i, (true, pred, probs) in enumerate(zip(y_true, y_pred_labels, y_proba)):
        max_prob = np.max(probs)
        if max_prob < threshold:
            review_indices.append(i)
        else:
            kept_indices.append(i)
            kept_true.append(true)
            kept_pred.append(pred)

    return kept_indices, review_indices, kept_true, kept_pred


# -----------------
# Main: reliability experiment
# -----------------

def main():
    print("Week 6 - Reliability & Confidence Thresholding (Best model)")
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

    # 4) Baseline metrics (no thresholding)
    base_acc = accuracy_score(y_test, y_pred)
    base_macro_f1 = f1_score(y_test, y_pred, average="macro")
    print(f"\nBaseline (no threshold) - Test Accuracy: {base_acc:.4f}")
    print(f"Baseline (no threshold) - Test Macro F1: {base_macro_f1:.4f}")

    # 5) Build per-example predictions table with confidence scores
    print("\nBuilding per-example predictions table with confidence scores...")
    max_probs = np.max(y_proba, axis=1)
    pred_rows = []

    has_tweet_id = "tweet_id" in df_test.columns

    for i, (text, true, pred, max_p) in enumerate(zip(X_test, y_test, y_pred, max_probs)):
        row = {
            "test_index": i,
            "tweet_text": text,
            "true_label": true,
            "pred_label": pred,
            "max_prob": float(max_p),
        }
        if has_tweet_id:
            row["tweet_id"] = df_test.iloc[i]["tweet_id"]
        pred_rows.append(row)

    df_preds = pd.DataFrame(pred_rows)
    df_preds.to_csv(PREDICTIONS_CSV, index=False)
    print(f"Saved per-example predictions with confidence to {PREDICTIONS_CSV}")

    # 6) Reliability summary for multiple thresholds
    print("\nEvaluating reliability under different confidence thresholds...")
    rows = []
    n_total = len(y_test)

    for thresh in THRESHOLDS:
        print(f"\nThreshold = {thresh:.2f}")
        kept_idx, review_idx, kept_true, kept_pred = apply_confidence_threshold(
            y_true=y_test,
            y_pred_labels=y_pred,
            y_proba=y_proba,
            classes=classes,
            threshold=thresh,
        )

        n_kept = len(kept_idx)
        n_review = len(review_idx)

        coverage = n_kept / n_total if n_total > 0 else 0.0
        review_rate = n_review / n_total if n_total > 0 else 0.0

        if n_kept > 0:
            acc_kept = accuracy_score(kept_true, kept_pred)
            macro_f1_kept = f1_score(kept_true, kept_pred, average="macro")
        else:
            # No examples above threshold; metrics undefined
            acc_kept = float("nan")
            macro_f1_kept = float("nan")

        print(f"  Kept (auto-labeled): {n_kept} / {n_total} ({coverage:.3f} coverage)")
        print(f"  Sent to REVIEW:      {n_review} / {n_total} ({review_rate:.3f} review rate)")
        print(f"  Accuracy on kept:    {acc_kept:.4f}")
        print(f"  Macro F1 on kept:    {macro_f1_kept:.4f}")

        rows.append(
            {
                "threshold": thresh,
                "n_total": n_total,
                "n_kept": n_kept,
                "n_review": n_review,
                "coverage": coverage,
                "review_rate": review_rate,
                "accuracy_on_kept": acc_kept,
                "macro_f1_on_kept": macro_f1_kept,
                "baseline_accuracy_no_threshold": base_acc,
                "baseline_macro_f1_no_threshold": base_macro_f1,
            }
        )

    df_reliability = pd.DataFrame(rows)
    df_reliability.to_csv(RELIABILITY_CSV, index=False)
    print(f"\nSaved reliability summary to {RELIABILITY_CSV}")

    print("\nReliability experiment complete.")
    print("Use these results in your report to discuss:")
    print("- How increasing the threshold increases review rate but improves reliability")
    print("- Example: 'At threshold 0.7, the model auto-labels X% of tweets with")
    print("  accuracy Y and macro-F1 Z, sending the rest to human review.'")


if __name__ == "__main__":
    main()
