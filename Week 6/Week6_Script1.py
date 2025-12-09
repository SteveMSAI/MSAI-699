

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt  # not used yet, but handy for later plots

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, cross_validate


# -----------------
# Basic configuration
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

# Week 6-specific config
N_SPLITS = 5
CV_RESULTS_CSV = f"week6_cv_results_{EVENT_NAME}.csv"
TEST_SUMMARY_CSV = f"week6_test_summary_{EVENT_NAME}.csv"


# -----------------
# Helper functions (from Week 4 script)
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


# -----------------
# Week 6: explicit A/B model builders
# -----------------

def build_baseline_model():
    """
    Baseline model:

    - TF–IDF with uni+bi-grams (same vectorizer setup)
    - LogisticRegression with sklearn defaults:
        * no class_weight
        * default C
    """
    return build_model(
        ngram_range=(1, 2),
        C=None,
        class_weight=None,
    )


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
# Week 6: cross-validation helper
# -----------------

def run_cross_validation(model, X, y, model_name, n_splits=N_SPLITS):
    """
    Run stratified k-fold cross-validation for a given model.

    Returns:
        (mean_acc, std_acc, mean_macro_f1, std_macro_f1)
    and also prints the results.
    """
    print(f"\nRunning {n_splits}-fold stratified CV for: {model_name}")

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_SEED,
    )

    scoring = {
        "accuracy": "accuracy",
        "macro_f1": "f1_macro",
    }

    results = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=False,
    )

    acc_scores = results["test_accuracy"]
    f1_scores = results["test_macro_f1"]

    mean_acc = acc_scores.mean()
    std_acc = acc_scores.std()
    mean_f1 = f1_scores.mean()
    std_f1 = f1_scores.std()

    print(f"  Accuracy:  {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"  Macro F1:  {mean_f1:.4f} ± {std_f1:.4f}")

    return mean_acc, std_acc, mean_f1, std_f1


# -----------------
# Week 6: test-set evaluation helper
# -----------------

def evaluate_model_on_test(model, X_train, y_train, X_test, y_test, model_name):
    """
    Train the model on the full training set and evaluate on the held-out test set.

    Saves:
      - classification report CSV for this model
      - confusion matrix CSV for this model

    Returns:
      A dict with summary metrics for easy aggregation.
    """
    print(f"\nFitting {model_name} model on full training data...")
    model.fit(X_train, y_train)

    print(f"Evaluating {model_name} on test set...")
    y_pred = model.predict(X_test)

    # Basic metrics
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    print(f"{model_name} Test Accuracy: {acc:.4f}")
    print(f"{model_name} Test Macro F1: {macro_f1:.4f}")

    # Detailed classification report
    report_dict = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0,
    )
    df_report = pd.DataFrame(report_dict).transpose()

    safe_name = model_name.lower().replace(" ", "_")
    report_csv = f"week6_test_classification_report_{safe_name}_{EVENT_NAME}.csv"
    df_report.to_csv(report_csv, index=True)
    print(f"  Saved classification report to {report_csv}")

    # Confusion matrix
    # Use sorted unique labels from y_train/y_test for consistent ordering
    labels = sorted(list(set(y_train) | set(y_test)))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    df_cm = pd.DataFrame(cm, index=labels, columns=labels)

    cm_csv = f"week6_test_confusion_matrix_{safe_name}_{EVENT_NAME}.csv"
    df_cm.to_csv(cm_csv, index=True)
    print(f"  Saved confusion matrix to {cm_csv}")

    return {
        "model": model_name,
        "test_accuracy": acc,
        "test_macro_f1": macro_f1,
    }


# -----------------
# Main entry point
# -----------------

def main():
    print("Week 6 - Model Testing & Debugging")
    print("Checking data files...")

    # 1) Check data files
    check_data_files_exist()
    print("Data files found.\n")

    # 2) Load train/test data
    print("Loading training and test data...")
    X_train, y_train, df_train = load_data(TRAIN_PATH)
    X_test, y_test, df_test = load_data(TEST_PATH)
    print(f"Loaded {len(X_train)} training examples and {len(X_test)} test examples.\n")

    # 3) Build baseline and best models
    print("Building baseline model...")
    baseline_model = build_baseline_model()
    print("Building tuned 'best' model...")
    best_model = build_best_model()
    print("Models constructed.\n")

    # 4) Cross-validation A/B comparison on training set
    cv_rows = []

    for name, model in [
        ("Baseline", baseline_model),
        ("Best", best_model),
    ]:
        mean_acc, std_acc, mean_f1, std_f1 = run_cross_validation(
            model=model,
            X=X_train,
            y=y_train,
            model_name=name,
            n_splits=N_SPLITS,
        )

        cv_rows.append(
            {
                "model": name,
                "cv_splits": N_SPLITS,
                "mean_accuracy": mean_acc,
                "std_accuracy": std_acc,
                "mean_macro_f1": mean_f1,
                "std_macro_f1": std_f1,
            }
        )

    # 5) Save CV results to CSV for the report
    df_cv = pd.DataFrame(cv_rows)
    df_cv.to_csv(CV_RESULTS_CSV, index=False)
    print(f"\nSaved cross-validation summary to {CV_RESULTS_CSV}")

    # 6) Final evaluation on held-out test set for both models
    print("\n=== Evaluating models on held-out test set ===")
    test_rows = []

    for name, builder in [
        ("Baseline", build_baseline_model),
        ("Best", build_best_model),
    ]:
        model = builder()
        summary = evaluate_model_on_test(
            model=model,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            model_name=name,
        )
        test_rows.append(summary)

    df_test = pd.DataFrame(test_rows)
    df_test.to_csv(TEST_SUMMARY_CSV, index=False)
    print(f"\nSaved test-set summary to {TEST_SUMMARY_CSV}")

    print("\nStep 3 complete: cross-validation + test-set evaluation finished.")


if __name__ == "__main__":
    main()
