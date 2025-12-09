import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# -----------------
# Basic configuration (aligned with Week 6 scripts)
# -----------------

# Keep this relative setup the same since you're running inside the Week 6 folder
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

# Tuned hyperparameters from Week 4/6
BEST_C = 1.0
BEST_CLASS_WEIGHT = "balanced"

# CV
N_SPLITS = 5

# Output folder (updated for Week 8 demo)
PLOT_DIR = "Week8_Demo_Plots"  # now used for ALL outputs (plots + CSVs)

# Week 8 CSV names (all saved into PLOT_DIR)
CV_RESULTS_CSV = os.path.join(PLOT_DIR, f"week8_cv_results_{EVENT_NAME}.csv")
TEST_SUMMARY_CSV = os.path.join(PLOT_DIR, f"week8_test_summary_{EVENT_NAME}.csv")

# Error analysis output
MISCLASSIFIED_CSV = os.path.join(PLOT_DIR, f"week8_misclassified_examples_best_{EVENT_NAME}.csv")

# Reliability outputs
RELIABILITY_CSV = os.path.join(PLOT_DIR, f"week8_reliability_thresholds_best_{EVENT_NAME}.csv")
PREDICTIONS_CSV = os.path.join(PLOT_DIR, f"week8_test_predictions_with_confidence_best_{EVENT_NAME}.csv")
THRESHOLDS = [0.5, 0.6, 0.7, 0.8]

# Live demo inputs (you can edit these)
LIVE_SAMPLE_TWEETS = [
    "Need water and food urgently in Fort McMurray",
    "Roads closed due to heavy smoke, please avoid the area",
    "Volunteers are collecting donations at the community center",
    "Power lines down and homes damaged near the highway",
    "We are safe but running low on medical supplies",
]


# -----------------
# Helpers
# -----------------

def ensure_plot_dir():
    os.makedirs(PLOT_DIR, exist_ok=True)


def check_data_files_exist():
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
    df = pd.read_csv(path, sep="\t")

    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(
            f"Expected columns '{text_col}' and '{label_col}' not both found in {path}."
        )

    texts = df[text_col].fillna("").astype(str).tolist()
    labels = df[label_col].astype(str).tolist()
    return texts, labels, df


def build_model(ngram_range=(1, 2), C=None, class_weight=None):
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


def build_baseline_model():
    return build_model(
        ngram_range=(1, 2),
        C=None,
        class_weight=None,
    )


def build_best_model():
    return build_model(
        ngram_range=(1, 2),
        C=BEST_C,
        class_weight=BEST_CLASS_WEIGHT,
    )


def run_cross_validation(model, X, y, model_name, n_splits=N_SPLITS):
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


def evaluate_model_on_test(model, X_train, y_train, X_test, y_test, model_name):
    ensure_plot_dir()

    print(f"\nFitting {model_name} model on full training data.")
    model.fit(X_train, y_train)

    print(f"Evaluating {model_name} on test set.")
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    print(f"{model_name} Test Accuracy: {acc:.4f}")
    print(f"{model_name} Test Macro F1: {macro_f1:.4f}")

    # Classification report
    report_dict = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0,
    )
    df_report = pd.DataFrame(report_dict).transpose()
    safe_name = model_name.lower().replace(" ", "_")
    report_csv = os.path.join(
        PLOT_DIR,
        f"week8_test_classification_report_{safe_name}_{EVENT_NAME}.csv"
    )
    df_report.to_csv(report_csv, index=True)
    print(f"  Saved classification report to {report_csv}")

    # Confusion matrix
    labels = sorted(list(set(y_train) | set(y_test)))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    df_cm = pd.DataFrame(cm, index=labels, columns=labels)
    cm_csv = os.path.join(
        PLOT_DIR,
        f"week8_test_confusion_matrix_{safe_name}_{EVENT_NAME}.csv"
    )
    df_cm.to_csv(cm_csv, index=True)
    print(f"  Saved confusion matrix to {cm_csv}")

    return {
        "model": model_name,
        "test_accuracy": acc,
        "test_macro_f1": macro_f1,
        "labels": labels,
        "cm": cm,
        "y_pred": y_pred,
        "report_df": df_report,
    }


def compute_topk_accuracy(y_true, y_proba, classes, k=2):
    correct = 0
    for true, probs in zip(y_true, y_proba):
        topk_idx = np.argsort(probs)[-k:]
        topk_labels = classes[topk_idx]
        if true in topk_labels:
            correct += 1
    return correct / len(y_true)


def error_analysis_best(best_model, X_train, y_train, X_test, y_test, df_test):
    ensure_plot_dir()

    print("\n=== Error Analysis (Best model) ===")
    print("Fitting Best model on full training data.")
    best_model.fit(X_train, y_train)

    print("Predicting on test set.")
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)
    classes = best_model.named_steps["logreg"].classes_

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    top1 = acc
    top2 = compute_topk_accuracy(y_test, y_proba, classes, k=2)

    print(f"\nBest model - Test Accuracy: {acc:.4f}")
    print(f"Best model - Test Macro F1: {macro_f1:.4f}")
    print(f"Top-1 Accuracy: {top1:.4f}")
    print(f"Top-2 Accuracy: {top2:.4f}")

    # Collect misclassified examples with top-2 predictions
    print("\nCollecting misclassified examples.")
    mis_rows = []
    has_tweet_id = "tweet_id" in df_test.columns

    for idx, (text, true, pred, probs) in enumerate(zip(X_test, y_test, y_pred, y_proba)):
        if true != pred:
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
    print(f"Saved misclassified examples to {MISCLASSIFIED_CSV} "
          f"({len(df_mis)} rows)")

    return {
        "top1_acc": top1,
        "top2_acc": top2,
        "misclassified_df": df_mis,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "classes": classes,
    }


def apply_confidence_threshold(y_true, y_pred_labels, y_proba, threshold):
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


def reliability_best(best_model, X_train, y_train, X_test, y_test, df_test):
    ensure_plot_dir()

    print("\n=== Reliability & Confidence Thresholding (Best model) ===")

    print("Fitting Best model on full training data.")
    best_model.fit(X_train, y_train)

    print("Predicting on test set.")
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)

    base_acc = accuracy_score(y_test, y_pred)
    base_macro_f1 = f1_score(y_test, y_pred, average="macro")
    print(f"\nBaseline (no threshold) - Test Accuracy: {base_acc:.4f}")
    print(f"Baseline (no threshold) - Test Macro F1: {base_macro_f1:.4f}")

    # Save per-example predictions with max probability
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

    # Threshold sweep summary
    rows = []
    n_total = len(y_test)

    for thresh in THRESHOLDS:
        print(f"\nThreshold = {thresh:.2f}")

        kept_idx, review_idx, kept_true, kept_pred = apply_confidence_threshold(
            y_true=y_test,
            y_pred_labels=y_pred,
            y_proba=y_proba,
            threshold=thresh,
        )

        n_kept = len(kept_idx)
        n_review = len(review_idx)

        coverage = n_kept / n_total if n_total else 0.0
        review_rate = n_review / n_total if n_total else 0.0

        if n_kept > 0:
            acc_kept = accuracy_score(kept_true, kept_pred)
            macro_f1_kept = f1_score(kept_true, kept_pred, average="macro")
        else:
            acc_kept = float("nan")
            macro_f1_kept = float("nan")

        print(f"  Kept (auto-labeled): {n_kept} / {n_total} ({coverage:.3f} coverage)")
        print(f"  Sent to REVIEW:      {n_review} / {n_total} ({review_rate:.3f} review rate)")
        print(f"  Accuracy on kept:    {acc_kept:.4f}")
        print(f"  Macro F1 on kept:    {macro_f1_kept:.4f}")

        rows.append({
            "threshold": thresh,
            "n_total": n_total,
            "n_kept": n_kept,
            "n_review": n_review,
            "coverage": coverage,
            "review_rate": review_rate,
            "accuracy_kept": acc_kept,
            "macro_f1_kept": macro_f1_kept,
        })

    df_rel = pd.DataFrame(rows)
    df_rel.to_csv(RELIABILITY_CSV, index=False)
    print(f"\nSaved reliability threshold summary to {RELIABILITY_CSV}")

    return {
        "base_acc": base_acc,
        "base_macro_f1": base_macro_f1,
        "reliability_df": df_rel,
    }


# -----------------
# Live Demo Predictions
# -----------------

def live_demo_predictions(X_train, y_train, sample_tweets=None):
    if sample_tweets is None:
        sample_tweets = LIVE_SAMPLE_TWEETS

    print("\n=== Live Demo: Sample Tweet Predictions (Best model) ===")

    model = build_best_model()
    model.fit(X_train, y_train)

    classes = model.named_steps["logreg"].classes_

    for t in sample_tweets:
        probs = model.predict_proba([t])[0]
        pred = classes[np.argmax(probs)]
        max_p = float(np.max(probs))

        top2_idx = np.argsort(probs)[-2:][::-1]
        top2_labels = classes[top2_idx]
        top2_probs = probs[top2_idx]

        print("\nTweet:")
        print(f"  {t}")
        print(f"Predicted label: {pred}")
        print(f"Confidence: {max_p:.3f}")
        print("Top-2:")
        print(f"  1) {top2_labels[0]} ({float(top2_probs[0]):.3f})")
        print(f"  2) {top2_labels[1]} ({float(top2_probs[1]):.3f})")


# -----------------
# Plotting
# -----------------

def plot_cv_results(df_cv, show=False):
    ensure_plot_dir()

    fig = plt.figure()
    x = np.arange(len(df_cv))
    width = 0.35

    plt.bar(x - width/2, df_cv["mean_accuracy"], width, label="Mean Accuracy")
    plt.bar(x + width/2, df_cv["mean_macro_f1"], width, label="Mean Macro F1")

    plt.xticks(x, df_cv["model"])
    plt.ylabel("Score")
    plt.title("CV: Baseline vs Best")
    plt.legend()

    out = os.path.join(PLOT_DIR, f"cv_baseline_vs_best_{EVENT_NAME}.png")
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    print(f"Saved plot: {out}")

    if show:
        plt.show()
    plt.close(fig)


def plot_confusion(cm, labels, title, filename, show=False):
    ensure_plot_dir()

    fig = plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()

    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=45, ha="right")
    plt.yticks(tick_marks, labels)

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()

    out = os.path.join(PLOT_DIR, filename)
    plt.savefig(out, dpi=200)
    print(f"Saved plot: {out}")

    if show:
        plt.show()
    plt.close(fig)


def plot_threshold_tradeoff(df_rel, show=False):
    ensure_plot_dir()

    fig = plt.figure()
    plt.plot(df_rel["threshold"], df_rel["coverage"], marker="o", label="Coverage")
    plt.plot(df_rel["threshold"], df_rel["macro_f1_kept"], marker="o", label="Macro F1 (kept)")

    plt.xlabel("Confidence threshold")
    plt.ylabel("Value")
    plt.title("Reliability Tradeoff (Best model)")
    plt.legend()
    plt.tight_layout()

    out = os.path.join(PLOT_DIR, f"threshold_tradeoff_best_{EVENT_NAME}.png")
    plt.savefig(out, dpi=200)
    print(f"Saved plot: {out}")

    if show:
        plt.show()
    plt.close(fig)


# -----------------
# Main demo
# -----------------

def main(show_plots=False):
    ensure_plot_dir()

    print("Week 8 - Unified Terminal Demo (built from Week 6 scripts)")
    print("=== 1) Checking data files ===")
    check_data_files_exist()
    print("Data files found.\n")

    print("=== 2) Loading training and test data ===")
    X_train, y_train, df_train = load_data(TRAIN_PATH)
    X_test, y_test, df_test = load_data(TEST_PATH)
    print(f"Loaded {len(X_train)} training examples and {len(X_test)} test examples.\n")

    print("=== 3) Building models ===")
    baseline_model = build_baseline_model()
    best_model = build_best_model()
    print("Models constructed.\n")

    print("=== 4) Cross-validation A/B comparison ===")
    cv_rows = []
    for name, model in [("Baseline", baseline_model), ("Best", best_model)]:
        mean_acc, std_acc, mean_f1, std_f1 = run_cross_validation(
            model=model,
            X=X_train,
            y=y_train,
            model_name=name,
            n_splits=N_SPLITS,
        )
        cv_rows.append({
            "model": name,
            "cv_splits": N_SPLITS,
            "mean_accuracy": mean_acc,
            "std_accuracy": std_acc,
            "mean_macro_f1": mean_f1,
            "std_macro_f1": std_f1,
        })

    df_cv = pd.DataFrame(cv_rows)
    df_cv.to_csv(CV_RESULTS_CSV, index=False)
    print(f"\nSaved cross-validation summary to {CV_RESULTS_CSV}")

    print("\n=== 5) Held-out test evaluation ===")
    test_rows = []
    test_artifacts = {}

    for name, builder in [("Baseline", build_baseline_model), ("Best", build_best_model)]:
        model = builder()
        result = evaluate_model_on_test(
            model=model,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            model_name=name,
        )
        test_rows.append({
            "model": result["model"],
            "test_accuracy": result["test_accuracy"],
            "test_macro_f1": result["test_macro_f1"],
        })
        test_artifacts[name] = result

    df_test_summary = pd.DataFrame(test_rows)
    df_test_summary.to_csv(TEST_SUMMARY_CSV, index=False)
    print(f"\nSaved test-set summary to {TEST_SUMMARY_CSV}")

    print("\n=== 6) Error analysis on Best model ===")
    _ = error_analysis_best(
        best_model=build_best_model(),
        X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test,
        df_test=df_test,
    )

    print("\n=== 7) Reliability / confidence thresholding ===")
    best_rel = reliability_best(
        best_model=build_best_model(),
        X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test,
        df_test=df_test,
    )

    print("\n=== 8) Live sample predictions ===")
    live_demo_predictions(X_train, y_train)

    print("\n=== 9) Generating plots ===")
    plot_cv_results(df_cv, show=show_plots)

    for name in ["Baseline", "Best"]:
        cm = test_artifacts[name]["cm"]
        labels = test_artifacts[name]["labels"]
        plot_confusion(
            cm=cm,
            labels=labels,
            title=f"Confusion Matrix - {name}",
            filename=f"confusion_{name.lower()}_{EVENT_NAME}.png",
            show=show_plots,
        )

    plot_threshold_tradeoff(best_rel["reliability_df"], show=show_plots)

    print("\nDemo complete.")
    print(f"All outputs saved in: {PLOT_DIR}")
    print("Key CSV outputs:")
    print(" -", CV_RESULTS_CSV)
    print(" -", TEST_SUMMARY_CSV)
    print(" -", MISCLASSIFIED_CSV)
    print(" -", PREDICTIONS_CSV)
    print(" -", RELIABILITY_CSV)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Week 8 unified terminal demo.")
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display plots interactively in addition to saving PNGs.",
    )
    args = parser.parse_args()
    main(show_plots=args.show)
