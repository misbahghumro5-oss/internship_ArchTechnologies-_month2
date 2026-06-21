"""
Task 4: Credit Card Fraud Detection
------------------------------------------------
Description:
    Trains and evaluates a machine learning model that classifies credit
    card transactions as legitimate or fraudulent.

Expected dataset:
    A CSV file containing a target column named 'Class' where:
        0 = legitimate transaction
        1 = fraudulent transaction
    Typical columns: Time, V1, V2, ..., V28, Amount, Class
    (this matches the structure of the public Kaggle "Credit Card Fraud
    Detection" dataset).

Usage:
    python task4_credit_card_fraud_detection.py --data creditcard.csv
    python task4_credit_card_fraud_detection.py --data creditcard.csv --output results

If --data is omitted, the script generates a small synthetic, imbalanced
transaction dataset so the pipeline can still be demonstrated end to end.

Output (written to --output, default "fraud_output"):
    fraud_metrics.json          - all evaluation metrics
    fraud_classification_report.txt
    feature_importance.csv
    confusion_matrix.png        - confusion matrix heat map
    feature_importance.png      - top feature importances bar chart
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # safe for headless / non-interactive environments
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def load_dataset(filepath: str | None) -> pd.DataFrame:
    """Load a dataset from CSV, or build a synthetic one for demonstration."""
    if filepath is None:
        return build_synthetic_dataset()

    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {filepath}")
    return pd.read_csv(path)


def build_synthetic_dataset(n_samples: int = 5000, fraud_ratio: float = 0.03) -> pd.DataFrame:
    """Create a small, realistically imbalanced synthetic transaction dataset."""
    rng = np.random.default_rng(42)
    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud

    legit = rng.normal(loc=0.0, scale=1.0, size=(n_legit, 10))
    fraud = rng.normal(loc=2.5, scale=1.8, size=(n_fraud, 10))

    X = np.vstack([legit, fraud])
    y = np.concatenate([np.zeros(n_legit), np.ones(n_fraud)])

    amount = np.concatenate(
        [rng.gamma(shape=2.0, scale=40.0, size=n_legit), rng.gamma(shape=2.0, scale=250.0, size=n_fraud)]
    )
    time = rng.integers(0, 172800, size=n_samples)

    columns = [f"V{i+1}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=columns)
    df.insert(0, "Time", time)
    df["Amount"] = amount
    df["Class"] = y.astype(int)

    return df.sample(frac=1.0, random_state=42).reset_index(drop=True)


def validate_dataset(df: pd.DataFrame) -> None:
    if "Class" not in df.columns:
        raise ValueError("Dataset must contain a 'Class' target column.")


def split_features_target(df: pd.DataFrame):
    X = df.drop(columns=["Class"])
    y = df["Class"]
    return X, y


def build_model() -> Pipeline:
    """Preprocessing + Random Forest classifier with class balancing."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=12,
                    random_state=42,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, zero_division=0),
    }


def save_metrics(metrics: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "fraud_metrics.json").write_text(json.dumps(metrics, indent=4), encoding="utf-8")
    (output_dir / "fraud_classification_report.txt").write_text(
        metrics["classification_report"], encoding="utf-8"
    )

    print(f"[SAVED]    Metrics JSON -> {output_dir / 'fraud_metrics.json'}")
    print(f"[SAVED]    Classification report -> {output_dir / 'fraud_classification_report.txt'}")


def save_confusion_matrix_plot(metrics: dict, output_dir: Path) -> None:
    cm = np.array(metrics["confusion_matrix"])

    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title("Confusion Matrix - Fraud Detection")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Legitimate (0)", "Fraud (1)"])
    ax.set_yticklabels(["Legitimate (0)", "Fraud (1)"])

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()

    out_path = output_dir / "confusion_matrix.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[SAVED]    Confusion matrix plot -> {out_path}")


def save_feature_importance(model: Pipeline, feature_names: list[str], output_dir: Path) -> pd.DataFrame:
    classifier = model.named_steps["classifier"]
    importances = classifier.feature_importances_

    importance_df = pd.DataFrame(
        {"feature": feature_names, "importance": importances}
    ).sort_values(by="importance", ascending=False)

    csv_path = output_dir / "feature_importance.csv"
    importance_df.to_csv(csv_path, index=False)
    print(f"[SAVED]    Feature importance CSV -> {csv_path}")

    top = importance_df.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(top["feature"], top["importance"], color="#2E75B6")
    ax.set_title("Top 10 Feature Importances - Random Forest")
    ax.set_xlabel("Importance")
    fig.tight_layout()

    png_path = output_dir / "feature_importance.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"[SAVED]    Feature importance plot -> {png_path}")

    return importance_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Credit Card Fraud Detection using Python")
    parser.add_argument("--data", default=None, help="Path to CSV dataset (optional; synthetic data used if omitted)")
    parser.add_argument("--output", default="fraud_output", help="Directory to save results")
    args = parser.parse_args()

    print("=== Task 4: Credit Card Fraud Detection ===")
    output_dir = Path(args.output)

    print("[1] Loading dataset...")
    df = load_dataset(args.data)

    print("[2] Validating dataset...")
    validate_dataset(df)

    print("[3] Splitting features and target...")
    X, y = split_features_target(df)

    print("[4] Creating train/test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("[5] Building and training model...")
    model = build_model()
    model.fit(X_train, y_train)

    print("[6] Evaluating model...")
    metrics = evaluate_model(model, X_test, y_test)

    print("\n=== Evaluation Summary ===")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1 Score : {metrics['f1_score']:.4f}")
    print(f"ROC-AUC  : {metrics['roc_auc']:.4f}")
    print("Confusion Matrix:")
    print(metrics["confusion_matrix"])
    print("\nClassification Report:")
    print(metrics["classification_report"])

    print("\n[7] Saving results...")
    save_metrics(metrics, output_dir)
    save_confusion_matrix_plot(metrics, output_dir)
    save_feature_importance(model, list(X.columns), output_dir)

    print("\nCompleted successfully.")


if __name__ == "__main__":
    main()
