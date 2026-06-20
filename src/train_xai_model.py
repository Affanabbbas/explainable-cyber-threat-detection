"""Train a compact cyber-threat detector and generate XAI reports.

The default dataset is synthetic, safe, and included for reproducibility.
Replace data/sample_security_events.csv with CICIDS, UNSW-NB15, EMBER-style
features, or another approved defensive security dataset for real experiments.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "flow_duration",
    "packet_count",
    "byte_rate",
    "failed_logins",
    "suspicious_dns_queries",
    "file_entropy",
    "process_count",
    "file_write_count",
    "registry_modifications",
    "outbound_connections",
    "unique_destination_ips",
    "port_scan_score",
    "privilege_events",
    "executable_downloads",
]


def save_bar_plot(names, values, title, xlabel, out_path: Path) -> None:
    order = np.argsort(values)
    plt.figure(figsize=(9, 5.5))
    plt.barh(np.array(names)[order], np.array(values)[order])
    plt.title(title)
    plt.xlabel(xlabel)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def main() -> None:
    data_path = Path("data/sample_security_events.csv")
    results_dir = Path("results")
    fig_dir = results_dir / "figures"
    results_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    X = df[FEATURES]
    y = df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", max_iter=250, random_state=42, early_stopping=True)),
    ])
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "dataset": "synthetic cybersecurity-style security events",
        "note": "Demo results generated from a safe synthetic dataset; not a production malware benchmark.",
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds)), 4),
        "recall": round(float(recall_score(y_test, preds)), 4),
        "f1_score": round(float(f1_score(y_test, preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "samples": int(len(y)),
        "features": len(FEATURES),
        "model": "MLP neural network classifier with two hidden layers",
        "xai_method": "Permutation importance over tabular security-event features",
    }
    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (results_dir / "classification_report.txt").write_text(
        classification_report(y_test, preds, target_names=["benign", "suspicious"])
    )

    # Training curve from sklearn validation scores/loss if available.
    mlp = model.named_steps["mlp"]
    plt.figure(figsize=(7, 4.5))
    plt.plot(range(1, len(mlp.loss_curve_) + 1), mlp.loss_curve_, marker="o")
    plt.title("Training Loss")
    plt.xlabel("Iteration")
    plt.ylabel("Log loss")
    plt.tight_layout()
    plt.savefig(fig_dir / "training_loss.png", dpi=160)
    plt.close()

    # Confusion matrix
    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(5.5, 4.8))
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xticks([0, 1], ["Benign", "Suspicious"])
    plt.yticks([0, 1], ["Benign", "Suspicious"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(fig_dir / "confusion_matrix.png", dpi=160)
    plt.close()

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, probs)
    plt.figure(figsize=(6.5, 4.8))
    plt.plot(fpr, tpr, label=f"AUC = {metrics['roc_auc']}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title("ROC Curve")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "roc_curve.png", dpi=160)
    plt.close()

    # Precision-recall curve
    precision, recall, _ = precision_recall_curve(y_test, probs)
    plt.figure(figsize=(6.5, 4.8))
    plt.plot(recall, precision)
    plt.title("Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.tight_layout()
    plt.savefig(fig_dir / "precision_recall_curve.png", dpi=160)
    plt.close()

    # Model-agnostic explainability via permutation importance.
    pi = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42, scoring="f1")
    importance_df = pd.DataFrame({"feature": FEATURES, "mean_importance": pi.importances_mean, "std_importance": pi.importances_std})
    importance_df = importance_df.sort_values("mean_importance", ascending=False)
    importance_df.to_csv(results_dir / "xai_feature_importance.csv", index=False)
    save_bar_plot(
        importance_df["feature"].tolist(),
        importance_df["mean_importance"].tolist(),
        "XAI Feature Importance (Permutation Importance)",
        "Mean F1 decrease when feature is shuffled",
        fig_dir / "xai_feature_importance.png",
    )

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
