"""Train the MLP threat detector + permutation-importance XAI on UNSW-NB15.

Usage:
    python src/train_unsw_nb15.py --train data/unsw/train.csv --test data/unsw/test.csv
    python src/train_unsw_nb15.py --train data/unsw/train.csv          # no test file: stratified 75/25 split

Outputs go to results/ (the synthetic-data results in results/ are untouched).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL = ["proto", "service", "state"]
DROP = ["id", "attack_cat", "label"]  # id = row index; attack_cat would leak the answer


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if "label" not in df.columns:
        raise SystemExit(f"{path}: no 'label' column. Columns found: {list(df.columns)}")
    return df


def split_xy(df: pd.DataFrame):
    y = df["label"].astype(int)
    X = df.drop(columns=[c for c in DROP if c in df.columns])
    return X, y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pi-samples", type=int, default=20000, help="rows used for permutation importance")
    ap.add_argument("--pi-repeats", type=int, default=5)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    tr = load(args.train)
    if args.test:
        te = load(args.test)
    else:
        tr, te = train_test_split(tr, test_size=0.25, stratify=tr["label"], random_state=args.seed)
    X_train, y_train = split_xy(tr)
    X_test, y_test = split_xy(te)
    print(f"train rows: {len(X_train):,}  test rows: {len(X_test):,}  (official UNSW split is 175,341 / 82,332)")
    print(f"train attack share: {y_train.mean():.3f}  test attack share: {y_test.mean():.3f}")

    cats = [c for c in CATEGORICAL if c in X_train.columns]
    nums = [c for c in X_train.columns if c not in cats]
    pre = ColumnTransformer([
        ("num", StandardScaler(), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False), cats),
    ])
    model = Pipeline([
        ("pre", pre),
        ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=100, early_stopping=True,
                              random_state=args.seed)),
    ])
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "dataset": "UNSW-NB15 official training/testing partition" if args.test else "UNSW-NB15 (random 75/25 split)",
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds)), 4),
        "recall": round(float(recall_score(y_test, preds)), 4),
        "f1_score": round(float(f1_score(y_test, preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
        "raw_features": int(X_train.shape[1]),
        "xai_method": f"Permutation importance on raw columns ({args.pi_samples} test rows, {args.pi_repeats} repeats, F1)",
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "classification_report.txt").write_text(
        classification_report(y_test, preds, target_names=["normal", "attack"]))

    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(5.5, 4.8)); plt.imshow(cm); plt.title("Confusion Matrix (UNSW-NB15)")
    plt.xticks([0, 1], ["Normal", "Attack"]); plt.yticks([0, 1], ["Normal", "Attack"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.tight_layout()
    plt.savefig(out / "figures" / "confusion_matrix.png", dpi=160); plt.close()

    fpr, tpr, _ = roc_curve(y_test, probs)
    plt.figure(figsize=(6.5, 4.8)); plt.plot(fpr, tpr, label=f"AUC = {metrics['roc_auc']}")
    plt.plot([0, 1], [0, 1], "--"); plt.legend(); plt.title("ROC Curve (UNSW-NB15)")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.tight_layout()
    plt.savefig(out / "figures" / "roc_curve.png", dpi=160); plt.close()

    n = min(args.pi_samples, len(X_test))
    idx = np.random.RandomState(args.seed).choice(len(X_test), n, replace=False)
    pi = permutation_importance(model, X_test.iloc[idx], y_test.iloc[idx], n_repeats=args.pi_repeats,
                                random_state=args.seed, scoring="f1", n_jobs=-1)
    imp = (pd.DataFrame({"feature": X_test.columns, "mean_importance": pi.importances_mean,
                         "std_importance": pi.importances_std})
           .sort_values("mean_importance", ascending=False))
    imp.to_csv(out / "xai_feature_importance.csv", index=False)
    top = imp.head(15).iloc[::-1]
    plt.figure(figsize=(9, 5.5)); plt.barh(top["feature"], top["mean_importance"])
    plt.title("Top-15 Permutation Importance (UNSW-NB15)"); plt.xlabel("Mean F1 decrease when shuffled")
    plt.tight_layout(); plt.savefig(out / "figures" / "xai_feature_importance.png", dpi=160); plt.close()

    print(json.dumps(metrics, indent=2))
    print("\nTop-10 features:\n", imp.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
