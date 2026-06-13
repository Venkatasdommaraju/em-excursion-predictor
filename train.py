"""Train and evaluate the EM-excursion classifier.

Compares a logistic-regression baseline against gradient boosting with 5-fold
cross-validation, retrains the winner on the full training split, evaluates on a
held-out test set, and saves the fitted pipeline, a metrics JSON, and diagnostic
plots (ROC, precision-recall, confusion matrix, permutation importance).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # headless: render plots to files, no display needed
import matplotlib.pyplot as plt  # noqa: E402

from sklearn.ensemble import GradientBoostingClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_score, train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from data_gen import DATA_PATH, generate  # noqa: E402
from features import FEATURES, TARGET, build_preprocessor  # noqa: E402

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
MODEL_PATH = MODEL_DIR / "model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"


def load_data() -> pd.DataFrame:
    """Load the dataset, generating it on first run if it doesn't exist yet."""
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    df = generate()
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    return df


def build_models() -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline([
            ("pre", build_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
        "gradient_boosting": Pipeline([
            ("pre", build_preprocessor()),
            ("clf", GradientBoostingClassifier(random_state=42)),
        ]),
    }


def _save_plots(y_test, proba, pred, model, X_test) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, proba)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, proba):.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC curve"); plt.legend(); plt.tight_layout()
    plt.savefig(MODEL_DIR / "roc_curve.png", dpi=120); plt.close()

    # Precision-recall curve
    prec, rec, _ = precision_recall_curve(y_test, proba)
    plt.figure(figsize=(5, 4))
    plt.plot(rec, prec, label=f"AP = {average_precision_score(y_test, proba):.3f}")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Precision-Recall curve"); plt.legend(); plt.tight_layout()
    plt.savefig(MODEL_DIR / "pr_curve.png", dpi=120); plt.close()

    # Confusion matrix
    cm = confusion_matrix(y_test, pred)
    plt.figure(figsize=(4, 4))
    plt.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha="center", va="center")
    plt.xticks([0, 1], ["No excursion", "Excursion"])
    plt.yticks([0, 1], ["No excursion", "Excursion"])
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title("Confusion matrix (threshold 0.5)"); plt.tight_layout()
    plt.savefig(MODEL_DIR / "confusion_matrix.png", dpi=120); plt.close()

    # Permutation importance (top 12)
    result = permutation_importance(model, X_test, y_test, n_repeats=8,
                                    random_state=42, scoring="roc_auc")
    order = result.importances_mean.argsort()[::-1][:12]
    plt.figure(figsize=(6, 4.5))
    plt.barh([FEATURES[i] for i in order][::-1],
             result.importances_mean[order][::-1])
    plt.xlabel("Mean ROC-AUC drop when shuffled")
    plt.title("Permutation feature importance"); plt.tight_layout()
    plt.savefig(MODEL_DIR / "feature_importance.png", dpi=120); plt.close()


def train_and_save(save_plots: bool = True) -> dict:
    """Train, select, evaluate, and persist the best model. Returns the metrics."""
    df = load_data()
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    cv_scores = {}
    models = build_models()
    for name, pipe in models.items():
        scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="roc_auc")
        cv_scores[name] = float(scores.mean())

    best_name = max(cv_scores, key=cv_scores.get)
    best = models[best_name]
    best.fit(X_train, y_train)

    proba = best.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    metrics = {
        "best_model": best_name,
        "cv_roc_auc": cv_scores,
        "test": {
            "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
            "pr_auc": round(float(average_precision_score(y_test, proba)), 4),
            "f1": round(float(f1_score(y_test, pred)), 4),
            "precision": round(float(precision_score(y_test, pred)), 4),
            "recall": round(float(recall_score(y_test, pred)), 4),
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        },
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "positive_rate": round(float(y.mean()), 4),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    if save_plots:
        _save_plots(y_test, proba, pred, best, X_test)
    return metrics


def main() -> None:
    metrics = train_and_save()
    t = metrics["test"]
    print(f"Best model      : {metrics['best_model']}")
    print(f"CV ROC-AUC      : {metrics['cv_roc_auc']}")
    print(f"Test ROC-AUC    : {t['roc_auc']}")
    print(f"Test PR-AUC     : {t['pr_auc']}")
    print(f"Test F1 / P / R : {t['f1']} / {t['precision']} / {t['recall']}")
    print(f"Saved model     -> {MODEL_PATH}")
    print(f"Saved metrics   -> {METRICS_PATH}")


if __name__ == "__main__":
    main()
