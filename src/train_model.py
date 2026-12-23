"""Train and compare attrition prediction models on the synthetic dataset.

Models: logistic regression (interpretable baseline), random forest, and
histogram gradient boosting. Evaluation uses a stratified hold-out split and
reports accuracy, precision, recall, F1, ROC-AUC, and PR-AUC. Because the
data is simulated with known effects baked in, these scores demonstrate the
pipeline only - they are not evidence about real-world attrition prediction.

``gender`` and ``employee_id`` are deliberately excluded from the features.

Usage:
    python -m src.train_model [--data data/employees.csv] [--out-dir outputs]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "age",
    "job_level",
    "tenure_years",
    "monthly_salary_jpy",
    "overtime_hours_month",
    "remote_days_week",
    "performance_rating",
    "training_hours_year",
    "years_since_promotion",
    "commute_minutes",
    "job_satisfaction",
    "work_life_balance",
    "engagement_score",
]
CATEGORICAL_FEATURES = ["department"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "attrition"


def build_models(seed: int = 42) -> dict[str, Pipeline]:
    """Return {name: unfitted pipeline} for the three compared models."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return {
        "logistic_regression": Pipeline(
            [
                ("prep", preprocessor),
                ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("prep", preprocessor),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=400,
                        min_samples_leaf=5,
                        class_weight="balanced_subsample",
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "gradient_boosting": Pipeline(
            [
                ("prep", preprocessor),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=300, learning_rate=0.06, random_state=seed
                    ),
                ),
            ]
        ),
    }


def evaluate(y_true: pd.Series, y_pred: np.ndarray, y_proba: np.ndarray) -> dict:
    """Classification metrics for one model on the hold-out set."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def feature_names(pipeline: Pipeline) -> list[str]:
    prep = pipeline.named_steps["prep"]
    cat_names = list(
        prep.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES)
    )
    return NUMERIC_FEATURES + cat_names


def train_and_evaluate(
    df: pd.DataFrame, seed: int = 42, test_size: float = 0.2
) -> tuple[dict, dict]:
    """Fit all models; return (metrics_by_model, fitted_pipelines)."""
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    metrics: dict[str, dict] = {}
    fitted: dict[str, Pipeline] = {}
    for name, pipeline in build_models(seed).items():
        pipeline.fit(X_train, y_train)
        proba = pipeline.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        metrics[name] = evaluate(y_test, pred, proba)
        metrics[name]["_y_test"] = y_test.to_numpy()
        metrics[name]["_proba"] = proba
        fitted[name] = pipeline

    metrics["_split"] = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_leavers": int(y_test.sum()),
        "seed": seed,
    }
    return metrics, fitted


def save_outputs(metrics: dict, fitted: dict, out_dir: Path) -> dict:
    """Write metrics.json, ROC chart, and feature-importance chart."""
    out_dir.mkdir(parents=True, exist_ok=True)

    public = {
        name: {k: v for k, v in m.items() if not k.startswith("_")}
        for name, m in metrics.items()
        if not name.startswith("_")
    }
    public["split"] = metrics["_split"]
    (out_dir / "metrics.json").write_text(
        json.dumps(public, indent=2), encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, m in metrics.items():
        if name.startswith("_"):
            continue
        fpr, tpr, _ = roc_curve(m["_y_test"], m["_proba"])
        ax.plot(fpr, tpr, label=f"{name} (AUC {m['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves - hold-out set (synthetic data)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "roc_curves.png", dpi=150)
    plt.close(fig)

    forest = fitted["random_forest"]
    names = feature_names(forest)
    importances = forest.named_steps["model"].feature_importances_
    order = np.argsort(importances)[::-1][:12]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([names[i] for i in order][::-1], importances[order][::-1],
            color="#3b6ea5")
    ax.set_title("Random forest feature importance (synthetic data)")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(out_dir / "feature_importance.png", dpi=150)
    plt.close(fig)

    return public


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/employees.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    metrics, fitted = train_and_evaluate(df, seed=args.seed)
    public = save_outputs(metrics, fitted, args.out_dir)

    print(f"Train/test rows: {public['split']['train_rows']}/"
          f"{public['split']['test_rows']} "
          f"(test leavers: {public['split']['test_leavers']})")
    for name, m in public.items():
        if name == "split":
            continue
        print(f"{name:22s} acc={m['accuracy']:.3f} prec={m['precision']:.3f} "
              f"rec={m['recall']:.3f} f1={m['f1']:.3f} "
              f"roc_auc={m['roc_auc']:.3f} pr_auc={m['pr_auc']:.3f}")
    print(f"Metrics and charts written to {args.out_dir}/")


if __name__ == "__main__":
    main()
