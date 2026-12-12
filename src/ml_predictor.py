"""Predictive ML pipeline for early learning-gap risk estimation using behavioral features."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODELS_DIR / "risk_model.joblib"
METRICS_PATH = MODELS_DIR / "eval_metrics.json"

FEATURE_COLUMNS = [
    "prior_topic_acc",
    "overall_student_acc",
    "avg_time_sec",
    "difficulty_level",
    "attempt_count",
    "semantic_score",
]

FEATURE_LABELS = {
    "prior_topic_acc": "Prior Topic Accuracy (%)",
    "overall_student_acc": "Overall Student Accuracy (%)",
    "avg_time_sec": "Avg. Response Latency (sec)",
    "difficulty_level": "Topic Difficulty (1–3)",
    "attempt_count": "Prior Attempts Count",
    "semantic_score": "NLP Concept Score (0–1)",
}


def generate_behavioral_training_data(n_students: int = 180, records_per_student: int = 8, seed: int = 42) -> pd.DataFrame:
    """
    Generate a realistic student-grouped behavioral dataset for training and leak-free evaluation.
    Explicitly avoids using student_id as an input feature; student_id is used ONLY for GroupKFold splitting.
    """
    rng = np.random.default_rng(seed)
    rows = []

    for s_idx in range(n_students):
        student_id = f"STU-{s_idx + 1:03d}"
        base_ability = rng.normal(76.0, 12.0)
        base_ability = float(np.clip(base_ability, 40.0, 97.0))

        for _ in range(records_per_student):
            difficulty = int(rng.choice([1, 2, 3], p=[0.30, 0.45, 0.25]))
            attempt_count = int(rng.integers(1, 5))
            prior_topic_acc = float(np.clip(base_ability + rng.normal(0.0, 11.0) - (difficulty - 1) * 4.5, 20.0, 100.0))
            overall_student_acc = float(np.clip(base_ability + rng.normal(0.0, 4.5), 30.0, 98.0))
            # Weak students / harder topics take longer on average
            avg_time_sec = float(
                np.clip(
                    11.0 + (100.0 - prior_topic_acc) * 0.36 + (difficulty - 1) * 6.5 + rng.normal(0.0, 3.8),
                    5.0,
                    75.0,
                )
            )
            semantic_score = float(
                np.clip(
                    0.32 + (prior_topic_acc / 100.0) * 0.58 + rng.normal(0.0, 0.06),
                    0.05,
                    0.99,
                )
            )

            # Latent mastery trajectory on upcoming assessment (< 70% indicates learning gap risk)
            latent_next_mastery = (
                0.56 * prior_topic_acc
                + 0.24 * overall_student_acc
                + 16.0 * semantic_score
                - 0.22 * max(0.0, avg_time_sec - 12.0)
                - 3.8 * (difficulty - 1)
                + 2.0 * (attempt_count - 1)
                + rng.normal(0.0, 2.6)
            )
            at_risk_next_topic = int(latent_next_mastery < 70.0)

            rows.append(
                {
                    "student_id": student_id,
                    "prior_topic_acc": round(prior_topic_acc, 1),
                    "overall_student_acc": round(overall_student_acc, 1),
                    "avg_time_sec": round(avg_time_sec, 1),
                    "difficulty_level": difficulty,
                    "attempt_count": attempt_count,
                    "semantic_score": round(semantic_score, 3),
                    "at_risk": at_risk_next_topic,
                }
            )

    return pd.DataFrame(rows)


def train_and_evaluate_models(
    df: pd.DataFrame | None = None,
    model_path: str | Path = MODEL_PATH,
    metrics_path: str | Path = METRICS_PATH,
) -> dict[str, Any]:
    """
    Compare LogisticRegression, RandomForestClassifier, and GradientBoostingClassifier
    using leak-free student-grouped splits (GroupShuffleSplit + 5-fold GroupKFold),
    persist the best model via joblib, and return full evaluation metrics.
    """
    if df is None:
        df = generate_behavioral_training_data()

    X = df[FEATURE_COLUMNS]
    y = df["at_risk"].astype(int)
    groups = df["student_id"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]

    candidates = {
        "Logistic Regression": Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=180, max_depth=6, min_samples_leaf=4, random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=120, learning_rate=0.06, max_depth=3, random_state=42
        ),
    }

    gkf = GroupKFold(n_splits=5)
    comparison: list[dict[str, Any]] = []
    best_name = ""
    best_f1 = -1.0
    best_model = None
    best_cm = None

    for name, model in candidates.items():
        # Cross-validated F1 on training students (grouped by student_id)
        cv_f1s = []
        for tr_i, val_i in gkf.split(X_train, y_train, groups_train):
            model.fit(X_train.iloc[tr_i], y_train.iloc[tr_i])
            preds_val = model.predict(X_train.iloc[val_i])
            cv_f1s.append(f1_score(y_train.iloc[val_i], preds_val, zero_division=0))

        # Fit on full training split and evaluate on unseen held-out students
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        auc = float(roc_auc_score(y_test, y_prob))
        cm = confusion_matrix(y_test, y_pred).tolist()

        comparison.append(
            {
                "model": name,
                "cv_f1_mean": round(float(np.mean(cv_f1s)), 3),
                "test_accuracy": round(acc, 3),
                "test_precision": round(prec, 3),
                "test_recall": round(rec, 3),
                "test_f1": round(f1, 3),
                "test_roc_auc": round(auc, 3),
            }
        )

        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_model = model
            best_cm = cm

    # Extract feature importances (tree importance or abs standardized coef)
    if hasattr(best_model, "feature_importances_"):
        raw_imp = best_model.feature_importances_
    else:
        raw_imp = np.abs(best_model.named_steps["clf"].coef_[0])
    norm_imp = raw_imp / max(float(np.sum(raw_imp)), 1e-9)
    feature_importance = [
        {
            "feature": col,
            "label": FEATURE_LABELS[col],
            "importance": round(float(imp), 4),
        }
        for col, imp in sorted(zip(FEATURE_COLUMNS, norm_imp), key=lambda x: -x[1])
    ]

    # Refit best model on full dataset? Keep held-out-validated model for consistency with metrics,
    # or save the trained model trained on train split so reported test metrics strictly match saved artifact.
    model_path = Path(model_path)
    metrics_path = Path(metrics_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_path)

    payload = {
        "best_model_name": best_name,
        "n_total_records": int(len(df)),
        "n_train_students": int(groups_train.nunique()),
        "n_test_students": int(groups.iloc[test_idx].nunique()),
        "positive_rate_pct": round(float(y.mean() * 100.0), 1),
        "comparison": comparison,
        "confusion_matrix": best_cm,
        "feature_importance": feature_importance,
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_or_train_model(
    model_path: str | Path = MODEL_PATH,
    metrics_path: str | Path = METRICS_PATH,
) -> tuple[Any, dict[str, Any]]:
    """Load persisted model and metrics, training them if missing."""
    model_path = Path(model_path)
    metrics_path = Path(metrics_path)
    if not model_path.exists() or not metrics_path.exists():
        metrics = train_and_evaluate_models(model_path=model_path, metrics_path=metrics_path)
    else:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    model = joblib.load(model_path)
    return model, metrics


def predict_topic_risk(
    prior_topic_acc: float,
    overall_student_acc: float,
    avg_time_sec: float,
    difficulty_level: float = 2.0,
    attempt_count: int = 1,
    semantic_score: float = 0.70,
    model_path: str | Path = MODEL_PATH,
    metrics_path: str | Path = METRICS_PATH,
) -> dict[str, Any]:
    """Predict probability (0-100%) that a student will experience a learning gap."""
    model, metrics = load_or_train_model(model_path=model_path, metrics_path=metrics_path)
    row_df = pd.DataFrame(
        [
            {
                "prior_topic_acc": float(prior_topic_acc),
                "overall_student_acc": float(overall_student_acc),
                "avg_time_sec": float(avg_time_sec),
                "difficulty_level": float(difficulty_level),
                "attempt_count": int(attempt_count),
                "semantic_score": float(semantic_score),
            }
        ]
    )
    prob = float(model.predict_proba(row_df)[0, 1])
    risk_pct = round(prob * 100.0, 1)
    if risk_pct >= 65.0:
        level = "High Risk"
    elif risk_pct >= 35.0:
        level = "Moderate Risk"
    else:
        level = "Low Risk"

    return {
        "risk_probability_pct": risk_pct,
        "risk_level": level,
        "model_used": metrics["best_model_name"],
    }
