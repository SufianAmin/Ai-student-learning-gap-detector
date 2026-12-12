"""Tests for scikit-learn predictive modeling and NLP semantic grading."""

from __future__ import annotations

from pathlib import Path

from src.ml_predictor import predict_topic_risk, train_and_evaluate_models
from src.nlp_grader import evaluate_conceptual_answer


def test_ml_training_and_prediction(tmp_path: Path) -> None:
    m_path = tmp_path / "model.joblib"
    met_path = tmp_path / "metrics.json"
    metrics = train_and_evaluate_models(model_path=m_path, metrics_path=met_path)

    assert m_path.exists() and met_path.exists()
    assert len(metrics["comparison"]) == 3
    best = max(metrics["comparison"], key=lambda r: r["test_f1"])
    assert best["test_accuracy"] >= 0.90
    assert best["test_roc_auc"] > 0.90

    high_risk = predict_topic_risk(35.0, 48.0, 50.0, 3, 1, 0.35, model_path=m_path, metrics_path=met_path)
    low_risk = predict_topic_risk(92.0, 90.0, 10.0, 1, 2, 0.90, model_path=m_path, metrics_path=met_path)
    assert high_risk["risk_probability_pct"] > low_risk["risk_probability_pct"]


def test_nlp_conceptual_grading() -> None:
    ref = "Database normalization organizes tables into 1NF, 2NF, and 3NF to reduce redundancy and eliminate update anomalies."
    kws = ["redundancy", "anomalies", "tables", "dependency"]

    strong = evaluate_conceptual_answer(
        "Normalization structures tables into normal forms to reduce data redundancy and prevent dependency anomalies.",
        ref,
        kws,
        prefer_transformer=False,
    )
    weak = evaluate_conceptual_answer(
        "I like playing cricket on weekends.",
        ref,
        kws,
        prefer_transformer=False,
    )
    assert strong["combined_score"] > weak["combined_score"]
    assert weak["tier"] == "Concept Gap Flagged"
    assert len(weak["missing_keywords"]) == 4
