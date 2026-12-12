"""Semantic NLP evaluator for short conceptual student explanations."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_NAME = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _load_sentence_transformer():
    """Attempt to load SentenceTransformer; return None if unavailable offline or uninstalled."""
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(MODEL_NAME)
    except Exception:
        return None


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", text.lower()).strip()


def evaluate_conceptual_answer(
    student_answer: str,
    reference_answer: str,
    expected_keywords: list[str] | None = None,
    prefer_transformer: bool = True,
) -> dict[str, Any]:
    """
    Score a student's conceptual explanation against a reference answer.

    Combines dense Sentence-Transformer cosine similarity (with TF-IDF fallback
    when transformer weights cannot be loaded) and key-concept coverage so the
    student receives both a semantic score and concrete missing-concept hints.
    """
    cleaned_student = student_answer.strip()
    if not cleaned_student:
        missing = list(expected_keywords or [])
        return {
            "semantic_score": 0.0,
            "keyword_score": 0.0,
            "combined_score": 0.0,
            "tier": "Concept Gap Flagged",
            "matched_keywords": [],
            "missing_keywords": missing,
            "engine_used": "No input provided",
        }

    # 1. Semantic similarity via Sentence-Transformers (or TF-IDF fallback)
    model = _load_sentence_transformer() if prefer_transformer else None
    if model is not None:
        embeddings = model.encode([cleaned_student, reference_answer], normalize_embeddings=True)
        sim = float(np.dot(embeddings[0], embeddings[1]))
        sim = float(np.clip(sim, 0.0, 1.0))
        engine_used = f"Sentence-Transformers ({MODEL_NAME})"
    else:
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        tfidf = vec.fit_transform([cleaned_student, reference_answer])
        sim = float(cosine_similarity(tfidf[0:1], tfidf[1:2])[0, 0])
        sim = float(np.clip(sim, 0.0, 1.0))
        engine_used = "TF-IDF Cosine Fallback"

    # 2. Key-concept coverage check for actionable missing-term hints
    norm_student = _normalize_text(cleaned_student)
    expected = expected_keywords or []
    matched = [kw for kw in expected if _normalize_text(kw) in norm_student]
    missing = [kw for kw in expected if kw not in matched]
    kw_score = (len(matched) / len(expected)) if expected else sim

    # Combined score weights semantic meaning heavily (75%) + key concepts (25%)
    combined = round(float(np.clip(0.75 * sim + 0.25 * kw_score, 0.0, 1.0)), 3)

    if combined >= 0.72:
        tier = "Strong Concept Mastery"
    elif combined >= 0.45:
        tier = "Partial Understanding"
    else:
        tier = "Concept Gap Flagged"

    return {
        "semantic_score": round(sim, 3),
        "keyword_score": round(kw_score, 3),
        "combined_score": combined,
        "tier": tier,
        "matched_keywords": matched,
        "missing_keywords": missing,
        "engine_used": engine_used,
    }
