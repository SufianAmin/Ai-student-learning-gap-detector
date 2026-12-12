"""Unit tests for SQLite persistence, seeding, and topic-level knowledge gap detection."""

from __future__ import annotations

from pathlib import Path

from src.db import (
    get_concept_prompts,
    get_questions,
    get_student_attempts,
    list_students,
    log_attempt,
    seed_initial_data,
    upsert_student,
)
from src.gap_detector import compute_cohort_matrix, compute_topic_mastery


def test_db_seeding_and_attempt_logging(tmp_path: Path) -> None:
    db_file = tmp_path / "test.db"
    seed_initial_data(db_file)

    students = list_students(db_file)
    rolls = {s["roll_no"] for s in students}
    assert {"SP23-BCS-026", "SP23-BCS-001", "FA21-BSE-003"}.issubset(rolls)

    # Every seeded student should have a unique overall accuracy
    from src.gap_detector import compute_topic_mastery

    accuracies = [
        compute_topic_mastery(get_student_attempts(s["roll_no"], db_path=db_file))["overall_accuracy"]
        for s in students
    ]
    assert len(accuracies) == len(set(accuracies))

    questions = get_questions(db_path=db_file)
    assert len(questions) >= 36

    prompts = get_concept_prompts(db_path=db_file)
    assert len(prompts) >= 6

    upsert_student("SP23-BCS-999", "Test Learner", db_path=db_file)
    q = questions[0]
    log_attempt(
        "SP23-BCS-999",
        q["id"],
        q["subject"],
        q["topic"],
        q["difficulty"],
        q["correct_idx"],
        1,
        14.5,
        db_path=db_file,
    )
    attempts = get_student_attempts("SP23-BCS-999", db_path=db_file)
    assert len(attempts) == 1
    assert attempts[0]["is_correct"] == 1


def test_gap_detection_threshold_and_ranking() -> None:
    sample_attempts = [
        {"subject": "CS", "topic": "Algebra", "is_correct": 1, "time_taken_sec": 10.0, "difficulty": 1, "attempt_number": 1},
        {"subject": "CS", "topic": "Algebra", "is_correct": 1, "time_taken_sec": 12.0, "difficulty": 2, "attempt_number": 1},
        *[
            {"subject": "CS", "topic": "Exact70", "is_correct": 1 if i < 7 else 0, "time_taken_sec": 12.0, "difficulty": 2, "attempt_number": 1}
            for i in range(10)
        ],
        {"subject": "CS", "topic": "Recursion", "is_correct": 1, "time_taken_sec": 35.0, "difficulty": 2, "attempt_number": 1},
        {"subject": "CS", "topic": "Recursion", "is_correct": 0, "time_taken_sec": 40.0, "difficulty": 3, "attempt_number": 1},
    ]
    res = compute_topic_mastery(sample_attempts, threshold=70.0)
    gap_topics = [g["topic"] for g in res["gaps"]]
    assert "Exact70" not in gap_topics
    assert gap_topics == ["Recursion"]
    assert res["recommended_topic"]["topic"] == "Recursion"


def test_cohort_matrix_empty_and_seeded(tmp_path: Path) -> None:
    assert compute_cohort_matrix([])["student_topic_rows"] == []

    db_file = tmp_path / "cohort.db"
    seed_initial_data(db_file)
    from src.db import get_all_attempts

    cohort = compute_cohort_matrix(get_all_attempts(db_file), threshold=70.0)
    assert len(cohort["student_topic_rows"]) > 0
    assert len(cohort["topic_failure_rates"]) > 0
