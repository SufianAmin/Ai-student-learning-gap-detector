"""Topic-level knowledge gap detection and recommendation engine."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from src.question_bank import STUDY_RESOURCES

DEFAULT_MASTERY_THRESHOLD = 70.0


def compute_topic_mastery(
    attempts: list[dict[str, Any]],
    threshold: float = DEFAULT_MASTERY_THRESHOLD,
) -> dict[str, Any]:
    """
    Aggregate quiz attempts by (subject, topic) and flag knowledge gaps.

    Gap rule: Gap(topic) = 1 if accuracy_pct < threshold else 0.
    Also computes a composite severity score combining inaccuracy, normalized
    response time, and difficulty weighting so weakest topics rank first.
    """
    if not attempts:
        return {
            "overall_accuracy": 0.0,
            "total_attempts": 0,
            "topics": [],
            "gaps": [],
            "recommended_topic": None,
        }

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    total_correct = 0
    for row in attempts:
        grouped[(row["subject"], row["topic"])].append(row)
        total_correct += int(row["is_correct"])

    topic_summaries: list[dict[str, Any]] = []
    for (subject, topic), rows in grouped.items():
        n = len(rows)
        correct = sum(int(r["is_correct"]) for r in rows)
        accuracy_pct = round((correct / n) * 100.0, 1)
        avg_time = round(sum(float(r["time_taken_sec"]) for r in rows) / n, 1)
        avg_diff = round(sum(float(r["difficulty"]) for r in rows) / n, 2)
        max_attempt = max(int(r.get("attempt_number", 1)) for r in rows)

        # Normalized components in [0, 1] for composite gap severity
        inaccuracy_n = 1.0 - (accuracy_pct / 100.0)
        time_n = min(avg_time / 60.0, 1.0)
        diff_n = (avg_diff - 1.0) / 2.0  # difficulty in [1, 3] -> [0, 1]
        composite_gap_score = round(0.65 * inaccuracy_n + 0.20 * time_n + 0.15 * diff_n, 3)

        is_gap = accuracy_pct < threshold
        resource = STUDY_RESOURCES.get(
            topic,
            {
                "summary": f"Review core concepts and worked examples for {topic}.",
                "tip": "Attempt medium-difficulty problems without time pressure first.",
                "duration": "20 min",
            },
        )
        topic_summaries.append(
            {
                "subject": subject,
                "topic": topic,
                "attempts": n,
                "correct": correct,
                "accuracy_pct": accuracy_pct,
                "avg_time_sec": avg_time,
                "avg_difficulty": avg_diff,
                "max_attempt_number": max_attempt,
                "composite_gap_score": composite_gap_score,
                "is_gap": is_gap,
                "status": "Knowledge Gap" if is_gap else "Mastered",
                "resource": resource,
            }
        )

    # Sort ascending by accuracy (weakest first), breaking ties by higher composite severity
    topic_summaries.sort(key=lambda t: (t["accuracy_pct"], -t["composite_gap_score"], t["topic"]))
    gaps = [t for t in topic_summaries if t["is_gap"]]
    overall_accuracy = round((total_correct / len(attempts)) * 100.0, 1)

    return {
        "overall_accuracy": overall_accuracy,
        "total_attempts": len(attempts),
        "topics": topic_summaries,
        "gaps": gaps,
        "recommended_topic": gaps[0] if gaps else None,
    }


def compute_cohort_matrix(all_attempts: list[dict[str, Any]], threshold: float = DEFAULT_MASTERY_THRESHOLD) -> dict[str, Any]:
    """Compute student-by-topic accuracy records and topic-level failure rates."""
    if not all_attempts:
        return {"student_topic_rows": [], "topic_failure_rates": [], "at_risk_students": []}

    by_student: dict[str, dict[str, Any]] = {}
    for row in all_attempts:
        roll = row["roll_no"]
        if roll not in by_student:
            by_student[roll] = {"name": row.get("student_name", roll), "attempts": []}
        by_student[roll]["attempts"].append(row)

    student_topic_rows = []
    at_risk_students = []
    topic_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"total_students": 0, "gap_students": 0})

    for roll, info in sorted(by_student.items()):
        summary = compute_topic_mastery(info["attempts"], threshold=threshold)
        for t in summary["topics"]:
            student_topic_rows.append(
                {
                    "roll_no": roll,
                    "student_name": info["name"],
                    "subject": t["subject"],
                    "topic": t["topic"],
                    "accuracy_pct": t["accuracy_pct"],
                    "is_gap": t["is_gap"],
                }
            )
            topic_stats[t["topic"]]["total_students"] += 1
            if t["is_gap"]:
                topic_stats[t["topic"]]["gap_students"] += 1

        if summary["overall_accuracy"] < threshold or len(summary["gaps"]) >= 3:
            weakest = summary["gaps"][0]["topic"] if summary["gaps"] else "None"
            at_risk_students.append(
                {
                    "roll_no": roll,
                    "student_name": info["name"],
                    "overall_accuracy": summary["overall_accuracy"],
                    "gap_count": len(summary["gaps"]),
                    "weakest_topic": weakest,
                }
            )

    topic_failure_rates = []
    for topic, counts in topic_stats.items():
        rate = round((counts["gap_students"] / max(counts["total_students"], 1)) * 100.0, 1)
        topic_failure_rates.append(
            {
                "topic": topic,
                "students_assessed": counts["total_students"],
                "students_with_gap": counts["gap_students"],
                "gap_rate_pct": rate,
            }
        )
    topic_failure_rates.sort(key=lambda x: -x["gap_rate_pct"])
    at_risk_students.sort(key=lambda x: (x["overall_accuracy"], -x["gap_count"]))

    return {
        "student_topic_rows": student_topic_rows,
        "topic_failure_rates": topic_failure_rates,
        "at_risk_students": at_risk_students,
    }
