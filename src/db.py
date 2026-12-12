"""SQLite persistence layer and cohort seed data for the Learning Gap Detector."""

from __future__ import annotations

import json
import os
import random
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from src.question_bank import DEFAULT_CONCEPT_PROMPTS, DEFAULT_MCQS

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "learning_gaps.db"


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Return a SQLite connection with row_factory enabled."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Create database tables if they do not exist."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS students (
                roll_no TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                program TEXT NOT NULL DEFAULT 'BSCS',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS questions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject TEXT NOT NULL,
                topic TEXT NOT NULL,
                difficulty INTEGER NOT NULL CHECK(difficulty BETWEEN 1 AND 3),
                question TEXT NOT NULL UNIQUE,
                options_json TEXT NOT NULL,
                correct_idx INTEGER NOT NULL,
                explanation TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS concept_prompts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject TEXT NOT NULL,
                topic TEXT NOT NULL,
                prompt TEXT NOT NULL UNIQUE,
                reference_answer TEXT NOT NULL,
                keywords_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                roll_no TEXT NOT NULL,
                question_id INTEGER NOT NULL,
                subject TEXT NOT NULL,
                topic TEXT NOT NULL,
                difficulty INTEGER NOT NULL,
                selected_idx INTEGER NOT NULL,
                is_correct INTEGER NOT NULL CHECK(is_correct IN (0, 1)),
                time_taken_sec REAL NOT NULL,
                attempt_number INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                FOREIGN KEY (roll_no) REFERENCES students(roll_no),
                FOREIGN KEY (question_id) REFERENCES questions(id)
            );

            CREATE TABLE IF NOT EXISTS concept_responses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                roll_no TEXT NOT NULL,
                prompt_id INTEGER NOT NULL,
                subject TEXT NOT NULL,
                topic TEXT NOT NULL,
                student_answer TEXT NOT NULL,
                semantic_score REAL NOT NULL,
                keyword_score REAL NOT NULL,
                combined_score REAL NOT NULL,
                tier TEXT NOT NULL,
                missing_keywords_json TEXT NOT NULL,
                engine_used TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (roll_no) REFERENCES students(roll_no),
                FOREIGN KEY (prompt_id) REFERENCES concept_prompts(id)
            );
            """
        )


def seed_initial_data(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Seed question bank, concept prompts, group members, and a realistic pilot cohort."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        now = datetime.now()

        # 1. Seed MCQ question bank
        for q in DEFAULT_MCQS:
            conn.execute(
                """
                INSERT OR IGNORE INTO questions
                (subject, topic, difficulty, question, options_json, correct_idx, explanation)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    q["subject"],
                    q["topic"],
                    q["difficulty"],
                    q["question"],
                    json.dumps(q["options"]),
                    q["correct_idx"],
                    q["explanation"],
                ),
            )

        # 2. Seed conceptual short-answer prompts
        for cp in DEFAULT_CONCEPT_PROMPTS:
            conn.execute(
                """
                INSERT OR IGNORE INTO concept_prompts
                (subject, topic, prompt, reference_answer, keywords_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    cp["subject"],
                    cp["topic"],
                    cp["prompt"],
                    cp["reference_answer"],
                    json.dumps(cp["keywords"]),
                ),
            )

        # 3. Seed students if empty (team members + 12 cohort peers)
        existing_students = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        if existing_students == 0:
            seed_students = [
                ("SP23-BCS-026", "Sufian Amin", "BSCS"),
                ("SP23-BCS-001", "Hissam Mohuddin", "BSCS"),
                ("FA21-BSE-003", "Khubaib Qaiser", "BSE"),
                ("SP23-BCS-004", "Ayesha Tariq", "BSCS"),
                ("SP23-BCS-007", "Bilal Ahmed", "BSCS"),
                ("SP23-BCS-011", "Zainab Raza", "BSCS"),
                ("SP23-BCS-015", "Hamza Khalid", "BSCS"),
                ("SP23-BCS-019", "Fatima Noor", "BSCS"),
                ("SP23-BCS-022", "Usman Farooq", "BSCS"),
                ("SP23-BCS-029", "Mariam Siddiqui", "BSCS"),
                ("SP23-BCS-033", "Omar Siddiq", "BSCS"),
                ("SP23-BCS-038", "Hira Mansoor", "BSCS"),
                ("SP23-BCS-041", "Saad Mehmood", "BSCS"),
                ("SP23-BCS-045", "Laiba Shakeel", "BSCS"),
                ("SP23-BCS-049", "Daniyal Shah", "BSCS"),
            ]
            for roll, name, prog in seed_students:
                conn.execute(
                    "INSERT OR IGNORE INTO students (roll_no, name, program, created_at) VALUES (?, ?, ?, ?)",
                    (roll, name, prog, now.isoformat(timespec="seconds")),
                )

            # Seed varied realistic quiz attempts so Cohort Heatmap & Skill Maps work out-of-the-box
            # Guarantee every student has a distinct overall accuracy while preserving realistic topic gaps
            rng = random.Random(42)
            questions = conn.execute("SELECT * FROM questions").fetchall()
            topics = sorted({q["topic"] for q in questions})
            team_profiles = {
                "SP23-BCS-026": {"weak": {"Recursion"}, "wrong_count": 1},           # 29/30 = 96.7%
                "SP23-BCS-001": {"weak": {"SQL Joins"}, "wrong_count": 2},           # 28/30 = 93.3%
                "FA21-BSE-003": {"weak": {"Trees & Graphs", "Normalization"}, "wrong_count": 3},  # 27/30 = 90.0%
            }
            # Distinct target correct counts (out of 36) for the 12 cohort peers -> 12 unique percentages
            peer_correct_targets = [35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 24, 21]

            for s_idx, (roll, _, _) in enumerate(seed_students):
                if roll in team_profiles:
                    profile = team_profiles[roll]
                    weak_topics = profile["weak"]
                    student_qs = [q for q in questions if q["topic"] not in {"Indexing & B-Trees", "Model Evaluation"}]
                    target_wrong = profile["wrong_count"]
                else:
                    weak_topics = set(rng.sample(topics, k=rng.choice([2, 3])))
                    student_qs = list(questions)
                    target_correct = peer_correct_targets[s_idx - 3]
                    target_wrong = len(student_qs) - target_correct

                # Prioritize placing wrong answers inside the student's weak topics (harder questions first)
                ranked_qs = sorted(
                    student_qs,
                    key=lambda q: (0 if q["topic"] in weak_topics else 1, -q["difficulty"], rng.random()),
                )
                wrong_q_ids = {q["id"] for q in ranked_qs[:target_wrong]}

                for q_idx, q in enumerate(student_qs):
                    is_weak = q["topic"] in weak_topics
                    is_correct = 0 if q["id"] in wrong_q_ids else 1
                    time_sec = round(
                        rng.uniform(26.0, 48.0) if (is_weak or is_correct == 0) else rng.uniform(7.0, 19.0),
                        1,
                    )
                    ts = (now - timedelta(days=rng.randint(1, 14), minutes=q_idx * 3)).isoformat(timespec="seconds")
                    selected = q["correct_idx"] if is_correct else (q["correct_idx"] + 1) % 4
                    conn.execute(
                        """
                        INSERT INTO attempts
                        (roll_no, question_id, subject, topic, difficulty, selected_idx, is_correct, time_taken_sec, attempt_number, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            roll,
                            q["id"],
                            q["subject"],
                            q["topic"],
                            q["difficulty"],
                            selected,
                            is_correct,
                            time_sec,
                            1,
                            ts,
                        ),
                    )


def upsert_student(roll_no: str, name: str, program: str = "BSCS", db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Fetch or create a student record by roll number."""
    roll_no = roll_no.strip().upper()
    name = name.strip() or roll_no
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM students WHERE roll_no = ?", (roll_no,)).fetchone()
        if row is None:
            now = datetime.now().isoformat(timespec="seconds")
            conn.execute(
                "INSERT INTO students (roll_no, name, program, created_at) VALUES (?, ?, ?, ?)",
                (roll_no, name, program, now),
            )
            row = conn.execute("SELECT * FROM students WHERE roll_no = ?", (roll_no,)).fetchone()
        return dict(row)


def list_students(db_path: str | Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM students ORDER BY roll_no").fetchall()
        return [dict(r) for r in rows]


def get_subjects_and_topics(db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, list[str]]:
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT DISTINCT subject, topic FROM questions ORDER BY subject, topic").fetchall()
    mapping: dict[str, list[str]] = {}
    for r in rows:
        mapping.setdefault(r["subject"], []).append(r["topic"])
    return mapping


def get_questions(
    subject: str | None = None,
    topic: str | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    query = "SELECT * FROM questions WHERE 1=1"
    params: list[Any] = []
    if subject and subject != "All Subjects":
        query += " AND subject = ?"
        params.append(subject)
    if topic and topic != "All Topics":
        query += " AND topic = ?"
        params.append(topic)
    query += " ORDER BY subject, topic, difficulty, id"
    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    result = []
    for r in rows:
        item = dict(r)
        item["options"] = json.loads(item["options_json"])
        result.append(item)
    return result


def add_question(
    subject: str,
    topic: str,
    difficulty: int,
    question: str,
    options: list[str],
    correct_idx: int,
    explanation: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO questions (subject, topic, difficulty, question, options_json, correct_idx, explanation)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (subject.strip(), topic.strip(), int(difficulty), question.strip(), json.dumps(options), int(correct_idx), explanation.strip()),
        )


def log_attempt(
    roll_no: str,
    question_id: int,
    subject: str,
    topic: str,
    difficulty: int,
    selected_idx: int,
    is_correct: int,
    time_taken_sec: float,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    roll_no = roll_no.strip().upper()
    with get_connection(db_path) as conn:
        prev = conn.execute(
            "SELECT COUNT(*) FROM attempts WHERE roll_no = ? AND question_id = ?",
            (roll_no, question_id),
        ).fetchone()[0]
        conn.execute(
            """
            INSERT INTO attempts
            (roll_no, question_id, subject, topic, difficulty, selected_idx, is_correct, time_taken_sec, attempt_number, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                roll_no,
                question_id,
                subject,
                topic,
                int(difficulty),
                int(selected_idx),
                int(is_correct),
                round(float(time_taken_sec), 2),
                prev + 1,
                datetime.now().isoformat(timespec="seconds"),
            ),
        )


def get_student_attempts(roll_no: str, db_path: str | Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT a.*, q.question
            FROM attempts a
            JOIN questions q ON a.question_id = q.id
            WHERE a.roll_no = ?
            ORDER BY a.created_at DESC, a.id DESC
            """,
            (roll_no.strip().upper(),),
        ).fetchall()
    return [dict(r) for r in rows]


def get_all_attempts(db_path: str | Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT a.*, s.name AS student_name
            FROM attempts a
            JOIN students s ON a.roll_no = s.roll_no
            ORDER BY a.created_at DESC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def get_concept_prompts(subject: str | None = None, db_path: str | Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    query = "SELECT * FROM concept_prompts"
    params: list[Any] = []
    if subject and subject != "All Subjects":
        query += " WHERE subject = ?"
        params.append(subject)
    query += " ORDER BY subject, topic"
    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    out = []
    for r in rows:
        item = dict(r)
        item["keywords"] = json.loads(item["keywords_json"])
        out.append(item)
    return out


def log_concept_response(
    roll_no: str,
    prompt_id: int,
    subject: str,
    topic: str,
    student_answer: str,
    semantic_score: float,
    keyword_score: float,
    combined_score: float,
    tier: str,
    missing_keywords: list[str],
    engine_used: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO concept_responses
            (roll_no, prompt_id, subject, topic, student_answer, semantic_score, keyword_score, combined_score, tier, missing_keywords_json, engine_used, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                roll_no.strip().upper(),
                prompt_id,
                subject,
                topic,
                student_answer.strip(),
                round(float(semantic_score), 4),
                round(float(keyword_score), 4),
                round(float(combined_score), 4),
                tier,
                json.dumps(missing_keywords),
                engine_used,
                datetime.now().isoformat(timespec="seconds"),
            ),
        )


def get_student_concept_responses(roll_no: str, db_path: str | Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT c.*, p.prompt
            FROM concept_responses c
            JOIN concept_prompts p ON c.prompt_id = p.id
            WHERE c.roll_no = ?
            ORDER BY c.created_at DESC
            """,
            (roll_no.strip().upper(),),
        ).fetchall()
    out = []
    for r in rows:
        item = dict(r)
        item["missing_keywords"] = json.loads(item["missing_keywords_json"])
        out.append(item)
    return out
