"""Streamlit application for the AI-Based Student Learning Gap Detector."""

from __future__ import annotations

import time
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.db import (
    add_question,
    get_all_attempts,
    get_concept_prompts,
    get_questions,
    get_student_attempts,
    get_student_concept_responses,
    get_subjects_and_topics,
    list_students,
    log_attempt,
    log_concept_response,
    seed_initial_data,
    upsert_student,
)
from src.gap_detector import DEFAULT_MASTERY_THRESHOLD, compute_cohort_matrix, compute_topic_mastery
from src.ml_predictor import load_or_train_model, predict_topic_risk, train_and_evaluate_models
from src.nlp_grader import evaluate_conceptual_answer

st.set_page_config(
    page_title="AI Student Learning Gap Detector",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize database and ensure ML model exists
seed_initial_data()
_, INITIAL_METRICS = load_or_train_model()

# Subtle custom styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .metric-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.9rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_sidebar() -> tuple[str, dict, float]:
    with st.sidebar:
        st.title("🎓 Learning Gap Detector")
        st.caption(
            "**Course:** Artificial Intelligence  \n"
            "**Instructor:** Mam Syeda Rubab  \n"
            "**Team:** Sufian Amin (`SP23-BCS-026`),  \n"
            "Hissam Mohuddin (`SP23-BCS-001`),  \n"
            "Khubaib Qaiser (`FA21-BSE-003`)"
        )
        st.divider()

        role = st.radio("Select Portal", ["Student Portal", "Teacher Portal (Instructor)"], index=0)
        threshold = st.slider("Mastery Threshold (%)", min_value=50, max_value=85, value=int(DEFAULT_MASTERY_THRESHOLD), step=5)

        students = list_students()
        student_options = {f"{s['roll_no']} — {s['name']}": s for s in students}
        default_idx = next((i for i, s in enumerate(students) if s["roll_no"] == "SP23-BCS-026"), 0)
        selected_student = students[default_idx]

        if role == "Student Portal":
            st.subheader("Student Sign-In")
            choice = st.selectbox("Active Student", list(student_options.keys()), index=default_idx)
            selected_student = student_options[choice]

            with st.expander("Register New Student"):
                new_roll = st.text_input("Roll Number", placeholder="e.g., SP23-BCS-055")
                new_name = st.text_input("Full Name", placeholder="e.g., Ali Hassan")
                new_prog = st.selectbox("Program", ["BSCS", "BSE", "BSAI"])
                if st.button("Add & Switch Student", width="stretch"):
                    if new_roll.strip():
                        upsert_student(new_roll, new_name, new_prog)
                        st.success(f"Registered {new_roll.upper()}")
                        st.rerun()
                    else:
                        st.warning("Enter a valid roll number.")

        return role, selected_student, float(threshold)


def render_student_overview(student: dict, threshold: float) -> None:
    attempts = get_student_attempts(student["roll_no"])
    concept_logs = get_student_concept_responses(student["roll_no"])
    summary = compute_topic_mastery(attempts, threshold=threshold)

    st.subheader(f"📊 Skill Map & Diagnostics — {student['name']} (`{student['roll_no']}`)")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Overall Accuracy", f"{summary['overall_accuracy']}%")
    c2.metric("Questions Attempted", summary["total_attempts"])
    c3.metric("Knowledge Gaps (< {0:.0f}%)".format(threshold), len(summary["gaps"]))
    weakest_label = summary["recommended_topic"]["topic"] if summary["recommended_topic"] else "None 🎉"
    c4.metric("Recommended Next", weakest_label)

    if not summary["topics"]:
        st.info("No quiz attempts recorded yet. Go to **Take Topic Quiz** to generate your Skill Map!")
        return

    df_topics = pd.DataFrame(summary["topics"])

    col_left, col_right = st.columns([1.35, 1.0])
    with col_left:
        fig_bar = px.bar(
            df_topics,
            x="accuracy_pct",
            y="topic",
            orientation="h",
            color="status",
            color_discrete_map={"Knowledge Gap": "#e11d48", "Mastered": "#059669"},
            hover_data=["subject", "attempts", "avg_time_sec", "avg_difficulty"],
            title=f"Topic-Level Mastery vs. {threshold:.0f}% Threshold",
            labels={"accuracy_pct": "Accuracy (%)", "topic": "Topic", "status": ""},
        )
        fig_bar.add_vline(
            x=threshold,
            line_dash="dash",
            line_width=2,
            line_color="#f59e0b",
            layer="below",
            annotation_text=f"Threshold ({threshold:.0f}%)",
            annotation_position="top",
            annotation_yshift=8,
            annotation_font=dict(color="#f59e0b", size=12),
        )
        fig_bar.update_layout(
            xaxis_range=[0, 108],
            height=460,
            margin=dict(l=10, r=20, t=70, b=55),
            legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5, title_text=""),
        )
        st.plotly_chart(fig_bar, width="stretch")

    with col_right:
        fig_radar = go.Figure()
        fig_radar.add_trace(
            go.Scatterpolar(
                r=df_topics["accuracy_pct"].tolist(),
                theta=df_topics["topic"].tolist(),
                fill="toself",
                name="Student Mastery",
                line_color="#4f46e5",
            )
        )
        fig_radar.add_trace(
            go.Scatterpolar(
                r=[threshold] * len(df_topics),
                theta=df_topics["topic"].tolist(),
                name=f"Threshold ({threshold:.0f}%)",
                line=dict(color="#f59e0b", dash="dash"),
            )
        )
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            title="Mastery Radar Profile",
            height=460,
            margin=dict(l=65, r=65, t=60, b=55),
            legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_radar, width="stretch")

    # Recommended practice banner
    rec = summary["recommended_topic"]
    if rec:
        res = rec["resource"]
        st.error(
            f"**Priority Knowledge Gap Detected: {rec['topic']} ({rec['subject']}) — {rec['accuracy_pct']}% accuracy**\n\n"
            f"- **What to Review ({res['duration']}):** {res['summary']}\n"
            f"- **Study Tip:** {res['tip']}"
        )
    else:
        st.success("All attempted topics meet or exceed the mastery threshold!")

    st.markdown("#### Detailed Topic Breakdown")
    display_cols = ["subject", "topic", "attempts", "correct", "accuracy_pct", "avg_time_sec", "avg_difficulty", "composite_gap_score", "status"]
    st.dataframe(df_topics[display_cols], width="stretch", hide_index=True)

    if concept_logs:
        st.markdown("#### Recent NLP Conceptual Evaluations")
        df_c = pd.DataFrame(concept_logs)[["subject", "topic", "combined_score", "tier", "engine_used", "created_at"]]
        st.dataframe(df_c, width="stretch", hide_index=True)


def render_quiz_runner(student: dict) -> None:
    st.subheader("📝 Interactive Topic Quiz (With Response-Time Telemetry)")
    subject_map = get_subjects_and_topics()
    subjects = list(subject_map.keys())

    c1, c2, c3 = st.columns([1.2, 1.2, 0.8])
    chosen_subject = c1.selectbox("Subject", subjects)
    topic_choices = ["All Topics"] + subject_map[chosen_subject]
    chosen_topic = c2.selectbox("Topic", topic_choices)

    if "quiz_state" not in st.session_state:
        st.session_state.quiz_state = None

    if c3.button("Start / Reset Quiz", type="primary", width="stretch"):
        qs = get_questions(subject=chosen_subject, topic=chosen_topic)
        st.session_state.quiz_state = {
            "roll_no": student["roll_no"],
            "questions": qs,
            "idx": 0,
            "q_start_time": time.time(),
            "results": [],
        }
        st.rerun()

    state = st.session_state.quiz_state
    if state is None or state["roll_no"] != student["roll_no"]:
        st.info("Choose a subject and topic above, then click **Start / Reset Quiz**.")
        return

    qs = state["questions"]
    idx = state["idx"]

    if idx >= len(qs):
        st.success("Quiz Completed! All responses and response times were saved to SQLite.")
        res_df = pd.DataFrame(state["results"])
        if not res_df.empty:
            acc = round(res_df["is_correct"].mean() * 100, 1)
            avg_t = round(res_df["time_taken_sec"].mean(), 1)
            m1, m2, m3 = st.columns(3)
            m1.metric("Quiz Score", f"{int(res_df['is_correct'].sum())} / {len(res_df)} ({acc}%)")
            m2.metric("Avg. Time / Question", f"{avg_t} sec")
            m3.metric("Saved To", "SQLite (attempts)")
            st.dataframe(res_df[["topic", "difficulty", "is_correct", "time_taken_sec", "feedback"]], width="stretch", hide_index=True)
        return

    q = qs[idx]
    st.progress((idx) / len(qs), text=f"Question {idx + 1} of {len(qs)} — Topic: {q['topic']} (Difficulty {q['difficulty']}/3)")
    st.markdown(f"### {q['question']}")

    selected = st.radio("Choose an answer:", q["options"], index=None, key=f"q_radio_{q['id']}_{idx}")
    if st.button("Submit Answer", type="primary"):
        if selected is None:
            st.warning("Please select an option before submitting.")
            return
        elapsed = max(1.0, round(time.time() - state["q_start_time"], 1))
        selected_idx = q["options"].index(selected)
        is_correct = 1 if selected_idx == q["correct_idx"] else 0

        log_attempt(
            roll_no=student["roll_no"],
            question_id=q["id"],
            subject=q["subject"],
            topic=q["topic"],
            difficulty=q["difficulty"],
            selected_idx=selected_idx,
            is_correct=is_correct,
            time_taken_sec=elapsed,
        )

        feedback = "Correct!" if is_correct else f"Incorrect (Correct: {q['options'][q['correct_idx']]})."
        state["results"].append(
            {
                "topic": q["topic"],
                "difficulty": q["difficulty"],
                "is_correct": is_correct,
                "time_taken_sec": elapsed,
                "feedback": f"{feedback} {q['explanation']}",
            }
        )
        state["idx"] += 1
        state["q_start_time"] = time.time()
        st.rerun()


def render_nlp_evaluator(student: dict) -> None:
    st.subheader("🗣️ Conceptual Explanation Grader (Sentence-Transformers NLP)")
    prompts = get_concept_prompts()
    prompt_map = {f"[{p['subject']}] {p['topic']} — {p['prompt'][:60]}...": p for p in prompts}

    chosen_label = st.selectbox("Select Concept Prompt", list(prompt_map.keys()))
    cp = prompt_map[chosen_label]

    st.info(f"**Prompt ({cp['topic']}):** {cp['prompt']}")
    answer_text = st.text_area(
        "Explain the concept in your own words:",
        height=135,
        placeholder="Type a clear explanation covering how and why the concept works...",
    )

    if st.button("Evaluate Explanation with AI", type="primary"):
        if not answer_text.strip():
            st.warning("Please write an explanation first.")
            return
        with st.spinner("Computing semantic embeddings and keyword alignment..."):
            result = evaluate_conceptual_answer(
                student_answer=answer_text,
                reference_answer=cp["reference_answer"],
                expected_keywords=cp["keywords"],
            )
            log_concept_response(
                roll_no=student["roll_no"],
                prompt_id=cp["id"],
                subject=cp["subject"],
                topic=cp["topic"],
                student_answer=answer_text,
                semantic_score=result["semantic_score"],
                keyword_score=result["keyword_score"],
                combined_score=result["combined_score"],
                tier=result["tier"],
                missing_keywords=result["missing_keywords"],
                engine_used=result["engine_used"],
            )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Combined Score", f"{round(result['combined_score'] * 100)}%")
        c2.metric("Semantic Similarity", f"{round(result['semantic_score'] * 100)}%")
        c3.metric("Concept Keywords", f"{round(result['keyword_score'] * 100)}%")
        c4.metric("Feedback Tier", result["tier"])

        st.caption(f"NLP Engine Used: `{result['engine_used']}`")

        if result["missing_keywords"]:
            st.warning(f"**Missing Key Concepts to Include:** {', '.join(result['missing_keywords'])}")
        else:
            st.success("All core expected concepts were covered!")

        with st.expander("View Reference Answer"):
            st.write(cp["reference_answer"])


def render_risk_predictor(student: dict, threshold: float) -> None:
    st.subheader("🤖 Early Learning-Gap Risk Predictor (`scikit-learn`)")
    attempts = get_student_attempts(student["roll_no"])
    concept_logs = get_student_concept_responses(student["roll_no"])
    summary = compute_topic_mastery(attempts, threshold=threshold)

    avg_sem = (
        round(sum(c["combined_score"] for c in concept_logs) / len(concept_logs), 3)
        if concept_logs
        else 0.70
    )

    if summary["topics"]:
        st.markdown("#### Live Risk Forecast Across Your Topics")
        risk_rows = []
        for t in summary["topics"]:
            pred = predict_topic_risk(
                prior_topic_acc=t["accuracy_pct"],
                overall_student_acc=summary["overall_accuracy"],
                avg_time_sec=t["avg_time_sec"],
                difficulty_level=t["avg_difficulty"],
                attempt_count=t["max_attempt_number"],
                semantic_score=avg_sem,
            )
            risk_rows.append(
                {
                    "Subject": t["subject"],
                    "Topic": t["topic"],
                    "Current Accuracy (%)": t["accuracy_pct"],
                    "Avg Time (sec)": t["avg_time_sec"],
                    "Predicted Gap Risk (%)": pred["risk_probability_pct"],
                    "Risk Level": pred["risk_level"],
                }
            )
        df_risk = pd.DataFrame(risk_rows).sort_values("Predicted Gap Risk (%)", ascending=False)
        st.dataframe(df_risk, width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### Interactive Behavioral Risk Simulator (What-If Analysis)")
    col1, col2, col3 = st.columns(3)
    sim_topic_acc = col1.slider("Prior Topic Accuracy (%)", 10, 100, 62)
    sim_overall_acc = col1.slider("Overall Accuracy (%)", 20, 100, 74)
    sim_time = col2.slider("Avg. Response Time (sec)", 5, 70, 34)
    sim_diff = col2.select_slider("Difficulty Level", options=[1, 2, 3], value=2)
    sim_attempts = col3.slider("Prior Attempts", 1, 5, 1)
    sim_sem = col3.slider("NLP Concept Score", 0.0, 1.0, 0.58, step=0.02)

    sim_res = predict_topic_risk(sim_topic_acc, sim_overall_acc, sim_time, sim_diff, sim_attempts, sim_sem)
    st.info(
        f"**Predicted Risk Probability:** `{sim_res['risk_probability_pct']}%` "
        f"(**{sim_res['risk_level']}**) — Model: `{sim_res['model_used']}`"
    )


def render_student_history(student: dict) -> None:
    st.subheader(f"📜 Attempt History — {student['name']}")
    attempts = get_student_attempts(student["roll_no"])
    if not attempts:
        st.info("No MCQ attempts logged yet.")
    else:
        df = pd.DataFrame(attempts)[["created_at", "subject", "topic", "difficulty", "is_correct", "time_taken_sec", "attempt_number", "question"]]
        st.dataframe(df, width="stretch", hide_index=True)


def render_teacher_cohort(threshold: float) -> None:
    st.subheader("🏫 Cohort Analytics & Class-Wide Knowledge Gap Heatmap")
    all_attempts = get_all_attempts()
    cohort = compute_cohort_matrix(all_attempts, threshold=threshold)

    if not cohort["student_topic_rows"]:
        st.info("No cohort attempts available.")
        return

    df_st = pd.DataFrame(cohort["student_topic_rows"])
    df_rates = pd.DataFrame(cohort["topic_failure_rates"])
    df_risk = pd.DataFrame(cohort["at_risk_students"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students Assessed", df_st["roll_no"].nunique())
    c2.metric("Total Logged Responses", len(all_attempts))
    c3.metric("At-Risk Students", len(df_risk))
    top_weak = df_rates.iloc[0]["topic"] if not df_rates.empty else "—"
    c4.metric("Hardest Class Topic", top_weak)

    pivot = df_st.pivot_table(index="student_name", columns="topic", values="accuracy_pct", aggfunc="mean")
    fig_hm = px.imshow(
        pivot,
        text_auto=".0f",
        aspect="auto",
        color_continuous_scale="RdYlGn",
        range_color=[20, 100],
        title="Student × Topic Mastery Heatmap (% Accuracy)",
        labels=dict(x="Topic", y="Student", color="Accuracy %"),
    )
    fig_hm.update_layout(height=470, margin=dict(l=10, r=10, t=45, b=10))
    st.plotly_chart(fig_hm, width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Topic-Wise Gap Rate Across Class")
        fig_tr = px.bar(
            df_rates,
            x="gap_rate_pct",
            y="topic",
            orientation="h",
            color="gap_rate_pct",
            color_continuous_scale="Reds",
            labels={"gap_rate_pct": "% of Students Below Threshold", "topic": "Topic"},
        )
        fig_tr.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_tr, width="stretch")

    with col_b:
        st.markdown("#### Flagged At-Risk Students")
        if df_risk.empty:
            st.success("No students currently flagged at risk.")
        else:
            st.dataframe(df_risk, width="stretch", hide_index=True)


def render_teacher_ml_eval() -> None:
    st.subheader("📈 ML Model Comparison & Leak-Free Validation")
    col_btn, col_info = st.columns([0.3, 0.7])
    if col_btn.button("Retrain & Re-Evaluate Models", type="primary"):
        with st.spinner("Training Logistic Regression, Random Forest, and Gradient Boosting with GroupKFold..."):
            metrics = train_and_evaluate_models()
        st.success(f"Retrained! Best model: {metrics['best_model_name']}")
    else:
        _, metrics = load_or_train_model()

    col_info.caption(
        f"Student-grouped evaluation (`GroupShuffleSplit` + 5-fold `GroupKFold` by `student_id`): "
        f"**{metrics['n_train_students']}** training students, **{metrics['n_test_students']}** unseen test students "
        f"({metrics['n_total_records']} behavioral records, {metrics['positive_rate_pct']}% positive gap rate)."
    )

    c1, c2 = st.columns([1.2, 1.0])
    with c1:
        st.markdown("#### Model Benchmark (Unseen Test Students)")
        df_comp = pd.DataFrame(metrics["comparison"])
        st.dataframe(df_comp, width="stretch", hide_index=True)

        st.markdown("#### Behavioral Feature Importances")
        df_imp = pd.DataFrame(metrics["feature_importance"])
        fig_imp = px.bar(
            df_imp,
            x="importance",
            y="label",
            orientation="h",
            color="importance",
            color_continuous_scale="Blues",
            labels={"importance": "Normalized Importance", "label": "Feature"},
        )
        fig_imp.update_layout(height=310, margin=dict(l=10, r=10, t=15, b=10), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_imp, width="stretch")

    with c2:
        st.markdown(f"#### Confusion Matrix — {metrics['best_model_name']}")
        cm = metrics["confusion_matrix"]
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Pred: Safe", "Pred: At-Risk"],
            y=["Actual: Safe", "Actual: At-Risk"],
            color_continuous_scale="Blues",
        )
        fig_cm.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_cm, width="stretch")


def render_teacher_question_bank() -> None:
    st.subheader("📚 Manage Question Bank")
    subject_map = get_subjects_and_topics()
    with st.expander("Add a New MCQ Question"):
        subj = st.selectbox("Subject", list(subject_map.keys()), key="add_q_subj")
        topic = st.selectbox("Topic", subject_map[subj], key="add_q_topic")
        diff = st.select_slider("Difficulty", options=[1, 2, 3], value=2, key="add_q_diff")
        q_text = st.text_input("Question Text")
        opt0 = st.text_input("Option A")
        opt1 = st.text_input("Option B")
        opt2 = st.text_input("Option C")
        opt3 = st.text_input("Option D")
        correct = st.selectbox("Correct Option", [0, 1, 2, 3], format_func=lambda i: ["Option A", "Option B", "Option C", "Option D"][i])
        expl = st.text_input("Explanation")
        if st.button("Save Question to SQLite", type="primary"):
            if q_text.strip() and all(o.strip() for o in [opt0, opt1, opt2, opt3]):
                add_question(subj, topic, diff, q_text, [opt0, opt1, opt2, opt3], correct, expl)
                st.success("Question added!")
                st.rerun()
            else:
                st.warning("Fill out the question and all 4 options.")

    qs = get_questions()
    df_q = pd.DataFrame(qs)[["id", "subject", "topic", "difficulty", "question"]]
    st.dataframe(df_q, width="stretch", hide_index=True)


def main() -> None:
    role, student, threshold = render_sidebar()
    st.title("AI-Based Student Learning Gap Detector")

    if role == "Student Portal":
        tabs = st.tabs(["Skill Map & Overview", "Take Topic Quiz", "Concept Check (NLP)", "AI Risk Predictor", "Attempt History"])
        with tabs[0]:
            render_student_overview(student, threshold)
        with tabs[1]:
            render_quiz_runner(student)
        with tabs[2]:
            render_nlp_evaluator(student)
        with tabs[3]:
            render_risk_predictor(student, threshold)
        with tabs[4]:
            render_student_history(student)
    else:
        tabs = st.tabs(["Cohort Heatmap & Alerts", "ML Model Evaluation", "Manage Question Bank"])
        with tabs[0]:
            render_teacher_cohort(threshold)
        with tabs[1]:
            render_teacher_ml_eval()
        with tabs[2]:
            render_teacher_question_bank()


if __name__ == "__main__":
    main()
