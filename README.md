# AI-Based Student Learning Gap Detector

**Course:** Artificial Intelligence (AI)  
**Instructor:** Mam Syeda Rubab  
**Group Members:**
- **Sufian Amin** (`SP23-BCS-026`)
- **Hissam Mohuddin** (`SP23-BCS-001`)
- **Khubaib Qaiser** (`FA21-BSE-003`)

---

## Project Overview
Single overall exam percentages hide which specific concepts a student has mastered or failed. This system provides:
1. **Topic-Level Knowledge Gap Detection (`src/gap_detector.py`):** Computes per-topic accuracy, flags topics below a configurable `70%` mastery threshold, and ranks the weakest topic for next practice with study tips.
2. **Predictive ML Risk Model (`src/ml_predictor.py`):** Compares Logistic Regression, Random Forest, and Gradient Boosting using leak-free `GroupKFold` validation (grouped by `student_id`) over behavioral features—accuracy, response latency, difficulty level, attempt count, and NLP concept score.
3. **NLP Semantic Concept Grader (`src/nlp_grader.py`):** Evaluates short written explanations using **Sentence-Transformers (`all-MiniLM-L6-v2`)** cosine similarity plus key-concept coverage (with automatic TF-IDF fallback if offline).
4. **Streamlit Portal (`app.py`) + SQLite (`src/db.py`):** Separate **Student Portal** (Skill Map, Timed Quiz, NLP Concept Check, AI Risk Predictor, History) and **Teacher Portal** (Cohort Heatmap, At-Risk Alerts, ML Benchmark Metrics, Question Bank Manager).

---

## Quick Start

```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Run automated tests
pytest -v

# 3. Launch the Streamlit web app
streamlit run app.py
```

If setting up from scratch:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
