# Marketplace Compliance AI

AI-powered marketplace listing moderation: rules → ML → (later) LLM → risk scoring → human review.

## Architecture (target state)

```
Listing → Preprocess → Rules → ML/LLM → Risk score → Decision → Dashboard / Review queue
```

**Build in phases.** Do not implement everything at once.

## Phase 1 — MVP (current focus)

| Step | Task | Status |
|------|------|--------|
| 1 | Policy taxonomy | `docs/POLICY_TAXONOMY.md` |
| 2 | Dataset (`title`, `description`, `category`, `label`) | Raw catalog: `data/raw/dataset/train.csv` (~2.25M rows) — see `docs/DATASET_NOTES.md` |
| 3 | Rule engine (`src/rules.py`) | Done — run `python -m src.run_rules` |
| 4 | TF-IDF + Logistic Regression + metrics | Done — `pip install -r requirements.txt` then `python -m src.run_train` |
| 5 | LLM moderation layer | Phase 2 |
| 6 | Explainable JSON output | Done (`src/moderate.py`) |
| 7 | Streamlit dashboard | Done — `streamlit run app/dashboard.py` |
| 8 | Human review queue | Done (dashboard **Review queue** tab) |
| 9 | Seller risk scoring | Phase 3 |
| 10 | RAG + policy docs | Phase 3 |

## Project layout (planned)

```
marketplace_compliance_ai/
├── docs/                 # Policy taxonomy, design notes
├── data/
│   ├── samples/          # Small labeled CSV for dev
│   ├── raw/              # Downloaded Kaggle data (gitignored)
│   └── processed/        # Cleaned training files
├── src/
│   ├── rules.py          # Keyword / heuristic engine
│   ├── preprocess.py
│   ├── train.py          # ML baseline
│   ├── predict.py
│   └── explain.py        # Structured reasons
├── app/
│   └── dashboard.py      # Streamlit
├── tests/
├── requirements.txt
└── README.md
```

## Quick start

```powershell
cd c:\Users\shahs\Desktop\marketplace_compliance_ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Rules only
python -m src.run_rules

# Train ML model (needs labeled CSV)
python -m src.run_train

# Rules + ML together
python -m src.run_moderate

# Dashboard (use python -m on Windows if `streamlit` is not on PATH)
python -m streamlit run app/dashboard.py

# Export rows to label manually
python scripts/export_labeling_batch.py --n 50
```

## Resume bullet (when Phase 1–2 are done)

Built an AI marketplace compliance pipeline combining rule-based filtering, NLP classification, and LLM review with explainable outputs and moderation metrics.
