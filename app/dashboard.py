"""
Streamlit dashboard for marketplace listing moderation.

Run from repo root:
  streamlit run app/dashboard.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.batch import load_listings_dataframe, moderate_dataframe
from src.moderate import moderate
SAMPLE_PATH = REPO_ROOT / "data" / "samples" / "listings_sample.csv"
BATCH_DEMO_PATH = REPO_ROOT / "data" / "samples" / "batch_analyze.csv"
CATALOG_PATH = REPO_ROOT / "data" / "processed" / "catalog_sample_10k.csv"
METRICS_PATH = REPO_ROOT / "models" / "training_metrics.json"
MODEL_PATH = REPO_ROOT / "models" / "listing_classifier.joblib"

st.set_page_config(
    page_title="Marketplace Compliance AI",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Marketplace Compliance Dashboard")
st.caption("Rules + ML moderation with explainability and human review queue")


def load_metrics() -> dict | None:
    if METRICS_PATH.is_file():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return None


with st.sidebar:
    st.header("Settings")
    use_ml = st.toggle("Use ML model", value=MODEL_PATH.is_file())
    if not MODEL_PATH.is_file():
        st.warning("No trained model. Run: `python -m src.run_train`")
    confidence_threshold = st.slider(
        "Review queue: max confidence",
        min_value=0.5,
        max_value=0.99,
        value=0.75,
        help="Listings below this confidence go to human review.",
    )
    max_rows = st.number_input("Max rows to process", min_value=10, max_value=5000, value=200)

    if st.button("Retrain ML model"):
        with st.spinner("Training..."):
            proc = subprocess.run(
                [sys.executable, "-m", "src.run_train"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
        if proc.returncode == 0:
            st.success("Model retrained.")
            st.code(proc.stdout[-800:] if proc.stdout else "Done.")
        else:
            st.error(proc.stderr or proc.stdout)


tab_single, tab_batch, tab_review, tab_metrics = st.tabs(
    ["Check one listing", "Batch analyze", "Review queue", "Model metrics"]
)

# --- Single listing ---
with tab_single:
    st.subheader("Moderate a single listing")
    c1, c2 = st.columns(2)
    with c1:
        title = st.text_input("Title", placeholder="e.g. Replica Nike shoes")
    with c2:
        category = st.text_input("Category (optional)", placeholder="Footwear")

    description = st.text_area("Description", height=120)

    if st.button("Moderate", type="primary"):
        result = moderate(title, description, use_ml=use_ml)
        decision_color = {
            "allowed": "green",
            "suspicious": "orange",
            "prohibited": "red",
        }.get(result.decision, "gray")

        st.markdown(f"**Decision:** :{decision_color}[{result.decision.upper()}]")
        st.markdown(f"**Label:** `{result.label}`  |  **Confidence:** {result.confidence}")
        st.info(result.reason)
        st.json(result.to_dict())

# --- Batch ---
with tab_batch:
    st.subheader("Analyze a CSV of listings")

    source = st.radio(
        "Data source",
        [
            "Batch demo file (recommended)",
            "Upload CSV",
            "Sample labeled file",
            "Catalog sample (unlabeled)",
        ],
        horizontal=True,
    )

    df: pd.DataFrame | None = None

    if source == "Batch demo file (recommended)":
        if BATCH_DEMO_PATH.is_file():
            df = load_listings_dataframe(BATCH_DEMO_PATH)
            st.caption(f"Loaded `{BATCH_DEMO_PATH.name}` — 27 mixed safe/violation examples.")
        else:
            st.error(f"Missing {BATCH_DEMO_PATH}")
    elif source == "Upload CSV":
        uploaded = st.file_uploader("CSV file", type=["csv"])
        if uploaded:
            df = pd.read_csv(uploaded)
    elif source == "Sample labeled file":
        if SAMPLE_PATH.is_file():
            df = load_listings_dataframe(SAMPLE_PATH)
        else:
            st.error(f"Missing {SAMPLE_PATH}")
    else:
        if CATALOG_PATH.is_file():
            df = pd.read_csv(CATALOG_PATH, encoding="utf-8-sig")
            if "title" not in [c.lower() for c in df.columns]:
                st.error("CSV must have a title column.")
        else:
            st.error(f"Missing {CATALOG_PATH}. Run scripts/sample_catalog.py first.")

    if df is not None:
        df = df.head(int(max_rows))
        st.write(f"Loaded **{len(df)}** rows")

        if st.button("Run moderation", type="primary"):
            with st.spinner("Moderating..."):
                results = moderate_dataframe(
                    df,
                    use_ml=use_ml,
                    confidence_threshold=confidence_threshold,
                )
            st.session_state["batch_results"] = results

    if "batch_results" in st.session_state:
        results: pd.DataFrame = st.session_state["batch_results"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total", len(results))
        m2.metric("Prohibited", (results["decision"] == "prohibited").sum())
        m3.metric("Suspicious", (results["decision"] == "suspicious").sum())
        m4.metric("Needs review", results["needs_review"].sum())

        st.subheader("Decision distribution")
        st.bar_chart(results["decision"].value_counts())

        st.subheader("Label distribution")
        st.bar_chart(results["label"].value_counts())

        if "label_correct" in results.columns:
            acc = results["label_correct"].mean()
            st.metric("Accuracy vs expected label", f"{acc:.1%}")

        st.subheader("Results")
        st.dataframe(
            results,
            use_container_width=True,
            column_config={
                "reason": st.column_config.TextColumn(width="large"),
            },
        )

        st.download_button(
            "Download results CSV",
            results.to_csv(index=False).encode("utf-8"),
            file_name="moderation_results.csv",
            mime="text/csv",
        )

# --- Review queue ---
with tab_review:
    st.subheader("Human review queue")
    st.write(
        "Listings flagged when: decision is **suspicious**, confidence is low, "
        "or rules and ML disagree."
    )

    if "batch_results" not in st.session_state:
        st.info("Run **Batch analyze** first to populate the review queue.")
    else:
        results = st.session_state["batch_results"]
        queue = results[results["needs_review"]].copy()
        st.metric("Queue size", len(queue))

        if queue.empty:
            st.success("No listings need review at current settings.")
        else:
            st.dataframe(queue, use_container_width=True)
            st.download_button(
                "Download review queue CSV",
                queue.to_csv(index=False).encode("utf-8"),
                file_name="review_queue.csv",
                mime="text/csv",
            )

# --- Metrics ---
with tab_metrics:
    st.subheader("ML training metrics")
    metrics = load_metrics()
    if not metrics:
        st.warning("Train a model first: `python -m src.run_train`")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Samples", metrics.get("n_samples", "—"))
        c2.metric("Accuracy (CV)", f"{metrics.get('accuracy', 0):.1%}")
        c3.metric("Macro F1 (CV)", f"{metrics.get('f1_macro', 0):.3f}")

        pb = metrics.get("prohibited_binary", {})
        if pb:
            st.markdown("#### Prohibited vs rest (binary)")
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Precision", f"{pb.get('precision', 0):.2f}")
            b2.metric("Recall", f"{pb.get('recall', 0):.2f}")
            b3.metric("False positives", pb.get("false_positives", 0))
            b4.metric("False negatives", pb.get("false_negatives", 0))

        st.markdown("#### Per-class scores")
        report = metrics.get("classification_report", {})
        rows = []
        for label, scores in report.items():
            if isinstance(scores, dict) and "f1-score" in scores:
                rows.append(
                    {
                        "label": label,
                        "precision": scores["precision"],
                        "recall": scores["recall"],
                        "f1": scores["f1-score"],
                        "support": scores["support"],
                    }
                )
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

        with st.expander("Raw metrics JSON"):
            st.json(metrics)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Labeling help:**\n\n"
    "`python scripts/export_labeling_batch.py --n 50`"
)
