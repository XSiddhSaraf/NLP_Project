"""
Central configuration for the Enterprise Communication Sentiment Analysis Pipeline.
"""
import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT_DIR   = Path(__file__).resolve().parents[1]
DATA_RAW   = ROOT_DIR / "data" / "raw"
DATA_PROC  = ROOT_DIR / "data" / "processed"
REPORTS    = ROOT_DIR / "reports"

# ── Sentiment Models ──────────────────────────────────────────────────────────
# Ensemble weights  (must sum to 1.0)
VADER_WEIGHT     = 0.40
TEXTBLOB_WEIGHT  = 0.20
TRANSFORMER_WEIGHT = 0.40
TRANSFORMER_MODEL  = "cardiffnlp/twitter-roberta-base-sentiment-latest"

# Thresholds
POSITIVE_THRESHOLD = 0.05     # compound score above this → positive
NEGATIVE_THRESHOLD = -0.05    # compound score below this → negative
ESCALATION_THRESHOLD = -0.30  # rolling avg below this → alert

# ── Topic Modeling ─────────────────────────────────────────────────────────────
LDA_NUM_TOPICS   = 8
LDA_PASSES       = 15
LDA_CHUNKSIZE    = 100
LDA_TOP_WORDS    = 10

# ── NER ────────────────────────────────────────────────────────────────────────
SPACY_MODEL      = "en_core_web_sm"
NER_ENTITY_TYPES = ["PERSON", "ORG", "PRODUCT", "GPE", "EVENT"]

# ── Departments ────────────────────────────────────────────────────────────────
DEPARTMENTS = [
    "Engineering",
    "Sales",
    "HR",
    "Leadership",
    "Finance",
    "Marketing",
    "Operations",
]

# ── Data sources ───────────────────────────────────────────────────────────────
DATA_SOURCES = ["email", "slack", "meeting_notes", "quarterly_report"]

# ── Dashboard ──────────────────────────────────────────────────────────────────
SENTIMENT_COLORS = {
    "positive": "#22c55e",
    "neutral":  "#f59e0b",
    "negative": "#ef4444",
}

DEPT_COLORS = [
    "#6366f1", "#06b6d4", "#f59e0b",
    "#10b981", "#f43f5e", "#8b5cf6", "#0ea5e9",
]

ROLLING_WINDOW_DAYS = 7

# ── Report ────────────────────────────────────────────────────────────────────
COMPANY_NAME = "Acme Corp"
REPORT_AUTHOR = "NLP Analytics Engine"
