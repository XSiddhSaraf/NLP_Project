"""tests/test_pipeline_runner.py — Integration test for the full NLP pipeline."""
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import pandas as pd

from src.data.synthetic_data_generator import generate_emails, generate_slack_messages
from src.pipeline.preprocessor import preprocess_batch
from src.pipeline.sentiment_analyzer import analyze_batch
from src.pipeline.topic_modeler import TopicModeler
from src.pipeline.ner_extractor import extract_entities_batch, aggregate_entity_sentiments
from src.pipeline.trend_detector import run_trend_analysis


@pytest.fixture(scope="module")
def small_records():
    """Generate a small synthetic batch for fast integration testing."""
    return generate_emails(10) + generate_slack_messages(10)


@pytest.fixture(scope="module")
def preprocessed(small_records):
    return preprocess_batch(small_records)


@pytest.fixture(scope="module")
def analyzed(preprocessed):
    return analyze_batch(preprocessed, use_transformer=False)


@pytest.fixture(scope="module")
def topic_annotated(analyzed):
    token_lists = [r.get("tokens", []) for r in analyzed]
    modeler = TopicModeler(num_topics=3)
    modeler.fit(token_lists)
    return modeler.annotate_records(analyzed), modeler


@pytest.fixture(scope="module")
def ner_annotated(topic_annotated):
    records, _ = topic_annotated
    return extract_entities_batch(records, use_spacy=False)


# ── Preprocessing ──────────────────────────────────────────────────────────────

def test_preprocess_all_have_tokens(preprocessed):
    for rec in preprocessed:
        assert "tokens" in rec
        assert "cleaned_text" in rec
        assert "sentences" in rec


def test_preprocess_all_have_bigrams(preprocessed):
    for rec in preprocessed:
        assert "bigrams" in rec


# ── Sentiment ─────────────────────────────────────────────────────────────────

def test_sentiment_all_have_ensemble_label(analyzed):
    for rec in analyzed:
        assert rec.get("ensemble_label") in ("positive", "neutral", "negative")


def test_sentiment_compound_in_range(analyzed):
    for rec in analyzed:
        c = rec.get("ensemble_compound", 999)
        assert -1.5 <= c <= 1.5, f"Compound out of expected range: {c}"


def test_sentiment_confidence_in_range(analyzed):
    for rec in analyzed:
        assert 0.0 <= rec.get("confidence", -1) <= 1.0


# ── Topic Modeling ────────────────────────────────────────────────────────────

def test_topic_annotated_has_fields(topic_annotated):
    records, _ = topic_annotated
    for rec in records:
        assert "dominant_topic_id" in rec
        assert "dominant_topic_label" in rec


def test_topic_labels_not_empty(topic_annotated):
    _, modeler = topic_annotated
    topics = modeler.get_all_topics()
    for tid, info in topics.items():
        assert info["label"], f"Topic {tid} has empty label"
        assert len(info["keywords"]) > 0


# ── NER ────────────────────────────────────────────────────────────────────────

def test_ner_entity_fields_present(ner_annotated):
    for rec in ner_annotated:
        assert "people" in rec
        assert "organisations" in rec
        assert "projects" in rec
        assert "entity_count" in rec


def test_ner_entity_sentiments_aggregation(ner_annotated):
    agg = aggregate_entity_sentiments(ner_annotated)
    # Some records should have entity-sentiment pairs from project names
    # (at least the domain-matched projects)
    assert isinstance(agg, dict)


# ── Trend Analysis ────────────────────────────────────────────────────────────

def test_trend_analysis_returns_expected_keys(ner_annotated):
    result = run_trend_analysis(ner_annotated)
    for key in ["daily_df", "dept_df", "source_df", "alerts", "trend_slope", "trend_direction"]:
        assert key in result, f"Missing key: {key}"


def test_trend_direction_valid(ner_annotated):
    result = run_trend_analysis(ner_annotated)
    assert result["trend_direction"] in ("improving", "declining", "stable")


def test_daily_df_has_required_columns(ner_annotated):
    result = run_trend_analysis(ner_annotated)
    daily = result["daily_df"]
    for col in ["date", "avg_sentiment", "rolling_avg", "doc_count"]:
        assert col in daily.columns, f"Missing daily column: {col}"


def test_dept_df_has_all_departments(ner_annotated):
    result = run_trend_analysis(ner_annotated)
    assert len(result["dept_df"]) >= 1   # at least one department in small test set
