"""tests/test_sentiment_analyzer.py — Unit tests for the multi-model sentiment pipeline."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from src.pipeline.sentiment_analyzer import (
    score_vader, score_textblob, score_naive_bayes, ensemble_score, analyze,
)


def _make_rec(text: str) -> dict:
    from src.pipeline.preprocessor import preprocess
    return preprocess({"id": "t", "text": text, "source": "email",
                       "department": "Test", "timestamp": "2025-01-01T10:00:00"})


# ── VADER ──────────────────────────────────────────────────────────────────────

def test_vader_positive():
    result = score_vader("This is absolutely outstanding! The team did a phenomenal job.")
    assert result["vader_compound"] > 0
    assert result["vader_label"] == "positive"


def test_vader_negative():
    result = score_vader("This is a catastrophic failure. Very disappointing and completely unacceptable.")
    assert result["vader_compound"] < 0
    assert result["vader_label"] == "negative"


def test_vader_neutral():
    result = score_vader("The meeting is scheduled for tomorrow at 3 PM.")
    assert result["vader_label"] == "neutral"


def test_vader_custom_lexicon():
    # 'churn' was added as -3.0, should strongly pull negative
    result = score_vader("We are facing serious churn risk from our top enterprise clients.")
    assert result["vader_compound"] < 0


# ── TextBlob ──────────────────────────────────────────────────────────────────

def test_textblob_positive():
    result = score_textblob("Excellent results this quarter! We exceeded all targets.")
    assert result["tb_polarity"] > 0


def test_textblob_negative():
    result = score_textblob("Terrible performance. Very bad outcomes.")
    assert result["tb_polarity"] < 0


def test_textblob_subjectivity_range():
    result = score_textblob("The report was submitted yesterday.")
    assert 0.0 <= result["tb_subjectivity"] <= 1.0


# ── NaiveBayes ────────────────────────────────────────────────────────────────

def test_naive_bayes_returns_valid_label():
    result = score_naive_bayes(["great", "success", "team", "excellent"])
    assert result["nb_label"] in ("pos", "neg")


def test_naive_bayes_probabilities_sum_to_one():
    result = score_naive_bayes(["great", "success"])
    total = result["nb_pos_prob"] + result["nb_neg_prob"]
    assert abs(total - 1.0) < 1e-6


# ── Ensemble ──────────────────────────────────────────────────────────────────

def test_ensemble_returns_label_and_confidence():
    vader = {"vader_compound": 0.6, "vader_label": "positive"}
    tb    = {"tb_polarity": 0.5, "tb_subjectivity": 0.6, "tb_label": "positive"}
    nb    = {"nb_label": "pos", "nb_pos_prob": 0.8, "nb_neg_prob": 0.2}
    result = ensemble_score(vader, tb, nb, None)
    assert "ensemble_compound" in result
    assert result["ensemble_label"] in ("positive", "neutral", "negative")
    assert 0.0 <= result["confidence"] <= 1.0


def test_ensemble_negative_push():
    vader = {"vader_compound": -0.7, "vader_label": "negative"}
    tb    = {"tb_polarity": -0.6, "tb_subjectivity": 0.5, "tb_label": "negative"}
    nb    = {"nb_label": "neg", "nb_pos_prob": 0.2, "nb_neg_prob": 0.8}
    result = ensemble_score(vader, tb, nb, None)
    assert result["ensemble_label"] == "negative"
    assert result["ensemble_compound"] < 0


# ── Full analyze ──────────────────────────────────────────────────────────────

def test_analyze_positive_message():
    rec = _make_rec("Absolutely thrilled with the Q3 results! Outstanding performance across the board.")
    result = analyze(rec, use_transformer=False)
    assert result["ensemble_label"] == "positive"
    assert "vader_compound" in result
    assert "tb_polarity" in result
    assert "nb_label" in result


def test_analyze_negative_message():
    rec = _make_rec("Total failure. Clients are furious. This is a disaster for the company.")
    result = analyze(rec, use_transformer=False)
    assert result["ensemble_label"] == "negative"


def test_analyze_all_fields_present():
    rec = _make_rec("The meeting will be held on Monday.")
    result = analyze(rec, use_transformer=False)
    for field in ["vader_compound", "vader_label", "tb_polarity", "tb_label",
                  "nb_label", "ensemble_compound", "ensemble_label", "confidence"]:
        assert field in result, f"Missing field: {field}"
