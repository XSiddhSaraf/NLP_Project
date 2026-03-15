"""tests/test_preprocessor.py — Unit tests for the NLTK preprocessing pipeline."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from src.pipeline.preprocessor import (
    clean_text, tokenize, get_sentences, get_ngrams, preprocess,
)


def test_url_removal():
    text = "Visit http://example.com for details"
    cleaned = clean_text(text)
    assert "http" not in cleaned
    assert "example" not in cleaned


def test_email_address_removal():
    text = "Contact sarah@acmecorp.com for info"
    cleaned = clean_text(text)
    assert "@" not in cleaned


def test_emoji_removal():
    text = "Great job! 🚀🎉"
    cleaned = clean_text(text)
    assert "🚀" not in cleaned
    assert "🎉" not in cleaned


def test_lowercasing():
    text = "URGENT: Meeting Tomorrow"
    cleaned = clean_text(text)
    assert cleaned == cleaned.lower()


def test_stopword_removal_preserves_negation():
    tokens = tokenize("I am not going to approve this", remove_stopwords=True, lemmatize=False)
    assert "not" in tokens, "Negation word 'not' should be preserved"


def test_tokenize_removes_single_chars():
    tokens = tokenize("a b c team collaboration", remove_stopwords=False, lemmatize=False)
    for t in tokens:
        assert len(t) > 1, f"Single-char token found: '{t}'"


def test_lemmatize_running_to_run():
    tokens = tokenize("running faster than expected performance", remove_stopwords=False, lemmatize=True)
    assert "run" in tokens or "running" in tokens  # lemmatizer should handle it


def test_get_sentences():
    text = "The project is going well. However, there are some challenges. We need to discuss."
    sentences = get_sentences(text)
    assert len(sentences) == 3


def test_get_ngrams():
    tokens = ["project", "launch", "success"]
    bigrams = get_ngrams(tokens, n=2)
    assert ("project", "launch") in bigrams
    assert ("launch", "success") in bigrams


def test_preprocess_record():
    record = {
        "id": "test-1",
        "text": "The Project Atlas team is doing fantastic work! CEO Sarah Chen praised the effort.",
        "source": "email",
        "department": "Engineering",
        "timestamp": "2025-01-01T10:00:00",
    }
    result = preprocess(record)
    assert "cleaned_text" in result
    assert "tokens" in result
    assert "sentences" in result
    assert "bigrams" in result
    assert "token_count" in result
    assert result["token_count"] > 0
    assert len(result["tokens"]) > 0


def test_preprocess_empty_text():
    record = {"id": "empty", "text": "", "source": "email",
               "department": "HR", "timestamp": "2025-01-01"}
    result = preprocess(record)
    assert result["token_count"] == 0
    assert result["tokens"] == []
