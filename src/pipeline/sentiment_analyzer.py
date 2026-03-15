"""
Multi-Model Sentiment Analyzer (NLTK-centric)
Primary: NLTK VADER + NaiveBayes
Secondary: TextBlob, Transformer (optional)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.classify import NaiveBayesClassifier
from nltk.classify.util import accuracy
from textblob import TextBlob

for resource in ["vader_lexicon", "movie_reviews", "subjectivity"]:
    nltk.download(resource, quiet=True)

from config.settings import (
    VADER_WEIGHT, TEXTBLOB_WEIGHT, TRANSFORMER_WEIGHT, TRANSFORMER_MODEL,
    POSITIVE_THRESHOLD, NEGATIVE_THRESHOLD,
)

# ── VADER ─────────────────────────────────────────────────────────────────────
_vader = SentimentIntensityAnalyzer()

# ── Custom domain lexicon additions ───────────────────────────────────────────
CUSTOM_LEXICON = {
    # positive enterprise signals
    "phenomenal": 3.5, "outstanding": 3.5, "exceeded": 2.5,
    "milestone": 1.5, "strategic": 1.2, "innovative": 2.0,
    "collaborative": 1.8, "efficient": 1.5,
    # negative enterprise signals
    "churn": -3.0, "attrition": -2.5, "escalation": -2.5,
    "breach": -3.5, "burnout": -3.0, "overrun": -2.0,
    "delayed": -1.5, "bottleneck": -1.5, "critical": -1.0,
    "disappointed": -2.5, "unhappy": -2.5, "frustrated": -2.5,
}
_vader.lexicon.update(CUSTOM_LEXICON)

# ── NLTK Naive Bayes (trained on movie_reviews as a baseline) ──────────────
def _word_features(words: list[str]) -> dict:
    return {f"contains({w})": True for w in words}

def _build_nb_classifier():
    from nltk.corpus import movie_reviews
    docs = [(list(movie_reviews.words(fileid)), cat)
            for cat in movie_reviews.categories()
            for fileid in movie_reviews.fileids(cat)]
    import random; random.seed(42)
    random.shuffle(docs)
    featuresets = [(_word_features(d), c) for d, c in docs]
    split = int(0.8 * len(featuresets))
    train, test = featuresets[:split], featuresets[split:]
    clf = NaiveBayesClassifier.train(train)
    acc = accuracy(clf, test)
    print(f"   ↳ NLTK NaiveBayes accuracy on movie_reviews: {acc:.2%}")
    return clf

print("Training NLTK NaiveBayes classifier (one-time) …")
_nb_clf = _build_nb_classifier()

# ── Transformer (lazy-loaded to avoid startup cost) ───────────────────────────
_transformer_pipeline = None

def _get_transformer():
    global _transformer_pipeline
    if _transformer_pipeline is None:
        try:
            from transformers import pipeline as hf_pipeline
            _transformer_pipeline = hf_pipeline(
                "sentiment-analysis",
                model=TRANSFORMER_MODEL,
                top_k=None,
                truncation=True,
                max_length=512,
            )
            print("   ↳ Transformer loaded:", TRANSFORMER_MODEL)
        except Exception as e:
            print(f"   ↳ Transformer unavailable ({e}). Falling back to VADER+TextBlob only.")
            _transformer_pipeline = False
    return _transformer_pipeline


# ── Scorer helpers ─────────────────────────────────────────────────────────────

def score_vader(text: str) -> dict:
    scores = _vader.polarity_scores(text)
    compound = scores["compound"]
    if compound >= POSITIVE_THRESHOLD:
        label = "positive"
    elif compound <= NEGATIVE_THRESHOLD:
        label = "negative"
    else:
        label = "neutral"
    return {
        "vader_compound": compound,
        "vader_pos":  scores["pos"],
        "vader_neu":  scores["neu"],
        "vader_neg":  scores["neg"],
        "vader_label": label,
    }


def score_textblob(text: str) -> dict:
    blob = TextBlob(text)
    polarity     = blob.sentiment.polarity          # -1 … +1
    subjectivity = blob.sentiment.subjectivity      # 0 … 1
    if polarity >= POSITIVE_THRESHOLD:
        label = "positive"
    elif polarity <= NEGATIVE_THRESHOLD:
        label = "negative"
    else:
        label = "neutral"
    return {
        "tb_polarity":     polarity,
        "tb_subjectivity": subjectivity,
        "tb_label":        label,
    }


def score_naive_bayes(tokens: list[str]) -> dict:
    features = _word_features(tokens)
    label    = _nb_clf.classify(features)
    prob     = _nb_clf.prob_classify(features)
    return {
        "nb_label":    label,
        "nb_pos_prob": prob.prob("pos"),
        "nb_neg_prob": prob.prob("neg"),
    }


def score_transformer(text: str) -> dict | None:
    pipe = _get_transformer()
    if not pipe:
        return None
    try:
        out = pipe(text[:512], truncation=True)[0]
        label_map = {"positive": "positive", "negative": "negative", "neutral": "neutral",
                     "LABEL_2": "positive", "LABEL_1": "neutral", "LABEL_0": "negative"}
        scores_map = {item["label"].lower(): item["score"] for item in out}
        pos = scores_map.get("positive", scores_map.get("label_2", 0.0))
        neu = scores_map.get("neutral",  scores_map.get("label_1", 0.0))
        neg = scores_map.get("negative", scores_map.get("label_0", 0.0))
        dominant = max(scores_map, key=scores_map.get)
        mapped = label_map.get(dominant, "neutral")
        return {
            "transformer_pos": pos,
            "transformer_neu": neu,
            "transformer_neg": neg,
            "transformer_label": mapped,
        }
    except Exception:
        return None


def ensemble_score(vader: dict, tb: dict, nb: dict, transformer: dict | None) -> dict:
    """
    Weighted ensemble of VADER compound, TextBlob polarity,
    NaiveBayes prob (as -1/+1 signal), and optional transformer.
    """
    # Normalise NaiveBayes to -1…+1
    nb_signal = nb["nb_pos_prob"] - nb["nb_neg_prob"]

    if transformer:
        trans_signal = transformer["transformer_pos"] - transformer["transformer_neg"]
        ensemble_compound = (
            VADER_WEIGHT    * vader["vader_compound"]
            + TEXTBLOB_WEIGHT * tb["tb_polarity"]
            + 0.20          * nb_signal
            + TRANSFORMER_WEIGHT * trans_signal
        )
        weights_sum = VADER_WEIGHT + TEXTBLOB_WEIGHT + 0.20 + TRANSFORMER_WEIGHT
    else:
        w_v, w_t, w_n = 0.50, 0.25, 0.25
        ensemble_compound = (
            w_v * vader["vader_compound"]
            + w_t * tb["tb_polarity"]
            + w_n * nb_signal
        )
        weights_sum = w_v + w_t + w_n

    ensemble_compound /= weights_sum  # normalise

    if ensemble_compound >= POSITIVE_THRESHOLD:
        label = "positive"
        confidence = min((ensemble_compound - POSITIVE_THRESHOLD) / (1 - POSITIVE_THRESHOLD), 1.0)
    elif ensemble_compound <= NEGATIVE_THRESHOLD:
        label = "negative"
        confidence = min((NEGATIVE_THRESHOLD - ensemble_compound) / (1 + NEGATIVE_THRESHOLD), 1.0)
    else:
        label = "neutral"
        width = POSITIVE_THRESHOLD - NEGATIVE_THRESHOLD
        confidence = 1.0 - abs(ensemble_compound) / (width / 2)

    return {
        "ensemble_compound": round(ensemble_compound, 4),
        "ensemble_label":    label,
        "confidence":        round(confidence, 4),
    }


# ── Public API ─────────────────────────────────────────────────────────────────

def analyze(record: dict, use_transformer: bool = False) -> dict:
    """
    Run full sentiment analysis on a preprocessed record.
    record must have: 'cleaned_text', 'cleaned_text_orig_case', 'tokens'
    """
    text        = record.get("cleaned_text_orig_case") or record.get("text", "")
    clean_text  = record.get("cleaned_text") or text
    tokens      = record.get("tokens") or clean_text.split()

    vader_r = score_vader(text)
    tb_r    = score_textblob(text)
    nb_r    = score_naive_bayes(tokens)
    trans_r = score_transformer(text) if use_transformer else None

    ens = ensemble_score(vader_r, tb_r, nb_r, trans_r)

    return {
        **record,
        **vader_r,
        **tb_r,
        **nb_r,
        **(trans_r or {}),
        **ens,
    }


def analyze_batch(records: list[dict], use_transformer: bool = False) -> list[dict]:
    from tqdm import tqdm
    return [analyze(r, use_transformer) for r in tqdm(records, desc="Sentiment Analysis")]


if __name__ == "__main__":
    tests = [
        "The project is going exceptionally well! Team morale is incredibly high.",
        "We need to discuss the report before the board meeting tomorrow at 3 PM.",
        "This is completely unacceptable. The system is down for the third time and clients are furious.",
    ]
    for t in tests:
        cleaned = t.lower()
        tokens  = cleaned.split()
        rec = {"text": t, "cleaned_text": cleaned,
               "cleaned_text_orig_case": t, "tokens": tokens}
        result = analyze(rec)
        print(f"\n'{t[:60]}…'")
        print(f"  VADER={result['vader_label']} ({result['vader_compound']:.3f}) | "
              f"TB={result['tb_label']} ({result['tb_polarity']:.3f}) | "
              f"NB={result['nb_label']} | "
              f"ENSEMBLE={result['ensemble_label']} (conf={result['confidence']:.2f})")
