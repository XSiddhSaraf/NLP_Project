"""
Topic Modeler — LDA via Gensim + NLTK FreqDist keyword analysis
Discovers latent topics in enterprise communication corpus.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import nltk
from nltk import FreqDist
from nltk.collocations import BigramCollocationFinder, BigramAssocMeasures
from gensim import corpora, models
from gensim.models import CoherenceModel

nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)

from config.settings import LDA_NUM_TOPICS, LDA_PASSES, LDA_CHUNKSIZE, LDA_TOP_WORDS


class TopicModeler:
    """LDA topic model with NLTK-powered keyword and collocation analysis."""

    def __init__(self, num_topics: int = LDA_NUM_TOPICS):
        self.num_topics  = num_topics
        self.dictionary  = None
        self.corpus      = None
        self.lda_model   = None
        self.topic_labels = {}

    # ── Train ──────────────────────────────────────────────────────────────────

    def fit(self, token_lists: list[list[str]]) -> None:
        """Train LDA model on a list of token lists."""
        self.dictionary = corpora.Dictionary(token_lists)
        # Filter extremes: ignore tokens in <2 or >95% of docs
        self.dictionary.filter_extremes(no_below=2, no_above=0.95)
        self.corpus = [self.dictionary.doc2bow(toks) for toks in token_lists]
        print(f"  Dictionary size: {len(self.dictionary)} terms, {len(self.corpus)} docs")

        self.lda_model = models.LdaModel(
            corpus=self.corpus,
            id2word=self.dictionary,
            num_topics=self.num_topics,
            passes=LDA_PASSES,
            chunksize=LDA_CHUNKSIZE,
            alpha="auto",
            eta="auto",
            random_state=42,
        )
        self._auto_label_topics()

    def _auto_label_topics(self) -> None:
        """Assign a human-readable label to each topic using top-3 words."""
        for tid in range(self.num_topics):
            top_words = [w for w, _ in self.lda_model.show_topic(tid, topn=3)]
            self.topic_labels[tid] = " / ".join(top_words)

    # ── Inference ──────────────────────────────────────────────────────────────

    def get_topic_distribution(self, tokens: list[str]) -> list[tuple[int, float]]:
        """Return topic distribution for a single document."""
        if self.lda_model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        bow = self.dictionary.doc2bow(tokens)
        return sorted(self.lda_model[bow], key=lambda x: -x[1])

    def get_dominant_topic(self, tokens: list[str]) -> dict:
        """Return dominant topic id, label, and probability."""
        dist = self.get_topic_distribution(tokens)
        if not dist:
            return {"dominant_topic_id": -1, "dominant_topic_label": "Unknown", "topic_prob": 0.0}
        tid, prob = dist[0]
        return {
            "dominant_topic_id":    int(tid),
            "dominant_topic_label": self.topic_labels.get(tid, f"Topic {tid}"),
            "topic_prob":           round(float(prob), 4),
            "all_topics":           [(int(t), round(float(p), 4)) for t, p in dist[:5]],
        }

    def get_all_topics(self, top_n: int = LDA_TOP_WORDS) -> dict:
        """Return all topic descriptions."""
        return {
            tid: {
                "label":    self.topic_labels.get(tid, f"Topic {tid}"),
                "keywords": [(w, round(p, 4)) for w, p in self.lda_model.show_topic(tid, topn=top_n)],
            }
            for tid in range(self.num_topics)
        }

    def coherence_score(self, token_lists: list[list[str]]) -> float:
        cm = CoherenceModel(
            model=self.lda_model,
            texts=token_lists,
            dictionary=self.dictionary,
            coherence="c_v",
        )
        return round(cm.get_coherence(), 4)

    # ── NLTK Keyword Analysis ─────────────────────────────────────────────────

    @staticmethod
    def top_keywords(all_tokens: list[str], top_n: int = 20) -> list[tuple[str, int]]:
        """FreqDist-based keyword frequency analysis across corpus."""
        return FreqDist(all_tokens).most_common(top_n)

    @staticmethod
    def top_bigram_collocations(all_tokens: list[str], top_n: int = 15) -> list[tuple]:
        """Extract top bigram collocations using PMI."""
        finder = BigramCollocationFinder.from_words(all_tokens)
        finder.apply_freq_filter(3)   # bigram must appear ≥3 times
        bgm    = BigramAssocMeasures()
        return finder.nbest(bgm.pmi, top_n)

    # ── Annotate records ──────────────────────────────────────────────────────

    def annotate_records(self, records: list[dict]) -> list[dict]:
        """Add topic fields to each preprocessed record."""
        from tqdm import tqdm
        result = []
        for rec in tqdm(records, desc="Topic Modeling"):
            tokens   = rec.get("tokens", [])
            topic_r  = self.get_dominant_topic(tokens)
            result.append({**rec, **topic_r})
        return result


# ── Standalone ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sample_tokens = [
        ["project", "atlas", "launch", "success", "revenue", "growth"],
        ["team", "morale", "low", "attrition", "burnout", "retention"],
        ["quarterly", "budget", "forecast", "financial", "target"],
        ["engineering", "sprint", "feature", "delivery", "pipeline"],
        ["sales", "pipeline", "deal", "close", "quota", "client"],
    ] * 5  # replicate for minimal training

    modeler = TopicModeler(num_topics=3)
    modeler.fit(sample_tokens)
    topics = modeler.get_all_topics()
    for tid, info in topics.items():
        print(f"Topic {tid} [{info['label']}]: {info['keywords'][:5]}")
