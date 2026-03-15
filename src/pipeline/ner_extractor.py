"""
Named Entity Recognition — NLTK (primary) + spaCy (fallback)
Extracts persons, organisations, and projects; links entities to sentiment.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import re
import nltk
from nltk import ne_chunk, pos_tag, word_tokenize
from nltk.tree import Tree
from collections import defaultdict

for resource in ["maxent_ne_chunker", "maxent_ne_chunker_tab",
                 "words", "punkt", "averaged_perceptron_tagger",
                 "averaged_perceptron_tagger_eng"]:
    nltk.download(resource, quiet=True)

from config.settings import SPACY_MODEL, NER_ENTITY_TYPES

# ── Known project names (domain-specific supplement) ─────────────────────────
KNOWN_PROJECTS = {
    "project atlas", "horizon initiative", "phoenix relaunch", "nexus platform",
    "project orion", "databridge migration", "cloudshift", "project titan",
    "fusion analytics", "project lighthouse",
}


def _extract_nltk_entities(text: str) -> list[dict]:
    """Use NLTK's chunker to extract Named Entities."""
    tokens     = word_tokenize(text)
    pos_tags   = pos_tag(tokens)
    chunked    = ne_chunk(pos_tags, binary=False)

    entities = []
    for subtree in chunked:
        if isinstance(subtree, Tree):
            entity_text  = " ".join(word for word, tag in subtree.leaves())
            entity_type  = subtree.label()
            entities.append({"text": entity_text, "type": entity_type, "source": "nltk"})
    return entities


def _extract_project_entities(text: str) -> list[dict]:
    """Pattern-match known project names from domain list."""
    lower_text = text.lower()
    found = []
    for proj in KNOWN_PROJECTS:
        if proj in lower_text:
            found.append({"text": proj.title(), "type": "PROJECT", "source": "domain"})
    return found


def _extract_spacy_entities(text: str) -> list[dict]:
    """Use spaCy for high-quality NER (fallback / supplement)."""
    try:
        import spacy
        nlp = spacy.load(SPACY_MODEL)
        doc = nlp(text[:5000])   # limit doc length
        return [
            {"text": ent.text, "type": ent.label_, "source": "spacy"}
            for ent in doc.ents
            if ent.label_ in NER_ENTITY_TYPES
        ]
    except Exception:
        return []


def extract_entities(record: dict, use_spacy: bool = True) -> dict:
    """
    Extract entities from a record using NLTK (primary) + domain patterns.
    Optionally supplements with spaCy.
    """
    original_text = record.get("text", "")

    nltk_ents    = _extract_nltk_entities(original_text)
    project_ents = _extract_project_entities(original_text)
    spacy_ents   = _extract_spacy_entities(original_text) if use_spacy else []

    # Merge and de-duplicate by (normalised text, type)
    all_ents = nltk_ents + project_ents + spacy_ents
    seen = set()
    unique_ents = []
    for e in all_ents:
        key = (e["text"].strip().lower(), e["type"])
        if key not in seen:
            seen.add(key)
            unique_ents.append(e)

    # Group by entity type
    by_type: dict[str, list[str]] = defaultdict(list)
    for e in unique_ents:
        by_type[e["type"]].append(e["text"])

    # Link entities to sentiment (inherit from record)
    sentiment_label = record.get("ensemble_label", "neutral")

    return {
        **record,
        "entities":      unique_ents,
        "people":        list({e["text"] for e in unique_ents if e["type"] in ("PERSON",)}),
        "organisations": list({e["text"] for e in unique_ents if e["type"] in ("ORGANIZATION", "ORG")}),
        "projects":      list({e["text"] for e in unique_ents if e["type"] == "PROJECT"}),
        "locations":     list({e["text"] for e in unique_ents if e["type"] in ("GPE", "LOC")}),
        "entity_count":  len(unique_ents),
        # Convenience: list of (entity, type, sentiment) for aggregation
        "entity_sentiment_pairs": [
            {"entity": e["text"], "type": e["type"], "sentiment": sentiment_label}
            for e in unique_ents
        ],
    }


def extract_entities_batch(records: list[dict], use_spacy: bool = True) -> list[dict]:
    from tqdm import tqdm
    return [extract_entities(r, use_spacy) for r in tqdm(records, desc="NER Extraction")]


def aggregate_entity_sentiments(records: list[dict]) -> dict:
    """
    Aggregate entity-level sentiment across all records.
    Returns: {entity_name: {positive: n, neutral: n, negative: n, dominant: label}}
    """
    agg: dict[str, dict] = defaultdict(lambda: {"positive": 0, "neutral": 0, "negative": 0})
    for rec in records:
        for pair in rec.get("entity_sentiment_pairs", []):
            entity    = pair["entity"]
            sentiment = pair["sentiment"]
            agg[entity][sentiment] += 1

    result = {}
    for entity, counts in agg.items():
        total   = sum(counts.values())
        dominant = max(counts, key=counts.get)
        result[entity] = {
            **counts,
            "total":    total,
            "dominant_sentiment": dominant,
        }
    return dict(sorted(result.items(), key=lambda x: -x[1]["total"]))


if __name__ == "__main__":
    test_record = {
        "text": (
            "Sarah Chen from Engineering presented the Project Atlas roadmap. "
            "Marcus Thompson (CEO) expressed concern about Q3 targets. "
            "The partnership with GlobalEdge Partners is at risk."
        ),
        "ensemble_label": "negative",
    }
    result = extract_entities(test_record)
    print("People      :", result["people"])
    print("Orgs        :", result["organisations"])
    print("Projects    :", result["projects"])
    print("All entities:", result["entities"])
