"""
Pipeline Runner — Orchestrates the full NLP analysis pipeline end-to-end.
1. Load raw data  →  2. Preprocess (NLTK)  →  3. Sentiment (VADER+NB+TextBlob+Transformer)
4. Topic modeling (LDA)  →  5. NER  →  6. Trend Analysis  →  7. Save results
"""
import sys
import json
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from config.settings import DATA_RAW, DATA_PROC
from src.data.synthetic_data_generator import generate_and_save
from src.pipeline.preprocessor import preprocess_batch
from src.pipeline.sentiment_analyzer import analyze_batch
from src.pipeline.topic_modeler import TopicModeler
from src.pipeline.ner_extractor import extract_entities_batch, aggregate_entity_sentiments
from src.pipeline.trend_detector import run_trend_analysis

USE_TRANSFORMER = False   # Set True to enable RoBERTa (requires ~1 GB download)
USE_SPACY_NER   = True    # Set False if spaCy model not installed


def load_raw_data(regenerate: bool = False) -> list[dict]:
    combined = DATA_RAW / "combined.json"
    if regenerate or not combined.exists():
        print("\n📋 Generating synthetic dataset…")
        return generate_and_save()
    print(f"\n📂 Loading existing data from {combined}")
    with open(combined) as f:
        data = json.load(f)
    print(f"   Loaded {len(data)} records.")
    return data


def run(regenerate: bool = False) -> dict:
    t0 = time.time()
    DATA_PROC.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Load ──────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print(" Enterprise Communication NLP Pipeline")
    print("="*60)
    records = load_raw_data(regenerate)

    # ── Step 2: Preprocess ────────────────────────────────────────────────────
    print("\n🔧 Step 2 / 6 — Preprocessing (NLTK tokenisation, lemmatisation…)")
    records = preprocess_batch(records)

    # ── Step 3: Sentiment Analysis ────────────────────────────────────────────
    print(f"\n💬 Step 3 / 6 — Sentiment Analysis "
          f"(VADER + TextBlob + NaiveBayes"
          f"{' + Transformer' if USE_TRANSFORMER else ''}…)")
    records = analyze_batch(records, use_transformer=USE_TRANSFORMER)

    # ── Step 4: Topic Modeling ────────────────────────────────────────────────
    print("\n📚 Step 4 / 6 — LDA Topic Modeling…")
    token_lists = [r.get("tokens", []) for r in records]
    modeler = TopicModeler()
    modeler.fit(token_lists)
    try:
        coh = modeler.coherence_score(token_lists)
        print(f"   ↳ LDA coherence score (c_v): {coh}")
    except Exception as e:
        print(f"   ↳ Coherence score unavailable ({e})")
    records = modeler.annotate_records(records)
    all_topics = modeler.get_all_topics()

    all_tokens = [tok for r in records for tok in r.get("tokens", [])]
    top_keywords = modeler.top_keywords(all_tokens, top_n=25)
    top_bigrams  = modeler.top_bigram_collocations(all_tokens, top_n=15)
    print(f"   ↳ Top keywords: {[w for w, _ in top_keywords[:10]]}")

    # ── Step 5: NER ───────────────────────────────────────────────────────────
    print(f"\n🏷️  Step 5 / 6 — Named Entity Recognition (NLTK ne_chunk"
          f"{' + spaCy' if USE_SPACY_NER else ''}…)")
    records = extract_entities_batch(records, use_spacy=USE_SPACY_NER)
    entity_sentiments = aggregate_entity_sentiments(records)
    print(f"   ↳ Unique entities found: {len(entity_sentiments)}")

    # ── Step 6: Trend Analysis ────────────────────────────────────────────────
    print("\n📈 Step 6 / 6 — Temporal Trend Analysis…")
    trend_data = run_trend_analysis(records)
    print(f"   ↳ Trend direction: {trend_data['trend_direction']} "
          f"(slope={trend_data['trend_slope']:.6f})")
    print(f"   ↳ Escalation alerts: {len(trend_data['alerts'])}")

    # ── Save results ──────────────────────────────────────────────────────────
    print("\n💾 Saving results…")

    # Main results CSV
    safe_records = []
    for r in records:
        safe = {k: v for k, v in r.items()
                if not isinstance(v, (list, dict))}
        safe["entities_json"]  = json.dumps(r.get("entities", []))
        safe["people"]         = ", ".join(r.get("people", []))
        safe["organisations"]  = ", ".join(r.get("organisations", []))
        safe["projects"]       = ", ".join(r.get("projects", []))
        safe["top_tokens"]     = ", ".join(r.get("tokens", [])[:10])
        safe_records.append(safe)

    df = pd.DataFrame(safe_records)
    df.to_csv(DATA_PROC / "results.csv", index=False)
    print(f"   ✅ results.csv  → {DATA_PROC / 'results.csv'}")

    # Full JSON (for dashboard)
    out = {
        "records":          records,
        "topics":           all_topics,
        "top_keywords":     top_keywords,
        "top_bigrams":      [list(b) for b in top_bigrams],
        "entity_sentiments": entity_sentiments,
        "alerts":           trend_data["alerts"],
        "trend_direction":  trend_data["trend_direction"],
        "trend_slope":      trend_data["trend_slope"],
        "freq_stats":       trend_data["freq_stats"],
    }

    # Save JSON (excluding DataFrames)
    def json_safe(obj):
        from datetime import date, datetime
        import numpy as np
        if isinstance(obj, (date, datetime)):
            return obj.isoformat()
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        raise TypeError(f"Type {type(obj)} not serialisable")

    with open(DATA_PROC / "results.json", "w") as f:
        json.dump(out, f, indent=2, default=json_safe)
    print(f"   ✅ results.json → {DATA_PROC / 'results.json'}")

    # Save daily / dept aggregates
    trend_data["daily_df"].to_csv(DATA_PROC / "daily_trends.csv", index=False)
    trend_data["dept_df"].to_csv(DATA_PROC / "dept_summary.csv", index=False)
    trend_data["source_df"].to_csv(DATA_PROC / "source_summary.csv", index=False)
    if not trend_data["heatmap_df"].empty:
        trend_data["heatmap_df"].to_csv(DATA_PROC / "topic_heatmap.csv")
    print(f"   ✅ Aggregation CSVs saved.")

    elapsed = round(time.time() - t0, 1)
    print(f"\n✨ Pipeline complete in {elapsed}s!")
    print(f"   📁 Results → {DATA_PROC}")
    print("="*60)

    return {**out, **trend_data}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Enterprise NLP Sentiment Pipeline")
    parser.add_argument("--regenerate", action="store_true",
                        help="Regenerate synthetic data from scratch")
    parser.add_argument("--transformer", action="store_true",
                        help="Enable RoBERTa transformer scoring (slow, requires model download)")
    args = parser.parse_args()
    if args.transformer:
        USE_TRANSFORMER = True
    run(regenerate=args.regenerate)
