"""
Temporal Trend Detector & Escalation Alerting
Rolling sentiment averages, trend analysis, and anomaly detection using NLTK + pandas.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import numpy as np
from datetime import timedelta

import nltk
from nltk.probability import FreqDist

from config.settings import ESCALATION_THRESHOLD, ROLLING_WINDOW_DAYS, DEPARTMENTS


def build_timeseries(records: list[dict]) -> pd.DataFrame:
    """Convert records to a time-indexed DataFrame."""
    rows = []
    for rec in records:
        try:
            ts = pd.to_datetime(rec["timestamp"])
        except Exception:
            continue
        rows.append({
            "id":               rec.get("id", ""),
            "timestamp":        ts,
            "date":             ts.date(),
            "department":       rec.get("department", "Unknown"),
            "source":           rec.get("source", ""),
            "ensemble_compound": rec.get("ensemble_compound", 0.0),
            "ensemble_label":   rec.get("ensemble_label", "neutral"),
            "confidence":       rec.get("confidence", 0.0),
            "vader_compound":   rec.get("vader_compound", 0.0),
            "tb_polarity":      rec.get("tb_polarity", 0.0),
            "token_count":      rec.get("token_count", 0),
        })
    df = pd.DataFrame(rows).sort_values("timestamp")
    return df


def daily_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate metrics by day."""
    daily = (
        df.groupby("date")
        .agg(
            doc_count=("id", "count"),
            avg_sentiment=("ensemble_compound", "mean"),
            avg_vader=("vader_compound", "mean"),
            avg_tb_polarity=("tb_polarity", "mean"),
            positive_count=("ensemble_label", lambda x: (x == "positive").sum()),
            neutral_count=("ensemble_label",  lambda x: (x == "neutral").sum()),
            negative_count=("ensemble_label", lambda x: (x == "negative").sum()),
        )
        .reset_index()
    )
    daily["rolling_avg"] = (
        daily["avg_sentiment"]
        .rolling(window=ROLLING_WINDOW_DAYS, min_periods=1)
        .mean()
    )
    return daily


def department_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate metrics by department."""
    dept = (
        df.groupby("department")
        .agg(
            doc_count=("id", "count"),
            avg_sentiment=("ensemble_compound", "mean"),
            positive_pct=("ensemble_label", lambda x: round(100 * (x == "positive").sum() / len(x), 1)),
            neutral_pct=("ensemble_label",  lambda x: round(100 * (x == "neutral").sum() / len(x), 1)),
            negative_pct=("ensemble_label", lambda x: round(100 * (x == "negative").sum() / len(x), 1)),
        )
        .reset_index()
        .sort_values("avg_sentiment", ascending=False)
    )
    return dept


def source_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate metrics by data source (email, slack, etc.)."""
    return (
        df.groupby("source")
        .agg(
            doc_count=("id", "count"),
            avg_sentiment=("ensemble_compound", "mean"),
        )
        .reset_index()
        .sort_values("avg_sentiment", ascending=False)
    )


def detect_escalations(daily_df: pd.DataFrame,
                       threshold: float = ESCALATION_THRESHOLD) -> list[dict]:
    """
    Flag days where the rolling sentiment average drops below threshold.
    Returns list of alert dicts.
    """
    alerts = []
    prev_avg = None
    for _, row in daily_df.iterrows():
        avg = row["rolling_avg"]
        if avg <= threshold:
            severity = "CRITICAL" if avg <= threshold * 1.5 else "WARNING"
            drop = round((avg - prev_avg) * 100, 1) if prev_avg is not None else 0.0
            alerts.append({
                "date":           str(row["date"]),
                "rolling_avg":    round(avg, 4),
                "doc_count":      int(row["doc_count"]),
                "negative_count": int(row["negative_count"]),
                "severity":       severity,
                "drop_pct":       drop,
                "message":        (
                    f"{severity}: Sentiment rolling average dropped to {avg:.3f} "
                    f"on {row['date']}. {int(row['negative_count'])} negative messages detected."
                ),
            })
        prev_avg = avg
    return alerts


def sentiment_trend_slope(daily_df: pd.DataFrame, last_n_days: int = 30) -> float:
    """
    Compute linear trend slope of sentiment over last N days.
    Positive = improving, Negative = declining.
    """
    recent = daily_df.tail(last_n_days)
    if len(recent) < 2:
        return 0.0
    x = np.arange(len(recent))
    y = recent["avg_sentiment"].values
    slope, _ = np.polyfit(x, y, 1)
    return round(float(slope), 6)


def dept_topic_heatmap(records: list[dict]) -> pd.DataFrame:
    """
    Build a department × topic pivot table (count of messages per cell).
    Requires 'department' and 'dominant_topic_label' fields.
    """
    rows = [
        {"department": r.get("department", "Unknown"),
         "topic": r.get("dominant_topic_label", "Unknown")}
        for r in records
        if r.get("dominant_topic_label")
    ]
    if not rows:
        return pd.DataFrame()
    df_t = pd.DataFrame(rows)
    pivot = df_t.pivot_table(index="department", columns="topic",
                             aggfunc="size", fill_value=0)
    return pivot


def compute_nltk_frequency_stats(records: list[dict]) -> dict:
    """
    Use NLTK FreqDist to compute corpus-level token frequency stats.
    """
    all_tokens = []
    for r in records:
        all_tokens.extend(r.get("tokens", []))
    fd = FreqDist(all_tokens)
    return {
        "total_tokens":  fd.N(),
        "unique_tokens": fd.B(),
        "top_20_words":  fd.most_common(20),
        "hapax_count":   len(fd.hapaxes()),   # words appearing only once
    }


def run_trend_analysis(records: list[dict]) -> dict:
    """Full trend analysis pipeline. Returns all aggregations + alerts."""
    df = build_timeseries(records)
    daily     = daily_aggregates(df)
    dept      = department_aggregates(df)
    source    = source_aggregates(df)
    alerts    = detect_escalations(daily)
    slope     = sentiment_trend_slope(daily)
    heatmap   = dept_topic_heatmap(records)
    freq_stats = compute_nltk_frequency_stats(records)

    return {
        "timeseries_df":  df,
        "daily_df":       daily,
        "dept_df":        dept,
        "source_df":      source,
        "alerts":         alerts,
        "trend_slope":    slope,
        "trend_direction": "improving" if slope > 0 else ("declining" if slope < 0 else "stable"),
        "heatmap_df":     heatmap,
        "freq_stats":     freq_stats,
    }


if __name__ == "__main__":
    # Quick test
    recs = [
        {"id": "1", "timestamp": "2025-01-10T09:00:00", "department": "Engineering",
         "source": "email", "ensemble_compound": 0.3, "ensemble_label": "positive",
         "confidence": 0.8, "vader_compound": 0.4, "tb_polarity": 0.2,
         "token_count": 50, "tokens": ["great", "progress", "launch", "success"]},
        {"id": "2", "timestamp": "2025-01-11T09:00:00", "department": "Sales",
         "source": "slack", "ensemble_compound": -0.5, "ensemble_label": "negative",
         "confidence": 0.7, "vader_compound": -0.6, "tb_polarity": -0.4,
         "token_count": 30, "tokens": ["churn", "risk", "client", "angry"]},
    ]
    result = run_trend_analysis(recs)
    print("Trend slope:", result["trend_slope"])
    print("Alerts     :", result["alerts"])
    print("Freq stats :", result["freq_stats"])
