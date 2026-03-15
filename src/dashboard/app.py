"""
Executive Sentiment Dashboard — Streamlit
Visualises enterprise communication sentiment trends for senior leadership.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import io
import base64

from config.settings import (
    DATA_PROC, DATA_RAW, DEPARTMENTS, SENTIMENT_COLORS, DEPT_COLORS,
    COMPANY_NAME, ROLLING_WINDOW_DAYS,
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=f"{COMPANY_NAME} | Sentiment Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.main { background: #0f1117; }

.kpi-card {
    background: linear-gradient(135deg, #1e2130 0%, #252a3a 100%);
    border: 1px solid #2d3548;
    border-radius: 16px;
    padding: 20px 24px;
    text-align: center;
    box-shadow: 0 4px 24px rgba(0,0,0,0.3);
}
.kpi-value { font-size: 2.4rem; font-weight: 700; line-height: 1; }
.kpi-label { font-size: 0.78rem; color: #8892a8; margin-top: 6px; letter-spacing: 0.05em; text-transform: uppercase; }
.kpi-delta { font-size: 0.85rem; margin-top: 4px; }

.alert-box {
    background: linear-gradient(135deg, #2d1515 0%, #3a1e1e 100%);
    border: 1px solid #ef4444;
    border-radius: 12px;
    padding: 14px 18px;
    margin: 6px 0;
}
.alert-warn {
    background: linear-gradient(135deg, #2d2515 0%, #3a2e1e 100%);
    border: 1px solid #f59e0b;
}

.section-header {
    font-size: 1.1rem; font-weight: 600; color: #e2e8f0;
    border-bottom: 2px solid #6366f1; padding-bottom: 8px; margin-bottom: 16px;
}

.stSelectbox label, .stMultiSelect label, .stDateInput label { color: #94a3b8 !important; }

div[data-testid="metric-container"] {
    background: #1e2130;
    border: 1px solid #2d3548;
    border-radius: 12px;
    padding: 12px;
}
</style>
""", unsafe_allow_html=True)


# ── Data loading ───────────────────────────────────────────────────────────────

@st.cache_data(ttl=300)
def load_results() -> tuple[pd.DataFrame, dict]:
    results_json = DATA_PROC / "results.json"
    results_csv  = DATA_PROC / "results.csv"

    if not results_csv.exists():
        return None, {}

    df = pd.read_csv(results_csv)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["timestamp"].dt.date

    meta = {}
    if results_json.exists():
        with open(results_json) as f:
            data = json.load(f)
        meta["topics"]           = data.get("topics", {})
        meta["top_keywords"]     = data.get("top_keywords", [])
        meta["top_bigrams"]      = data.get("top_bigrams", [])
        meta["entity_sentiments"] = data.get("entity_sentiments", {})
        meta["alerts"]           = data.get("alerts", [])
        meta["trend_direction"]  = data.get("trend_direction", "stable")
        meta["trend_slope"]      = data.get("trend_slope", 0.0)
        meta["freq_stats"]       = data.get("freq_stats", {})

    return df, meta


def run_pipeline_cached():
    """Run the pipeline and return fresh data."""
    with st.spinner("🔄 Running NLP pipeline… (this takes ~60-90 seconds)"):
        import subprocess, sys
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parents[2] / "src/pipeline/pipeline_runner.py")],
            capture_output=True, text=True
        )
    return result.returncode == 0, result.stdout, result.stderr


# ── Chart helpers ──────────────────────────────────────────────────────────────

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color="#cbd5e1"),
    margin=dict(l=20, r=20, t=40, b=20),
)


def sentiment_donut(df: pd.DataFrame) -> go.Figure:
    counts = df["ensemble_label"].value_counts()
    labels = [l.capitalize() for l in counts.index.tolist()]
    colors = [SENTIMENT_COLORS.get(l.lower(), "#94a3b8") for l in counts.index]
    fig = go.Figure(go.Pie(
        labels=labels, values=counts.values,
        hole=0.58,
        marker=dict(colors=colors, line=dict(color="#0f1117", width=2)),
        textinfo="percent+label",
        textfont=dict(size=13),
    ))
    total = len(df)
    fig.add_annotation(text=f"<b>{total}</b><br><span style='font-size:11px'>messages</span>",
                        x=0.5, y=0.5, showarrow=False, font=dict(size=18, color="#e2e8f0"),
                        align="center")
    fig.update_layout(**PLOTLY_LAYOUT, title="Sentiment Distribution", height=320,
                      showlegend=True, legend=dict(orientation="h", y=-0.05))
    return fig


def sentiment_timeline(daily_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    # Background fill by label
    fig.add_trace(go.Bar(
        x=daily_df["date"], y=daily_df["positive_count"],
        name="Positive", marker_color=SENTIMENT_COLORS["positive"], opacity=0.55,
    ))
    fig.add_trace(go.Bar(
        x=daily_df["date"], y=daily_df["neutral_count"],
        name="Neutral", marker_color=SENTIMENT_COLORS["neutral"], opacity=0.55,
    ))
    fig.add_trace(go.Bar(
        x=daily_df["date"], y=daily_df["negative_count"],
        name="Negative", marker_color=SENTIMENT_COLORS["negative"], opacity=0.55,
    ))
    # Rolling average line (on second y-axis)
    fig.add_trace(go.Scatter(
        x=daily_df["date"], y=daily_df["rolling_avg"],
        name=f"{ROLLING_WINDOW_DAYS}d Rolling Avg",
        line=dict(color="#818cf8", width=2.5),
        yaxis="y2",
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title="Daily Message Volume & Sentiment Trend",
        barmode="stack",
        height=360,
        yaxis=dict(title="Message Count"),
        yaxis2=dict(title="Avg Compound Score", overlaying="y", side="right",
                    range=[-1, 1], showgrid=False),
        legend=dict(orientation="h", y=-0.12),
    )
    return fig


def dept_comparison(dept_df: pd.DataFrame) -> go.Figure:
    dept_df = dept_df.sort_values("avg_sentiment")
    colors  = [SENTIMENT_COLORS["positive"] if v >= 0 else SENTIMENT_COLORS["negative"]
               for v in dept_df["avg_sentiment"]]
    fig = go.Figure(go.Bar(
        x=dept_df["avg_sentiment"],
        y=dept_df["department"],
        orientation="h",
        marker_color=colors,
        text=[f"{v:+.3f}" for v in dept_df["avg_sentiment"]],
        textposition="outside",
    ))
    fig.add_vline(x=0, line_dash="dash", line_color="#64748b", line_width=1)
    fig.update_layout(**PLOTLY_LAYOUT, title="Avg Sentiment by Department",
                      height=340, xaxis_title="Compound Score", yaxis_title="")
    return fig


def dept_stacked_pct(dept_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for label, col, color in [
        ("Positive", "positive_pct", SENTIMENT_COLORS["positive"]),
        ("Neutral",  "neutral_pct",  SENTIMENT_COLORS["neutral"]),
        ("Negative", "negative_pct", SENTIMENT_COLORS["negative"]),
    ]:
        fig.add_trace(go.Bar(
            name=label, x=dept_df["department"], y=dept_df[col],
            marker_color=color, opacity=0.85,
        ))
    fig.update_layout(**PLOTLY_LAYOUT, barmode="stack",
                      title="Sentiment Breakdown by Department (%)",
                      height=340, yaxis_title="% of Messages",
                      legend=dict(orientation="h", y=-0.12))
    return fig


def keyword_wordcloud(top_keywords: list) -> plt.Figure:
    freq = {w: c for w, c in top_keywords}
    if not freq:
        return None
    wc = WordCloud(
        width=700, height=300, background_color="#1e2130",
        colormap="RdYlGn", max_words=60, prefer_horizontal=0.8,
    ).generate_from_frequencies(freq)
    fig, ax = plt.subplots(figsize=(7, 3), facecolor="#1e2130")
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    plt.tight_layout(pad=0)
    return fig


def topic_heatmap_chart(heatmap_csv: Path) -> go.Figure | None:
    if not heatmap_csv.exists():
        return None
    pivot = pd.read_csv(heatmap_csv, index_col=0)
    fig = px.imshow(
        pivot,
        color_continuous_scale="Viridis",
        title="Topic Distribution Across Departments",
        labels=dict(x="Topic", y="Department", color="Count"),
        aspect="auto",
    )
    fig.update_layout(**PLOTLY_LAYOUT, height=360)
    return fig


def entity_bar(entity_sentiments: dict, top_n: int = 12) -> go.Figure:
    items = [(e, d) for e, d in entity_sentiments.items()][:top_n]
    if not items:
        return go.Figure()
    labels = [i[0] for i in items]
    pos    = [i[1]["positive"] for i in items]
    net    = [i[1]["neutral"]  for i in items]
    neg    = [i[1]["negative"] for i in items]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Positive", x=labels, y=pos, marker_color=SENTIMENT_COLORS["positive"]))
    fig.add_trace(go.Bar(name="Neutral",  x=labels, y=net, marker_color=SENTIMENT_COLORS["neutral"]))
    fig.add_trace(go.Bar(name="Negative", x=labels, y=neg, marker_color=SENTIMENT_COLORS["negative"]))
    fig.update_layout(**PLOTLY_LAYOUT, barmode="stack",
                      title="Entity Mentions by Sentiment",
                      height=360, xaxis_tickangle=-35,
                      legend=dict(orientation="h", y=-0.2))
    return fig


def source_pie(source_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Pie(
        labels=source_df["source"].str.replace("_", " ").str.title(),
        values=source_df["doc_count"],
        marker=dict(colors=DEPT_COLORS, line=dict(color="#0f1117", width=2)),
        textinfo="percent+label", hole=0.4,
    ))
    fig.update_layout(**PLOTLY_LAYOUT, title="Messages by Source", height=300,
                      showlegend=False)
    return fig


# ── Main App ───────────────────────────────────────────────────────────────────

def main():
    # ── Header ─────────────────────────────────────────────────────────────────
    st.markdown(f"""
    <div style="padding: 24px 0 8px 0;">
        <h1 style="font-size:2rem; font-weight:700; color:#e2e8f0; margin:0;">
            📊 {COMPANY_NAME} — Sentiment Intelligence Platform
        </h1>
        <p style="color:#64748b; margin:4px 0 0 0; font-size:0.9rem;">
            NLP-Powered Analysis of Enterprise Communications &nbsp;·&nbsp;
            Powered by VADER · TextBlob · NLTK · LDA · SpaCy
        </p>
    </div>
    <hr style="border:none; border-top:1px solid #2d3548; margin: 8px 0 24px 0;">
    """, unsafe_allow_html=True)

    # ── Load data ──────────────────────────────────────────────────────────────
    df, meta = load_results()

    if df is None or df.empty:
        st.warning("⚠️ No results found. Run the pipeline first.")
        if st.button("▶️ Run NLP Pipeline Now", type="primary"):
            ok, stdout, stderr = run_pipeline_cached()
            if ok:
                st.success("Pipeline complete! Refresh the page.")
                st.cache_data.clear()
            else:
                st.error(f"Pipeline failed:\n{stderr[-2000:]}")
        return

    # ── Sidebar Filters ────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(f"### 🎛️ Filters")
        st.markdown("---")

        # Date range
        min_date = df["date"].min()
        max_date = df["date"].max()
        date_range = st.date_input(
            "Date Range",
            value=(min_date, max_date),
            min_value=min_date, max_value=max_date,
        )

        # Department
        all_depts = ["All"] + sorted(df["department"].unique().tolist())
        dept_filter = st.multiselect("Department", all_depts, default=["All"])

        # Source
        all_sources = ["All"] + sorted(df["source"].unique().tolist())
        source_filter = st.selectbox("Data Source", all_sources)

        # Sentiment
        sentiment_filter = st.multiselect(
            "Sentiment Label",
            ["positive", "neutral", "negative"],
            default=["positive", "neutral", "negative"],
        )

        st.markdown("---")
        st.markdown("### ⚙️ Actions")
        if st.button("🔄 Re-run Pipeline"):
            ok, _, err = run_pipeline_cached()
            if ok:
                st.cache_data.clear()
                st.rerun()
            else:
                st.error(err[-1000:])

        # PDF report button
        if st.button("📄 Generate PDF Report"):
            try:
                from src.dashboard.report_generator import generate_report
                path = generate_report(df, meta)
                st.success(f"✅ Report saved: {path.name}")
                with open(path, "rb") as f:
                    st.download_button("⬇️ Download PDF", f, file_name=path.name,
                                       mime="application/pdf")
            except Exception as e:
                st.error(f"Report error: {e}")

    # ── Apply filters ──────────────────────────────────────────────────────────
    filtered = df.copy()
    if len(date_range) == 2:
        filtered = filtered[
            (filtered["date"] >= date_range[0]) &
            (filtered["date"] <= date_range[1])
        ]
    if "All" not in dept_filter and dept_filter:
        filtered = filtered[filtered["department"].isin(dept_filter)]
    if source_filter != "All":
        filtered = filtered[filtered["source"] == source_filter]
    if sentiment_filter:
        filtered = filtered[filtered["ensemble_label"].isin(sentiment_filter)]

    n_filtered   = len(filtered)
    avg_compound = filtered["ensemble_compound"].mean() if n_filtered else 0.0
    pos_pct      = 100 * (filtered["ensemble_label"] == "positive").sum() / max(n_filtered, 1)
    neg_pct      = 100 * (filtered["ensemble_label"] == "negative").sum() / max(n_filtered, 1)
    n_alerts     = len(meta.get("alerts", []))
    trend_dir    = meta.get("trend_direction", "stable")

    # ── KPI Row ────────────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5 = st.columns(5)

    def kpi(col, value, label, color="#e2e8f0", delta=""):
        col.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value" style="color:{color};">{value}</div>
            <div class="kpi-label">{label}</div>
            <div class="kpi-delta" style="color:#94a3b8;">{delta}</div>
        </div>""", unsafe_allow_html=True)

    sentiment_color = (SENTIMENT_COLORS["positive"] if avg_compound > 0.05
                       else SENTIMENT_COLORS["negative"] if avg_compound < -0.05
                       else SENTIMENT_COLORS["neutral"])

    kpi(k1, f"{n_filtered:,}", "Messages Analysed", "#818cf8")
    kpi(k2, f"{avg_compound:+.3f}", "Avg Sentiment Score", sentiment_color, trend_dir.capitalize())
    kpi(k3, f"{pos_pct:.1f}%", "Positive Messages", SENTIMENT_COLORS["positive"])
    kpi(k4, f"{neg_pct:.1f}%", "Negative Messages", SENTIMENT_COLORS["negative"])
    kpi(k5, f"{n_alerts}", "Escalation Alerts", "#f59e0b" if n_alerts else "#22c55e")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Alerts ─────────────────────────────────────────────────────────────────
    alerts = meta.get("alerts", [])
    if alerts:
        with st.expander(f"🚨 {len(alerts)} Escalation Alert(s) Detected", expanded=len(alerts) > 0):
            for alert in alerts:
                cls = "alert-box" if alert["severity"] == "CRITICAL" else "alert-box alert-warn"
                icon = "🔴" if alert["severity"] == "CRITICAL" else "🟡"
                st.markdown(f"""
                <div class="{cls}">
                    {icon} <strong>{alert['severity']}</strong> &nbsp;|&nbsp;
                    {alert['date']} &nbsp;|&nbsp; {alert['message']}
                </div>""", unsafe_allow_html=True)

    # ── Row 1: Donut + Timeline ────────────────────────────────────────────────
    col1, col2 = st.columns([1, 2])
    with col1:
        st.plotly_chart(sentiment_donut(filtered), use_container_width=True)
    with col2:
        daily_csv = DATA_PROC / "daily_trends.csv"
        if daily_csv.exists():
            daily_df = pd.read_csv(daily_csv)
            daily_df["date"] = pd.to_datetime(daily_df["date"]).dt.date
            if len(date_range) == 2:
                daily_df = daily_df[
                    (daily_df["date"] >= date_range[0]) &
                    (daily_df["date"] <= date_range[1])
                ]
            st.plotly_chart(sentiment_timeline(daily_df), use_container_width=True)

    # ── Row 2: Dept comparison + Source pie ───────────────────────────────────
    col3, col4 = st.columns([2, 1])
    with col3:
        dept_csv = DATA_PROC / "dept_summary.csv"
        if dept_csv.exists():
            dept_df = pd.read_csv(dept_csv)
            tab1, tab2 = st.tabs(["Average Score", "Breakdown %"])
            with tab1:
                st.plotly_chart(dept_comparison(dept_df), use_container_width=True)
            with tab2:
                st.plotly_chart(dept_stacked_pct(dept_df), use_container_width=True)
    with col4:
        src_csv = DATA_PROC / "source_summary.csv"
        if src_csv.exists():
            src_df = pd.read_csv(src_csv)
            st.plotly_chart(source_pie(src_df), use_container_width=True)

    # ── Row 3: Wordcloud + Entity bar ─────────────────────────────────────────
    col5, col6 = st.columns([1, 1])
    with col5:
        st.markdown('<div class="section-header">🔑 Top Keywords (Corpus)</div>',
                    unsafe_allow_html=True)
        keywords = meta.get("top_keywords", [])
        if keywords:
            fig_wc = keyword_wordcloud(keywords)
            if fig_wc:
                plt.savefig("/tmp/wc.png", bbox_inches="tight", dpi=120, facecolor="#1e2130")
                st.image("/tmp/wc.png", use_container_width=True)
    with col6:
        entity_sentiments = meta.get("entity_sentiments", {})
        if entity_sentiments:
            st.plotly_chart(entity_bar(entity_sentiments), use_container_width=True)

    # ── Row 4: Topic heatmap ──────────────────────────────────────────────────
    heatmap_csv = DATA_PROC / "topic_heatmap.csv"
    hfig = topic_heatmap_chart(heatmap_csv)
    if hfig:
        st.plotly_chart(hfig, use_container_width=True)

    # ── Row 5: Topics summary ─────────────────────────────────────────────────
    topics = meta.get("topics", {})
    if topics:
        st.markdown('<div class="section-header">📚 Discovered Topics (LDA)</div>',
                    unsafe_allow_html=True)
        cols = st.columns(4)
        for i, (tid, info) in enumerate(topics.items()):
            with cols[i % 4]:
                kws = ", ".join(w for w, _ in info["keywords"][:6])
                st.markdown(f"""
                <div class="kpi-card" style="text-align:left; padding:14px 16px;">
                    <div style="font-size:0.7rem; color:#6366f1; font-weight:600; text-transform:uppercase; letter-spacing:0.08em;">Topic {tid}</div>
                    <div style="font-weight:600; color:#e2e8f0; margin:4px 0 6px 0;">{info['label']}</div>
                    <div style="font-size:0.75rem; color:#64748b;">{kws}</div>
                </div><br>""", unsafe_allow_html=True)

    # ── Row 6: Bigrams ────────────────────────────────────────────────────────
    bigrams = meta.get("top_bigrams", [])
    if bigrams:
        st.markdown('<div class="section-header">🔗 Top Bigram Collocations</div>',
                    unsafe_allow_html=True)
        bg_df = pd.DataFrame([{"Bigram": f"{b[0]} + {b[1]}"} for b in bigrams])
        bg_cols = st.columns(5)
        for i, (_, row) in enumerate(bg_df.iterrows()):
            with bg_cols[i % 5]:
                st.markdown(f"""<div class="kpi-card" style="padding:10px 12px;">
                    <div style="font-size:0.82rem; color:#818cf8;">🔗 {row['Bigram']}</div>
                </div><br>""", unsafe_allow_html=True)

    # ── Row 7: Raw data explorer ──────────────────────────────────────────────
    with st.expander("🗃️ Raw Message Explorer"):
        search = st.text_input("Search messages:", placeholder="Enter keyword…")
        display_cols = ["timestamp", "source", "department", "ensemble_label",
                        "ensemble_compound", "vader_compound", "dominant_topic_label", "text"]
        display_cols = [c for c in display_cols if c in filtered.columns]
        exp_df = filtered[display_cols].copy()
        if search:
            exp_df = exp_df[exp_df["text"].str.contains(search, case=False, na=False)]
        exp_df["ensemble_label"] = exp_df["ensemble_label"].map({
            "positive": "✅ positive",
            "negative": "🔴 negative",
            "neutral":  "🟡 neutral",
        })
        st.dataframe(exp_df.rename(columns={
            "ensemble_compound": "score", "dominant_topic_label": "topic"
        }), use_container_width=True, height=350)

    # ── Footer ─────────────────────────────────────────────────────────────────
    st.markdown("""
    <hr style="border:none; border-top:1px solid #2d3548; margin:40px 0 16px 0;">
    <div style="text-align:center; color:#475569; font-size:0.8rem;">
        Built with NLTK · VADER · TextBlob · LDA · spaCy · Streamlit · Plotly
        &nbsp;|&nbsp; Enterprise NLP Sentiment Analysis Pipeline
    </div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
