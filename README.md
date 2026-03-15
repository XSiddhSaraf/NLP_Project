# Enterprise Communication Sentiment Analysis Pipeline

> **Resume statement**: *"Built advanced NLP-based sentiment analysis pipelines on unstructured enterprise communication data, enabling actionable insights for senior leadership, strategic initiatives."*

This project is a **production-grade NLP system** that analyses enterprise communication data (emails, Slack messages, meeting notes, quarterly reports) and surfaces actionable sentiment insights for leadership teams through an interactive dashboard and automated PDF reports.

---

## 🏗️ Architecture

```
NLP_Project/
├── config/
│   └── settings.py              # Central config (models, thresholds, paths)
├── data/
│   ├── raw/                     # Synthetic enterprise communication data
│   └── processed/               # Results (CSV, JSON, aggregations)
├── src/
│   ├── data/
│   │   └── synthetic_data_generator.py   # Generates 238 synthetic records
│   ├── pipeline/
│   │   ├── preprocessor.py      # NLTK: tokenize, lemmatize, stopwords, bigrams
│   │   ├── sentiment_analyzer.py # VADER + TextBlob + NaiveBayes + Transformer ensemble
│   │   ├── topic_modeler.py     # LDA + NLTK FreqDist + PMI collocations
│   │   ├── ner_extractor.py     # NLTK ne_chunk + spaCy + domain patterns
│   │   ├── trend_detector.py    # Rolling trends, escalation alerts, dept × topic heatmap
│   │   └── pipeline_runner.py   # End-to-end orchestrator
│   ├── dashboard/
│   │   ├── app.py               # Streamlit executive dashboard
│   │   └── report_generator.py  # PDF report (fpdf2)
│   └── utils/
│       └── logger.py            # Structured logging
├── tests/
│   ├── test_preprocessor.py
│   ├── test_sentiment_analyzer.py
│   └── test_pipeline_runner.py     # Integration test
├── reports/                     # Generated PDF reports
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
cd /path/to/NLP_Project
pip install -r requirements.txt
```

### 2. Download NLP models

```bash
python -c "
import nltk
for r in ['punkt','punkt_tab','stopwords','wordnet','averaged_perceptron_tagger',
          'averaged_perceptron_tagger_eng','vader_lexicon','movie_reviews',
          'maxent_ne_chunker','maxent_ne_chunker_tab','words','omw-1.4']:
    nltk.download(r, quiet=False)
"
python -m spacy download en_core_web_sm
```

### 3. Run the full pipeline

```bash
python src/pipeline/pipeline_runner.py
# Optional: enable transformer scoring
python src/pipeline/pipeline_runner.py --transformer
```

### 4. Launch the dashboard

```bash
streamlit run src/dashboard/app.py
```

Then open `http://localhost:8501` — the executive dashboard will load automatically.

### 5. Generate a PDF report

Click **"📄 Generate PDF Report"** in the sidebar, or run directly:

```bash
python src/dashboard/report_generator.py
```

---

## 🧠 NLP Techniques Used

| Technique | Library | Purpose |
|---|---|---|
| Tokenization | **NLTK** `word_tokenize` | Split text into tokens |
| Stopword removal | **NLTK** `corpus.stopwords` | Remove noise (preserving negation) |
| POS-aware Lemmatization | **NLTK** `WordNetLemmatizer` | Normalise word forms |
| Sentence splitting | **NLTK** `sent_tokenize` | Sentence-level analysis |
| Bigram collocations | **NLTK** `BigramCollocationFinder` + PMI | Find meaningful word pairs |
| Keyword frequency | **NLTK** `FreqDist` | Corpus statistics |
| POS tagging | **NLTK** `pos_tag` | Part-of-speech labels |
| VADER Sentiment | **NLTK** `SentimentIntensityAnalyzer` | Rule-based sentiment + custom lexicon |
| NaiveBayes Classifier | **NLTK** `NaiveBayesClassifier` | ML-based sentiment (trained on movie_reviews) |
| Named Entity Recognition | **NLTK** `ne_chunk` + spaCy | People, orgs, projects |
| TextBlob Sentiment | **TextBlob** | Polarity + subjectivity |
| Topic Modeling (LDA) | **Gensim** | Discover latent topics |
| Transformer Sentiment | **HuggingFace** RoBERTa | Deep NLP (optional) |

---

## 📊 Dashboard Features

- **KPI Cards**: total messages, avg sentiment score, % positive, % negative, alert count
- **Sentiment Distribution**: donut chart
- **Temporal Trend**: stacked bar + 7-day rolling average line chart
- **Department Comparison**: horizontal bar chart + stacked % breakdown
- **Word Cloud**: NLTK FreqDist-powered keyword cloud
- **Entity Sentiment Bar**: which people/orgs are mentioned positively vs negatively
- **Topic Heatmap**: LDA topics × departments
- **Topic Cards**: LDA discovered topic labels and keywords
- **Bigram Collocations**: top PMI-scored word pairs
- **Escalation Alerts**: auto-detected negative sentiment spikes
- **Sidebar Filters**: date range, department, source, sentiment label
- **Raw Message Explorer**: searchable full data table
- **PDF Report Export**: one-click executive report

---

## 🧪 Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test files
python -m pytest tests/test_preprocessor.py -v
python -m pytest tests/test_sentiment_analyzer.py -v
python -m pytest tests/test_pipeline_runner.py -v
```

---

## ⚙️ Configuration

Edit `config/settings.py` to:
- Change ensemble model weights (`VADER_WEIGHT`, `TEXTBLOB_WEIGHT`, `TRANSFORMER_WEIGHT`)
- Adjust escalation threshold (`ESCALATION_THRESHOLD = -0.30`)
- Change number of LDA topics (`LDA_NUM_TOPICS = 8`)
- Add departments or data sources

---

## 📄 Output Files

After running `pipeline_runner.py`:
- `data/processed/results.csv` — per-message analysis (all sentiment scores, labels, topics, entities)
- `data/processed/results.json` — full results + topics + keywords + entity sentiments + alerts
- `data/processed/daily_trends.csv` — daily aggregates + rolling average
- `data/processed/dept_summary.csv` — per-department sentiment breakdown
- `data/processed/source_summary.csv` — per-source breakdown
- `data/processed/topic_heatmap.csv` — department × topic pivot
- `reports/leadership_report_YYYYMMDD_HHMM.pdf` — executive PDF report
