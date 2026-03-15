"""
Text Preprocessing Pipeline (NLTK-centric)
Cleans and normalises raw enterprise communication text.
"""
import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize, sent_tokenize

# Download required NLTK resources
for resource in ["punkt", "stopwords", "wordnet", "averaged_perceptron_tagger",
                 "punkt_tab", "omw-1.4"]:
    nltk.download(resource, quiet=True)

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

# Preserve negation words — important for sentiment
NEGATION_WORDS = {"no", "not", "nor", "neither", "never", "nobody",
                  "nothing", "nowhere", "hardly", "barely", "scarcely"}
EFFECTIVE_STOPWORDS = STOP_WORDS - NEGATION_WORDS

# Regex patterns
EMAIL_HEADER_RE = re.compile(
    r"(From:|To:|CC:|Subject:|Date:|Sent:|Attachments:|Meeting:.*\n|"
    r"Attendees:.*\n|Action Items:.*\n)",
    re.IGNORECASE,
)
URL_RE      = re.compile(r"http\S+|www\.\S+")
EMAIL_RE    = re.compile(r"\S+@\S+\.\S+")
MENTION_RE  = re.compile(r"@\w+")
EMOJI_RE    = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F9FF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "]+",
    flags=re.UNICODE,
)
WHITESPACE_RE = re.compile(r"\s+")


def strip_metadata(text: str) -> str:
    """Remove email/meeting header lines."""
    return EMAIL_HEADER_RE.sub(" ", text)


def clean_text(text: str, preserve_case: bool = False) -> str:
    """Full cleaning pipeline: noise removal, normalisation."""
    text = strip_metadata(text)
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = EMOJI_RE.sub(" ", text)
    # Remove punctuation except apostrophes (can't, don't …)
    text = text.translate(str.maketrans("", "", string.punctuation.replace("'", "")))
    text = WHITESPACE_RE.sub(" ", text).strip()
    if not preserve_case:
        text = text.lower()
    return text


def get_pos_tag(nltk_tag: str) -> str:
    """Map NLTK POS tag to WordNet POS for better lemmatisation."""
    from nltk.corpus import wordnet
    if nltk_tag.startswith("J"):
        return wordnet.ADJ
    if nltk_tag.startswith("V"):
        return wordnet.VERB
    if nltk_tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def tokenize(text: str, remove_stopwords: bool = True, lemmatize: bool = True) -> list[str]:
    """Tokenize → optionally remove stopwords → optionally lemmatize."""
    tokens = word_tokenize(text)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in EFFECTIVE_STOPWORDS]
    if lemmatize:
        pos_tags = nltk.pos_tag(tokens)
        tokens = [
            LEMMATIZER.lemmatize(tok, get_pos_tag(pos))
            for tok, pos in pos_tags
        ]
    return [t for t in tokens if len(t) > 1]   # drop single characters


def get_sentences(text: str) -> list[str]:
    """Split text into sentences (useful for sentence-level sentiment)."""
    return sent_tokenize(text)


def get_pos_tags(tokens: list[str]) -> list[tuple]:
    """Return POS tags for a token list."""
    return nltk.pos_tag(tokens)


def get_ngrams(tokens: list[str], n: int = 2) -> list[tuple]:
    """Generate n-grams from token list."""
    return list(nltk.ngrams(tokens, n))


def preprocess(record: dict) -> dict:
    """
    Full preprocessing for a single record dict.
    Returns enriched record with cleaned_text, tokens, sentences.
    """
    raw = record.get("text", "")
    cleaned       = clean_text(raw, preserve_case=False)
    cleaned_orig  = clean_text(raw, preserve_case=True)   # for transformer (case-sensitive)
    tokens        = tokenize(cleaned, remove_stopwords=True, lemmatize=True)
    raw_tokens    = tokenize(cleaned, remove_stopwords=False, lemmatize=False)
    sentences     = get_sentences(raw)
    pos_tags      = get_pos_tags(raw_tokens[:50])          # limit for speed
    bigrams       = get_ngrams(tokens, n=2)

    return {
        **record,
        "cleaned_text": cleaned,
        "cleaned_text_orig_case": cleaned_orig,
        "tokens":       tokens,
        "sentences":    sentences,
        "pos_tags":     [f"{w}/{t}" for w, t in pos_tags],
        "bigrams":      [f"{a}_{b}" for a, b in bigrams],
        "token_count":  len(tokens),
        "sentence_count": len(sentences),
    }


def preprocess_batch(records: list[dict]) -> list[dict]:
    """Preprocess a list of records with progress tracking."""
    from tqdm import tqdm
    return [preprocess(r) for r in tqdm(records, desc="Preprocessing")]


if __name__ == "__main__":
    sample = {
        "id": "test-001",
        "text": (
            "URGENT: The Project Atlas launch is FAILING! "
            "@sarah @marcus please jump on a call NOW. "
            "Check http://internal-dashboard.corp/atlas for details. 😤"
        ),
        "source": "email", "department": "Engineering",
        "timestamp": "2025-03-01T10:00:00",
    }
    result = preprocess(sample)
    print("Cleaned :", result["cleaned_text"])
    print("Tokens  :", result["tokens"])
    print("Bigrams :", result["bigrams"][:5])
    print("Sentences:", result["sentences"])
