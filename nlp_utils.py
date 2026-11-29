"""Shared text preprocessing for the ticket-triage lab."""
import re

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

PLACEHOLDERS = [
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), " EMAILTOKEN "),
    (re.compile(r"\bORD-\d{6}\b", re.I), " ORDERIDTOKEN "),
    (re.compile(r"\bE-\d{3}\b", re.I), " ERRORCODETOKEN "),
    (re.compile(r"\$\d+(?:\.\d{2})?(?![\d.]\d)"), " MONEYTOKEN "),
]

CONTRACTIONS = {"n't": "not", "ca": "can", "wo": "will"}
KEEP = {"not", "no", "nor"}
STOPWORDS = set(stopwords.words("english")) - KEEP

_stemmer = PorterStemmer()
_lemmatizer = WordNetLemmatizer()


def normalize(text: str) -> str:
    for pattern, repl in PLACEHOLDERS:
        text = pattern.sub(repl, text)
    return text.lower()


def preprocess(text: str, method: str = "lemma") -> list:
    if method not in {"lemma", "stem", "none"}:
        raise ValueError(f"Invalid method: {method}")

    tokens = word_tokenize(normalize(text))
    tokens = [CONTRACTIONS.get(t, t) for t in tokens]
    tokens = [
        t for t in tokens
        if t.isalnum() and t not in STOPWORDS
    ]

    if method == "lemma":
        tokens = [
            _lemmatizer.lemmatize(
                _lemmatizer.lemmatize(t, pos="v"),
                pos="n"
            )
            for t in tokens
        ]
    elif method == "stem":
        tokens = [_stemmer.stem(t) for t in tokens]

    return tokens
