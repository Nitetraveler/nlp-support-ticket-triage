"""Northwind Ticket Triage API.

Author: Tariq Hussain
"""
import os
import re
from typing import List, Literal

import joblib
import spacy
import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import pipeline

torch.set_num_threads(2)

MODEL_DIR = os.environ.get("MODEL_DIR", "models")

clf = joblib.load(f"{MODEL_DIR}/ticket_clf.joblib")
nlp = spacy.load(f"{MODEL_DIR}/ner_pipeline")

sentiment = pipeline(
    "sentiment-analysis",
    model=f"{MODEL_DIR}/sentiment",
    tokenizer=f"{MODEL_DIR}/sentiment",
    device=-1
)

bert = pipeline(
    "text-classification",
    model=f"{MODEL_DIR}/ticket_bert",
    tokenizer=f"{MODEL_DIR}/ticket_bert",
    device=-1
)

ENTITY_LABELS = {
    "ORDER_ID", "ERROR_CODE", "EMAIL",
    "DEVICE", "MONEY", "DATE"
}

URGENT_RE = re.compile(
    r"(?i)\b(urgent|asap|immediately)\b"
)

app = FastAPI(
    title="Northwind Ticket Triage API",
    version="1.1.0"
)


class Ticket(BaseModel):
    text: str = Field(..., min_length=3, max_length=5000)


class Batch(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=32)


def extract_entities(doc):
    results = []
    seen = set()

    for ent in doc.ents:
        if ent.label_ not in ENTITY_LABELS:
            continue

        key = (ent.label_, ent.text)

        if key in seen:
            continue

        seen.add(key)

        results.append({
            "label": ent.label_,
            "text": ent.text,
            "start": ent.start_char,
            "end": ent.end_char
        })

    return results


def compute_priority(text: str, label: str, score: float) -> str:
    if URGENT_RE.search(text):
        return "high"

    if label == "NEGATIVE" and score >= 0.98:
        return "high"

    if label == "NEGATIVE":
        return "medium"

    return "low"


def analyze_text(
    text: str,
    engine: Literal["tfidf", "bert"] = "tfidf"
) -> dict:
    if engine == "bert":
        result = bert(
            text,
            truncation=True,
            max_length=64
        )[0]
        category = result["label"]
        confidence = float(result["score"])
    else:
        proba = clf.predict_proba([text])[0]
        top = int(proba.argmax())
        category = str(clf.classes_[top])
        confidence = float(proba[top])

    doc = nlp(text)
    s = sentiment(text, truncation=True)[0]

    return {
        "category": category,
        "confidence": round(confidence, 3),
        "entities": extract_entities(doc),
        "sentiment": {
            "label": s["label"],
            "score": round(float(s["score"]), 3)
        },
        "priority": compute_priority(
            text, s["label"], float(s["score"])
        )
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "classes": [str(c) for c in clf.classes_],
        "ner_pipes": nlp.pipe_names
    }


@app.post("/analyze")
def analyze(
    ticket: Ticket,
    engine: Literal["tfidf", "bert"] = "tfidf"
):
    return analyze_text(ticket.text, engine)


@app.post("/analyze/batch")
def analyze_batch(batch: Batch):
    return {
        "results": [
            analyze_text(t) for t in batch.texts
        ]
    }
