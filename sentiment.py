import json
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import pipeline

torch.set_num_threads(2)

MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

print("Loading:", MODEL_ID)

clf = pipeline(
    "sentiment-analysis",
    model=MODEL_ID,
    device=-1
)

samples = [
    "Thank you, the replacement FitBand 5 works perfectly.",
    "This is very frustrating! My order ORD-583920 still has not arrived.",
    "The package for order ORD-120934 was delivered to the wrong address.",
    "I am not unhappy with how quickly you fixed my invoice.",
    "Great, the app crashed again. Just what I needed.",
    "How do I change the email address on my account?",
]

sample_results = []

print("\n========== SENTIMENT EXAMPLES ==========")

for s, r in zip(samples, clf(samples, truncation=True)):
    print(f"{r['label']:8s} {r['score']:.3f}  {s}")

    sample_results.append({
        "text": s,
        "label": r["label"],
        "score": float(r["score"])
    })

df = (
    pd.read_csv("data/tickets.csv")
    .drop_duplicates("text")
    .sample(300, random_state=42)
    .copy()
)

print("\n========== SCORE 300 TICKETS ==========")

t0 = time.perf_counter()

res = clf(
    df["text"].tolist(),
    truncation=True,
    batch_size=16
)

dt = time.perf_counter() - t0

df["sentiment"] = [r["label"] for r in res]
df["sentiment_score"] = [r["score"] for r in res]

print(
    f"Scored {len(df)} tickets in {dt:.1f}s "
    f"({len(df)/dt:.1f} tickets/s on CPU)"
)

negative_share = df.groupby("category")["sentiment"].apply(
    lambda s: (s == "NEGATIVE").mean()
)

print("\nShare NEGATIVE per category:")
print(negative_share.round(3).to_string())

print("\nSentiment counts:")
print(df["sentiment"].value_counts().to_string())

df.to_csv("reports/sentiment-scored.csv", index=False)

report = {
    "model": MODEL_ID,
    "device": "cpu",
    "n_tickets": len(df),
    "duration_seconds": dt,
    "tickets_per_second": len(df) / dt,
    "negative_share_by_category": negative_share.to_dict(),
    "sentiment_counts": df["sentiment"].value_counts().to_dict(),
    "samples": sample_results
}

Path("reports/sentiment-metrics.json").write_text(
    json.dumps(report, indent=2)
)

clf.model.save_pretrained(
    "models/sentiment",
    safe_serialization=True
)

clf.tokenizer.save_pretrained("models/sentiment")

print("\nSaved model + tokenizer to models/sentiment")

assert sample_results[0]["label"] == "POSITIVE"
assert sample_results[1]["label"] == "NEGATIVE"
assert len(df) == 300

print("PASS: Sentiment sample predictions")
print("PASS: 300-ticket sentiment evaluation")
