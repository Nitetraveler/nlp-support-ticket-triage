import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

from nlp_utils import preprocess

torch.set_num_threads(2)

df = (
    pd.read_csv("data/tickets.csv")
    .drop_duplicates("text")
    .reset_index(drop=True)
)

texts = df["text"].tolist()
y = df["category"].values

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

print("Loading:", MODEL_ID)

model = SentenceTransformer(
    MODEL_ID,
    device="cpu"
)

print("\n========== GENERATE SENTENCE EMBEDDINGS ==========")

t0 = time.perf_counter()

emb = model.encode(
    texts,
    batch_size=64,
    normalize_embeddings=True,
    show_progress_bar=True
)

dt = time.perf_counter() - t0

print(
    f"Encoded {len(texts)} tickets -> "
    f"{emb.shape} in {dt:.1f}s"
)

np.save("data/embeddings.npy", emb)

tfidf = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

X = tfidf.fit_transform([
    " ".join(preprocess(t)) for t in texts
])

QUERIES = [
    (
        "I am still waiting for my purchase to show up at my door",
        "shipping"
    ),
    (
        "you took money from me two times",
        "billing"
    ),
    (
        "the gadget freezes and reboots by itself",
        "technical"
    ),
    (
        "I would like to close my profile and erase my information",
        "account"
    ),
]

K = 5
hits = {"tfidf": [], "embed": []}
query_results = []

print("\n========== PARAPHRASED QUERY COMPARISON ==========")

for q, expected in QUERIES:
    s_t = cosine_similarity(
        tfidf.transform([" ".join(preprocess(q))]),
        X
    ).ravel()

    s_e = emb @ model.encode(
        [q],
        normalize_embeddings=True
    )[0]

    print(f"\nQuery ({expected}): {q}")

    record = {
        "query": q,
        "expected_category": expected
    }

    for name, s in [("tfidf", s_t), ("embed", s_e)]:
        top = np.argsort(-s)[:K]

        rate = float(np.mean(y[top] == expected))
        hits[name].append(rate)

        print(
            f"  {name:5s} hit@{K}={rate:.2f} "
            f"top1 {s[top[0]]:.3f} "
            f"[{y[top[0]]}] {texts[top[0]][:60]}"
        )

        record[name] = {
            "hit_at_5": rate,
            "top_results": [
                {
                    "score": float(s[i]),
                    "category": str(y[i]),
                    "text": texts[i]
                }
                for i in top
            ]
        }

    query_results.append(record)

mean_tfidf = float(np.mean(hits["tfidf"]))
mean_embed = float(np.mean(hits["embed"]))

print(
    f"\nMean hit@{K}: "
    f"TF-IDF={mean_tfidf:.2f} "
    f"embeddings={mean_embed:.2f}"
)

print("\n========== EMBEDDING CLASSIFIER COMPARISON ==========")

idx_tr, idx_te = train_test_split(
    np.arange(len(df)),
    test_size=0.2,
    stratify=y,
    random_state=42
)

lr = LogisticRegression(max_iter=2000)

lr.fit(emb[idx_tr], y[idx_tr])

f1_emb = float(f1_score(
    y[idx_te],
    lr.predict(emb[idx_te]),
    average="macro"
))

with open("models/metrics.json") as f:
    f1_tfidf = json.load(f)["macro_f1"]

print(
    f"Test macro-F1 TF-IDF+LR: {f1_tfidf:.4f} "
    f"MiniLM embeddings+LR: {f1_emb:.4f}"
)

report = {
    "model": MODEL_ID,
    "embedding_shape": list(emb.shape),
    "encoding_seconds": dt,
    "tickets_per_second": len(texts) / dt,
    "mean_tfidf_hit_at_5": mean_tfidf,
    "mean_embedding_hit_at_5": mean_embed,
    "tfidf_macro_f1": f1_tfidf,
    "embedding_macro_f1": f1_emb,
    "n_train": len(idx_tr),
    "n_test": len(idx_te),
    "queries": query_results
}

Path("reports/semantic-search-metrics.json").write_text(
    json.dumps(report, indent=2)
)

with open("answers.txt", "a") as f:
    f.write(
        "\n[Task 6]\n"
        "Q1: Sentence embeddings represent semantic meaning "
        "rather than requiring exact shared vocabulary. "
        f"Measured mean hit@5: TF-IDF={mean_tfidf:.2f}; "
        f"MiniLM={mean_embed:.2f}.\n"
        "Q2: The synthetic corpus uses repeated templates "
        "with highly discriminative category-specific words. "
        "TF-IDF can therefore classify these tickets effectively. "
        f"Measured test macro-F1: TF-IDF={f1_tfidf:.4f}; "
        f"MiniLM={f1_emb:.4f}.\n"
        "Q3: SST-2 is trained on movie reviews, not support "
        "tickets. It has no neutral class and may misinterpret "
        "factual complaints, sarcasm or double negation. "
        "Its confidence should not be treated as calibrated "
        "business urgency.\n"
    )

print("PASS: Semantic search report saved")
print("PASS: Embedding classifier evaluated")
print("PASS: Task 6 written answers")
