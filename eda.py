from collections import Counter
from pathlib import Path
import json

import pandas as pd
from nltk.util import ngrams
from nlp_utils import preprocess

df = pd.read_csv("data/tickets.csv")

print("Shape:", df.shape)
print("\nClass distribution:")
print(df["category"].value_counts().to_string())

df["n_chars"] = df["text"].str.len()
df["tokens"] = df["text"].apply(preprocess)
df["n_tokens"] = df["tokens"].apply(len)

lengths = df.groupby("category")[["n_chars", "n_tokens"]].mean().round(1)

print("\nMean length per class:")
print(lengths.to_string())

duplicates = int(df["text"].duplicated().sum())
conflict = df.groupby("text")["category"].nunique()
conflicts = int((conflict > 1).sum())

print(f"\nExact duplicate texts: {duplicates}")
print(f"Distinct texts with conflicting labels: {conflicts}")

print("\nTop 8 unigrams per class:")
unigrams = {}

for cat, grp in df.groupby("category"):
    c = Counter(t for toks in grp["tokens"] for t in toks)
    unigrams[cat] = c.most_common(8)
    print(f"  {cat:10s}", ", ".join(w for w, _ in c.most_common(8)))

print("\nTop 10 bigrams overall:")
bg = Counter(b for toks in df["tokens"] for b in ngrams(toks, 2))

for (a, b), n in bg.most_common(10):
    print(f"  {a} {b}: {n}")

vocab = Counter(t for toks in df["tokens"] for t in toks)
hapax = sum(1 for v in vocab.values() if v == 1)

print(f"\nVocabulary size: {len(vocab)} | hapax legomena: {hapax}")
print("Sample hapax:", [w for w, n in vocab.items() if n == 1][:10])

counts = df["category"].value_counts()
minority = counts.idxmin()
majority = counts.idxmax()

report = {
    "rows": len(df),
    "class_counts": counts.to_dict(),
    "duplicates": duplicates,
    "conflicting_texts": conflicts,
    "vocabulary_size": len(vocab),
    "hapax": hapax,
    "unigrams": unigrams,
    "bigrams": bg.most_common(10),
    "mean_lengths": lengths.to_dict(),
}

Path("reports/eda.json").write_text(json.dumps(report, indent=2))

Path("answers.txt").write_text(
    "[Task 2]\n"
    f"Q1: {minority} is the minority class with {counts.min()} tickets. "
    f"{majority} is the majority with {counts.max()} tickets. "
    f"Minority-to-majority ratio: {counts.min()/counts.max():.3f}:1.\n"
    "Q2: Synthetic typing errors introduce rare token variants, "
    "increasing vocabulary size and feature sparsity.\n"
    "Q3: Exact duplicates across train and test partitions cause "
    "data leakage and optimistic evaluation scores.\n"
)
