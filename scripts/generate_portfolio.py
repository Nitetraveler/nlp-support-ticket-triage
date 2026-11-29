"""Northwind NLP professional portfolio.

Author: Tariq Hussain
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from matplotlib.patches import FancyBboxPatch

AUTHOR = "Tariq Hussain"
ROOT = Path("portfolio")

NAVY = "#14263D"
BLUE = "#2563EB"
TEAL = "#0D9488"
GOLD = "#D97706"
PURPLE = "#7C3AED"
GRAY = "#64748B"

PALETTE = [BLUE, TEAL, GOLD, PURPLE, GRAY]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "axes.labelcolor": NAVY,
    "axes.edgecolor": "#CBD5E1",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white"
})

generated = []


def load(name):
    return json.loads(
        Path("reports", name).read_text()
    )


def save(fig, folder, name):
    path = ROOT / folder / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.text(
        0.02, 0.018,
        f"Northwind NLP | Author: {AUTHOR}",
        fontsize=9, color=GRAY
    )

    fig.tight_layout(rect=[0, 0.055, 1, 0.97])

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    generated.append(str(path))
    print("PASS:", path)


def bars(folder, name, title, labels, values,
         ylabel="", limit=None, log=False):

    fig, ax = plt.subplots(figsize=(10, 5.8))

    values = np.asarray(values, dtype=float)

    b = ax.bar(
        labels, values,
        color=[
            PALETTE[i % len(PALETTE)]
            for i in range(len(values))
        ],
        width=0.62
    )

    ax.set_title(title, pad=18)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)

    if log:
        ax.set_yscale("log")

    if limit:
        ax.set_ylim(*limit)
    elif not log:
        ax.set_ylim(0, max(values) * 1.22 or 1)

    for bar, value in zip(b, values):
        ax.annotate(
            f"{value:,.3f}".rstrip("0").rstrip("."),
            (
                bar.get_x() + bar.get_width()/2,
                bar.get_height()
            ),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            fontweight="bold"
        )

    if len(labels) > 5:
        ax.tick_params(axis="x", rotation=20)

    save(fig, folder, name)


def grouped(folder, name, title, labels, series,
            ylabel="", limit=None):

    fig, ax = plt.subplots(figsize=(11, 6))

    x = np.arange(len(labels))
    width = 0.8 / len(series)

    for i, (label, values) in enumerate(series.items()):
        offset = (
            i - (len(series)-1)/2
        ) * width

        ax.bar(
            x + offset, values,
            width=width,
            label=label,
            color=PALETTE[i]
        )

    ax.set_xticks(x, labels)
    ax.set_title(title, pad=18)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)

    if limit:
        ax.set_ylim(*limit)

    save(fig, folder, name)


def line(folder, name, title, series,
         xlabel="", ylabel=""):

    fig, ax = plt.subplots(figsize=(10, 5.8))

    for i, (label, pair) in enumerate(series.items()):
        x, y = pair

        ax.plot(
            x, y,
            marker="o",
            linewidth=2.5,
            color=PALETTE[i],
            label=label
        )

    ax.set_title(title, pad=18)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.2)

    if len(series) > 1:
        ax.legend(frameon=False)

    save(fig, folder, name)


def heatmap(folder, name, title, matrix, labels):

    fig, ax = plt.subplots(figsize=(8, 6.5))

    sns.heatmap(
        np.asarray(matrix),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.5,
        ax=ax
    )

    ax.set_title(title, pad=18)
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("Actual category")

    save(fig, folder, name)


def diagram(name, title, nodes):

    fig, ax = plt.subplots(figsize=(11, 7))

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title(title, pad=15)

    positions = np.linspace(8.6, 1.1, len(nodes))

    for i, ((heading, detail), y) in enumerate(
        zip(nodes, positions)
    ):

        patch = FancyBboxPatch(
            (1.2, y-0.42),
            7.6, 0.84,
            boxstyle="round,pad=0.10",
            facecolor=PALETTE[i % len(PALETTE)],
            edgecolor="none",
            alpha=0.93
        )

        ax.add_patch(patch)

        ax.text(
            5, y+0.12, heading,
            color="white",
            ha="center",
            fontweight="bold",
            fontsize=13
        )

        ax.text(
            5, y-0.19, detail,
            color="white",
            ha="center",
            fontsize=9
        )

        if i < len(nodes)-1:
            ax.annotate(
                "",
                xy=(5, positions[i+1]+0.52),
                xytext=(5, y-0.52),
                arrowprops={
                    "arrowstyle": "->",
                    "color": GRAY,
                    "lw": 2
                }
            )

    save(fig, "architecture", name)


eda = load("eda.json")
clf = load("classifier-report.json")
bert = load("bert-metrics.json")
ner = load("ner-metrics.json")
sem = load("semantic-search-metrics.json")
sent = load("sentiment-metrics.json")
bench = load("dual-engine-benchmark.json")
base = load("baseline-training-time.json")
lat = load("api-latency-1.0.json")
dupes = load("near_dupes.json")

df = pd.read_csv("data/tickets.csv")

metrics = json.loads(
    Path("models/metrics.json").read_text()
)

labels = clf["labels"]

# ==========================================
# ARCHITECTURE: 5 GRAPHICS
# ==========================================

diagram(
    "01_end_to_end_architecture",
    "End-to-End Support Ticket Triage",
    [
        ("Synthetic support tickets", "2,000 labeled records"),
        ("Preprocessing and deduplication", "NLTK and regex normalization"),
        ("Feature engineering", "BoW, TF-IDF and MiniLM embeddings"),
        ("Classification", "Logistic regression or BERT-mini"),
        ("Entity and sentiment analysis", "spaCy hybrid NER and DistilBERT"),
        ("Production API", "FastAPI, Docker and priority routing")
    ]
)

diagram(
    "02_preprocessing_pipeline",
    "Text Normalization Pipeline",
    [
        ("Raw ticket", "Unstructured support request"),
        ("Pattern normalization", "Email, money, order and error identifiers"),
        ("Tokenization", "NLTK word tokenizer"),
        ("Filtering", "Stopwords with negation preservation"),
        ("Normalization", "Lemmatization, stemming or unchanged tokens")
    ]
)

diagram(
    "03_classifier_training",
    "Leakage-Aware Classifier Training",
    [
        ("Original corpus", f"{len(df):,} tickets"),
        ("Exact-text deduplication", f"{len(df.drop_duplicates('text')):,} unique tickets"),
        ("Stratified split", "1,516 train / 379 test"),
        ("Model selection", "Five-fold CV and logistic regression grid search"),
        ("Held-out evaluation", "97.54% macro-F1"),
        ("Saved pipeline", "TF-IDF and classifier in joblib")
    ]
)

diagram(
    "04_hybrid_ner",
    "Hybrid Named Entity Recognition",
    [
        ("Raw support ticket", "Original text and character offsets"),
        ("spaCy tokenization", "Language pipeline"),
        ("EntityRuler", "Order IDs, error codes, emails and devices"),
        ("Statistical NER", "Money and date recognition"),
        ("Structured entities", "Labels, text and offsets")
    ]
)

diagram(
    "05_dual_engine_deployment",
    "Docker 1.1 Dual-Engine API",
    [
        ("HTTP request", "POST /analyze"),
        ("Engine selection", "Default TF-IDF or optional BERT"),
        ("Category prediction", "Four support categories"),
        ("Shared NLP services", "NER and offline sentiment"),
        ("Priority assignment", "High, medium or low"),
        ("JSON response", "Non-root FastAPI container")
    ]
)

# ==========================================
# EXPLORATORY DATA ANALYSIS: 5 GRAPHICS
# ==========================================

counts = df.category.value_counts().sort_index()

bars(
    "eda", "06_category_distribution",
    "Support Ticket Category Distribution",
    counts.index.tolist(),
    counts.values,
    "Tickets"
)

fig, ax = plt.subplots(figsize=(9, 6))

ax.pie(
    counts.values,
    labels=counts.index,
    autopct="%1.1f%%",
    colors=PALETTE[:len(counts)],
    wedgeprops={"width": 0.42, "edgecolor": "white"}
)

ax.set_title("Relative Category Composition")
ax.text(
    0, 0, f"{len(df):,}\nTickets",
    ha="center", va="center",
    fontsize=17, fontweight="bold"
)

save(fig, "eda", "07_category_proportions")

lengths = df.assign(
    characters=df.text.str.len()
).groupby("category").characters.mean()

bars(
    "eda", "08_mean_character_length",
    "Average Ticket Length by Category",
    lengths.index.tolist(),
    lengths.values,
    "Characters"
)

bars(
    "eda", "09_duplicate_analysis",
    "Corpus Deduplication and Label Conflicts",
    ["Original", "Unique", "Duplicates", "Conflicting texts"],
    [
        len(df),
        len(df.drop_duplicates("text")),
        eda["duplicates"],
        eda["conflicting_texts"]
    ],
    "Records"
)

bars(
    "eda", "10_vocabulary_profile",
    "Vocabulary and Rare Token Profile",
    [
        "Vocabulary",
        "Hapax tokens",
        "Repeated tokens"
    ],
    [
        eda["vocabulary_size"],
        eda["hapax"],
        eda["vocabulary_size"]-eda["hapax"]
    ],
    "Distinct token types"
)

# ==========================================
# CLASSIFICATION: 5 GRAPHICS
# ==========================================

heatmap(
    "classification", "11_tfidf_confusion_matrix",
    "TF-IDF Classifier — Held-Out Confusion Matrix",
    clf["confusion_matrix"], labels
)

heatmap(
    "classification", "12_bert_confusion_matrix",
    "BERT-mini — Held-Out Confusion Matrix",
    bert["confusion_matrix"], bert["labels"]
)

grouped(
    "classification", "13_classification_metrics",
    "TF-IDF Per-Class Evaluation",
    labels,
    {
        "Precision": [
            clf["classification_report"][k]["precision"]
            for k in labels
        ],
        "Recall": [
            clf["classification_report"][k]["recall"]
            for k in labels
        ],
        "F1": [
            clf["classification_report"][k]["f1-score"]
            for k in labels
        ]
    },
    "Score", (0, 1.12)
)

grouped(
    "classification", "14_classifier_comparison",
    "Held-Out Classifier Performance",
    ["Accuracy", "Macro-F1"],
    {
        "TF-IDF": [
            base["accuracy"],
            base["macro_f1"]
        ],
        "BERT-mini": [
            bert["accuracy"],
            bert["macro_f1"]
        ]
    },
    "Score", (0, 1.12)
)

bars(
    "classification", "15_leakage_diagnostic",
    "Exact-Text Leakage Before and After Deduplication",
    ["Raw split", "Deduplicated split"],
    [clf["raw_leaked_test_rows"], 0],
    "Overlapping test records"
)

# ==========================================
# NER: 4 GRAPHICS
# ==========================================

entities = list(ner["hybrid"])

grouped(
    "ner", "16_baseline_vs_hybrid",
    "Statistical NER vs Hybrid NER",
    entities,
    {
        "Baseline": [
            ner["baseline"][k]["f1"]
            for k in entities
        ],
        "Hybrid": [
            ner["hybrid"][k]["f1"]
            for k in entities
        ]
    },
    "F1 score", (0, 1.15)
)

grouped(
    "ner", "17_hybrid_precision_recall",
    "Hybrid Entity Extraction Performance",
    entities,
    {
        "Precision": [
            ner["hybrid"][k]["precision"]
            for k in entities
        ],
        "Recall": [
            ner["hybrid"][k]["recall"]
            for k in entities
        ],
        "F1": [
            ner["hybrid"][k]["f1"]
            for k in entities
        ]
    },
    "Score", (0, 1.15)
)

bars(
    "ner", "18_case_sensitivity",
    "ORDER_ID Recall — Case Sensitivity Experiment",
    ["Case-sensitive", "Case-insensitive"],
    [
        ner["case_sensitive"]["ORDER_ID"]["recall"],
        ner["hybrid"]["ORDER_ID"]["recall"]
    ],
    "Recall", (0, 1.15)
)

bars(
    "ner", "19_gold_entity_distribution",
    "Gold Entity Annotation Distribution",
    entities,
    [ner["hybrid"][k]["gold"] for k in entities],
    "Annotated entities"
)

# ==========================================
# TRANSFORMERS: 5 GRAPHICS
# ==========================================

history = [
    r for r in bert["training_history"]
    if "loss" in r and "epoch" in r
]

line(
    "transformers", "20_bert_training_loss",
    "BERT-mini Fine-Tuning Loss",
    {
        "Training loss": (
            [r["epoch"] for r in history],
            [r["loss"] for r in history]
        )
    },
    "Epoch", "Loss"
)

line(
    "transformers", "21_learning_rate_schedule",
    "BERT-mini Learning Rate Schedule",
    {
        "Learning rate": (
            [r["epoch"] for r in history],
            [r["learning_rate"] for r in history]
        )
    },
    "Epoch", "Learning rate"
)

bars(
    "transformers", "22_semantic_retrieval",
    "Mean Semantic Retrieval Hit@5",
    ["TF-IDF", "MiniLM"],
    [
        sem["mean_tfidf_hit_at_5"],
        sem["mean_embedding_hit_at_5"]
    ],
    "Mean hit@5", (0, 1.15)
)

bars(
    "transformers", "23_sentiment_distribution",
    "DistilBERT Sentiment Distribution",
    list(sent["sentiment_counts"]),
    list(sent["sentiment_counts"].values()),
    "Tickets"
)

bars(
    "transformers", "24_negative_sentiment_by_category",
    "Negative Sentiment Share by Category",
    list(sent["negative_share_by_category"]),
    list(sent["negative_share_by_category"].values()),
    "Negative share"
)

# ==========================================
# PERFORMANCE: 4 GRAPHICS
# ==========================================

grouped(
    "performance", "25_api_latency_comparison",
    "Dual-Engine API Latency Comparison",
    ["Mean", "Median", "P95"],
    {
        engine: [
            bench[engine]["mean_ms"],
            bench[engine]["median_ms"],
            bench[engine]["p95_ms"]
        ]
        for engine in ["tfidf", "bert"]
    },
    "Milliseconds"
)

line(
    "performance", "26_request_latency",
    "Measured API Request Latency",
    {
        "TF-IDF": (
            range(1, 11),
            bench["tfidf"]["samples_ms"]
        ),
        "BERT": (
            range(1, 11),
            bench["bert"]["samples_ms"]
        )
    },
    "Request number", "Milliseconds"
)

bars(
    "performance", "27_training_time",
    "Training Time — Final Refit vs Fine-Tuning",
    ["TF-IDF final refit", "BERT fine-tuning"],
    [
        base["training_seconds"],
        bert["training_seconds"]
    ],
    "Seconds (log scale)",
    log=True
)

sizes = [
    int(
        Path(f"reports/docker-image-size-{v}.txt")
        .read_text()
    ) / 1e9
    for v in ["1.0", "1.1"]
]

bars(
    "performance", "28_docker_image_size",
    "Docker Image Size Comparison",
    ["Version 1.0", "Version 1.1"],
    sizes,
    "GB"
)

# ==========================================
# VALIDATION: 2 GRAPHICS
# ==========================================

grouped(
    "validation", "29_performance_thresholds",
    "Required vs Achieved Classification F1",
    ["Main classifier", "BERT challenge"],
    {
        "Required": [0.85, 0.90],
        "Achieved": [
            metrics["macro_f1"],
            metrics["transformer_macro_f1"]
        ]
    },
    "Macro-F1", (0, 1.15)
)

validation = Path(
    "evidence/official-validation.log"
).read_text()

assert "Passed: 7  Failed: 0" in validation

fig, ax = plt.subplots(figsize=(12, 7))
ax.axis("off")

ax.text(
    0.5, 0.91,
    "NORTHWIND NLP — FINAL ACHIEVEMENT",
    transform=ax.transAxes,
    ha="center",
    fontsize=20,
    fontweight="bold",
    color=NAVY
)

cards = [
    ("7/7", "Official validation"),
    ("97.54%", "Classifier macro-F1"),
    ("97.54%", "BERT macro-F1"),
    ("100%", "Hybrid NER F1"),
    ("100%", "MiniLM mean hit@5"),
    ("20/20", "Dual-engine requests")
]

for i, (value, label) in enumerate(cards):
    col = i % 3
    row = i // 3

    x = 0.025 + col * 0.33
    y = 0.52 - row * 0.36

    ax.add_patch(
        FancyBboxPatch(
            (x, y), 0.29, 0.27,
            transform=ax.transAxes,
            boxstyle="round,pad=0.015",
            facecolor="#EFF6FF",
            edgecolor="#CBD5E1"
        )
    )

    ax.text(
        x+0.145, y+0.16, value,
        transform=ax.transAxes,
        ha="center",
        fontsize=26,
        fontweight="bold",
        color=TEAL
    )

    ax.text(
        x+0.145, y+0.065, label,
        transform=ax.transAxes,
        ha="center",
        fontsize=10,
        color=NAVY
    )

save(fig, "validation", "30_final_achievement_dashboard")

assert len(generated) == 30

Path("portfolio/graphics-manifest.json").write_text(
    json.dumps({
        "author": AUTHOR,
        "graphics_count": len(generated),
        "graphics": generated
    }, indent=2)
)

print("\nPASS: All 30 portfolio graphics generated")
