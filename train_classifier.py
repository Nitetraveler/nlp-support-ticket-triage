import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, f1_score, recall_score
)
from sklearn.model_selection import (
    GridSearchCV, StratifiedKFold,
    cross_val_score, train_test_split
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SEED = 42
df = pd.read_csv("data/tickets.csv")

print("========== DATA LEAKAGE DIAGNOSTIC ==========")

tr, te = train_test_split(
    df, test_size=0.2,
    stratify=df["category"],
    random_state=SEED
)

leak = int(te["text"].isin(set(tr["text"])).sum())

print(f"Leaked test rows: {leak} of {len(te)} ({leak/len(te):.1%})")

before = len(df)
df = df.drop_duplicates("text").reset_index(drop=True)

print(f"Rows: {before} -> {len(df)} after removing exact duplicates")

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["category"],
    test_size=0.2,
    stratify=df["category"],
    random_state=SEED
)

assert not set(X_train) & set(X_test)

print(f"Train: {len(X_train)} Test: {len(X_test)}")
print("PASS: No exact-text leakage after deduplication")


def make_pipe(clf):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )),
        ("clf", clf),
    ])


cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

candidates = {
    "MultinomialNB": MultinomialNB(),
    "LogisticRegression": LogisticRegression(max_iter=2000),
    "LinearSVC": LinearSVC(),
}

cv_results = {}

print("\n5-fold CV macro-F1 on the training set:")

for name, clf in candidates.items():
    scores = cross_val_score(
        make_pipe(clf),
        X_train, y_train,
        cv=cv,
        scoring="f1_macro",
        n_jobs=2
    )

    cv_results[name] = {
        "mean": float(scores.mean()),
        "std": float(scores.std()),
        "folds": scores.tolist()
    }

    print(f"  {name:20s} {scores.mean():.3f} +/- {scores.std():.3f}")

print("\n========== HYPERPARAMETER GRID SEARCH ==========")

param_grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "clf__C": [0.5, 2.0, 10.0],
    "clf__class_weight": [None, "balanced"],
}

grid = GridSearchCV(
    make_pipe(LogisticRegression(max_iter=2000)),
    param_grid,
    cv=cv,
    scoring="f1_macro",
    n_jobs=2,
    verbose=1
)

grid.fit(X_train, y_train)

print("\nBest params:", grid.best_params_)
print(f"Best CV macro-F1: {grid.best_score_:.3f}")

model = grid.best_estimator_
pred = model.predict(X_test)

labels = sorted(df["category"].unique())

print("\nTest-set classification report:")
print(classification_report(y_test, pred, digits=3))

cm = confusion_matrix(y_test, pred, labels=labels)

print("Confusion matrix:")
print(pd.DataFrame(cm, index=labels, columns=labels))

vec = model.named_steps["tfidf"]
clf = model.named_steps["clf"]
names = vec.get_feature_names_out()

features = {}

print("\nTop 6 features per class:")

for i, cls in enumerate(clf.classes_):
    top = np.argsort(clf.coef_[i])[-6:][::-1]
    features[cls] = names[top].tolist()
    print(f"  {cls:10s}", ", ".join(names[top]))

errors = pd.DataFrame({
    "text": X_test,
    "true": y_test,
    "pred": pred
})

errors = errors[errors["true"] != errors["pred"]]

print(f"\nMisclassified test tickets: {len(errors)}")

for _, r in errors.head(5).iterrows():
    print(f"  [{r.true} -> {r.pred}] {r.text[:90]}")

errors.to_csv("reports/classifier-errors.csv", index=False)

print("\n========== CLASS WEIGHT EXPERIMENT ==========")

weight_results = {}

for weight in [None, "balanced"]:
    m = make_pipe(LogisticRegression(max_iter=2000))

    params = dict(grid.best_params_)
    params["clf__class_weight"] = weight

    m.set_params(**params)
    m.fit(X_train, y_train)

    p = m.predict(X_test)

    recall = recall_score(
        y_test, p,
        labels=["account"],
        average=None,
        zero_division=0
    )[0]

    weight_results[str(weight)] = {
        "account_recall": float(recall),
        "macro_f1": float(f1_score(
            y_test, p, average="macro"
        ))
    }

    print(f"class_weight={str(weight):10s} account recall={recall:.4f}")

metrics = {
    "accuracy": round(float(accuracy_score(y_test, pred)), 4),
    "macro_f1": round(float(f1_score(
        y_test, pred, average="macro"
    )), 4),
    "best_params": {
        k: str(v) for k, v in grid.best_params_.items()
    },
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
}

joblib.dump(model, "models/ticket_clf.joblib")

Path("models/metrics.json").write_text(
    json.dumps(metrics, indent=2)
)

report = {
    "raw_leaked_test_rows": leak,
    "raw_test_rows": len(te),
    "cv_results": cv_results,
    "best_cv_macro_f1": float(grid.best_score_),
    "classification_report": classification_report(
        y_test, pred, output_dict=True
    ),
    "labels": labels,
    "confusion_matrix": cm.tolist(),
    "top_features": features,
    "class_weight_experiment": weight_results,
    "misclassified_count": len(errors)
}

Path("reports/classifier-report.json").write_text(
    json.dumps(report, indent=2)
)

pd.DataFrame(grid.cv_results_).to_csv(
    "reports/grid-search.csv", index=False
)

r0 = weight_results["None"]["account_recall"]
r1 = weight_results["balanced"]["account_recall"]

with open("answers.txt", "a") as f:
    f.write(
        "\n[Task 4]\n"
        "Q1: Macro-F1 is more appropriate because it gives equal "
        "importance to each class despite class imbalance.\n"
        f"Q2: Account recall without weighting: {r0:.4f}; "
        f"with balanced weighting: {r1:.4f}. "
        f"Difference: {r1-r0:+.4f}.\n"
        "Q3: See reports/classifier-errors.csv. "
        "Individual examples require semantic review to "
        "distinguish label noise from genuine ambiguity.\n"
    )

print("\nSaved models/ticket_clf.joblib")
print("Saved models/metrics.json")
print(json.dumps(metrics, indent=2))

assert metrics["macro_f1"] >= 0.85

print("PASS: Required macro-F1 threshold")
