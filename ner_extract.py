import json
from collections import defaultdict
from pathlib import Path

import spacy

DEVICES = [
    "SmartHub X2",
    "AeroBuds",
    "HomeCam Pro",
    "FitBand 5",
    "PowerDock"
]

LABELS = [
    "ORDER_ID",
    "ERROR_CODE",
    "EMAIL",
    "DEVICE",
    "MONEY"
]


def build_patterns(case_sensitive=False):
    order_regex = (
        r"^ORD-\d{6}$"
        if case_sensitive
        else r"(?i)^ORD-\d{6}$"
    )

    patterns = [
        {
            "label": "ORDER_ID",
            "pattern": [{"TEXT": {"REGEX": order_regex}}]
        },
        {
            "label": "ERROR_CODE",
            "pattern": [{"TEXT": {"REGEX": r"(?i)^E-\d{3}$"}}]
        },
        {
            "label": "EMAIL",
            "pattern": [{"LIKE_EMAIL": True}]
        }
    ]

    for device in DEVICES:
        patterns.append({
            "label": "DEVICE",
            "pattern": [
                {"LOWER": word.lower()}
                for word in device.split()
            ]
        })

    return patterns


def build_nlp(case_sensitive=False):
    nlp = spacy.load("en_core_web_sm")

    ruler = nlp.add_pipe(
        "entity_ruler",
        before="ner"
    )

    ruler.add_patterns(build_patterns(case_sensitive))

    return nlp


def norm(label, text):
    t = text.lower().strip()

    if label == "MONEY":
        t = t.replace("$", "").replace(" ", "")

    return t


def evaluate(nlp, records, title):
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)

    money_errors = []

    texts = [r["text"] for r in records]

    for rec, doc in zip(
        records, nlp.pipe(texts, batch_size=64)
    ):
        pred = {
            (e.label_, norm(e.label_, e.text))
            for e in doc.ents
            if e.label_ in LABELS
        }

        gold = {
            (lab, norm(lab, v))
            for lab, vals in rec["entities"].items()
            for v in vals
        }

        for lab in LABELS:
            p = {x for x in pred if x[0] == lab}
            g = {x for x in gold if x[0] == lab}

            tp[lab] += len(p & g)
            fp[lab] += len(p - g)
            fn[lab] += len(g - p)

            if lab == "MONEY" and p != g:
                if len(money_errors) < 10:
                    money_errors.append({
                        "text": rec["text"],
                        "gold": sorted(g),
                        "predicted": sorted(p)
                    })

    print(f"\n{title}")
    print(f"  {'label':11s} {'P':>6s} {'R':>6s} {'F1':>6s} {'gold':>6s}")

    result = {}

    for lab in LABELS:
        p = (
            tp[lab] / (tp[lab] + fp[lab])
            if tp[lab] + fp[lab] else 0.0
        )

        r = (
            tp[lab] / (tp[lab] + fn[lab])
            if tp[lab] + fn[lab] else 0.0
        )

        f = 2 * p * r / (p + r) if p + r else 0.0

        print(
            f"  {lab:11s} {p:6.3f} {r:6.3f} "
            f"{f:6.3f} {tp[lab] + fn[lab]:6d}"
        )

        result[lab] = {
            "precision": p,
            "recall": r,
            "f1": f,
            "gold": tp[lab] + fn[lab],
            "tp": tp[lab],
            "fp": fp[lab],
            "fn": fn[lab]
        }

    return result, money_errors


if __name__ == "__main__":
    with open("data/entities.jsonl") as fh:
        records = [json.loads(line) for line in fh]

    baseline = spacy.load("en_core_web_sm")

    print("Built-in labels:", baseline.get_pipe("ner").labels)

    sample = (
        "URGENT: order ORD-583920 arrived damaged, "
        "the HomeCam Pro box was crushed. "
        "I paid $59.99 on March 3."
    )

    print("\nBaseline sample:")

    for e in baseline(sample).ents:
        print(f"  {e.label_:10s} {e.text}")

    base_results, _ = evaluate(
        baseline,
        records,
        "Baseline: en_core_web_sm only"
    )

    del baseline

    nlp = build_nlp()

    hybrid_results, money_errors = evaluate(
        nlp,
        records,
        "Hybrid: EntityRuler + en_core_web_sm"
    )

    print("\nSample extractions:")

    for s in [
        "URGENT: order ORD-583920 arrived damaged and the HomeCam Pro box was crushed.",
        "after the update on march 3 my smarthub x2 keeps showing error code e-503.",
        "Please delete my account and all personal data linked to grace12@example.com. Worst service ever."
    ]:
        print("  ", [(e.label_, e.text) for e in nlp(s).ents])

    nlp.to_disk("models/ner_pipeline")

    print("\nSaved hybrid pipeline:", nlp.pipe_names)

    del nlp

    print("\n========== CASE-SENSITIVITY EXPERIMENT ==========")

    sensitive = build_nlp(case_sensitive=True)

    sensitive_results, _ = evaluate(
        sensitive,
        records,
        "Case-sensitive ORDER_ID experiment"
    )

    del sensitive

    r1 = hybrid_results["ORDER_ID"]["recall"]
    r0 = sensitive_results["ORDER_ID"]["recall"]

    print(f"\nCase-insensitive ORDER_ID recall: {r1:.4f}")
    print(f"Case-sensitive ORDER_ID recall:   {r0:.4f}")
    print(f"Recall degradation: {r1-r0:.4f}")

    assert r1 > r0

    report = {
        "baseline": base_results,
        "hybrid": hybrid_results,
        "case_sensitive": sensitive_results,
        "money_errors": money_errors
    }

    Path("reports/ner-metrics.json").write_text(
        json.dumps(report, indent=2)
    )

    with open("answers.txt", "a") as f:
        f.write(
            "\n[Task 5]\n"
            "Q1: Rule-based entities perform well because synthetic "
            "tickets use predictable identifier formats and a fixed "
            "device vocabulary. Real tickets may contain unseen "
            "devices, misspellings and irregular identifiers.\n"
            "Q2: EntityRuler runs before statistical NER so that "
            "domain-specific spans are established first and "
            "respected by the statistical recognizer.\n"
            f"Case-sensitive ORDER_ID recall: {r0:.4f}; "
            f"case-insensitive recall: {r1:.4f}.\n"
        )

        if money_errors:
            e = money_errors[0]
            f.write(
                f"Q3: Example: {e['text']}\n"
                f"Gold: {e['gold']}; predicted: {e['predicted']}.\n"
                "The statistical model can miss currency spans "
                "or predict incorrect entity boundaries because "
                "it is not trained specifically on these tickets.\n"
            )
        else:
            f.write(
                "Q3: No MONEY extraction errors observed "
                "in this evaluation.\n"
            )

    print("\nMONEY error examples:")

    for e in money_errors[:3]:
        print(json.dumps(e))

    print("PASS: Case-sensitivity experiment")
    print("PASS: NER metrics saved")
