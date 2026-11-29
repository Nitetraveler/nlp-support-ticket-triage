"""CPU transformer fine-tuning for support-ticket triage.

Author: Tariq Hussain
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

from sklearn.model_selection import train_test_split

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed
)

torch.set_num_threads(2)
set_seed(42)

MODEL_ID = "prajjwal1/bert-mini"
OUTPUT_DIR = "models/ticket_bert"

df = (
    pd.read_csv("data/tickets.csv")
    .drop_duplicates("text")
    .reset_index(drop=True)
)

labels = sorted(df["category"].unique())

label2id = {
    label: i for i, label in enumerate(labels)
}

id2label = {
    i: label for label, i in label2id.items()
}

train, test = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["category"]
)

assert len(train) == 1516
assert len(test) == 379
assert not set(train.text) & set(test.text)

print("Model:", MODEL_ID)
print("Labels:", label2id)
print("Train:", len(train))
print("Test:", len(test))
print("CPU threads:", torch.get_num_threads())

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)


class TicketDataset(torch.utils.data.Dataset):

    def __init__(self, frame):

        self.encodings = tokenizer(
            frame["text"].tolist(),
            max_length=64,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        self.labels = torch.tensor(
            frame["category"].map(label2id).tolist(),
            dtype=torch.long
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):

        item = {
            key: value[idx]
            for key, value in self.encodings.items()
        }

        item["labels"] = self.labels[idx]

        return item


train_ds = TicketDataset(train)
test_ds = TicketDataset(test)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_ID,
    num_labels=len(labels),
    id2label=id2label,
    label2id=label2id
)

print(
    "Parameters:",
    sum(p.numel() for p in model.parameters())
)


def compute_metrics(pred):

    logits, gold = pred
    predicted = np.argmax(logits, axis=1)

    return {
        "accuracy": accuracy_score(gold, predicted),
        "macro_f1": f1_score(
            gold,
            predicted,
            average="macro"
        )
    }


args = TrainingArguments(
    output_dir="reports/bert-training",
    num_train_epochs=2,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    learning_rate=5e-5,
    use_cpu=True,
    seed=42,
    data_seed=42,
    logging_steps=20,
    evaluation_strategy="no",
    save_strategy="no",
    report_to=[],
    dataloader_num_workers=0
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics
)

print("\n========== START BERT TRAINING ==========")

start = time.perf_counter()

training_result = trainer.train()

duration = time.perf_counter() - start

print("\n========== HELD-OUT TEST EVALUATION ==========")

prediction = trainer.predict(test_ds)

gold = prediction.label_ids
pred = np.argmax(prediction.predictions, axis=1)

accuracy = float(accuracy_score(gold, pred))

macro_f1 = float(
    f1_score(gold, pred, average="macro")
)

print("Training seconds:", round(duration, 2))
print("Test accuracy:", round(accuracy, 4))
print("Test macro-F1:", round(macro_f1, 4))

print(
    classification_report(
        gold,
        pred,
        labels=list(range(len(labels))),
        target_names=labels,
        zero_division=0
    )
)

cm = confusion_matrix(
    gold,
    pred,
    labels=list(range(len(labels)))
)

print("Confusion matrix:")
print(cm)

print("\n========== SAVE FINE-TUNED MODEL ==========")

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

report = {
    "model": MODEL_ID,
    "device": "cpu",
    "epochs": 2,
    "batch_size": 16,
    "learning_rate": 5e-5,
    "max_length": 64,
    "n_train": len(train),
    "n_test": len(test),
    "training_seconds": duration,
    "accuracy": accuracy,
    "macro_f1": macro_f1,
    "labels": labels,
    "confusion_matrix": cm.tolist(),
    "training_metrics": training_result.metrics,
    "training_history": trainer.state.log_history,
    "classification_report": classification_report(
        gold,
        pred,
        labels=list(range(len(labels))),
        target_names=labels,
        output_dict=True,
        zero_division=0
    )
}

Path("reports/bert-metrics.json").write_text(
    json.dumps(report, indent=2)
)

errors = test.copy()
errors["predicted"] = [
    id2label[int(i)] for i in pred
]

errors[
    errors["category"] != errors["predicted"]
].to_csv(
    "reports/bert-errors.csv",
    index=False
)

metrics_path = Path("models/metrics.json")
metrics = json.loads(metrics_path.read_text())

metrics["transformer_macro_f1"] = round(macro_f1, 4)

metrics_path.write_text(
    json.dumps(metrics, indent=2)
)

print("\n========== CLASSIFIER COMPARISON ==========")

print("TF-IDF macro-F1:", metrics["macro_f1"])
print("BERT macro-F1:", macro_f1)
print("TF-IDF accuracy:", metrics["accuracy"])
print("BERT accuracy:", accuracy)

assert macro_f1 >= 0.90, "Challenge F1 threshold not met"

print("PASS: BERT challenge performance threshold")
print("PASS: Fine-tuned model saved")
print("PASS: Evaluation evidence saved")
