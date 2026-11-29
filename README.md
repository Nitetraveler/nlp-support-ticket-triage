# Northwind NLP — Intelligent Support Ticket Triage

**Author:** Tariq Hussain

End-to-end Natural Language Processing, Machine Learning,
Transformer Fine-Tuning and CPU-Based MLOps Project.

![Final achievement dashboard](portfolio/validation/30_final_achievement_dashboard.png)

## Project Overview

An intelligent support-ticket triage system that automatically
classifies customer requests, extracts domain-specific entities,
evaluates sentiment and assigns operational priority.

The system provides two classification engines:

- TF-IDF with Logistic Regression (default).
- Fine-tuned BERT-mini (optional transformer engine).

Both engines share a hybrid spaCy NER pipeline, DistilBERT
sentiment analysis and rule-based priority assignment.

## Project Architecture

![Architecture](portfolio/architecture/01_end_to_end_architecture.png)

![Deployment](portfolio/architecture/05_dual_engine_deployment.png)

## Final Results

| Metric | Result |
|---|---:|
| Official lab validation | 7/7 passed |
| Challenge validation | Passed |
| Original tickets | 2,000 |
| Unique tickets | 1,895 |
| Training records | 1,516 |
| Held-out test records | 379 |
| TF-IDF accuracy | 97.89% |
| TF-IDF macro-F1 | 97.54% |
| BERT accuracy | 97.89% |
| BERT macro-F1 | 97.54% |
| Hybrid NER F1 | 100% on synthetic evaluation |
| TF-IDF mean hit@5 | 40% |
| MiniLM mean hit@5 | 100% |
| API benchmark | 20/20 successful |
| Portfolio graphics | 30 |

## Completed Lab Tasks

| Task | Implementation | Status |
|---|---|---|
| 1 | Text preprocessing and unit tests | PASS |
| 2 | Synthetic corpus and exploratory analysis | PASS |
| 3 | BoW, TF-IDF and cosine similarity | PASS |
| 4 | Classification and hyperparameter tuning | PASS |
| 5 | Hybrid named entity recognition | PASS |
| 6 | Sentiment and semantic embeddings | PASS |
| 7 | FastAPI and Docker deployment | PASS |
| Challenge | BERT fine-tuning and dual-engine API | PASS |

## Exploratory Data Analysis

![Category distribution](portfolio/eda/06_category_distribution.png)

![Duplicate analysis](portfolio/eda/09_duplicate_analysis.png)

Exact-text deduplication removed 105 duplicate records.
The raw split contained 27 overlapping test records.
Deduplication eliminated exact-text train/test leakage.

## Classification Results

![TF-IDF confusion matrix](portfolio/classification/11_tfidf_confusion_matrix.png)

![BERT confusion matrix](portfolio/classification/12_bert_confusion_matrix.png)

![Classifier comparison](portfolio/classification/14_classifier_comparison.png)

Both classifiers achieved identical held-out confusion matrices.
Eight disagreements appear consistent with injected label noise.
Original dataset labels were preserved.

## Hybrid Named Entity Recognition

![Hybrid NER](portfolio/ner/16_baseline_vs_hybrid.png)

Supported domain entities include:

- ORDER_ID
- ERROR_CODE
- EMAIL
- DEVICE
- MONEY
- DATE (API extraction)

The five evaluated entity types achieved perfect F1 on
the synthetic corpus. This does not establish equivalent
performance on unseen real-world customer tickets.

## Transformer Challenge

![BERT training loss](portfolio/transformers/20_bert_training_loss.png)

Model: prajjwal1/bert-mini

- Parameters: 11,171,588
- Epochs: 2
- Batch size: 16
- Maximum sequence length: 64
- Learning rate: 5e-5
- Device: CPU
- Training time: 96.30 seconds
- Held-out macro-F1: 97.54%

## Semantic Search

![Semantic retrieval](portfolio/transformers/22_semantic_retrieval.png)

MiniLM embeddings achieved a mean hit@5 of 1.00 across
four paraphrase queries, compared with 0.40 for TF-IDF.

## API Performance

![API latency](portfolio/performance/25_api_latency_comparison.png)

| Metric | TF-IDF | BERT-mini |
|---|---:|---:|
| Accuracy | 97.89% | 97.89% |
| Macro-F1 | 97.54% | 97.54% |
| Mean API latency | 81.32 ms | 93.87 ms |
| P95 API latency | 83.87 ms | 112.33 ms |
| Classifier artifact | 30.60 KiB | 43.53 MiB |
| Training duration | 0.0726 s | 96.30 s |

TF-IDF timing measures only the final pipeline refit,
excluding cross-validation and hyperparameter search.

API timing includes shared sentiment and NER processing.
Each engine was measured over ten requests after warm-up.

## Quick Start

Clone this repository and retrieve Git LFS model objects:

    git lfs install
    git lfs pull

Build and run the complete API:

    docker build -t ticket-nlp-api:1.1 .
    docker run -d --name ticket-api \
      -p 127.0.0.1:8080:8000 \
      --memory 3g ticket-nlp-api:1.1

Check service health:

    curl http://localhost:8080/health

Default classifier:

    curl -X POST http://localhost:8080/analyze \
      -H 'Content-Type: application/json' \
      -d '{"text":"My package has not arrived."}'

Transformer classifier:

    curl -X POST \
      'http://localhost:8080/analyze?engine=bert' \
      -H 'Content-Type: application/json' \
      -d '{"text":"My SmartHub X2 shows error E-503."}'

Interactive API documentation:

    http://localhost:8080/docs

## Repository Contents

| Path | Purpose |
|---|---|
| data/ | Synthetic corpus, entity annotations and embeddings |
| models/ | Trained classifiers, sentiment and NER pipelines |
| reports/ | Measured experiment results |
| evidence/ | Execution and validation logs |
| portfolio/ | Thirty professional graphics |
| docs/ | Technical documentation |
| scripts/ | Reproducible portfolio generation |
| app.py | Dual-engine FastAPI application |
| finetune.py | Transformer fine-tuning |
| validate_lab.sh | Seven-task validation script |
| answers.txt | Written lab and challenge answers |
| Dockerfile | Offline CPU inference container |

## Technical Documentation

- [Reproduction guide](docs/reproduction.md)
- [Model card](docs/model-card.md)
- [API documentation](docs/api-reference.md)
- [Security and limitations](docs/security.md)
- [Lab implementation deviations](docs/lab-deviations.md)
- [Complete graphics gallery](portfolio/README.md)

## Validation

The supplied validator expects the project at ~/nlp-lab,
an activated virtual environment and a running API on port 8080.

    ./validate_lab.sh

Recorded result:

    Passed: 7  Failed: 0
    Official validator exit code: 0

Project integrity:

    sha256sum -c evidence/SHA256SUMS

## Production Recommendation

Retain TF-IDF as the default classifier because it achieves
equivalent measured accuracy with lower latency and a much
smaller classifier artifact.

Retain BERT as an optional engine for further evaluation
on more diverse, representative real-world datasets.

## Attribution

Project implementation and portfolio: Tariq Hussain.

Pretrained models and third-party libraries retain their
respective upstream licenses and attribution requirements.

This is an educational lab implementation, not a claim
of production certification or independently awarded marks.
