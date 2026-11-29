# Model Card

Author: Tariq Hussain

## Intended Use

Educational demonstration of automated support-ticket triage.

Categories: account, billing, shipping and technical.

## Models

| Component | Model |
|---|---|
| Default classifier | TF-IDF + Logistic Regression |
| Optional classifier | prajjwal1/bert-mini |
| Sentiment | DistilBERT SST-2 |
| Semantic retrieval | all-MiniLM-L6-v2 |
| NER | spaCy en_core_web_sm + EntityRuler |

## Dataset

Synthetic support-ticket corpus containing 2,000 records.
Exact-text deduplication produced 1,895 unique records.

The stratified 80/20 split uses random seed 42.
Training and test sizes are 1,516 and 379.

## Evaluation

Both classifiers achieved 0.9754 macro-F1 and
0.9789 accuracy on the held-out synthetic test set.

Five evaluated hybrid NER entity types achieved F1=1.0.

MiniLM achieved mean hit@5=1.0 across four paraphrase queries.

## Limitations

- Synthetic templates do not represent all real customer language.
- Injected label noise affects measured classification accuracy.
- Exact-text deduplication does not eliminate every near-duplicate.
- Binary sentiment lacks a neutral category.
- Sentiment confidence is not calibrated operational urgency.
- BERT truncates inputs to 64 tokens.
- Rule-based NER may miss unseen devices and irregular identifiers.
- The semantic retrieval benchmark contains only four queries.
- API benchmarks use sequential requests on one CPU instance.

Human review is recommended for consequential support decisions.

## Upstream Model Sources

- https://huggingface.co/prajjwal1/bert-mini
- https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english
- https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- https://spacy.io/models/en

Consult upstream model cards and licenses before redistribution
or commercial use.
