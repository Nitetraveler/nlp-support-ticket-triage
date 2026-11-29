# Reproduction Guide

Author: Tariq Hussain

## Tested Environment

- Ubuntu 24.04.5 LTS
- Python 3.12.3 host
- Python 3.10 Docker runtime
- Two CPU cores
- Approximately 3.7 GiB RAM
- Temporary 4 GiB swap during the lab
- PyTorch 2.2.2 CPU
- scikit-learn 1.4.2
- spaCy 3.7.4
- Transformers 4.40.2

## Environment Setup

    python3 -m venv .venv
    source .venv/bin/activate
    source lab-env.sh

    python -m pip install --upgrade pip==24.0
    python -m pip install numpy==1.26.4

    python -m pip install torch==2.2.2+cpu \
      --index-url https://download.pytorch.org/whl/cpu

    python -m pip install -r requirements.txt
    python -m pip install accelerate==0.30.1
    python -m pip install -r requirements-portfolio.txt

    python -m spacy download en_core_web_sm

    python -m nltk.downloader \
      punkt punkt_tab stopwords wordnet omw-1.4

    python -m pip check

## Training Workflow

Run from the project root:

    python test_nlp_utils.py
    python generate_tickets.py
    python eda.py
    python similarity.py
    python near_dupes.py
    python train_classifier.py
    python ner_extract.py
    python sentiment.py
    python semantic_search.py
    python finetune.py

The training workflow requires access to pretrained model
repositories. Saved inference models are included through
Git and Git LFS.

Reproduction may append written answers and overwrite
experiment reports. Use a separate clone for retraining.

## Deployment

    docker build -t ticket-nlp-api:1.1 .
    docker run -d --name ticket-api \
      -p 127.0.0.1:8080:8000 \
      --memory 3g ticket-nlp-api:1.1

## Validation

    ./validate_lab.sh

    python scripts/generate_portfolio.py

    sha256sum -c evidence/SHA256SUMS

The checksum manifest describes the original submitted
artifacts. Retraining or regenerating graphics can change
their hashes.

Exact training times depend on hardware and system load.
