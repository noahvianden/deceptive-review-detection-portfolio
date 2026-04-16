# Deceptive Review Detection Portfolio Prototype

This repository contains the code artifact for the portfolio project
"Detecting Deceptive Online Product Reviews with a Raw-Text NLP Pipeline".

## Scope

The prototype detects deceptive versus non-deceptive product reviews with a
raw-text NLP pipeline built around:

- lexical and character TF-IDF features
- lemmatized lexical features
- POS-tag n-grams
- stylometric features
- sentiment features
- multiple linear baselines and an ensemble comparison

The main benchmark is the `product_reviews` subset of the Hugging Face dataset
`difraud/difraud`. An auxiliary external transfer evaluation uses
`debojit01/fake-review-dataset`.

## Repository Structure

- `run_experiment.py`
  entry point for the full experiment
- `configs/raw_text_experiment.json`
  experiment settings
- `src/raw_text_review_pipeline/`
  modular pipeline implementation
- `tests/`
  unit tests for key loading and NLP feature utilities
- `results/`
  exported evaluation summaries from the current run

## Setup

Create and activate a Python environment, then install the dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

```powershell
python run_experiment.py
python -m unittest discover -s tests
```

On the first run, the pipeline downloads the required raw-text datasets from
Hugging Face and prepares local NLP caches. Repeated runs reuse those cached
artifacts.

## Current Results

Validation-based model selection chooses the `Raw-Text Hybrid Linear SVM`.
Its locked-test result on DIFrauD reaches:

- accuracy `0.6730`
- deceptive F1 `0.6708`
- average precision `0.7140`
- ROC AUC `0.7288`

A post-hoc retrained comparison across all five model families shows the
strongest locked-test score for the `Lemma + POS + Style Logistic Regression`
with:

- accuracy `0.6840`
- deceptive F1 `0.6844`
- average precision `0.7354`
- ROC AUC `0.7422`

The external transfer run on a balanced 6,000-row sample from
`debojit01/fake-review-dataset` reaches:

- accuracy `0.5868`
- deceptive F1 `0.5263`

## Notes

- The repository intentionally excludes vendored dependencies, cached NLP data,
  and local dataset snapshots.
- Results are reproducible through the public Hugging Face sources referenced
  above, subject to normal environment differences.
