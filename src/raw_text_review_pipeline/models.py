from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.special import expit
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import Normalizer

from .config import ExperimentConfig
from .features import (
    char_vectorizer,
    lemma_vectorizer,
    pos_vectorizer,
    stylometric_branch,
    word_vectorizer,
)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    description: str


def build_linear_margin_classifier(config: ExperimentConfig, alpha: float):
    return SGDClassifier(
        loss="hinge",
        alpha=alpha,
        max_iter=config.svm_max_iter,
        tol=config.svm_tol,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=5,
        average=True,
        random_state=config.random_state,
    )


def build_word_char_linear_svm(config: ExperimentConfig):
    return Pipeline(
        steps=[
            (
                "features",
                FeatureUnion(
                    n_jobs=config.parallel_jobs,
                    transformer_list=[
                        ("word_ngrams", word_vectorizer(config)),
                        ("char_ngrams", char_vectorizer(config)),
                    ]
                ),
            ),
            (
                "classifier",
                build_linear_margin_classifier(config, alpha=1e-5),
            ),
        ]
    )


def build_lemma_pos_style_logreg(config: ExperimentConfig):
    return Pipeline(
        steps=[
            (
                "features",
                FeatureUnion(
                    n_jobs=config.parallel_jobs,
                    transformer_list=[
                        ("lemma_ngrams", lemma_vectorizer(config)),
                        ("pos_ngrams", pos_vectorizer()),
                        ("style", stylometric_branch()),
                    ]
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=1.2,
                    max_iter=5000,
                    solver="liblinear",
                    random_state=config.random_state,
                ),
            ),
        ]
    )


def build_latent_semantic_logreg(config: ExperimentConfig):
    return Pipeline(
        steps=[
            ("features", lemma_vectorizer(config)),
            (
                "svd",
                TruncatedSVD(
                    n_components=config.latent_semantic_components,
                    n_iter=8,
                    random_state=config.random_state,
                ),
            ),
            ("normalize", Normalizer(copy=False)),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    max_iter=5000,
                    solver="liblinear",
                    random_state=config.random_state,
                ),
            ),
        ]
    )


def build_raw_text_hybrid_svm(config: ExperimentConfig):
    return Pipeline(
        steps=[
            (
                "features",
                FeatureUnion(
                    n_jobs=config.parallel_jobs,
                    transformer_list=[
                        ("word_ngrams", word_vectorizer(config)),
                        ("char_ngrams", char_vectorizer(config)),
                        ("lemma_ngrams", lemma_vectorizer(config)),
                        ("pos_ngrams", pos_vectorizer()),
                        ("style", stylometric_branch()),
                    ]
                ),
            ),
            (
                "classifier",
                build_linear_margin_classifier(config, alpha=2e-5),
            ),
        ]
    )


def build_stacked_hybrid(config: ExperimentConfig):
    return StackingClassifier(
        estimators=[
            ("word_char_linear_svm", build_word_char_linear_svm(config)),
            ("lemma_pos_style_logreg", build_lemma_pos_style_logreg(config)),
            ("latent_semantic_logreg", build_latent_semantic_logreg(config)),
            ("raw_text_hybrid_svm", build_raw_text_hybrid_svm(config)),
        ],
        final_estimator=LogisticRegression(
            C=1.0,
            max_iter=5000,
            solver="liblinear",
            random_state=config.random_state,
        ),
        cv=config.stacking_cv,
        n_jobs=config.parallel_jobs,
        stack_method="auto",
    )


def model_specs() -> tuple[ModelSpec, ...]:
    return (
        ModelSpec(
            key="word_char_linear_svm",
            label="Word + Character Linear SVM",
            description="Uses raw-word TF-IDF and character n-grams to model lexical meaning and orthographic style.",
        ),
        ModelSpec(
            key="lemma_pos_style_logreg",
            label="Lemma + POS + Style Logistic Regression",
            description="Combines lemmatized content, POS-tag sequences, and handcrafted stylometric features extracted from raw text.",
        ),
        ModelSpec(
            key="latent_semantic_logreg",
            label="Latent Semantic Logistic Regression",
            description="Compresses lemmatized TF-IDF with TruncatedSVD to add a denser semantic document view.",
        ),
        ModelSpec(
            key="raw_text_hybrid_svm",
            label="Raw-Text Hybrid Linear SVM",
            description="Fuses lexical, character, lemma, POS, and stylometric branches into a single wide-margin classifier.",
        ),
        ModelSpec(
            key="stacked_hybrid",
            label="Stacked Raw-Text Ensemble",
            description="Learns a meta-classifier over four complementary raw-text NLP models.",
        ),
    )


def model_builders() -> dict[str, Callable[[ExperimentConfig], object]]:
    return {
        "word_char_linear_svm": build_word_char_linear_svm,
        "lemma_pos_style_logreg": build_lemma_pos_style_logreg,
        "latent_semantic_logreg": build_latent_semantic_logreg,
        "raw_text_hybrid_svm": build_raw_text_hybrid_svm,
        "stacked_hybrid": build_stacked_hybrid,
    }


def extract_signal(estimator, X) -> tuple[list[float], list[float | None], str]:
    probabilities: list[float | None] = [None] * len(X)
    if hasattr(estimator, "predict_proba"):
        probability_matrix = estimator.predict_proba(X)
        positive_probabilities = probability_matrix[:, 1].astype(float)
        return positive_probabilities.tolist(), positive_probabilities.tolist(), "predict_proba"
    if hasattr(estimator, "decision_function"):
        decision_scores = estimator.decision_function(X)
        positive_scores = np.asarray(decision_scores, dtype=float).reshape(-1)
        calibrated = expit(positive_scores)
        return positive_scores.tolist(), calibrated.tolist(), "decision_function"
    predictions = estimator.predict(X)
    fallback_scores = np.asarray(predictions, dtype=float).reshape(-1)
    return fallback_scores.tolist(), probabilities, "prediction_only"


def confidence_from_signal(signal: float, probability: float | None, mode: str) -> float:
    if probability is not None:
        return abs(probability - 0.5) * 2.0
    if mode == "decision_function":
        return abs(signal)
    return 1.0
