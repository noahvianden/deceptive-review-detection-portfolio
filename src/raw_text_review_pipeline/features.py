from __future__ import annotations

from collections import Counter
from statistics import mean, pstdev

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ExperimentConfig
from .nlp import FIRST_PERSON_TOKENS, NEGATION_TOKENS, PreparedReview


def safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


class PreparedTextView(BaseEstimator, TransformerMixin):
    def __init__(self, view: str) -> None:
        self.view = view

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if self.view == "normalized":
            return [sample.normalized_text for sample in X]
        if self.view == "lemmas":
            return [" ".join(sample.lemma_tokens) for sample in X]
        if self.view == "pos":
            return [" ".join(sample.pos_tags) for sample in X]
        raise ValueError(f"Unknown text view: {self.view}")

    def get_feature_names_out(self, input_features=None):
        return np.asarray([self.view], dtype=object)


class StylometricFeatures(BaseEstimator, TransformerMixin):
    feature_names = np.asarray(
        [
            "token_count",
            "sentence_count",
            "avg_sentence_length",
            "std_sentence_length",
            "type_token_ratio",
            "hapax_ratio",
            "avg_token_length",
            "std_token_length",
            "punctuation_ratio",
            "digit_ratio",
            "uppercase_ratio",
            "titlecase_ratio",
            "stopword_ratio",
            "noun_ratio",
            "verb_ratio",
            "adjective_ratio",
            "adverb_ratio",
            "pronoun_ratio",
            "first_person_ratio",
            "negation_ratio",
            "exclamation_ratio",
            "question_ratio",
            "lexical_density",
            "sentiment_neg",
            "sentiment_neu",
            "sentiment_pos",
            "sentiment_compound",
        ],
        dtype=object,
    )

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray([self._extract(sample) for sample in X], dtype=float)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names

    def _extract(self, sample: PreparedReview) -> list[float]:
        alpha_count = max(1, len(sample.alpha_tokens))
        total_count = max(1, len(sample.lower_tokens))
        sentence_lengths = list(sample.sentence_lengths) or [0]
        token_lengths = [len(token) for token in sample.alpha_tokens] or [0]
        counts = Counter(sample.alpha_tokens)

        return [
            float(len(sample.lower_tokens)),
            float(len(sentence_lengths)),
            float(mean(sentence_lengths)),
            float(pstdev(sentence_lengths)) if len(sentence_lengths) > 1 else 0.0,
            safe_ratio(len(set(sample.alpha_tokens)), alpha_count),
            safe_ratio(sum(1 for count in counts.values() if count == 1), alpha_count),
            float(mean(token_lengths)),
            float(pstdev(token_lengths)) if len(token_lengths) > 1 else 0.0,
            safe_ratio(sample.punctuation_count, total_count),
            safe_ratio(sample.digit_token_count, total_count),
            safe_ratio(sample.uppercase_token_count, alpha_count),
            safe_ratio(sample.titlecase_token_count, alpha_count),
            safe_ratio(sample.stopword_count, alpha_count),
            safe_ratio(sum(tag.startswith("NN") for tag in sample.pos_tags), total_count),
            safe_ratio(sum(tag.startswith("VB") for tag in sample.pos_tags), total_count),
            safe_ratio(sum(tag.startswith("JJ") for tag in sample.pos_tags), total_count),
            safe_ratio(sum(tag.startswith("RB") for tag in sample.pos_tags), total_count),
            safe_ratio(sum(tag.startswith("PRP") or tag.startswith("WP") for tag in sample.pos_tags), total_count),
            safe_ratio(sum(token in FIRST_PERSON_TOKENS for token in sample.alpha_tokens), alpha_count),
            safe_ratio(
                sum(token in NEGATION_TOKENS or token.endswith("n't") for token in sample.alpha_tokens),
                alpha_count,
            ),
            safe_ratio(sample.exclamation_count, total_count),
            safe_ratio(sample.question_count, total_count),
            safe_ratio(
                sum(tag.startswith(("NN", "VB", "JJ", "RB")) for tag in sample.pos_tags),
                total_count,
            ),
            sample.sentiment_neg,
            sample.sentiment_neu,
            sample.sentiment_pos,
            sample.sentiment_compound,
        ]


def word_vectorizer(config: ExperimentConfig) -> Pipeline:
    return Pipeline(
        steps=[
            ("view", PreparedTextView("normalized")),
            (
                "vectorizer",
                TfidfVectorizer(
                    token_pattern=r"(?u)\b\w+\b",
                    lowercase=False,
                    ngram_range=(1, 2),
                    min_df=config.min_word_df,
                    max_df=0.97,
                    max_features=config.max_word_features,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def char_vectorizer(config: ExperimentConfig) -> Pipeline:
    return Pipeline(
        steps=[
            ("view", PreparedTextView("normalized")),
            (
                "vectorizer",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=config.min_char_df,
                    max_features=config.max_char_features,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def lemma_vectorizer(config: ExperimentConfig) -> Pipeline:
    return Pipeline(
        steps=[
            ("view", PreparedTextView("lemmas")),
            (
                "vectorizer",
                TfidfVectorizer(
                    token_pattern=r"(?u)\b\w+\b",
                    lowercase=False,
                    ngram_range=(1, 2),
                    min_df=config.min_word_df,
                    max_df=0.97,
                    max_features=config.max_word_features,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def pos_vectorizer() -> Pipeline:
    return Pipeline(
        steps=[
            ("view", PreparedTextView("pos")),
            (
                "vectorizer",
                TfidfVectorizer(
                    token_pattern=r"(?u)\b\S+\b",
                    lowercase=False,
                    ngram_range=(1, 3),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def stylometric_branch() -> Pipeline:
    return Pipeline(
        steps=[
            ("features", StylometricFeatures()),
            ("scale", StandardScaler()),
        ]
    )
