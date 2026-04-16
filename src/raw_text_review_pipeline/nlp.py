from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import nltk
from nltk import pos_tag_sents, sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.corpus.reader.wordnet import ADJ, ADV, NOUN, VERB
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.stem import WordNetLemmatizer

from .config import ExperimentConfig
from .data import RawReviewSample


REQUIRED_RESOURCES = (
    "tokenizers/punkt",
    "tokenizers/punkt_tab",
    "taggers/averaged_perceptron_tagger_eng",
    "corpora/stopwords",
    "corpora/wordnet",
    "corpora/omw-1.4",
    "sentiment/vader_lexicon.zip",
)

RESOURCE_NAMES = (
    "punkt",
    "punkt_tab",
    "averaged_perceptron_tagger_eng",
    "stopwords",
    "wordnet",
    "omw-1.4",
    "vader_lexicon",
)

WHITESPACE_PATTERN = re.compile(r"\s+")
FIRST_PERSON_TOKENS = {"i", "me", "my", "mine", "we", "us", "our", "ours"}
NEGATION_TOKENS = {"not", "never", "no", "none", "nothing", "neither", "nor", "n't"}


@dataclass(frozen=True)
class PreparedReview:
    sample_id: str
    source_dataset: str
    split: str
    label: int
    label_name: str
    text: str
    group: str
    metadata: tuple[tuple[str, str], ...]
    normalized_text: str
    raw_tokens: tuple[str, ...]
    lower_tokens: tuple[str, ...]
    alpha_tokens: tuple[str, ...]
    lemma_tokens: tuple[str, ...]
    pos_tags: tuple[str, ...]
    sentence_lengths: tuple[int, ...]
    punctuation_count: int
    exclamation_count: int
    question_count: int
    digit_token_count: int
    uppercase_token_count: int
    titlecase_token_count: int
    stopword_count: int
    sentiment_neg: float
    sentiment_neu: float
    sentiment_pos: float
    sentiment_compound: float


def ensure_nltk_resources(nltk_data_dir: Path) -> None:
    nltk_data_dir.mkdir(parents=True, exist_ok=True)
    if str(nltk_data_dir) not in nltk.data.path:
        nltk.data.path.insert(0, str(nltk_data_dir))

    for resource_path, resource_name in zip(REQUIRED_RESOURCES, RESOURCE_NAMES):
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(resource_name, download_dir=str(nltk_data_dir), quiet=True)


def normalize_text(text: str) -> str:
    return WHITESPACE_PATTERN.sub(" ", text.strip())


def wordnet_pos(tag: str) -> str | None:
    if tag.startswith("J"):
        return ADJ
    if tag.startswith("V"):
        return VERB
    if tag.startswith("N"):
        return NOUN
    if tag.startswith("R"):
        return ADV
    return None


def prepare_samples(
    samples: tuple[RawReviewSample, ...],
    config: ExperimentConfig,
) -> tuple[PreparedReview, ...]:
    if not samples:
        return ()

    ensure_nltk_resources(config.nltk_data_dir)
    config.cache_dir.mkdir(parents=True, exist_ok=True)
    lemmatizer = WordNetLemmatizer()
    stopword_set = set(stopwords.words("english"))
    sentiment = SentimentIntensityAnalyzer()

    split_name = samples[0].split
    source_name = samples[0].source_dataset
    cache_file = config.cache_dir / f"prepared_{source_name}_{split_name}.pkl"
    fingerprint = {
        "count": len(samples),
        "first_id": samples[0].sample_id,
        "last_id": samples[-1].sample_id,
        "total_chars": sum(len(sample.text) for sample in samples),
    }

    if cache_file.exists():
        with cache_file.open("rb") as handle:
            cached_payload = pickle.load(handle)
        if cached_payload.get("fingerprint") == fingerprint:
            return tuple(cached_payload["prepared"])

    normalized_texts = [normalize_text(sample.text) for sample in samples]
    token_sequences = [tuple(word_tokenize(text)) for text in normalized_texts]
    sentence_sequences = [tuple(sent_tokenize(text)) for text in normalized_texts]
    tagged_sequences = pos_tag_sents([list(tokens) for tokens in token_sequences])

    prepared: list[PreparedReview] = []
    for sample, normalized, tokens, sentences, tagged_tokens in zip(
        samples,
        normalized_texts,
        token_sequences,
        sentence_sequences,
        tagged_sequences,
    ):
        lower_tokens = tuple(token.lower() for token in tokens)
        alpha_tokens = tuple(token for token in lower_tokens if any(char.isalpha() for char in token))

        lemma_tokens = []
        for token, tag in tagged_tokens:
            lower_token = token.lower()
            wn_pos = wordnet_pos(tag)
            if wn_pos is None:
                lemma_tokens.append(lemmatizer.lemmatize(lower_token))
            else:
                lemma_tokens.append(lemmatizer.lemmatize(lower_token, wn_pos))

        sentence_lengths = []
        for sentence in sentences:
            sentence_lengths.append(len(word_tokenize(sentence)))

        raw_alpha_tokens = [token for token in tokens if any(char.isalpha() for char in token)]
        scores = sentiment.polarity_scores(normalized)

        prepared.append(
            PreparedReview(
                sample_id=sample.sample_id,
                source_dataset=sample.source_dataset,
                split=sample.split,
                label=sample.label,
                label_name=sample.label_name,
                text=sample.text,
                group=sample.group,
                metadata=sample.metadata,
                normalized_text=normalized,
                raw_tokens=tokens,
                lower_tokens=lower_tokens,
                alpha_tokens=alpha_tokens,
                lemma_tokens=tuple(lemma_tokens),
                pos_tags=tuple(tag for _, tag in tagged_tokens),
                sentence_lengths=tuple(sentence_lengths) if sentence_lengths else (len(tokens),),
                punctuation_count=sum(not any(char.isalnum() for char in token) for token in tokens),
                exclamation_count=normalized.count("!"),
                question_count=normalized.count("?"),
                digit_token_count=sum(any(char.isdigit() for char in token) for token in lower_tokens),
                uppercase_token_count=sum(
                    token.isupper() and any(char.isalpha() for char in token) for token in raw_alpha_tokens
                ),
                titlecase_token_count=sum(
                    token[:1].isupper() and any(char.isalpha() for char in token) for token in raw_alpha_tokens
                ),
                stopword_count=sum(token in stopword_set for token in alpha_tokens),
                sentiment_neg=float(scores["neg"]),
                sentiment_neu=float(scores["neu"]),
                sentiment_pos=float(scores["pos"]),
                sentiment_compound=float(scores["compound"]),
            )
        )

    with cache_file.open("wb") as handle:
        pickle.dump({"fingerprint": fingerprint, "prepared": prepared}, handle)

    return tuple(prepared)
