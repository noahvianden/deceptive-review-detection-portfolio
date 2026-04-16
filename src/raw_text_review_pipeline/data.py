from __future__ import annotations

import csv
import json
import os
import random
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import snapshot_download

from .config import ExperimentConfig


LABEL_NAMES = {
    0: "non-deceptive",
    1: "deceptive",
}


@dataclass(frozen=True)
class RawReviewSample:
    sample_id: str
    source_dataset: str
    split: str
    label: int
    label_name: str
    text: str
    group: str
    metadata: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class DatasetBundle:
    train: tuple[RawReviewSample, ...]
    validation: tuple[RawReviewSample, ...]
    test: tuple[RawReviewSample, ...]
    external_transfer: tuple[RawReviewSample, ...]
    manifest: dict

    @property
    def train_validation(self) -> tuple[RawReviewSample, ...]:
        return self.train + self.validation

    @property
    def all_primary(self) -> tuple[RawReviewSample, ...]:
        return self.train + self.validation + self.test


def download_hugging_face_snapshot(
    repo_id: str,
    local_dir: Path,
    allow_patterns: list[str],
) -> Path:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    local_dir.mkdir(parents=True, exist_ok=True)

    required_files = [local_dir / pattern for pattern in allow_patterns if "*" not in pattern]
    if required_files and all(path.exists() for path in required_files):
        return local_dir

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*local_dir_use_symlinks argument is deprecated.*",
        )
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=local_dir,
            allow_patterns=allow_patterns,
        )
    return local_dir


def parse_difraud_split(path: Path, split: str) -> tuple[RawReviewSample, ...]:
    samples: list[RawReviewSample] = []
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            row = json.loads(line)
            label = int(row["label"])
            samples.append(
                RawReviewSample(
                    sample_id=f"difraud-product-reviews-{split}-{index:05d}",
                    source_dataset="difraud_product_reviews",
                    split=split,
                    label=label,
                    label_name=LABEL_NAMES[label],
                    text=str(row["text"]).strip(),
                    group="amazon_product_reviews",
                    metadata=(),
                )
            )
    return tuple(samples)


def parse_debojit_csv(
    path: Path,
    max_per_label: int,
    random_state: int,
) -> tuple[RawReviewSample, ...]:
    grouped: dict[int, list[RawReviewSample]] = {0: [], 1: []}
    label_map = {
        "OR": 0,
        "CG": 1,
    }
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for index, row in enumerate(reader):
            raw_label = str(row["label"]).strip()
            if raw_label not in label_map:
                continue
            label = label_map[raw_label]
            grouped[label].append(
                RawReviewSample(
                    sample_id=f"debojit-fake-reviews-{index:05d}",
                    source_dataset="debojit_fake_review_dataset",
                    split="external_transfer",
                    label=label,
                    label_name=LABEL_NAMES[label],
                    text=str(row["text_"]).strip(),
                    group=str(row.get("category", "unknown")).strip().lower(),
                    metadata=(
                        ("rating", str(row.get("rating", ""))),
                        ("original_label", raw_label),
                    ),
                )
            )

    rng = random.Random(random_state)
    sampled: list[RawReviewSample] = []
    for label, rows in grouped.items():
        rng.shuffle(rows)
        sampled.extend(rows[:max_per_label])

    sampled.sort(key=lambda sample: sample.sample_id)
    return tuple(sampled)


def dataset_split_summary(samples: tuple[RawReviewSample, ...]) -> dict:
    label_counts = Counter(sample.label_name for sample in samples)
    token_lengths = [len(sample.text.split()) for sample in samples] or [0]
    return {
        "rows": len(samples),
        "labels": dict(sorted(label_counts.items())),
        "average_tokens": sum(token_lengths) / len(token_lengths),
        "max_tokens": max(token_lengths),
    }


def load_dataset_bundle(config: ExperimentConfig) -> DatasetBundle:
    difraud_dir = download_hugging_face_snapshot(
        repo_id=config.difraud_repo_id,
        local_dir=config.data_dir / "raw_text_sources" / "difraud",
        allow_patterns=[
            "README.md",
            "product_reviews/train.jsonl",
            "product_reviews/validation.jsonl",
            "product_reviews/test.jsonl",
        ],
    )
    debojit_dir = download_hugging_face_snapshot(
        repo_id=config.debojit_repo_id,
        local_dir=config.data_dir / "raw_text_sources" / "debojit",
        allow_patterns=[
            "README.md",
            "fake_reviews.csv",
        ],
    )

    train = parse_difraud_split(difraud_dir / "product_reviews" / "train.jsonl", "train")
    validation = parse_difraud_split(difraud_dir / "product_reviews" / "validation.jsonl", "validation")
    test = parse_difraud_split(difraud_dir / "product_reviews" / "test.jsonl", "test")
    external_transfer = parse_debojit_csv(
        debojit_dir / "fake_reviews.csv",
        max_per_label=config.external_transfer_max_per_label,
        random_state=config.random_state,
    )

    manifest = {
        "primary_dataset": {
            "name": "DIFrauD product_reviews",
            "repo_id": config.difraud_repo_id,
            "splits": {
                "train": dataset_split_summary(train),
                "validation": dataset_split_summary(validation),
                "test": dataset_split_summary(test),
            },
        },
        "external_transfer_dataset": {
            "name": "debojit01/fake-review-dataset",
            "repo_id": config.debojit_repo_id,
            "sampling": {
                "max_per_label": config.external_transfer_max_per_label,
                "random_state": config.random_state,
            },
            "split": dataset_split_summary(external_transfer),
        },
    }

    return DatasetBundle(
        train=train,
        validation=validation,
        test=test,
        external_transfer=external_transfer,
        manifest=manifest,
    )
