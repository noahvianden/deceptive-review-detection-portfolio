from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExperimentConfig:
    root: Path
    data_dir: Path
    results_dir: Path
    nltk_data_dir: Path
    cache_dir: Path
    difraud_repo_id: str
    debojit_repo_id: str
    random_state: int
    external_transfer_max_per_label: int
    min_word_df: int
    min_char_df: int
    max_word_features: int
    max_char_features: int
    latent_semantic_components: int
    parallel_jobs: int
    stacking_cv: int
    svm_max_iter: int
    svm_tol: float


def load_experiment_config(root: Path | None = None) -> ExperimentConfig:
    prototype_root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    config_path = prototype_root / "configs" / "raw_text_experiment.json"
    payload = json.loads(config_path.read_text(encoding="utf-8"))

    return ExperimentConfig(
        root=prototype_root,
        data_dir=prototype_root / "data",
        results_dir=prototype_root / "results",
        nltk_data_dir=prototype_root / "data" / "nltk_data",
        cache_dir=prototype_root / "data" / "cache",
        difraud_repo_id=str(payload["difraud_repo_id"]),
        debojit_repo_id=str(payload["debojit_repo_id"]),
        random_state=int(payload["random_state"]),
        external_transfer_max_per_label=int(payload["external_transfer_max_per_label"]),
        min_word_df=int(payload["min_word_df"]),
        min_char_df=int(payload["min_char_df"]),
        max_word_features=int(payload["max_word_features"]),
        max_char_features=int(payload["max_char_features"]),
        latent_semantic_components=int(payload["latent_semantic_components"]),
        parallel_jobs=int(payload["parallel_jobs"]),
        stacking_cv=int(payload["stacking_cv"]),
        svm_max_iter=int(payload["svm_max_iter"]),
        svm_tol=float(payload["svm_tol"]),
    )
