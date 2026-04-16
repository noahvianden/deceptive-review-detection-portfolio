from __future__ import annotations

import json
from time import perf_counter

from .config import load_experiment_config
from .data import load_dataset_bundle
from .evaluation import choose_champion, evaluate_fitted_estimator, evaluate_model, summarize_by_group
from .models import model_specs
from .nlp import prepare_samples
from .reporting import (
    build_summary_markdown,
    stacked_meta_weights,
    top_weighted_features,
    write_json,
    write_predictions_csv,
)


def build_interpretability_artifacts(test_results: list[dict]) -> dict:
    fitted_by_key = {result["model_key"]: result["fitted_estimator"] for result in test_results}
    hybrid = fitted_by_key["raw_text_hybrid_svm"]
    lemma_style = fitted_by_key["lemma_pos_style_logreg"]
    stacked = fitted_by_key["stacked_hybrid"]
    return {
        "raw_text_hybrid_svm": top_weighted_features(hybrid),
        "lemma_pos_style_logreg": top_weighted_features(lemma_style),
        "stacked_hybrid_meta_weights": stacked_meta_weights(stacked),
    }


def run_experiment_suite(root=None) -> dict:
    run_started = perf_counter()
    config = load_experiment_config(root)
    config.results_dir.mkdir(parents=True, exist_ok=True)

    dataset_bundle = load_dataset_bundle(config)
    preprocessing_started = perf_counter()
    prepared_train = prepare_samples(dataset_bundle.train, config)
    prepared_validation = prepare_samples(dataset_bundle.validation, config)
    prepared_test = prepare_samples(dataset_bundle.test, config)
    prepared_train_validation = prepared_train + prepared_validation
    prepared_external_transfer = prepare_samples(dataset_bundle.external_transfer, config)
    preprocessing_seconds = perf_counter() - preprocessing_started

    specs = model_specs()
    validation_started = perf_counter()
    validation_results = [
        evaluate_model(model_spec, config, prepared_train, prepared_validation, "validation_selection")
        for model_spec in specs
    ]
    validation_seconds = perf_counter() - validation_started
    champion_validation = choose_champion(validation_results)
    champion_spec = next(spec for spec in specs if spec.key == champion_validation["model_key"])

    test_started = perf_counter()
    test_results = [
        evaluate_model(model_spec, config, prepared_train_validation, prepared_test, "locked_test")
        for model_spec in specs
    ]
    test_seconds = perf_counter() - test_started
    champion_test = next(result for result in test_results if result["model_key"] == champion_validation["model_key"])
    external_started = perf_counter()
    external_transfer = evaluate_fitted_estimator(
        champion_spec,
        champion_test["fitted_estimator"],
        prepared_external_transfer,
        "external_transfer",
    )
    external_seconds = perf_counter() - external_started

    hardest_primary_groups = summarize_by_group(champion_test["prediction_rows"])
    hardest_external_groups = summarize_by_group(external_transfer["prediction_rows"])
    interpretability = build_interpretability_artifacts(test_results)
    total_seconds = perf_counter() - run_started

    suite = {
        "config": {
            "random_state": config.random_state,
            "external_transfer_max_per_label": config.external_transfer_max_per_label,
            "parallel_jobs": config.parallel_jobs,
            "stacking_cv": config.stacking_cv,
            "svm_max_iter": config.svm_max_iter,
            "svm_tol": config.svm_tol,
        },
        "runtime_seconds": {
            "preprocessing": round(preprocessing_seconds, 3),
            "validation_selection": round(validation_seconds, 3),
            "locked_test": round(test_seconds, 3),
            "external_transfer": round(external_seconds, 3),
            "total": round(total_seconds, 3),
        },
        "dataset_manifest": dataset_bundle.manifest,
        "models": [
            {
                "key": spec.key,
                "label": spec.label,
                "description": spec.description,
            }
            for spec in specs
        ],
        "validation_selection": [
            {key: value for key, value in result.items() if key not in {"prediction_rows", "fitted_estimator"}}
            for result in validation_results
        ],
        "selected_champion": {
            "model_key": champion_validation["model_key"],
            "model_label": champion_validation["model_label"],
            "model_description": champion_validation["model_description"],
        },
        "locked_test_comparison": [
            {key: value for key, value in result.items() if key not in {"prediction_rows", "fitted_estimator"}}
            for result in test_results
        ],
        "champion_locked_test": {
            key: value for key, value in champion_test.items() if key not in {"prediction_rows", "fitted_estimator"}
        },
        "external_transfer": {
            key: value for key, value in external_transfer.items() if key not in {"prediction_rows", "fitted_estimator"}
        },
        "hardest_primary_groups": hardest_primary_groups,
        "hardest_external_groups": hardest_external_groups,
        "interpretability": interpretability,
        "artifact_manifest": {
            "metrics_json": "results/metrics.json",
            "validation_selection_json": "results/validation_selection.json",
            "locked_test_json": "results/locked_test_comparison.json",
            "external_transfer_json": "results/external_transfer.json",
            "feature_importance_json": "results/feature_importance.json",
            "predictions_csv": "results/predictions.csv",
            "summary_md": "results/summary.md",
        },
    }

    write_json(config.results_dir / "metrics.json", suite)
    write_json(config.results_dir / "validation_selection.json", suite["validation_selection"])
    write_json(config.results_dir / "locked_test_comparison.json", suite["locked_test_comparison"])
    write_json(config.results_dir / "external_transfer.json", suite["external_transfer"])
    write_json(config.results_dir / "feature_importance.json", interpretability)
    write_predictions_csv(
        config.results_dir / "predictions.csv",
        champion_test["prediction_rows"] + external_transfer["prediction_rows"],
    )
    (config.results_dir / "summary.md").write_text(
        build_summary_markdown(
            dataset_manifest=dataset_bundle.manifest,
            validation_results=validation_results,
            champion_validation=champion_validation,
            test_results=test_results,
            champion_test=champion_test,
            external_transfer=external_transfer,
            hardest_primary_groups=hardest_primary_groups,
            hardest_external_groups=hardest_external_groups,
            interpretability=interpretability,
        ),
        encoding="utf-8",
    )

    return suite


def main() -> None:
    suite = run_experiment_suite()
    champion = suite["selected_champion"]
    metrics = suite["champion_locked_test"]["aggregate_metrics"]
    print(
        json.dumps(
            {
                "selected_champion": champion,
                "accuracy": metrics["accuracy"],
                "f1_deceptive": metrics["f1_deceptive"],
                "average_precision": metrics.get("average_precision"),
                "roc_auc": metrics.get("roc_auc"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
