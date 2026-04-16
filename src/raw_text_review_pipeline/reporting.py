from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import StackingClassifier
from sklearn.pipeline import FeatureUnion, Pipeline


def write_json(path: Path, payload: dict | list) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_predictions_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = [
        "evaluation",
        "model_key",
        "model_label",
        "source_dataset",
        "split",
        "group",
        "sample_id",
        "actual_label",
        "predicted_label",
        "correct",
        "deceptive_signal",
        "deceptive_probability",
        "confidence",
        "text_preview",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def branch_feature_names(transformer) -> list[str]:
    if isinstance(transformer, Pipeline):
        if "features" in transformer.named_steps and hasattr(transformer.named_steps["features"], "get_feature_names_out"):
            return [str(name) for name in transformer.named_steps["features"].get_feature_names_out()]
        if "vectorizer" in transformer.named_steps and hasattr(transformer.named_steps["vectorizer"], "get_feature_names_out"):
            return [str(name) for name in transformer.named_steps["vectorizer"].get_feature_names_out()]
        for _, step in reversed(transformer.steps):
            if hasattr(step, "get_feature_names_out"):
                return [str(name) for name in step.get_feature_names_out()]
    if hasattr(transformer, "get_feature_names_out"):
        return [str(name) for name in transformer.get_feature_names_out()]
    raise ValueError(f"Unable to extract feature names from transformer: {transformer}")


def feature_union_names(union: FeatureUnion) -> list[str]:
    names: list[str] = []
    for branch_name, transformer in union.transformer_list:
        branch_names = branch_feature_names(transformer)
        names.extend([f"{branch_name}__{name}" for name in branch_names])
    return names


def top_weighted_features(pipeline: Pipeline, top_n: int = 15) -> dict:
    classifier = pipeline.named_steps["classifier"]
    feature_union = pipeline.named_steps["features"]
    weights = np.asarray(classifier.coef_[0], dtype=float)
    names = feature_union_names(feature_union)
    weighted_features = list(zip(names, weights))
    weighted_features.sort(key=lambda item: item[1])

    truthful = [{"feature": feature, "weight": float(weight)} for feature, weight in weighted_features[:top_n]]
    deceptive = [{"feature": feature, "weight": float(weight)} for feature, weight in reversed(weighted_features[-top_n:])]
    return {
        "non_deceptive_indicators": truthful,
        "deceptive_indicators": deceptive,
    }


def stacked_meta_weights(estimator: StackingClassifier) -> dict:
    if not hasattr(estimator, "final_estimator_"):
        return {}
    coefficients = np.asarray(estimator.final_estimator_.coef_[0], dtype=float)
    feature_names = [name for name, _ in estimator.estimators]
    return {name: float(weight) for name, weight in zip(feature_names, coefficients)}


def build_summary_markdown(
    dataset_manifest: dict,
    validation_results: list[dict],
    champion_validation: dict,
    test_results: list[dict],
    champion_test: dict,
    external_transfer: dict,
    hardest_primary_groups: list[dict],
    hardest_external_groups: list[dict],
    interpretability: dict,
) -> str:
    lines = [
        "# Raw-Text Experiment Summary",
        "",
        "## Datasets",
        "",
        f"- Primary dataset: {dataset_manifest['primary_dataset']['name']} from Hugging Face (`{dataset_manifest['primary_dataset']['repo_id']}`)",
        f"- Primary rows: train={dataset_manifest['primary_dataset']['splits']['train']['rows']}, validation={dataset_manifest['primary_dataset']['splits']['validation']['rows']}, test={dataset_manifest['primary_dataset']['splits']['test']['rows']}",
        f"- External transfer dataset: {dataset_manifest['external_transfer_dataset']['name']} (`{dataset_manifest['external_transfer_dataset']['repo_id']}`)",
        f"- External sampled rows: {dataset_manifest['external_transfer_dataset']['split']['rows']}",
        "",
        "## Validation Ranking",
        "",
        "| Rank | Model | F1 | Accuracy | AP | ROC AUC |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    ranked_validation = sorted(
        validation_results,
        key=lambda result: (
            result["aggregate_metrics"]["f1_deceptive"],
            result["aggregate_metrics"].get("average_precision", 0.0),
        ),
        reverse=True,
    )
    for rank, result in enumerate(ranked_validation, start=1):
        metrics = result["aggregate_metrics"]
        lines.append(
            f"| {rank} | {result['model_label']} | {metrics['f1_deceptive']:.4f} | {metrics['accuracy']:.4f} | {metrics.get('average_precision', 0.0):.4f} | {metrics.get('roc_auc', 0.0):.4f} |"
        )

    champion_test_metrics = champion_test["aggregate_metrics"]
    champion_external_metrics = external_transfer["aggregate_metrics"]
    lines.extend(
        [
            "",
            "## Champion Selection",
            "",
            f"- Validation champion: {champion_validation['model_label']}",
            f"- Model key: `{champion_validation['model_key']}`",
            f"- Description: {champion_validation['model_description']}",
            "",
            "## Locked Test Result",
            "",
            f"- Accuracy: {champion_test_metrics['accuracy']:.4f}",
            f"- Balanced accuracy: {champion_test_metrics['balanced_accuracy']:.4f}",
            f"- Precision (deceptive): {champion_test_metrics['precision_deceptive']:.4f}",
            f"- Recall (deceptive): {champion_test_metrics['recall_deceptive']:.4f}",
            f"- F1 (deceptive): {champion_test_metrics['f1_deceptive']:.4f}",
            f"- Average precision: {champion_test_metrics.get('average_precision', 0.0):.4f}",
            f"- ROC AUC: {champion_test_metrics.get('roc_auc', 0.0):.4f}",
            f"- Brier score: {champion_test_metrics.get('brier_score', 0.0):.4f}",
            "",
            "## External Transfer Result",
            "",
            f"- Dataset: {external_transfer['prediction_rows'][0]['source_dataset'] if external_transfer['prediction_rows'] else 'n/a'}",
            f"- Accuracy: {champion_external_metrics['accuracy']:.4f}",
            f"- F1 (deceptive): {champion_external_metrics['f1_deceptive']:.4f}",
            f"- Average precision: {champion_external_metrics.get('average_precision', 0.0):.4f}",
            f"- ROC AUC: {champion_external_metrics.get('roc_auc', 0.0):.4f}",
            "",
            "## Test Ranking After Retraining on Train + Validation",
            "",
            "| Rank | Model | F1 | Accuracy | AP | ROC AUC |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )

    ranked_test = sorted(
        test_results,
        key=lambda result: (
            result["aggregate_metrics"]["f1_deceptive"],
            result["aggregate_metrics"].get("average_precision", 0.0),
        ),
        reverse=True,
    )
    for rank, result in enumerate(ranked_test, start=1):
        metrics = result["aggregate_metrics"]
        lines.append(
            f"| {rank} | {result['model_label']} | {metrics['f1_deceptive']:.4f} | {metrics['accuracy']:.4f} | {metrics.get('average_precision', 0.0):.4f} | {metrics.get('roc_auc', 0.0):.4f} |"
        )

    lines.extend(
        [
            "",
            "## Hardest Product-Review Groups",
            "",
            "| Group | Rows | Accuracy | F1 | False positives | False negatives |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in hardest_primary_groups[:5]:
        lines.append(
            f"| {row['group']} | {row['rows']} | {row['accuracy']:.4f} | {row['f1_deceptive']:.4f} | {row['false_positives']} | {row['false_negatives']} |"
        )

    lines.extend(
        [
            "",
            "## Hardest External Categories",
            "",
            "| Group | Rows | Accuracy | F1 | False positives | False negatives |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in hardest_external_groups[:5]:
        lines.append(
            f"| {row['group']} | {row['rows']} | {row['accuracy']:.4f} | {row['f1_deceptive']:.4f} | {row['false_positives']} | {row['false_negatives']} |"
        )

    lines.extend(
        [
            "",
            "## Interpretability Snapshot",
            "",
            f"- Strong deceptive indicators from the raw-text hybrid SVM: {', '.join(item['feature'] for item in interpretability['raw_text_hybrid_svm']['deceptive_indicators'][:5])}",
            f"- Strong deceptive indicators from the lemma/POS/style model: {', '.join(item['feature'] for item in interpretability['lemma_pos_style_logreg']['deceptive_indicators'][:5])}",
            f"- Ensemble meta-weights: {', '.join(f'{name}={weight:.3f}' for name, weight in interpretability['stacked_hybrid_meta_weights'].items())}",
            "",
            "## Notes",
            "",
            "- The prototype now trains on genuine raw text and derives NLP signals through tokenization, lemmatization, POS tagging, stylometric extraction, and sentiment scoring.",
            "- Model selection uses the official DIFrauD train/validation/test split instead of the earlier Ott fold package.",
            "- External transfer to the supplemental Hugging Face dataset is useful as a stress test, but it should be interpreted conservatively because the secondary labels mix computer-generated and original reviews.",
        ]
    )

    return "\n".join(lines) + "\n"
