from __future__ import annotations

from statistics import mean

from joblib import parallel_backend
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .models import ModelSpec, confidence_from_signal, extract_signal, model_builders


def compute_metric_bundle(
    y_true: list[int],
    y_pred: list[int],
    signal: list[float],
    probabilities: list[float | None],
) -> dict:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    bundle = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_deceptive": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_deceptive": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_deceptive": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "matthews_corrcoef": float(matthews_corrcoef(y_true, y_pred)),
        "confusion_matrix": {
            "labels": ["non-deceptive", "deceptive"],
            "matrix": matrix.tolist(),
        },
    }
    if signal:
        bundle["average_precision"] = float(average_precision_score(y_true, signal))
        bundle["roc_auc"] = float(roc_auc_score(y_true, signal))
    defined_probabilities = [probability for probability in probabilities if probability is not None]
    if defined_probabilities and len(defined_probabilities) == len(y_true):
        bundle["brier_score"] = float(brier_score_loss(y_true, defined_probabilities))
    return bundle


def evaluate_model(
    model_spec: ModelSpec,
    config,
    train_samples,
    evaluation_samples,
    evaluation_name: str,
) -> dict:
    estimator = model_builders()[model_spec.key](config)
    y_train = [sample.label for sample in train_samples]
    with parallel_backend("threading"):
        estimator.fit(train_samples, y_train)

    predictions = estimator.predict(evaluation_samples)
    signals, probabilities, signal_mode = extract_signal(estimator, evaluation_samples)

    rows = []
    for sample, predicted_label, signal, probability in zip(evaluation_samples, predictions, signals, probabilities):
        rows.append(
            {
                "evaluation": evaluation_name,
                "model_key": model_spec.key,
                "model_label": model_spec.label,
                "source_dataset": sample.source_dataset,
                "split": sample.split,
                "group": sample.group,
                "sample_id": sample.sample_id,
                "actual_label": sample.label_name,
                "predicted_label": "non-deceptive" if int(predicted_label) == 0 else "deceptive",
                "correct": bool(int(predicted_label) == sample.label),
                "deceptive_signal": float(signal),
                "deceptive_probability": None if probability is None else float(probability),
                "confidence": float(confidence_from_signal(signal, probability, signal_mode)),
                "text_preview": sample.text[:200],
            }
        )

    y_true = [sample.label for sample in evaluation_samples]
    y_pred = [int(value) for value in predictions]
    metrics = compute_metric_bundle(
        y_true=y_true,
        y_pred=y_pred,
        signal=[float(value) for value in signals],
        probabilities=probabilities,
    )

    errors = [row for row in rows if not row["correct"]]
    errors.sort(key=lambda row: row["confidence"], reverse=True)

    return {
        "model_key": model_spec.key,
        "model_label": model_spec.label,
        "model_description": model_spec.description,
        "evaluation": evaluation_name,
        "signal_mode": signal_mode,
        "training_rows": len(train_samples),
        "evaluation_rows": len(evaluation_samples),
        "aggregate_metrics": metrics,
        "prediction_rows": rows,
        "top_errors": errors[:20],
        "fitted_estimator": estimator,
    }


def evaluate_fitted_estimator(
    model_spec: ModelSpec,
    estimator,
    evaluation_samples,
    evaluation_name: str,
) -> dict:
    predictions = estimator.predict(evaluation_samples)
    signals, probabilities, signal_mode = extract_signal(estimator, evaluation_samples)

    rows = []
    for sample, predicted_label, signal, probability in zip(evaluation_samples, predictions, signals, probabilities):
        rows.append(
            {
                "evaluation": evaluation_name,
                "model_key": model_spec.key,
                "model_label": model_spec.label,
                "source_dataset": sample.source_dataset,
                "split": sample.split,
                "group": sample.group,
                "sample_id": sample.sample_id,
                "actual_label": sample.label_name,
                "predicted_label": "non-deceptive" if int(predicted_label) == 0 else "deceptive",
                "correct": bool(int(predicted_label) == sample.label),
                "deceptive_signal": float(signal),
                "deceptive_probability": None if probability is None else float(probability),
                "confidence": float(confidence_from_signal(signal, probability, signal_mode)),
                "text_preview": sample.text[:200],
            }
        )

    y_true = [sample.label for sample in evaluation_samples]
    y_pred = [int(value) for value in predictions]
    metrics = compute_metric_bundle(
        y_true=y_true,
        y_pred=y_pred,
        signal=[float(value) for value in signals],
        probabilities=probabilities,
    )

    errors = [row for row in rows if not row["correct"]]
    errors.sort(key=lambda row: row["confidence"], reverse=True)

    return {
        "model_key": model_spec.key,
        "model_label": model_spec.label,
        "model_description": model_spec.description,
        "evaluation": evaluation_name,
        "signal_mode": signal_mode,
        "training_rows": None,
        "evaluation_rows": len(evaluation_samples),
        "aggregate_metrics": metrics,
        "prediction_rows": rows,
        "top_errors": errors[:20],
        "fitted_estimator": estimator,
    }


def choose_champion(results: list[dict]) -> dict:
    ranked = sorted(
        results,
        key=lambda result: (
            result["aggregate_metrics"]["f1_deceptive"],
            result["aggregate_metrics"].get("average_precision", 0.0),
            result["aggregate_metrics"]["accuracy"],
        ),
        reverse=True,
    )
    return ranked[0]


def summarize_by_group(prediction_rows: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for row in prediction_rows:
        grouped.setdefault(row["group"], []).append(row)

    summaries = []
    for group, rows in grouped.items():
        y_true = [0 if row["actual_label"] == "non-deceptive" else 1 for row in rows]
        y_pred = [0 if row["predicted_label"] == "non-deceptive" else 1 for row in rows]
        metrics = compute_metric_bundle(
            y_true=y_true,
            y_pred=y_pred,
            signal=[row["deceptive_signal"] for row in rows],
            probabilities=[row["deceptive_probability"] for row in rows],
        )
        summaries.append(
            {
                "group": group,
                "rows": len(rows),
                "accuracy": metrics["accuracy"],
                "f1_deceptive": metrics["f1_deceptive"],
                "average_confidence": float(mean(row["confidence"] for row in rows)),
                "false_positives": sum(
                    row["actual_label"] == "non-deceptive" and row["predicted_label"] == "deceptive" for row in rows
                ),
                "false_negatives": sum(
                    row["actual_label"] == "deceptive" and row["predicted_label"] == "non-deceptive" for row in rows
                ),
            }
        )

    summaries.sort(key=lambda item: (item["accuracy"], item["f1_deceptive"], item["group"]))
    return summaries
