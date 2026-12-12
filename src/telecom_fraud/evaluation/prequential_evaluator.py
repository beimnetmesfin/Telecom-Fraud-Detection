
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

from telecom_fraud.models.online_hoeffding_tree import (
    OnlineHoeffdingTree,
)
from telecom_fraud.models.online_logistic_regression import (
    OnlineLogisticRegression,
)
from telecom_fraud.pipeline import FraudDetectionPipeline
from telecom_fraud.schema import CDRRecord


@dataclass(frozen=True)
class ModelEvaluationResult:
    """Summary of one model's prequential evaluation."""

    model_name: str
    total_records: int
    fraud_records: int
    normal_records: int
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    precision: float
    recall: float
    f1_score: float
    false_positive_rate: float
    average_precision: float
    average_processing_time_ms: float
    average_selected_features: float
    threshold: float

    @property
    def confusion_matrix(self) -> dict[str, int]:
        """Return confusion-matrix counts."""

        return {
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "true_negatives": self.true_negatives,
            "false_negatives": self.false_negatives,
        }

    @property
    def fraud_detection_rate(self) -> float:
        """Return the proportion of actual fraud records detected."""

        return self.recall


@dataclass
class _ModelState:
    """Mutable evaluation state maintained separately for each model."""

    model: object
    pipeline: FraudDetectionPipeline
    true_positives: int = 0
    false_positives: int = 0
    true_negatives: int = 0
    false_negatives: int = 0
    total_processing_time: float = 0.0
    total_selected_features: int = 0
    probabilities: list[float] | None = None
    labels: list[bool] | None = None

    def __post_init__(self) -> None:
        self.probabilities = []
        self.labels = []


class PrequentialEvaluator:
    """
    Compare online fraud classifiers using test-then-train evaluation.

    Every model receives the same CDR records in the same order.
    Each model has an independent pipeline, feature selector,
    and caller-history aggregator.

    For each record and model:

        1. Prepare features using past information.
        2. Select features using past selector statistics.
        3. Predict the fraud probability.
        4. Evaluate the prediction against the current label.
        5. Update the feature selector.
        6. Train the classifier.
        7. Update caller history.

    The current label is never used before its prediction is evaluated.
    """

    def __init__(
        self,
        models: dict[str, object] | None = None,
        pipelines: dict[str, FraudDetectionPipeline] | None = None,
    ) -> None:
        if models is None:
            models = {
                "online_logistic_regression": OnlineLogisticRegression(),
                "hoeffding_adaptive_tree": OnlineHoeffdingTree(),
            }

        if not isinstance(models, dict) or not models:
            raise ValueError("models must be a non-empty dictionary.")

        if any(
            not isinstance(name, str) or not name.strip()
            for name in models
        ):
            raise ValueError("Model names must be non-empty strings.")

        for name, model in models.items():
            if not callable(getattr(model, "predict_proba_one", None)):
                raise TypeError(
                    f"Model '{name}' must implement predict_proba_one()."
                )
            if not callable(getattr(model, "learn_one", None)):
                raise TypeError(
                    f"Model '{name}' must implement learn_one()."
                )

            threshold = getattr(model, "threshold", None)
            if (
                isinstance(threshold, bool)
                or not isinstance(threshold, (int, float))
                or not math.isfinite(threshold)
                or not 0.0 <= threshold <= 1.0
            ):
                raise ValueError(
                    f"Model '{name}' must have a valid threshold "
                    "between 0 and 1."
                )

        if pipelines is None:
            pipelines = {
                name: FraudDetectionPipeline()
                for name in models
            }

        if not isinstance(pipelines, dict):
            raise TypeError("pipelines must be a dictionary.")

        if set(pipelines) != set(models):
            raise ValueError(
                "pipelines must contain exactly the same names as models."
            )

        for name, pipeline in pipelines.items():
            if not isinstance(pipeline, FraudDetectionPipeline):
                raise TypeError(
                    f"Pipeline '{name}' must be a FraudDetectionPipeline."
                )

        if len({id(pipeline) for pipeline in pipelines.values()}) != len(
            pipelines
        ):
            raise ValueError(
                "Each model must have an independent pipeline instance."
            )

        self._states = {
            name: _ModelState(
                model=model,
                pipeline=pipelines[name],
            )
            for name, model in models.items()
        }

        self._last_timestamp: datetime | None = None
        self._total_records = 0

    def evaluate(
        self,
        records: Iterable[CDRRecord],
    ) -> dict[str, ModelEvaluationResult]:
        """
        Evaluate all models on one chronological stream.

        The evaluator is intended for one evaluation run. Create a new
        evaluator for a fresh run rather than reusing trained model state.
        """

        if isinstance(records, (str, bytes)):
            raise TypeError("records must be an iterable of CDRRecord objects.")

        try:
            iterator = iter(records)
        except TypeError as exc:
            raise TypeError(
                "records must be an iterable of CDRRecord objects."
            ) from exc

        processed = 0

        for record in iterator:
            if not isinstance(record, CDRRecord):
                raise TypeError(
                    "Every item in records must be a CDRRecord instance."
                )

            if (
                self._last_timestamp is not None
                and record.START_TIME < self._last_timestamp
            ):
                raise ValueError(
                    "CDR records must be provided in chronological order."
                )

            self._last_timestamp = record.START_TIME

            for state in self._states.values():
                started_at = time.perf_counter()

                prepared = state.pipeline.prepare_record(record)
                selected_features = state.pipeline.select_features(prepared)

                probability = state.model.predict_proba_one(
                    selected_features
                )

                if (
                    isinstance(probability, bool)
                    or not isinstance(probability, (int, float))
                    or not math.isfinite(probability)
                    or not 0.0 <= probability <= 1.0
                ):
                    raise ValueError(
                        "Model returned an invalid fraud probability."
                    )

                prediction = probability >= state.model.threshold
                actual = prepared.label

                # Evaluate before updating the selector or classifier.
                if actual and prediction:
                    state.true_positives += 1
                elif not actual and prediction:
                    state.false_positives += 1
                elif not actual and not prediction:
                    state.true_negatives += 1
                else:
                    state.false_negatives += 1

                state.probabilities.append(float(probability))
                state.labels.append(actual)
                state.total_selected_features += len(selected_features)

                # Learn only after evaluating the current prediction.
                state.pipeline.update_feature_selector(prepared)
                state.model.learn_one(selected_features, actual)
                state.pipeline.update_history(record)

                state.total_processing_time += (
                    time.perf_counter() - started_at
                )

            processed += 1
            self._total_records += 1

        if processed == 0:
            raise ValueError("At least one CDR record is required.")

        return {
            name: self._build_result(name, state)
            for name, state in self._states.items()
        }

    @staticmethod
    def _average_precision(
        labels: list[bool],
        probabilities: list[float],
    ) -> float:
        """
        Calculate non-interpolated average precision.

        Equal probability scores are processed as one threshold group.
        Returns zero when the evaluation stream contains no fraud cases.
        """

        positive_count = sum(labels)

        if positive_count == 0:
            return 0.0

        ranked = sorted(
            zip(probabilities, labels),
            key=lambda item: item[0],
            reverse=True,
        )

        true_positives = 0
        false_positives = 0
        previous_recall = 0.0
        average_precision = 0.0
        index = 0

        while index < len(ranked):
            score = ranked[index][0]
            group_positives = 0
            group_negatives = 0

            while index < len(ranked) and ranked[index][0] == score:
                if ranked[index][1]:
                    group_positives += 1
                else:
                    group_negatives += 1
                index += 1

            true_positives += group_positives
            false_positives += group_negatives

            recall = true_positives / positive_count
            precision = true_positives / (
                true_positives + false_positives
            )

            average_precision += (
                recall - previous_recall
            ) * precision

            previous_recall = recall

        return average_precision

    @classmethod
    def _build_result(
        cls,
        name: str,
        state: _ModelState,
    ) -> ModelEvaluationResult:
        """Calculate final metrics for one model."""

        tp = state.true_positives
        fp = state.false_positives
        tn = state.true_negatives
        fn = state.false_negatives

        total = tp + fp + tn + fn
        fraud_records = tp + fn
        normal_records = tn + fp

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / fraud_records if fraud_records else 0.0

        f1_score = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        false_positive_rate = (
            fp / normal_records if normal_records else 0.0
        )

        average_precision = cls._average_precision(
            state.labels,
            state.probabilities,
        )

        return ModelEvaluationResult(
            model_name=name,
            total_records=total,
            fraud_records=fraud_records,
            normal_records=normal_records,
            true_positives=tp,
            false_positives=fp,
            true_negatives=tn,
            false_negatives=fn,
            precision=precision,
            recall=recall,
            f1_score=f1_score,
            false_positive_rate=false_positive_rate,
            average_precision=average_precision,
            average_processing_time_ms=(
                state.total_processing_time / total * 1000.0
            ),
            average_selected_features=(
                state.total_selected_features / total
            ),
            threshold=state.model.threshold,
        )
