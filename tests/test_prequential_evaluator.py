
from datetime import timedelta

import pytest

from telecom_fraud.data.cdr_generator import CDRGenerator
from telecom_fraud.evaluation.prequential_evaluator import (
    PrequentialEvaluator,
)
from telecom_fraud.models.online_hoeffding_tree import (
    OnlineHoeffdingTree,
)
from telecom_fraud.models.online_logistic_regression import (
    OnlineLogisticRegression,
)
from telecom_fraud.pipeline import FraudDetectionPipeline


def make_records(count=20):
    generator = CDRGenerator(random_seed=42, fraud_rate=0.3)
    return generator.generate_batch(count)


def test_default_evaluator_initializes_both_models():
    evaluator = PrequentialEvaluator()

    assert set(evaluator._states) == {
        "online_logistic_regression",
        "hoeffding_adaptive_tree",
    }


def test_default_models_have_independent_pipelines():
    evaluator = PrequentialEvaluator()

    pipelines = [
        state.pipeline
        for state in evaluator._states.values()
    ]

    assert len(pipelines) == 2
    assert pipelines[0] is not pipelines[1]


def test_default_models_are_correct_types():
    evaluator = PrequentialEvaluator()

    assert isinstance(
        evaluator._states["online_logistic_regression"].model,
        OnlineLogisticRegression,
    )
    assert isinstance(
        evaluator._states["hoeffding_adaptive_tree"].model,
        OnlineHoeffdingTree,
    )


def test_custom_models_are_supported():
    models = {
        "logistic": OnlineLogisticRegression(),
        "tree": OnlineHoeffdingTree(),
    }

    evaluator = PrequentialEvaluator(models=models)

    assert set(evaluator._states) == {"logistic", "tree"}


def test_custom_independent_pipelines_are_supported():
    models = {
        "logistic": OnlineLogisticRegression(),
        "tree": OnlineHoeffdingTree(),
    }

    pipelines = {
        "logistic": FraudDetectionPipeline(),
        "tree": FraudDetectionPipeline(),
    }

    evaluator = PrequentialEvaluator(
        models=models,
        pipelines=pipelines,
    )

    assert (
        evaluator._states["logistic"].pipeline
        is pipelines["logistic"]
    )
    assert (
        evaluator._states["tree"].pipeline
        is pipelines["tree"]
    )


def test_shared_pipeline_is_rejected():
    shared_pipeline = FraudDetectionPipeline()

    models = {
        "logistic": OnlineLogisticRegression(),
        "tree": OnlineHoeffdingTree(),
    }

    pipelines = {
        "logistic": shared_pipeline,
        "tree": shared_pipeline,
    }

    with pytest.raises(ValueError):
        PrequentialEvaluator(
            models=models,
            pipelines=pipelines,
        )


@pytest.mark.parametrize(
    "models",
    [
        {},
        [],
    ],
)
def test_invalid_models_collection(models):
    with pytest.raises(ValueError):
        PrequentialEvaluator(models=models)


def test_none_models_uses_default_models():
    evaluator = PrequentialEvaluator(models=None)

    assert set(evaluator._states) == {
        "online_logistic_regression",
        "hoeffding_adaptive_tree",
    }


def test_invalid_model_name_is_rejected():
    with pytest.raises(ValueError):
        PrequentialEvaluator(
            models={"": OnlineLogisticRegression()}
        )


def test_model_without_required_methods_is_rejected():
    with pytest.raises(TypeError):
        PrequentialEvaluator(models={"invalid": object()})


def test_pipeline_names_must_match_model_names():
    with pytest.raises(ValueError):
        PrequentialEvaluator(
            models={"logistic": OnlineLogisticRegression()},
            pipelines={"tree": FraudDetectionPipeline()},
        )


def test_invalid_pipeline_type_is_rejected():
    with pytest.raises(TypeError):
        PrequentialEvaluator(
            models={"logistic": OnlineLogisticRegression()},
            pipelines={"logistic": object()},
        )


def test_evaluate_returns_results_for_both_models():
    evaluator = PrequentialEvaluator()

    results = evaluator.evaluate(make_records(20))

    assert set(results) == {
        "online_logistic_regression",
        "hoeffding_adaptive_tree",
    }


def test_each_model_processes_every_record():
    evaluator = PrequentialEvaluator()
    records = make_records(25)

    results = evaluator.evaluate(records)

    for result in results.values():
        assert result.total_records == 25


def test_models_train_on_every_record():
    evaluator = PrequentialEvaluator()
    evaluator.evaluate(make_records(20))

    for state in evaluator._states.values():
        assert state.model.observation_count == 20


def test_each_pipeline_updates_its_own_history():
    evaluator = PrequentialEvaluator()
    evaluator.evaluate(make_records(20))

    first, second = [
        state.pipeline
        for state in evaluator._states.values()
    ]

    assert first is not second
    assert first.active_caller_count > 0
    assert second.active_caller_count > 0


def test_result_contains_valid_metrics():
    evaluator = PrequentialEvaluator()

    results = evaluator.evaluate(make_records(30))

    for result in results.values():
        for metric in (
            result.precision,
            result.recall,
            result.f1_score,
            result.false_positive_rate,
            result.average_precision,
        ):
            assert 0.0 <= metric <= 1.0


def test_result_contains_confusion_matrix():
    evaluator = PrequentialEvaluator()

    results = evaluator.evaluate(make_records(20))

    for result in results.values():
        matrix = result.confusion_matrix

        assert set(matrix) == {
            "true_positives",
            "false_positives",
            "true_negatives",
            "false_negatives",
        }

        assert sum(matrix.values()) == result.total_records


def test_confusion_matrix_counts_match_labels():
    evaluator = PrequentialEvaluator()

    results = evaluator.evaluate(make_records(40))

    for result in results.values():
        assert (
            result.true_positives + result.false_negatives
            == result.fraud_records
        )
        assert (
            result.true_negatives + result.false_positives
            == result.normal_records
        )


def test_fraud_detection_rate_matches_recall():
    evaluator = PrequentialEvaluator()

    results = evaluator.evaluate(make_records(20))

    for result in results.values():
        assert result.fraud_detection_rate == result.recall


def test_average_processing_time_is_nonnegative():
    evaluator = PrequentialEvaluator()

    results = evaluator.evaluate(make_records(20))

    for result in results.values():
        assert result.average_processing_time_ms >= 0.0


def test_average_selected_features_is_positive():
    evaluator = PrequentialEvaluator()

    results = evaluator.evaluate(make_records(20))

    for result in results.values():
        assert result.average_selected_features > 0.0


def test_average_precision_perfect_ranking():
    labels = [True, False, True, False]
    probabilities = [0.9, 0.7, 0.4, 0.1]

    score = PrequentialEvaluator._average_precision(
        labels,
        probabilities,
    )

    assert score == pytest.approx(0.8333333333)


def test_average_precision_returns_zero_without_positive_labels():
    score = PrequentialEvaluator._average_precision(
        [False, False],
        [0.9, 0.1],
    )

    assert score == 0.0


def test_average_precision_handles_equal_scores():
    score = PrequentialEvaluator._average_precision(
        [True, False],
        [0.5, 0.5],
    )

    assert score == pytest.approx(0.5)


def test_invalid_record_type_is_rejected():
    evaluator = PrequentialEvaluator()

    with pytest.raises(TypeError):
        evaluator.evaluate([object()])


@pytest.mark.parametrize(
    "records",
    [
        [],
        None,
        "invalid",
    ],
)
def test_invalid_or_empty_record_input(records):
    evaluator = PrequentialEvaluator()

    if records is None:
        with pytest.raises(TypeError):
            evaluator.evaluate(records)
    elif records == []:
        with pytest.raises(ValueError):
            evaluator.evaluate(records)
    else:
        with pytest.raises(TypeError):
            evaluator.evaluate(records)


def test_out_of_order_records_are_rejected():
    records = make_records(5)
    records[1], records[2] = records[2], records[1]

    evaluator = PrequentialEvaluator()

    with pytest.raises(ValueError, match="chronological"):
        evaluator.evaluate(records)


def test_duplicate_timestamps_are_allowed():
    from dataclasses import replace

    records = make_records(2)
    duplicate_timestamp = records[0].START_TIME

    records[1] = replace(
        records[1],
        START_TIME=duplicate_timestamp,
        END_TIME=duplicate_timestamp
        + timedelta(seconds=records[1].DURATION),
    )

    evaluator = PrequentialEvaluator()
    results = evaluator.evaluate(records)

    assert all(
        result.total_records == 2
        for result in results.values()
    )


def test_custom_pipeline_instances_are_not_shared():
    models = {
        "first": OnlineLogisticRegression(),
        "second": OnlineLogisticRegression(),
    }

    evaluator = PrequentialEvaluator(models=models)

    assert (
        evaluator._states["first"].pipeline
        is not evaluator._states["second"].pipeline
    )


def test_evaluation_results_have_configured_thresholds():
    models = {
        "logistic": OnlineLogisticRegression(threshold=0.7),
        "tree": OnlineHoeffdingTree(threshold=0.6),
    }

    evaluator = PrequentialEvaluator(models=models)
    results = evaluator.evaluate(make_records(20))

    assert results["logistic"].threshold == 0.7
    assert results["tree"].threshold == 0.6
