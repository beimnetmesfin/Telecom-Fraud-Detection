
import math

import pytest

from telecom_fraud.models.online_logistic_regression import (
    OnlineLogisticRegression,
)


def test_default_configuration():
    model = OnlineLogisticRegression()

    assert model.threshold == 0.5
    assert model.learning_rate == 0.01
    assert model.l2 == 0.0
    assert model.observation_count == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"threshold": -0.1},
        {"threshold": 1.1},
        {"threshold": float("nan")},
        {"threshold": float("inf")},
        {"threshold": True},
        {"learning_rate": 0},
        {"learning_rate": -0.1},
        {"learning_rate": float("nan")},
        {"learning_rate": True},
        {"l2": -0.1},
        {"l2": float("inf")},
        {"l2": True},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        OnlineLogisticRegression(**kwargs)


def test_custom_configuration():
    model = OnlineLogisticRegression(
        threshold=0.7,
        learning_rate=0.05,
        l2=0.001,
    )

    assert model.threshold == 0.7
    assert model.learning_rate == 0.05
    assert model.l2 == 0.001


def test_initial_probability_is_valid():
    model = OnlineLogisticRegression()

    probability = model.predict_proba_one(
        {"duration_seconds": 120.0}
    )

    assert math.isfinite(probability)
    assert 0.0 <= probability <= 1.0


def test_prediction_returns_boolean():
    model = OnlineLogisticRegression()

    prediction = model.predict_one(
        {"duration_seconds": 120.0}
    )

    assert isinstance(prediction, bool)


def test_prediction_does_not_train_model():
    model = OnlineLogisticRegression()

    model.predict_one({"duration_seconds": 120.0})
    model.predict_proba_one({"duration_seconds": 180.0})

    assert model.observation_count == 0


def test_learning_increments_observation_count():
    model = OnlineLogisticRegression()

    model.learn_one(
        {"duration_seconds": 120.0},
        False,
    )

    model.learn_one(
        {"duration_seconds": 900.0},
        True,
    )

    assert model.observation_count == 2


def test_model_accepts_changing_feature_subsets():
    model = OnlineLogisticRegression()

    model.learn_one(
        {
            "duration_seconds": 120.0,
            "call_fee": 2.0,
            "calls_last_1h": 3.0,
        },
        False,
    )

    model.learn_one(
        {
            "duration_seconds": 900.0,
        },
        True,
    )

    model.learn_one(
        {
            "call_fee": 25.0,
            "is_international_hash_04": 1.0,
        },
        True,
    )

    probability = model.predict_proba_one(
        {
            "duration_seconds": 700.0,
            "call_fee": 15.0,
        }
    )

    assert model.observation_count == 3
    assert 0.0 <= probability <= 1.0


def test_model_accepts_all_111_features():
    model = OnlineLogisticRegression()

    features = {
        f"feature_{index}": float(index)
        for index in range(111)
    }

    model.learn_one(features, False)

    assert model.observation_count == 1


@pytest.mark.parametrize(
    "features",
    [
        None,
        [],
        {},
    ],
)
def test_invalid_feature_mapping(features):
    model = OnlineLogisticRegression()

    with pytest.raises((TypeError, ValueError)):
        model.predict_one(features)


@pytest.mark.parametrize(
    "features",
    [
        {"duration_seconds": True},
        {"duration_seconds": "120"},
        {"duration_seconds": float("nan")},
        {"duration_seconds": float("inf")},
        {"duration_seconds": float("-inf")},
        {"": 120.0},
        {1: 120.0},
    ],
)
def test_invalid_feature_values(features):
    model = OnlineLogisticRegression()

    with pytest.raises((TypeError, ValueError)):
        model.learn_one(features, False)


@pytest.mark.parametrize(
    "label",
    [
        0,
        1,
        "True",
        None,
    ],
)
def test_invalid_labels(label):
    model = OnlineLogisticRegression()

    with pytest.raises(TypeError):
        model.learn_one(
            {"duration_seconds": 120.0},
            label,
        )


def test_prediction_after_training_returns_valid_probability():
    model = OnlineLogisticRegression()

    for index in range(30):
        model.learn_one(
            {
                "duration_seconds": float(index * 10),
                "call_fee": float(index),
            },
            index >= 15,
        )

    probability = model.predict_proba_one(
        {
            "duration_seconds": 250.0,
            "call_fee": 25.0,
        }
    )

    assert math.isfinite(probability)
    assert 0.0 <= probability <= 1.0
    assert model.observation_count == 30
