
import math

import pytest

from telecom_fraud.models.online_hoeffding_tree import (
    OnlineHoeffdingTree,
)


def test_default_configuration():
    model = OnlineHoeffdingTree()

    assert model.threshold == 0.5
    assert model.grace_period == 200
    assert model.max_depth is None
    assert model.seed == 42
    assert model.observation_count == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"threshold": -0.1},
        {"threshold": 1.1},
        {"threshold": float("nan")},
        {"threshold": float("inf")},
        {"threshold": True},
        {"grace_period": 0},
        {"grace_period": -1},
        {"grace_period": True},
        {"max_depth": 0},
        {"max_depth": -1},
        {"max_depth": True},
        {"seed": -1},
        {"seed": True},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        OnlineHoeffdingTree(**kwargs)


def test_custom_configuration():
    model = OnlineHoeffdingTree(
        threshold=0.7,
        grace_period=50,
        max_depth=8,
        seed=123,
    )

    assert model.threshold == 0.7
    assert model.grace_period == 50
    assert model.max_depth == 8
    assert model.seed == 123


def test_initial_probability_is_valid():
    model = OnlineHoeffdingTree()

    probability = model.predict_proba_one(
        {"duration_seconds": 120.0}
    )

    assert math.isfinite(probability)
    assert 0.0 <= probability <= 1.0


def test_prediction_returns_boolean():
    model = OnlineHoeffdingTree()

    prediction = model.predict_one(
        {"duration_seconds": 120.0}
    )

    assert isinstance(prediction, bool)


def test_prediction_does_not_train_model():
    model = OnlineHoeffdingTree()

    model.predict_one({"duration_seconds": 120.0})
    model.predict_proba_one({"duration_seconds": 180.0})

    assert model.observation_count == 0


def test_learning_increments_observation_count():
    model = OnlineHoeffdingTree()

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
    model = OnlineHoeffdingTree()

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
    model = OnlineHoeffdingTree()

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
    model = OnlineHoeffdingTree()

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
    model = OnlineHoeffdingTree()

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
    model = OnlineHoeffdingTree()

    with pytest.raises(TypeError):
        model.learn_one(
            {"duration_seconds": 120.0},
            label,
        )


def test_prediction_after_training_returns_valid_probability():
    model = OnlineHoeffdingTree(grace_period=10)

    for index in range(100):
        model.learn_one(
            {
                "duration_seconds": float(index * 10),
                "call_fee": float(index),
            },
            index >= 50,
        )

    probability = model.predict_proba_one(
        {
            "duration_seconds": 750.0,
            "call_fee": 75.0,
        }
    )

    assert math.isfinite(probability)
    assert 0.0 <= probability <= 1.0
    assert model.observation_count == 100
