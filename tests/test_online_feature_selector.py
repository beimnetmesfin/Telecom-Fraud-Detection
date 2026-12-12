
import math

import pytest

from telecom_fraud.features.preprocessing import FEATURE_NAMES
from telecom_fraud.selection.online_feature_selector import (
    OnlineFeatureSelector,
)


def make_features(**overrides):
    """Create a complete valid feature dictionary."""

    features = {
        name: 0.0
        for name in FEATURE_NAMES
    }

    features.update(overrides)

    return features


def train_selector(
    selector,
    observation_count=100,
    feature_factory=None,
):
    """Train a selector with deterministic synthetic observations."""

    for index in range(observation_count):
        label = index % 2 == 1

        if feature_factory is None:
            features = make_features()
        else:
            features = feature_factory(index, label)

        selector.learn(features, label)


class TestOnlineFeatureSelectorInitialization:

    def test_default_configuration(self):
        selector = OnlineFeatureSelector()

        assert selector.feature_count == 111
        assert selector.warmup_observations == 100
        assert selector.max_features == 30
        assert selector.min_relevance == 0.01
        assert selector.max_redundancy == 0.95
        assert selector.observation_count == 0
        assert selector.is_warmed_up is False

    def test_custom_configuration(self):
        selector = OnlineFeatureSelector(
            warmup_observations=50,
            max_features=10,
            min_relevance=0.05,
            max_redundancy=0.90,
        )

        assert selector.warmup_observations == 50
        assert selector.max_features == 10
        assert selector.min_relevance == 0.05
        assert selector.max_redundancy == 0.90

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"warmup_observations": 1},
            {"warmup_observations": 0},
            {"warmup_observations": True},
            {"max_features": 0},
            {"max_features": 112},
            {"max_features": True},
            {"min_relevance": -0.1},
            {"min_relevance": 1.1},
            {"min_relevance": float("nan")},
            {"max_redundancy": -0.1},
            {"max_redundancy": 1.1},
            {"max_redundancy": float("inf")},
        ],
    )
    def test_invalid_configuration(self, kwargs):
        with pytest.raises(ValueError):
            OnlineFeatureSelector(**kwargs)


class TestOnlineFeatureSelectorWarmup:

    def test_initial_selection_returns_all_features(self):
        selector = OnlineFeatureSelector()
        features = make_features(duration_seconds=120.0)

        selected = selector.select(features)

        assert selected == features
        assert len(selected) == 111

    def test_all_features_pass_during_warmup(self):
        selector = OnlineFeatureSelector(
            warmup_observations=5
        )

        for index in range(4):
            features = make_features(
                duration_seconds=float(index)
            )

            selector.learn(features, bool(index % 2))

            selected = selector.select(features)

            assert len(selected) == 111
            assert selector.is_warmed_up is False

    def test_warmup_completes_at_configured_count(self):
        selector = OnlineFeatureSelector(
            warmup_observations=5
        )

        train_selector(selector, observation_count=5)

        assert selector.observation_count == 5
        assert selector.is_warmed_up is True


class TestOnlineFeatureSelectorValidation:

    def test_rejects_non_mapping_features(self):
        selector = OnlineFeatureSelector()

        with pytest.raises(TypeError):
            selector.select([])

    def test_rejects_missing_features(self):
        selector = OnlineFeatureSelector()
        features = make_features()

        features.pop("duration_seconds")

        with pytest.raises(ValueError, match="Missing features"):
            selector.select(features)

    def test_rejects_unexpected_features(self):
        selector = OnlineFeatureSelector()
        features = make_features()

        features["unexpected_feature"] = 1.0

        with pytest.raises(
            ValueError,
            match="Unexpected features",
        ):
            selector.select(features)

    @pytest.mark.parametrize(
        "invalid_value",
        [
            True,
            "invalid",
            None,
        ],
    )
    def test_rejects_non_numeric_feature_values(
        self,
        invalid_value,
    ):
        selector = OnlineFeatureSelector()

        features = make_features(
            duration_seconds=invalid_value
        )

        with pytest.raises(TypeError):
            selector.select(features)

    @pytest.mark.parametrize(
        "invalid_value",
        [
            float("nan"),
            float("inf"),
            float("-inf"),
        ],
    )
    def test_rejects_non_finite_feature_values(
        self,
        invalid_value,
    ):
        selector = OnlineFeatureSelector()

        features = make_features(
            duration_seconds=invalid_value
        )

        with pytest.raises(ValueError):
            selector.select(features)

    @pytest.mark.parametrize(
        "invalid_label",
        [
            0,
            1,
            "fraud",
            None,
            0.0,
        ],
    )
    def test_rejects_non_boolean_labels(self, invalid_label):
        selector = OnlineFeatureSelector()

        with pytest.raises(TypeError):
            selector.learn(
                make_features(),
                invalid_label,
            )

        assert selector.observation_count == 0


class TestOnlineFeatureSelectorLearning:

    def test_learn_increments_observation_count(self):
        selector = OnlineFeatureSelector()

        selector.learn(
            make_features(),
            False,
        )

        assert selector.observation_count == 1

    def test_learn_does_not_retain_individual_records(self):
        selector = OnlineFeatureSelector()

        train_selector(
            selector,
            observation_count=200,
        )

        assert selector.observation_count == 200
        assert not hasattr(selector, "_records")
        assert not hasattr(selector, "_observations")

    def test_selection_does_not_update_statistics(self):
        selector = OnlineFeatureSelector()

        features = make_features()

        selected = selector.select(features)

        assert selected == features
        assert selector.observation_count == 0

    def test_invalid_learning_does_not_increment_count(self):
        selector = OnlineFeatureSelector()

        with pytest.raises(TypeError):
            selector.learn(
                make_features(),
                "fraud",
            )

        assert selector.observation_count == 0


class TestOnlineFeatureSelectorRelevance:

    def test_selects_feature_perfectly_correlated_with_label(self):
        selector = OnlineFeatureSelector(
            warmup_observations=20,
            max_features=10,
        )

        def feature_factory(index, label):
            return make_features(
                duration_seconds=float(label)
            )

        train_selector(
            selector,
            observation_count=20,
            feature_factory=feature_factory,
        )

        selected = selector.select(
            make_features(duration_seconds=1.0)
        )

        assert "duration_seconds" in selected
        assert len(selected) == 1

    def test_selects_negatively_correlated_feature(self):
        selector = OnlineFeatureSelector(
            warmup_observations=20,
        )

        def feature_factory(index, label):
            return make_features(
                call_fee=float(not label)
            )

        train_selector(
            selector,
            observation_count=20,
            feature_factory=feature_factory,
        )

        selected = selector.select(
            make_features(call_fee=0.0)
        )

        assert "call_fee" in selected
        assert len(selected) == 1

    def test_constant_features_trigger_safe_fallback(self):
        selector = OnlineFeatureSelector(
            warmup_observations=10,
        )

        train_selector(
            selector,
            observation_count=10,
        )

        selected = selector.select(make_features())

        assert len(selected) == 111


class TestOnlineFeatureSelectorRedundancy:

    def test_removes_perfectly_redundant_feature(self):
        selector = OnlineFeatureSelector(
            warmup_observations=20,
            max_features=10,
        )

        def feature_factory(index, label):
            value = float(label)

            return make_features(
                call_fee=value,
                duration_seconds=value,
            )

        train_selector(
            selector,
            observation_count=20,
            feature_factory=feature_factory,
        )

        selected = selector.select(
            make_features(
                call_fee=1.0,
                duration_seconds=1.0,
            )
        )

        # Equal relevance is resolved alphabetically.
        assert "call_fee" in selected
        assert "duration_seconds" not in selected
        assert len(selected) == 1

    def test_selected_features_respect_maximum(self):
        selector = OnlineFeatureSelector(
            warmup_observations=20,
            max_features=1,
            min_relevance=0.0,
        )

        def feature_factory(index, label):
            return make_features(
                duration_seconds=float(label),
                call_fee=float(label),
                start_hour=float(not label),
            )

        train_selector(
            selector,
            observation_count=20,
            feature_factory=feature_factory,
        )

        selected = selector.select(make_features())

        assert len(selected) <= 1


class TestOnlineFeatureSelectorConsistency:

    def test_selection_preserves_original_feature_order(self):
        selector = OnlineFeatureSelector(
            warmup_observations=20,
        )

        def feature_factory(index, label):
            return make_features(
                duration_seconds=float(label),
                call_fee=float(label),
            )

        train_selector(
            selector,
            observation_count=20,
            feature_factory=feature_factory,
        )

        selected = selector.select(make_features())

        expected_order = [
            name
            for name in FEATURE_NAMES
            if name in selected
        ]

        assert list(selected.keys()) == expected_order

    def test_selected_feature_count_matches_names(self):
        selector = OnlineFeatureSelector(
            warmup_observations=10,
        )

        train_selector(
            selector,
            observation_count=10,
        )

        assert (
            selector.selected_feature_count
            == len(selector.selected_feature_names)
        )

    def test_repeated_training_is_deterministic(self):
        first = OnlineFeatureSelector(
            warmup_observations=20,
        )

        second = OnlineFeatureSelector(
            warmup_observations=20,
        )

        train_selector(first, observation_count=20)
        train_selector(second, observation_count=20)

        assert (
            first.selected_feature_names
            == second.selected_feature_names
        )
