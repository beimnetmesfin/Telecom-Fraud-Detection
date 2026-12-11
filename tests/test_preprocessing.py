
import math

import pytest

from telecom_fraud.features.preprocessing import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_NAMES,
    HASH_BUCKETS,
    HASH_FEATURE_NAMES,
    NUMERIC_FEATURES,
    FeaturePreprocessor,
)


def make_features() -> dict:
    """Create a valid combined per-call and historical feature dictionary."""

    return {
        # Per-call numeric features.
        "duration_seconds": 120,
        "call_fee": 2.5,
        "fee_per_minute": 1.25,
        "start_hour": 14,
        "day_of_week": 2,

        # Per-call boolean features.
        "is_international": False,
        "is_forwarded": False,
        "is_weekend": False,

        # Per-call categorical features.
        "called_country": "ET",
        "calling_carrier": "Ethio Telecom",
        "called_carrier": "Ethio Telecom",

        # Historical numeric features.
        "calls_last_5m": 2,
        "calls_last_1h": 5,
        "calls_last_24h": 12,
        "avg_duration_24h": 95.5,
        "international_calls_last_24h": 3,
        "distinct_destinations_last_24h": 8,
        "forwarded_calls_last_24h": 1,
    }


def test_transform_returns_dictionary():
    preprocessor = FeaturePreprocessor()

    result = preprocessor.transform(make_features())

    assert isinstance(result, dict)


def test_transform_returns_exactly_111_features():
    preprocessor = FeaturePreprocessor()

    result = preprocessor.transform(make_features())

    assert len(result) == 111
    assert len(FEATURE_NAMES) == 111
    assert preprocessor.feature_count == 111


def test_output_feature_names_are_stable():
    preprocessor = FeaturePreprocessor()

    result = preprocessor.transform(make_features())

    assert tuple(result.keys()) == FEATURE_NAMES
    assert preprocessor.feature_names == FEATURE_NAMES


def test_all_output_values_are_numeric_and_finite():
    preprocessor = FeaturePreprocessor()

    result = preprocessor.transform(make_features())

    assert all(
        isinstance(value, float)
        and math.isfinite(value)
        for value in result.values()
    )


def test_numeric_features_are_preserved():
    preprocessor = FeaturePreprocessor()

    result = preprocessor.transform(make_features())

    assert result["duration_seconds"] == 120.0
    assert result["call_fee"] == 2.5
    assert result["fee_per_minute"] == 1.25
    assert result["calls_last_5m"] == 2.0
    assert result["avg_duration_24h"] == 95.5


def test_boolean_features_are_converted_to_numeric():
    preprocessor = FeaturePreprocessor()

    features = make_features()
    features["is_international"] = True
    features["is_forwarded"] = False
    features["is_weekend"] = True

    result = preprocessor.transform(features)

    assert result["is_international"] == 1.0
    assert result["is_forwarded"] == 0.0
    assert result["is_weekend"] == 1.0


def test_each_categorical_feature_activates_one_bucket():
    preprocessor = FeaturePreprocessor()

    result = preprocessor.transform(make_features())

    for category in CATEGORICAL_FEATURES:
        bucket_features = [
            result[f"{category}_hash_{bucket:02d}"]
            for bucket in range(HASH_BUCKETS)
        ]

        assert sum(bucket_features) == 1.0


def test_categorical_hashing_is_deterministic():
    first = FeaturePreprocessor()
    second = FeaturePreprocessor()

    features = make_features()

    result_first = first.transform(features)
    result_second = second.transform(features)

    assert result_first == result_second


def test_category_normalization_ignores_case_and_surrounding_spaces():
    preprocessor = FeaturePreprocessor()

    first_features = make_features()

    second_features = make_features()
    second_features["called_country"] = " et "
    second_features["calling_carrier"] = "ETHIO TELECOM"
    second_features["called_carrier"] = " ethio telecom "

    first_result = preprocessor.transform(first_features)
    second_result = preprocessor.transform(second_features)

    for name in HASH_FEATURE_NAMES:
        assert first_result[name] == second_result[name]


def test_unseen_categories_are_supported():
    preprocessor = FeaturePreprocessor()

    features = make_features()
    features["called_country"] = "ZZ"
    features["calling_carrier"] = "New Telecom Provider"
    features["called_carrier"] = "Unknown Provider"

    result = preprocessor.transform(features)

    assert len(result) == 111

    for category in CATEGORICAL_FEATURES:
        active_buckets = sum(
            result[f"{category}_hash_{bucket:02d}"]
            for bucket in range(HASH_BUCKETS)
        )

        assert active_buckets == 1.0


def test_missing_features_are_rejected():
    preprocessor = FeaturePreprocessor()

    features = make_features()
    features.pop("duration_seconds")

    with pytest.raises(ValueError, match="Missing features"):
        preprocessor.transform(features)


def test_unexpected_features_are_rejected():
    preprocessor = FeaturePreprocessor()

    features = make_features()
    features["unexpected_feature"] = 10

    with pytest.raises(ValueError, match="Unexpected features"):
        preprocessor.transform(features)


def test_fraud_label_is_rejected():
    preprocessor = FeaturePreprocessor()

    features = make_features()
    features["IS_FRAUD"] = True

    with pytest.raises(ValueError, match="IS_FRAUD"):
        preprocessor.transform(features)


def test_personal_identifiers_are_rejected():
    preprocessor = FeaturePreprocessor()

    features = make_features()
    features["CALLING_NBR"] = "251911111111"

    with pytest.raises(ValueError, match="CALLING_NBR"):
        preprocessor.transform(features)


@pytest.mark.parametrize(
    "feature_name,value",
    [
        ("duration_seconds", -1),
        ("call_fee", -1.0),
        ("fee_per_minute", -1.0),
        ("calls_last_5m", -1),
        ("calls_last_24h", -1),
    ],
)
def test_negative_numeric_values_are_rejected(feature_name, value):
    preprocessor = FeaturePreprocessor()

    features = make_features()
    features[feature_name] = value

    with pytest.raises(ValueError, match="cannot be negative"):
        preprocessor.transform(features)


@pytest.mark.parametrize(
    "feature_name,value",
    [
        ("duration_seconds", 1.5),
        ("calls_last_5m", 2.5),
        ("day_of_week", 2.5),
    ],
)
def test_integer_features_reject_fractional_values(feature_name, value):
    preprocessor = FeaturePreprocessor()

    features = make_features()
    features[feature_name] = value

    with pytest.raises(TypeError, match="must be an integer"):
        preprocessor.transform(features)


@pytest.mark.parametrize(
    "feature_name,value",
    [
        ("start_hour", 24),
        ("start_hour", -1),
        ("day_of_week", 7),
        ("day_of_week", -1),
    ],
)
def test_time_features_reject_out_of_range_values(feature_name, value):
    preprocessor = FeaturePreprocessor()

    features = make_features()
    features[feature_name] = value

    with pytest.raises(ValueError):
        preprocessor.transform(features)


@pytest.mark.parametrize(
    "feature_name,value",
    [
        ("call_fee", float("nan")),
        ("call_fee", float("inf")),
        ("avg_duration_24h", float("-inf")),
    ],
)
def test_non_finite_numeric_values_are_rejected(feature_name, value):
    preprocessor = FeaturePreprocessor()

    features = make_features()
    features[feature_name] = value

    with pytest.raises(ValueError, match="finite"):
        preprocessor.transform(features)


@pytest.mark.parametrize(
    "feature_name,value",
    [
        ("is_international", 1),
        ("is_forwarded", 0),
        ("is_weekend", "true"),
    ],
)
def test_boolean_features_require_actual_booleans(feature_name, value):
    preprocessor = FeaturePreprocessor()

    features = make_features()
    features[feature_name] = value

    with pytest.raises(TypeError, match="must be a boolean"):
        preprocessor.transform(features)


@pytest.mark.parametrize(
    "feature_name,value",
    [
        ("called_country", ""),
        ("calling_carrier", "   "),
    ],
)
def test_empty_categories_are_rejected(feature_name, value):
    preprocessor = FeaturePreprocessor()

    features = make_features()
    features[feature_name] = value

    with pytest.raises(ValueError, match="cannot be empty"):
        preprocessor.transform(features)


def test_categorical_features_require_strings():
    preprocessor = FeaturePreprocessor()

    features = make_features()
    features["called_country"] = 123

    with pytest.raises(TypeError, match="must be a string"):
        preprocessor.transform(features)


def test_non_mapping_input_is_rejected():
    preprocessor = FeaturePreprocessor()

    with pytest.raises(TypeError, match="mapping"):
        preprocessor.transform(["invalid", "input"])


def test_transform_does_not_modify_original_features():
    preprocessor = FeaturePreprocessor()

    features = make_features()
    original_features = features.copy()

    preprocessor.transform(features)

    assert features == original_features


def test_preprocessor_has_no_fitted_state():
    preprocessor = FeaturePreprocessor()

    first = preprocessor.transform(make_features())

    second_features = make_features()
    second_features["calling_carrier"] = "A New Carrier"

    second = preprocessor.transform(second_features)

    assert tuple(first.keys()) == tuple(second.keys())
    assert len(first) == len(second) == 111
