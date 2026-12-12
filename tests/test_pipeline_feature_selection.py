
import pytest

from telecom_fraud.data.cdr_generator import CDRGenerator
from telecom_fraud.features.preprocessing import FEATURE_NAMES
from telecom_fraud.pipeline import (
    FraudDetectionPipeline,
    PreparedCDR,
)
from telecom_fraud.selection import OnlineFeatureSelector


@pytest.fixture
def generator():
    return CDRGenerator(
        random_seed=42,
        fraud_rate=0.2,
        subscriber_pool_size=1,
    )


@pytest.fixture
def selector():
    return OnlineFeatureSelector(
        warmup_observations=2,
    )


@pytest.fixture
def pipeline(selector):
    return FraudDetectionPipeline(
        timezone="UTC",
        feature_selector=selector,
    )


def test_pipeline_creates_default_feature_selector():
    pipeline = FraudDetectionPipeline(timezone="UTC")

    assert isinstance(
        pipeline.feature_selector,
        OnlineFeatureSelector,
    )


def test_pipeline_accepts_custom_feature_selector(selector):
    pipeline = FraudDetectionPipeline(
        feature_selector=selector,
    )

    assert pipeline.feature_selector is selector


def test_pipeline_rejects_invalid_feature_selector():
    with pytest.raises(
        TypeError,
        match="OnlineFeatureSelector",
    ):
        FraudDetectionPipeline(
            feature_selector=object(),
        )


def test_select_features_returns_numeric_feature_mapping(
    generator,
    pipeline,
):
    record = generator.generate_record()
    prepared = pipeline.prepare_record(record)

    selected = pipeline.select_features(prepared)

    assert isinstance(selected, dict)
    assert selected
    assert all(
        isinstance(value, float)
        for value in selected.values()
    )


def test_selected_features_belong_to_original_schema(
    generator,
    pipeline,
):
    record = generator.generate_record()
    prepared = pipeline.prepare_record(record)

    selected = pipeline.select_features(prepared)

    assert set(selected).issubset(set(FEATURE_NAMES))


def test_selector_is_not_updated_during_preparation(
    generator,
    pipeline,
):
    record = generator.generate_record()

    pipeline.prepare_record(record)

    assert pipeline.feature_selector.observation_count == 0


def test_selector_is_not_updated_during_selection(
    generator,
    pipeline,
):
    record = generator.generate_record()
    prepared = pipeline.prepare_record(record)

    pipeline.select_features(prepared)

    assert pipeline.feature_selector.observation_count == 0


def test_update_feature_selector_learns_current_record(
    generator,
    pipeline,
):
    record = generator.generate_record(is_fraud=True)
    prepared = pipeline.prepare_record(record)

    pipeline.update_feature_selector(prepared)

    assert pipeline.feature_selector.observation_count == 1


def test_selection_during_warmup_returns_all_features(
    generator,
    pipeline,
):
    record = generator.generate_record()
    prepared = pipeline.prepare_record(record)

    selected = pipeline.select_features(prepared)

    assert tuple(selected.keys()) == FEATURE_NAMES


def test_selector_uses_previous_observations(
    generator,
    pipeline,
):
    first_record = generator.generate_record(is_fraud=False)
    second_record = generator.generate_record(is_fraud=True)
    third_record = generator.generate_record(is_fraud=False)

    first = pipeline.prepare_record(first_record)
    pipeline.update_feature_selector(first)

    second = pipeline.prepare_record(second_record)
    pipeline.update_feature_selector(second)

    assert pipeline.feature_selector.observation_count == 2
    assert pipeline.feature_selector.is_warmed_up

    third = pipeline.prepare_record(third_record)
    selected = pipeline.select_features(third)

    assert selected
    assert set(selected).issubset(set(FEATURE_NAMES))


def test_update_selector_rejects_invalid_prepared_type(pipeline):
    with pytest.raises(
        TypeError,
        match="PreparedCDR",
    ):
        pipeline.update_feature_selector(
            {"features": {}, "label": False}
        )


def test_select_features_rejects_invalid_prepared_type(pipeline):
    with pytest.raises(
        TypeError,
        match="PreparedCDR",
    ):
        pipeline.select_features(
            {"features": {}, "label": False}
        )


def test_feature_selection_does_not_change_caller_history(
    generator,
    pipeline,
):
    record = generator.generate_record()
    prepared = pipeline.prepare_record(record)

    pipeline.select_features(prepared)
    pipeline.update_feature_selector(prepared)

    assert pipeline.active_caller_count == 0


def test_history_can_be_updated_after_feature_selection(
    generator,
    pipeline,
):
    record = generator.generate_record()
    prepared = pipeline.prepare_record(record)

    pipeline.select_features(prepared)
    pipeline.update_feature_selector(prepared)
    pipeline.update_history(record)

    assert pipeline.active_caller_count == 1


def test_prepare_record_still_returns_all_111_features(
    generator,
    pipeline,
):
    record = generator.generate_record()

    prepared = pipeline.prepare_record(record)

    assert len(prepared.features) == 111
    assert tuple(prepared.features.keys()) == FEATURE_NAMES


def test_feature_selection_does_not_modify_prepared_features(
    generator,
    pipeline,
):
    record = generator.generate_record()
    prepared = pipeline.prepare_record(record)
    original_features = prepared.features.copy()

    pipeline.select_features(prepared)

    assert prepared.features == original_features
