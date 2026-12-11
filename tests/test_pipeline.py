
import pytest

from telecom_fraud.data.cdr_generator import CDRGenerator
from telecom_fraud.features.preprocessing import FEATURE_NAMES
from telecom_fraud.pipeline import (
    FraudDetectionPipeline,
    PreparedCDR,
)
from telecom_fraud.schema import CDRRecord


@pytest.fixture
def generator():
    return CDRGenerator(
        random_seed=42,
        fraud_rate=0.2,
        subscriber_pool_size=1,
    )


@pytest.fixture
def pipeline():
    return FraudDetectionPipeline(
        timezone="UTC",
    )


def test_prepare_record_returns_prepared_cdr(generator, pipeline):
    record = generator.generate_record()

    result = pipeline.prepare_record(record)

    assert isinstance(result, PreparedCDR)


def test_prepared_record_contains_111_features(generator, pipeline):
    record = generator.generate_record()

    result = pipeline.prepare_record(record)

    assert len(result.features) == 111
    assert tuple(result.features.keys()) == FEATURE_NAMES


def test_prepared_features_are_numeric(generator, pipeline):
    record = generator.generate_record()

    result = pipeline.prepare_record(record)

    assert all(
        isinstance(value, float)
        for value in result.features.values()
    )


def test_prepared_features_are_finite(generator, pipeline):
    import math

    record = generator.generate_record()

    result = pipeline.prepare_record(record)

    assert all(
        math.isfinite(value)
        for value in result.features.values()
    )


def test_label_is_returned_separately(generator, pipeline):
    record = generator.generate_record(is_fraud=True)

    result = pipeline.prepare_record(record)

    assert result.label is True
    assert "IS_FRAUD" not in result.features


def test_normal_record_has_false_label(generator, pipeline):
    record = generator.generate_record(is_fraud=False)

    result = pipeline.prepare_record(record)

    assert result.label is False


def test_personal_identifiers_are_not_in_features(generator, pipeline):
    record = generator.generate_record()

    result = pipeline.prepare_record(record)

    forbidden_fields = {
        "CDR_ID",
        "RE_ID",
        "CALLING_NBR",
        "CALLED_NBR",
        "CALLING_IMEI",
        "CALLING_IMSI",
        "CALLING_SUB_ID",
        "BILLING_CYCLE_ID",
        "CELL_A",
        "CELL_B",
        "CALLING_TRUNK_ID",
        "CALLED_TRUNK_ID",
        "IS_FRAUD",
    }

    assert forbidden_fields.isdisjoint(result.features)


def test_prepare_record_does_not_update_history(generator, pipeline):
    record = generator.generate_record()

    pipeline.prepare_record(record)

    assert pipeline.active_caller_count == 0


def test_update_history_tracks_caller(generator, pipeline):
    record = generator.generate_record()

    pipeline.prepare_record(record)
    pipeline.update_history(record)

    assert pipeline.active_caller_count == 1


def test_current_record_is_excluded_from_its_own_history(
    generator,
    pipeline,
):
    record = generator.generate_record()

    first_result = pipeline.prepare_record(record)

    assert first_result.features["calls_last_24h"] == 0.0

    pipeline.update_history(record)

    second_record = generator.generate_record()

    second_result = pipeline.prepare_record(second_record)

    assert second_result.features["calls_last_24h"] == 1.0


def test_history_updates_change_later_features(generator, pipeline):
    first_record = generator.generate_record()
    second_record = generator.generate_record()

    before_update = pipeline.prepare_record(second_record)

    pipeline.update_history(first_record)

    after_update = pipeline.prepare_record(second_record)

    assert before_update.features["calls_last_24h"] == 0.0
    assert after_update.features["calls_last_24h"] == 1.0


def test_multiple_records_keep_fixed_feature_schema(generator, pipeline):
    records = generator.generate_batch(10)

    for record in records:
        result = pipeline.prepare_record(record)

        assert tuple(result.features.keys()) == FEATURE_NAMES

        pipeline.update_history(record)


def test_pipeline_rejects_invalid_record_type(pipeline):
    with pytest.raises(
        TypeError,
        match="CDRRecord",
    ):
        pipeline.prepare_record({"invalid": "record"})


def test_update_history_rejects_invalid_record_type(pipeline):
    with pytest.raises(
        TypeError,
        match="CDRRecord",
    ):
        pipeline.update_history({"invalid": "record"})


def test_pipeline_uses_configured_timezone(generator):
    record = generator.generate_record()

    utc_pipeline = FraudDetectionPipeline(timezone="UTC")
    local_pipeline = FraudDetectionPipeline(
        timezone="Africa/Addis_Ababa"
    )

    utc_result = utc_pipeline.prepare_record(record)
    local_result = local_pipeline.prepare_record(record)

    assert (
        local_result.features["start_hour"]
        == (utc_result.features["start_hour"] + 3) % 24
    )


def test_preparing_record_does_not_change_history(generator, pipeline):
    record = generator.generate_record()

    first = pipeline.prepare_record(record)
    second = pipeline.prepare_record(record)

    assert first.features == second.features
    assert first.label == second.label
    assert pipeline.active_caller_count == 0
