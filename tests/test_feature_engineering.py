
from datetime import datetime, timedelta, timezone

import pytest

from telecom_fraud.features.feature_engineering import (
    extract_call_features,
)
from telecom_fraud.schema import CDRRecord


def make_record(
    *,
    start_time=None,
    duration=120,
    call_fee=2.0,
    calling_country="ET",
    called_country="ET",
    forwarded=False,
    fraud=False,
):
    if start_time is None:
        start_time = datetime(
            2026, 12, 7, 10, 30, tzinfo=timezone.utc
        )

    return CDRRecord(
        CDR_ID="CDR-0000000001",
        RE_ID="RE-01",
        CALLING_NBR="+251911111111",
        CALLED_NBR="+251922222222",
        CALLING_IMEI="123456789012345",
        CALLING_IMSI="123456789012345",
        START_TIME=start_time,
        END_TIME=start_time + timedelta(seconds=duration),
        DURATION=duration,
        CALL_FEE=call_fee,
        CALLING_COUNTRY=calling_country,
        CALLED_COUNTRY=called_country,
        CALLING_CARRIER="Ethio Telecom",
        CALLED_CARRIER="Ethio Telecom",
        CELL_A="CELL-ET-0001",
        CELL_B="CELL-ET-0002",
        CALL_TYPE="VOICE",
        CALL_FORWARD_INDICATOR=forwarded,
        REDIRECT_NUMBER="+251933333333" if forwarded else None,
        CALLING_SUB_ID="SUB-000001",
        BILLING_CYCLE_ID="BILL-2026-12",
        CALLING_TRUNK_ID="TRK-ET-0001",
        CALLED_TRUNK_ID="TRK-ET-0002",
        IS_FRAUD=fraud,
    )


def test_extract_call_features_returns_dictionary():
    record = make_record()

    features = extract_call_features(record, timezone="UTC")

    assert isinstance(features, dict)


def test_extract_call_features_contains_expected_fields():
    record = make_record()

    features = extract_call_features(record, timezone="UTC")

    expected_fields = {
        "duration_seconds",
        "call_fee",
        "fee_per_minute",
        "is_international",
        "is_forwarded",
        "start_hour",
        "day_of_week",
        "is_weekend",
        "called_country",
        "calling_carrier",
        "called_carrier",
    }

    assert set(features) == expected_fields


def test_duration_and_fee_features_are_calculated():
    record = make_record(duration=120, call_fee=2.0)

    features = extract_call_features(record, timezone="UTC")

    assert features["duration_seconds"] == 120
    assert features["call_fee"] == 2.0
    assert features["fee_per_minute"] == 1.0


def test_zero_duration_does_not_cause_division_by_zero():
    record = make_record(duration=0, call_fee=0.0)

    features = extract_call_features(record, timezone="UTC")

    assert features["duration_seconds"] == 0
    assert features["fee_per_minute"] == 0.0


def test_international_call_is_detected():
    record = make_record(
        calling_country="ET",
        called_country="US",
    )

    features = extract_call_features(record, timezone="UTC")

    assert features["is_international"] is True


def test_domestic_call_is_not_international():
    record = make_record(
        calling_country="ET",
        called_country="ET",
    )

    features = extract_call_features(record, timezone="UTC")

    assert features["is_international"] is False


def test_forwarding_feature_is_extracted():
    record = make_record(forwarded=True)

    features = extract_call_features(record, timezone="UTC")

    assert features["is_forwarded"] is True


def test_weekday_and_hour_are_extracted_in_utc():
    record = make_record(
        start_time=datetime(
            2026, 12, 7, 10, 30, tzinfo=timezone.utc
        )
    )

    features = extract_call_features(record, timezone="UTC")

    assert features["start_hour"] == 10
    assert features["day_of_week"] == 0
    assert features["is_weekend"] is False


def test_weekend_is_detected():
    record = make_record(
        start_time=datetime(
            2026, 12, 12, 10, 30, tzinfo=timezone.utc
        )
    )

    features = extract_call_features(record, timezone="UTC")

    assert features["day_of_week"] == 5
    assert features["is_weekend"] is True


def test_configured_timezone_changes_local_hour():
    record = make_record(
        start_time=datetime(
            2026, 12, 7, 10, 30, tzinfo=timezone.utc
        )
    )

    features = extract_call_features(
        record,
        timezone="Africa/Addis_Ababa",
    )

    assert features["start_hour"] == 13


def test_fraud_label_is_never_returned():
    record = make_record(fraud=True)

    features = extract_call_features(record, timezone="UTC")

    assert "IS_FRAUD" not in features
    assert all(key != "IS_FRAUD" for key in features)


def test_personal_identifiers_are_not_returned():
    record = make_record()

    features = extract_call_features(record, timezone="UTC")

    excluded_fields = {
        "CALLING_NBR",
        "CALLED_NBR",
        "CALLING_IMEI",
        "CALLING_IMSI",
        "CALLING_SUB_ID",
        "CDR_ID",
    }

    assert excluded_fields.isdisjoint(features)


def test_invalid_record_type_is_rejected():
    with pytest.raises(TypeError, match="CDRRecord"):
        extract_call_features(
            {"DURATION": 120},
            timezone="UTC",
        )


def test_invalid_timezone_is_rejected():
    record = make_record()

    with pytest.raises(ValueError, match="Invalid timezone"):
        extract_call_features(
            record,
            timezone="Invalid/Timezone",
        )
