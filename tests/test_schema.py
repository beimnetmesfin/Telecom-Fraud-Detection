
from datetime import datetime, timedelta, timezone

import pytest

from telecom_fraud.schema import CDRRecord


def make_record(**overrides):
    start_time = datetime.now(timezone.utc).replace(microsecond=0)

    data = {
        "CDR_ID": "cdr-001",
        "RE_ID": "voice-system-001",
        "CALLING_NBR": "+251911000001",
        "CALLED_NBR": "+251911000002",
        "CALLING_IMEI": "123456789012345",
        "CALLING_IMSI": "636010123456789",
        "START_TIME": start_time,
        "END_TIME": start_time + timedelta(seconds=60),
        "DURATION": 60,
        "CALL_FEE": 30.0,
        "CALLING_COUNTRY": "ET",
        "CALLED_COUNTRY": "ET",
        "CALLING_CARRIER": "ETHIO_TELECOM",
        "CALLED_CARRIER": "ETHIO_TELECOM",
        "CELL_A": "CELL_001",
        "CELL_B": "CELL_002",
        "CALL_TYPE": "VOICE",
        "CALL_FORWARD_INDICATOR": False,
        "REDIRECT_NUMBER": None,
        "CALLING_SUB_ID": "SUB-001",
        "BILLING_CYCLE_ID": "2026-12",
        "CALLING_TRUNK_ID": "TRUNK-001",
        "CALLED_TRUNK_ID": "TRUNK-002",
        "IS_FRAUD": False,
    }

    data.update(overrides)
    return CDRRecord(**data)


def test_valid_record_creation():
    record = make_record()

    assert record.CDR_ID == "cdr-001"
    assert record.DURATION == 60
    assert record.IS_FRAUD is False


def test_model_features_exclude_fraud_label():
    record = make_record()

    features = record.to_features()

    assert "IS_FRAUD" not in features
    assert len(features) == 23


def test_end_time_must_match_duration():
    with pytest.raises(ValueError, match="END_TIME"):
        make_record(
            END_TIME=datetime.now(timezone.utc)
            + timedelta(seconds=100)
        )


def test_negative_duration_is_rejected():
    with pytest.raises(ValueError, match="DURATION"):
        make_record(DURATION=-1)


def test_invalid_country_code_is_rejected():
    with pytest.raises(ValueError, match="country code"):
        make_record(CALLED_COUNTRY="Ethiopia")


def test_forwarding_requires_redirect_number():
    with pytest.raises(ValueError, match="REDIRECT_NUMBER"):
        make_record(CALL_FORWARD_INDICATOR=True)


def test_valid_forwarding_record():
    record = make_record(
        CALL_FORWARD_INDICATOR=True,
        REDIRECT_NUMBER="+447700900123",
    )

    assert record.CALL_FORWARD_INDICATOR is True
    assert record.REDIRECT_NUMBER == "+447700900123"


def test_fraud_label_is_separate_from_features():
    record = make_record(IS_FRAUD=True)

    assert record.get_label() is True
    assert "IS_FRAUD" not in record.to_features()
