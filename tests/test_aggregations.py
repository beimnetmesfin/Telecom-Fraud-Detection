
from datetime import datetime, timedelta, timezone

import pytest

from telecom_fraud.features.aggregations import (
    CallerHistoryAggregator,
)
from telecom_fraud.schema import CDRRecord


BASE_TIME = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


def make_record(
    *,
    cdr_id: str = "cdr-1",
    caller: str = "251911111111",
    destination: str = "251922222222",
    timestamp: datetime = BASE_TIME,
    duration: int = 120,
    calling_country: str = "ET",
    called_country: str = "ET",
    forwarded: bool = False,
    fraud: bool = False,
) -> CDRRecord:
    return CDRRecord(
        CDR_ID=cdr_id,
        RE_ID="re-1",
        CALLING_NBR=caller,
        CALLED_NBR=destination,
        CALLING_IMEI="imei-1",
        CALLING_IMSI="imsi-1",
        START_TIME=timestamp,
        END_TIME=timestamp + timedelta(seconds=duration),
        DURATION=duration,
        CALL_FEE=2.5,
        CALLING_COUNTRY=calling_country,
        CALLED_COUNTRY=called_country,
        CALLING_CARRIER="Ethio Telecom",
        CALLED_CARRIER="Ethio Telecom",
        CELL_A="cell-a",
        CELL_B="cell-b",
        CALL_TYPE="VOICE",
        CALL_FORWARD_INDICATOR=forwarded,
        REDIRECT_NUMBER="251933333333" if forwarded else None,
        CALLING_SUB_ID="sub-1",
        BILLING_CYCLE_ID="cycle-1",
        CALLING_TRUNK_ID="trunk-a",
        CALLED_TRUNK_ID="trunk-b",
        IS_FRAUD=fraud,
    )


def test_first_call_has_zero_historical_features():
    aggregator = CallerHistoryAggregator()

    features = aggregator.get_features(make_record())

    assert features == {
        "calls_last_5m": 0,
        "calls_last_1h": 0,
        "calls_last_24h": 0,
        "avg_duration_24h": 0.0,
        "international_calls_last_24h": 0,
        "distinct_destinations_last_24h": 0,
        "forwarded_calls_last_24h": 0,
    }


def test_current_call_is_not_included_before_update():
    aggregator = CallerHistoryAggregator()
    record = make_record()

    features = aggregator.get_features(record)

    assert features["calls_last_24h"] == 0

    aggregator.update(record)

    next_record = make_record(
        cdr_id="cdr-2",
        timestamp=BASE_TIME + timedelta(minutes=1),
    )

    next_features = aggregator.get_features(next_record)

    assert next_features["calls_last_24h"] == 1


def test_call_counts_are_calculated_for_all_windows():
    aggregator = CallerHistoryAggregator()

    aggregator.update(make_record(cdr_id="cdr-1"))

    aggregator.update(
        make_record(
            cdr_id="cdr-2",
            timestamp=BASE_TIME + timedelta(minutes=10),
        )
    )

    aggregator.update(
        make_record(
            cdr_id="cdr-3",
            timestamp=BASE_TIME + timedelta(minutes=30),
        )
    )

    current = make_record(
        cdr_id="cdr-4",
        timestamp=BASE_TIME + timedelta(minutes=34),
    )

    features = aggregator.get_features(current)

    assert features["calls_last_5m"] == 1
    assert features["calls_last_1h"] == 3
    assert features["calls_last_24h"] == 3


def test_average_duration_uses_historical_calls():
    aggregator = CallerHistoryAggregator()

    aggregator.update(make_record(cdr_id="cdr-1", duration=60))
    aggregator.update(
        make_record(
            cdr_id="cdr-2",
            duration=180,
            timestamp=BASE_TIME + timedelta(minutes=1),
        )
    )

    current = make_record(
        cdr_id="cdr-3",
        timestamp=BASE_TIME + timedelta(minutes=2),
    )

    features = aggregator.get_features(current)

    assert features["avg_duration_24h"] == 120.0


def test_international_calls_are_counted():
    aggregator = CallerHistoryAggregator()

    aggregator.update(
        make_record(
            cdr_id="cdr-1",
            calling_country="ET",
            called_country="ET",
        )
    )

    aggregator.update(
        make_record(
            cdr_id="cdr-2",
            calling_country="ET",
            called_country="KE",
            timestamp=BASE_TIME + timedelta(minutes=1),
        )
    )

    current = make_record(
        cdr_id="cdr-3",
        timestamp=BASE_TIME + timedelta(minutes=2),
    )

    features = aggregator.get_features(current)

    assert features["international_calls_last_24h"] == 1


def test_distinct_destinations_are_counted():
    aggregator = CallerHistoryAggregator()

    aggregator.update(
        make_record(cdr_id="cdr-1", destination="251900000001")
    )
    aggregator.update(
        make_record(
            cdr_id="cdr-2",
            destination="251900000001",
            timestamp=BASE_TIME + timedelta(minutes=1),
        )
    )
    aggregator.update(
        make_record(
            cdr_id="cdr-3",
            destination="251900000002",
            timestamp=BASE_TIME + timedelta(minutes=2),
        )
    )

    current = make_record(
        cdr_id="cdr-4",
        timestamp=BASE_TIME + timedelta(minutes=3),
    )

    features = aggregator.get_features(current)

    assert features["distinct_destinations_last_24h"] == 2


def test_forwarded_calls_are_counted():
    aggregator = CallerHistoryAggregator()

    aggregator.update(
        make_record(cdr_id="cdr-1", forwarded=True)
    )
    aggregator.update(
        make_record(
            cdr_id="cdr-2",
            forwarded=False,
            timestamp=BASE_TIME + timedelta(minutes=1),
        )
    )

    current = make_record(
        cdr_id="cdr-3",
        timestamp=BASE_TIME + timedelta(minutes=2),
    )

    features = aggregator.get_features(current)

    assert features["forwarded_calls_last_24h"] == 1


def test_callers_have_independent_history():
    aggregator = CallerHistoryAggregator()

    aggregator.update(make_record(cdr_id="cdr-1", caller="caller-a"))

    features = aggregator.get_features(
        make_record(
            cdr_id="cdr-2",
            caller="caller-b",
            timestamp=BASE_TIME + timedelta(minutes=1),
        )
    )

    assert features["calls_last_24h"] == 0
    assert aggregator.active_caller_count == 1


def test_calls_older_than_24_hours_are_removed():
    aggregator = CallerHistoryAggregator()

    aggregator.update(make_record(cdr_id="cdr-1"))

    current = make_record(
        cdr_id="cdr-2",
        timestamp=BASE_TIME + timedelta(hours=24, seconds=1),
    )

    features = aggregator.get_features(current)

    assert features["calls_last_24h"] == 0


def test_call_exactly_24_hours_old_is_excluded():
    aggregator = CallerHistoryAggregator()

    aggregator.update(make_record(cdr_id="cdr-1"))

    current = make_record(
        cdr_id="cdr-2",
        timestamp=BASE_TIME + timedelta(hours=24),
    )

    features = aggregator.get_features(current)

    assert features["calls_last_24h"] == 0


def test_out_of_order_records_are_rejected():
    aggregator = CallerHistoryAggregator()

    aggregator.update(make_record(cdr_id="cdr-1"))

    older_record = make_record(
        cdr_id="cdr-2",
        timestamp=BASE_TIME - timedelta(minutes=1),
    )

    with pytest.raises(ValueError, match="non-decreasing"):
        aggregator.get_features(older_record)

    with pytest.raises(ValueError, match="non-decreasing"):
        aggregator.update(older_record)


def test_invalid_record_type_is_rejected():
    aggregator = CallerHistoryAggregator()

    with pytest.raises(TypeError, match="CDRRecord"):
        aggregator.get_features({"CALLING_NBR": "caller"})

    with pytest.raises(TypeError, match="CDRRecord"):
        aggregator.update({"CALLING_NBR": "caller"})


def test_fraud_label_does_not_change_aggregated_features():
    first = CallerHistoryAggregator()
    second = CallerHistoryAggregator()

    normal_record = make_record(
        cdr_id="cdr-1",
        fraud=False,
    )
    fraud_record = make_record(
        cdr_id="cdr-1",
        fraud=True,
    )

    first.update(normal_record)
    second.update(fraud_record)

    next_record = make_record(
        cdr_id="cdr-2",
        timestamp=BASE_TIME + timedelta(minutes=1),
    )

    assert first.get_features(next_record) == second.get_features(
        next_record
    )


def test_feature_output_does_not_expose_identifiers():
    aggregator = CallerHistoryAggregator()

    record = make_record()
    aggregator.update(record)

    current = make_record(
        cdr_id="cdr-2",
        timestamp=BASE_TIME + timedelta(minutes=1),
    )

    features = aggregator.get_features(current)

    assert "CALLING_NBR" not in features
    assert "CALLED_NBR" not in features
    assert "IS_FRAUD" not in features
    assert record.CALLING_NBR not in features
    assert record.CALLED_NBR not in features
