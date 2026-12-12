
import pytest

from telecom_fraud.data.cdr_generator import CDRGenerator
from telecom_fraud.schema import CDRRecord


def test_generate_record_returns_valid_cdr():
    generator = CDRGenerator(random_seed=42)

    record = generator.generate_record()

    assert isinstance(record, CDRRecord)
    assert record.CALL_TYPE == "VOICE"
    assert record.CALLING_COUNTRY == "ET"


def test_generate_record_excludes_fraud_label_from_features():
    generator = CDRGenerator(random_seed=42)

    record = generator.generate_record(is_fraud=True)

    assert record.IS_FRAUD is True
    assert "IS_FRAUD" not in record.to_features()


def test_generate_explicit_normal_record():
    generator = CDRGenerator(random_seed=42)

    record = generator.generate_record(is_fraud=False)

    assert record.IS_FRAUD is False


def test_generate_explicit_fraud_record():
    generator = CDRGenerator(random_seed=42)

    record = generator.generate_record(is_fraud=True)

    assert record.IS_FRAUD is True


def test_invalid_explicit_fraud_label_is_rejected():
    generator = CDRGenerator(random_seed=42)

    with pytest.raises(TypeError, match="is_fraud"):
        generator.generate_record(is_fraud=1)


def test_generated_records_have_unique_ids():
    generator = CDRGenerator(random_seed=42)

    records = generator.generate_batch(100)

    record_ids = [record.CDR_ID for record in records]

    assert len(record_ids) == len(set(record_ids))


def test_generated_records_have_chronological_timestamps():
    generator = CDRGenerator(random_seed=42)

    records = generator.generate_batch(100)

    timestamps = [
        record.START_TIME
        for record in records
    ]

    assert timestamps == sorted(timestamps)


def test_batch_contains_expected_fraud_count():
    generator = CDRGenerator(
        random_seed=42,
        fraud_rate=0.05,
    )

    records = generator.generate_batch(100)

    fraud_count = sum(
        record.IS_FRAUD
        for record in records
    )

    assert fraud_count == 5


def test_batch_can_override_fraud_rate():
    generator = CDRGenerator(
        random_seed=42,
        fraud_rate=0.05,
    )

    records = generator.generate_batch(
        n_records=100,
        fraud_rate=0.20,
    )

    fraud_count = sum(
        record.IS_FRAUD
        for record in records
    )

    assert fraud_count == 20


def test_zero_record_batch_returns_empty_list():
    generator = CDRGenerator(random_seed=42)

    records = generator.generate_batch(0)

    assert records == []


def test_negative_batch_size_is_rejected():
    generator = CDRGenerator(random_seed=42)

    with pytest.raises(ValueError, match="n_records"):
        generator.generate_batch(-1)


def test_boolean_batch_size_is_rejected():
    generator = CDRGenerator(random_seed=42)

    with pytest.raises(ValueError, match="n_records"):
        generator.generate_batch(True)


def test_invalid_fraud_rate_is_rejected():
    with pytest.raises(ValueError, match="fraud_rate"):
        CDRGenerator(fraud_rate=1.5)


def test_non_finite_fraud_rate_is_rejected():
    with pytest.raises(ValueError, match="fraud_rate"):
        CDRGenerator(fraud_rate=float("nan"))


def test_negative_random_seed_is_rejected():
    with pytest.raises(ValueError, match="random_seed"):
        CDRGenerator(random_seed=-1)


def test_invalid_subscriber_pool_size_is_rejected():
    with pytest.raises(ValueError, match="subscriber_pool_size"):
        CDRGenerator(subscriber_pool_size=0)


def test_same_seed_produces_identical_records():
    generator_one = CDRGenerator(
        random_seed=123,
        fraud_rate=0.10,
    )

    generator_two = CDRGenerator(
        random_seed=123,
        fraud_rate=0.10,
    )

    records_one = generator_one.generate_batch(20)
    records_two = generator_two.generate_batch(20)

    assert (
        [record.to_dict() for record in records_one]
        == [record.to_dict() for record in records_two]
    )


def test_subscriber_identity_is_stable_across_records():
    generator = CDRGenerator(random_seed=42)

    records = generator.generate_batch(500)

    subscribers = {}

    for record in records:
        subscriber_id = record.CALLING_SUB_ID

        if subscriber_id in subscribers:
            assert (
                subscribers[subscriber_id]["CALLING_NBR"]
                == record.CALLING_NBR
            )

            assert (
                subscribers[subscriber_id]["CALLING_IMSI"]
                == record.CALLING_IMSI
            )

            assert (
                subscribers[subscriber_id]["CALLING_IMEI"]
                == record.CALLING_IMEI
            )
        else:
            subscribers[subscriber_id] = {
                "CALLING_NBR": record.CALLING_NBR,
                "CALLING_IMSI": record.CALLING_IMSI,
                "CALLING_IMEI": record.CALLING_IMEI,
            }


def test_subscriber_calling_carrier_is_stable():
    generator = CDRGenerator(
        random_seed=42,
        subscriber_pool_size=20,
    )

    records = generator.generate_batch(1000)

    subscriber_carriers = {}

    for record in records:
        subscriber_id = record.CALLING_SUB_ID

        if subscriber_id in subscriber_carriers:
            assert (
                subscriber_carriers[subscriber_id]
                == record.CALLING_CARRIER
            )
        else:
            subscriber_carriers[subscriber_id] = (
                record.CALLING_CARRIER
            )


def test_subscriber_home_cell_is_stable():
    generator = CDRGenerator(
        random_seed=42,
        subscriber_pool_size=20,
    )

    records = generator.generate_batch(1000)

    subscriber_cells = {}

    for record in records:
        subscriber_id = record.CALLING_SUB_ID

        if subscriber_id in subscriber_cells:
            assert (
                subscriber_cells[subscriber_id]
                == record.CELL_A
            )
        else:
            subscriber_cells[subscriber_id] = record.CELL_A


def test_subscribers_have_different_behavioral_profiles():
    generator = CDRGenerator(
        random_seed=42,
        subscriber_pool_size=100,
    )

    records = generator.generate_batch(2000)

    calling_carriers = {
        record.CALLING_CARRIER
        for record in records
    }

    home_cells = {
        record.CELL_A
        for record in records
    }

    assert len(calling_carriers) == 2
    assert len(home_cells) > 1


def test_cell_b_uses_a_subscriber_specific_cell():
    generator = CDRGenerator(
        random_seed=42,
        subscriber_pool_size=20,
    )

    records = generator.generate_batch(500)

    for record in records:
        assert record.CELL_B.startswith("CELL-ET-")


def test_normal_subscribers_have_variable_international_calling_rates():
    generator = CDRGenerator(random_seed=42)

    records = generator.generate_batch(
        n_records=3000,
        fraud_rate=0.0,
    )

    international_count = sum(
        record.CALLED_COUNTRY != "ET"
        for record in records
    )

    international_rate = international_count / len(records)

    assert 0.04 < international_rate < 0.12


def test_fraud_records_have_higher_international_calling_rate():
    generator = CDRGenerator(random_seed=42)

    records = generator.generate_batch(
        n_records=3000,
        fraud_rate=1.0,
    )

    international_count = sum(
        record.CALLED_COUNTRY != "ET"
        for record in records
    )

    international_rate = international_count / len(records)

    assert 0.16 < international_rate < 0.30


def test_profiles_are_reproducible_with_the_same_seed():
    generator_one = CDRGenerator(
        random_seed=42,
        subscriber_pool_size=50,
    )

    generator_two = CDRGenerator(
        random_seed=42,
        subscriber_pool_size=50,
    )

    records_one = generator_one.generate_batch(500)
    records_two = generator_two.generate_batch(500)

    assert (
        [record.to_dict() for record in records_one]
        == [record.to_dict() for record in records_two]
    )


def test_boolean_random_seed_is_rejected():
    with pytest.raises(ValueError, match="random_seed"):
        CDRGenerator(random_seed=True)


def test_boolean_subscriber_pool_size_is_rejected():
    with pytest.raises(ValueError, match="subscriber_pool_size"):
        CDRGenerator(subscriber_pool_size=True)


def test_boolean_fraud_rate_is_rejected():
    with pytest.raises(ValueError, match="fraud_rate"):
        CDRGenerator(fraud_rate=True)
