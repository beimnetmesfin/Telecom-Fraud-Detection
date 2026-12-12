
import pytest

from telecom_fraud.data.cdr_generator import CDRGenerator


def test_fraud_records_use_persistent_actor_subscribers():
    generator = CDRGenerator(
        random_seed=42,
        subscriber_pool_size=100,
        fraud_actor_rate=0.10,
    )

    records = generator.generate_batch(
        n_records=2000,
        fraud_rate=0.20,
    )

    fraud_subscribers = {
        record.CALLING_SUB_ID
        for record in records
        if record.IS_FRAUD
    }

    normal_subscribers = {
        record.CALLING_SUB_ID
        for record in records
        if not record.IS_FRAUD
    }

    assert fraud_subscribers
    assert normal_subscribers
    assert fraud_subscribers.isdisjoint(normal_subscribers)


def test_fraud_actor_count_is_configurable():
    generator = CDRGenerator(
        random_seed=42,
        subscriber_pool_size=100,
        fraud_actor_rate=0.10,
    )

    assert len(generator._fraud_actor_ids) == 10


def test_fraud_actor_rate_rounds_to_nearest_subscriber():
    generator = CDRGenerator(
        random_seed=42,
        subscriber_pool_size=100,
        fraud_actor_rate=0.125,
    )

    assert len(generator._fraud_actor_ids) == 13


def test_fraud_actor_rate_preserves_at_least_one_normal_subscriber():
    generator = CDRGenerator(
        random_seed=42,
        subscriber_pool_size=10,
        fraud_actor_rate=0.99,
    )

    assert len(generator._fraud_actor_ids) == 9
    assert len(generator._normal_subscriber_profiles) == 1


@pytest.mark.parametrize(
    "fraud_actor_rate",
    [
        0,
        1,
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        True,
        "0.1",
    ],
)
def test_invalid_fraud_actor_rate_is_rejected(fraud_actor_rate):
    with pytest.raises(ValueError, match="fraud_actor_rate"):
        CDRGenerator(fraud_actor_rate=fraud_actor_rate)


def test_same_seed_produces_same_fraud_actor_assignments():
    generator_one = CDRGenerator(
        random_seed=42,
        subscriber_pool_size=100,
        fraud_actor_rate=0.10,
    )

    generator_two = CDRGenerator(
        random_seed=42,
        subscriber_pool_size=100,
        fraud_actor_rate=0.10,
    )

    assert (
        generator_one._fraud_actor_ids
        == generator_two._fraud_actor_ids
    )


def test_different_seeds_can_produce_different_actor_assignments():
    generator_one = CDRGenerator(
        random_seed=42,
        subscriber_pool_size=100,
        fraud_actor_rate=0.10,
    )

    generator_two = CDRGenerator(
        random_seed=43,
        subscriber_pool_size=100,
        fraud_actor_rate=0.10,
    )

    assert (
        generator_one._fraud_actor_ids
        != generator_two._fraud_actor_ids
    )


def test_explicit_fraud_record_uses_fraud_actor():
    generator = CDRGenerator(
        random_seed=42,
        subscriber_pool_size=100,
    )

    record = generator.generate_record(is_fraud=True)

    assert record.IS_FRAUD is True
    assert record.CALLING_SUB_ID in generator._fraud_actor_ids


def test_explicit_normal_record_uses_normal_subscriber():
    generator = CDRGenerator(
        random_seed=42,
        subscriber_pool_size=100,
    )

    record = generator.generate_record(is_fraud=False)

    assert record.IS_FRAUD is False
    assert (
        record.CALLING_SUB_ID
        not in generator._fraud_actor_ids
    )


def test_actor_identity_persists_across_fraud_records():
    generator = CDRGenerator(
        random_seed=42,
        subscriber_pool_size=20,
        fraud_actor_rate=0.20,
    )

    records = [
        generator.generate_record(is_fraud=True)
        for _ in range(100)
    ]

    observed_actors = {
        record.CALLING_SUB_ID
        for record in records
    }

    assert len(observed_actors) <= len(generator._fraud_actor_ids)
    assert observed_actors.issubset(generator._fraud_actor_ids)


def test_batch_keeps_exact_fraud_count_with_persistent_actors():
    generator = CDRGenerator(
        random_seed=42,
        subscriber_pool_size=100,
        fraud_actor_rate=0.10,
    )

    records = generator.generate_batch(
        n_records=1000,
        fraud_rate=0.15,
    )

    assert sum(record.IS_FRAUD for record in records) == 150

    fraud_subscribers = {
        record.CALLING_SUB_ID
        for record in records
        if record.IS_FRAUD
    }

    assert fraud_subscribers.issubset(
        generator._fraud_actor_ids
    )


def test_fraud_actor_metadata_is_not_exposed_as_model_features():
    generator = CDRGenerator(
        random_seed=42,
        subscriber_pool_size=100,
    )

    record = generator.generate_record(is_fraud=True)

    features = record.to_features()

    assert "IS_FRAUD" not in features
    assert "fraud_actor" not in features
    assert "fraud_actor_rate" not in features
