
import pytest

from telecom_fraud.config import Settings


def test_default_configuration(monkeypatch):
    monkeypatch.setattr(
        "telecom_fraud.config.load_dotenv",
        lambda *args, **kwargs: None,
    )

    for name in (
        "TELECOM_FRAUD_ENV",
        "TELECOM_FRAUD_LOG_LEVEL",
        "TELECOM_FRAUD_RANDOM_SEED",
        "TELECOM_FRAUD_FRAUD_RATE",
        "TELECOM_FRAUD_TIMEZONE",
        "KAFKA_BOOTSTRAP_SERVERS",
        "KAFKA_TOPIC",
    ):
        monkeypatch.delenv(name, raising=False)

    config = Settings.from_environment()

    assert config.environment == "development"
    assert config.log_level == "INFO"
    assert config.random_seed == 42
    assert config.fraud_rate == 0.05
    assert config.timezone == "UTC"
    assert config.kafka_bootstrap_servers == "localhost:9092"
    assert config.kafka_topic == "cdr-events"


def test_custom_fraud_rate(monkeypatch):
    monkeypatch.setenv("TELECOM_FRAUD_FRAUD_RATE", "0.10")

    config = Settings.from_environment()

    assert config.fraud_rate == 0.10


def test_invalid_fraud_rate_is_rejected(monkeypatch):
    monkeypatch.setenv("TELECOM_FRAUD_FRAUD_RATE", "1.5")

    with pytest.raises(ValueError, match="between 0 and 1"):
        Settings.from_environment()


def test_non_finite_fraud_rate_is_rejected(monkeypatch):
    monkeypatch.setenv("TELECOM_FRAUD_FRAUD_RATE", "nan")

    with pytest.raises(ValueError, match="between 0 and 1"):
        Settings.from_environment()


def test_invalid_random_seed_is_rejected(monkeypatch):
    monkeypatch.setenv("TELECOM_FRAUD_RANDOM_SEED", "invalid")

    with pytest.raises(ValueError, match="must be an integer"):
        Settings.from_environment()


def test_negative_random_seed_is_rejected(monkeypatch):
    monkeypatch.setenv("TELECOM_FRAUD_RANDOM_SEED", "-1")

    with pytest.raises(ValueError, match="cannot be negative"):
        Settings.from_environment()


def test_invalid_environment_is_rejected(monkeypatch):
    monkeypatch.setenv("TELECOM_FRAUD_ENV", "unknown")

    with pytest.raises(ValueError, match="TELECOM_FRAUD_ENV"):
        Settings.from_environment()


def test_invalid_log_level_is_rejected(monkeypatch):
    monkeypatch.setenv("TELECOM_FRAUD_LOG_LEVEL", "INVALID")

    with pytest.raises(ValueError, match="Invalid logging level"):
        Settings.from_environment()


def test_logging_module_attribute_is_not_accepted_as_level(monkeypatch):
    monkeypatch.setenv("TELECOM_FRAUD_LOG_LEVEL", "BASIC_FORMAT")

    with pytest.raises(ValueError, match="Invalid logging level"):
        Settings.from_environment()


def test_valid_custom_timezone(monkeypatch):
    monkeypatch.setenv("TELECOM_FRAUD_TIMEZONE", "Africa/Addis_Ababa")

    config = Settings.from_environment()

    assert config.timezone == "Africa/Addis_Ababa"


def test_invalid_timezone_is_rejected(monkeypatch):
    monkeypatch.setenv("TELECOM_FRAUD_TIMEZONE", "Invalid/Timezone")

    with pytest.raises(ValueError, match="Invalid timezone"):
        Settings.from_environment()
