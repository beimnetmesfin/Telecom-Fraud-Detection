
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load the project's .env file when it exists.
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    """Central application configuration."""

    environment: str
    log_level: str

    random_seed: int
    fraud_rate: float

    timezone: str

    kafka_bootstrap_servers: str
    kafka_topic: str

    @classmethod
    def from_environment(cls) -> "Settings":
        """Load and validate configuration from environment variables."""

        environment = os.getenv(
            "TELECOM_FRAUD_ENV", "development"
        ).strip().lower()

        log_level = os.getenv(
            "TELECOM_FRAUD_LOG_LEVEL", "INFO"
        ).strip().upper()

        try:
            random_seed = int(
                os.getenv("TELECOM_FRAUD_RANDOM_SEED", "42")
            )
        except ValueError as exc:
            raise ValueError(
                "TELECOM_FRAUD_RANDOM_SEED must be an integer."
            ) from exc

        try:
            fraud_rate = float(
                os.getenv("TELECOM_FRAUD_FRAUD_RATE", "0.05")
            )
        except ValueError as exc:
            raise ValueError(
                "TELECOM_FRAUD_FRAUD_RATE must be a number."
            ) from exc

        timezone = os.getenv(
            "TELECOM_FRAUD_TIMEZONE", "UTC"
        ).strip()

        kafka_bootstrap_servers = os.getenv(
            "KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"
        ).strip()

        kafka_topic = os.getenv(
            "KAFKA_TOPIC", "cdr-events"
        ).strip()

        if environment not in {
            "development",
            "testing",
            "production",
        }:
            raise ValueError(
                "TELECOM_FRAUD_ENV must be development, "
                "testing, or production."
            )

        if log_level not in logging.getLevelNamesMapping():
            raise ValueError(
                f"Invalid logging level: {log_level}"
            )

        if random_seed < 0:
            raise ValueError(
                "TELECOM_FRAUD_RANDOM_SEED cannot be negative."
            )

        if not math.isfinite(fraud_rate) or not 0.0 <= fraud_rate <= 1.0:
            raise ValueError(
                "TELECOM_FRAUD_FRAUD_RATE must be between 0 and 1."
            )

        if not timezone:
            raise ValueError("TELECOM_FRAUD_TIMEZONE cannot be empty.")

        try:
            ZoneInfo(timezone)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(
                f"Invalid timezone: {timezone}"
            ) from exc

        if not kafka_bootstrap_servers:
            raise ValueError(
                "KAFKA_BOOTSTRAP_SERVERS cannot be empty."
            )

        if not kafka_topic:
            raise ValueError("KAFKA_TOPIC cannot be empty.")

        return cls(
            environment=environment,
            log_level=log_level,
            random_seed=random_seed,
            fraud_rate=fraud_rate,
            timezone=timezone,
            kafka_bootstrap_servers=kafka_bootstrap_servers,
            kafka_topic=kafka_topic,
        )


settings = Settings.from_environment()
