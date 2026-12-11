
import math
import random
from datetime import datetime, timedelta, timezone

from telecom_fraud.config import settings
from telecom_fraud.schema import CDRRecord


class CDRGenerator:
    """Generate reproducible synthetic telecom CDR records."""

    CALLING_CARRIERS = (
        "Ethio Telecom",
        "Safaricom Ethiopia",
    )

    INTERNATIONAL_COUNTRIES = (
        "US",
        "KE",
        "GB",
        "AE",
        "SA",
    )

    COUNTRY_PREFIXES = {
        "ET": "+2519",
        "US": "+1202",
        "KE": "+2547",
        "GB": "+447",
        "AE": "+9715",
        "SA": "+9665",
    }

    def __init__(
        self,
        random_seed: int | None = None,
        fraud_rate: float | None = None,
        subscriber_pool_size: int = 200,
    ) -> None:
        """Initialize the generator and its reproducible random state."""

        if random_seed is None:
            random_seed = settings.random_seed

        if (
            not isinstance(random_seed, int)
            or isinstance(random_seed, bool)
            or random_seed < 0
        ):
            raise ValueError(
                "random_seed must be a non-negative integer."
            )

        if fraud_rate is None:
            fraud_rate = settings.fraud_rate

        self._validate_fraud_rate(fraud_rate)

        if (
            not isinstance(subscriber_pool_size, int)
            or isinstance(subscriber_pool_size, bool)
            or subscriber_pool_size <= 0
        ):
            raise ValueError(
                "subscriber_pool_size must be a positive integer."
            )

        self.random_seed = random_seed
        self.fraud_rate = float(fraud_rate)

        self._rng = random.Random(random_seed)
        self._record_count = 0

        # A fixed starting point makes generated data reproducible.
        self._next_start_time = datetime(
            2026, 1, 1, tzinfo=timezone.utc
        )

        self._subscriber_profiles = self._create_subscriber_profiles(
            subscriber_pool_size
        )

    @staticmethod
    def _validate_fraud_rate(fraud_rate: float) -> None:
        """Validate the configured fraud rate."""

        if (
            not isinstance(fraud_rate, (int, float))
            or isinstance(fraud_rate, bool)
            or not math.isfinite(fraud_rate)
            or not 0.0 <= fraud_rate <= 1.0
        ):
            raise ValueError(
                "fraud_rate must be a finite number between 0 and 1."
            )

    def _create_subscriber_profiles(
        self,
        pool_size: int,
    ) -> list[dict[str, str]]:
        """Create stable synthetic subscriber identities."""

        profiles = []

        for index in range(1, pool_size + 1):
            profiles.append(
                {
                    "CALLING_NBR": f"+2519{index:08d}",
                    "CALLING_IMEI": str(
                        self._rng.randrange(10**14, 10**15)
                    ),
                    "CALLING_IMSI": str(
                        self._rng.randrange(10**14, 10**15)
                    ),
                    "CALLING_SUB_ID": f"SUB-{index:06d}",
                }
            )

        return profiles

    def _generate_phone_number(self, country: str) -> str:
        """Generate a synthetic phone number for a country."""

        prefix = self.COUNTRY_PREFIXES[country]

        remaining_digits = {
            "ET": 8,
            "US": 7,
            "KE": 8,
            "GB": 9,
            "AE": 8,
            "SA": 8,
        }[country]

        suffix = "".join(
            str(self._rng.randint(0, 9))
            for _ in range(remaining_digits)
        )

        return prefix + suffix

    def _generate_called_country(self, is_fraud: bool) -> str:
        """Generate a destination country with overlapping patterns."""

        international_probability = 0.22 if is_fraud else 0.08

        if self._rng.random() < international_probability:
            return self._rng.choice(
                self.INTERNATIONAL_COUNTRIES
            )

        return "ET"

    def _generate_duration(self, is_fraud: bool) -> int:
        """Generate a call duration with overlapping distributions."""

        if is_fraud and self._rng.random() < 0.25:
            duration = self._rng.lognormvariate(4.0, 0.8)
        elif is_fraud:
            duration = self._rng.lognormvariate(5.2, 0.9)
        else:
            duration = self._rng.lognormvariate(5.1, 0.85)

        return max(1, min(int(duration), 3600))

    def _generate_start_time(self) -> datetime:
        """Return the next chronological UTC timestamp."""

        start_time = self._next_start_time

        interval_seconds = self._rng.randint(5, 180)

        self._next_start_time += timedelta(
            seconds=interval_seconds
        )

        return start_time

    def _generate_call_fee(
        self,
        duration: int,
        called_country: str,
    ) -> float:
        """Calculate a synthetic call fee."""

        rate_per_minute = self._rng.uniform(0.25, 1.50)

        international_multiplier = (
            self._rng.uniform(2.5, 6.0)
            if called_country != "ET"
            else 1.0
        )

        fee = (
            duration / 60
            * rate_per_minute
            * international_multiplier
        )

        return round(fee, 2)

    def generate_record(
        self,
        is_fraud: bool | None = None,
    ) -> CDRRecord:
        """Generate one validated CDR record."""

        if is_fraud is None:
            is_fraud = self._rng.random() < self.fraud_rate
        elif not isinstance(is_fraud, bool):
            raise TypeError("is_fraud must be a boolean or None.")

        subscriber = self._rng.choice(
            self._subscriber_profiles
        )

        called_country = self._generate_called_country(is_fraud)

        duration = self._generate_duration(is_fraud)

        start_time = self._generate_start_time()
        end_time = start_time + timedelta(seconds=duration)

        forwarding_probability = (
            0.16 if is_fraud else 0.05
        )

        call_forward_indicator = (
            self._rng.random() < forwarding_probability
        )

        redirect_number = (
            self._generate_phone_number("ET")
            if call_forward_indicator
            else None
        )

        if called_country == "ET":
            called_carrier = self._rng.choice(
                self.CALLING_CARRIERS
            )
        else:
            called_carrier = (
                f"{called_country}-Carrier-"
                f"{self._rng.choice(('A', 'B', 'C'))}"
            )

        self._record_count += 1

        return CDRRecord(
            CDR_ID=f"CDR-{self._record_count:010d}",
            RE_ID=f"RE-{self._rng.randint(1, 4):02d}",

            CALLING_NBR=subscriber["CALLING_NBR"],
            CALLED_NBR=self._generate_phone_number(
                called_country
            ),

            CALLING_IMEI=subscriber["CALLING_IMEI"],
            CALLING_IMSI=subscriber["CALLING_IMSI"],

            START_TIME=start_time,
            END_TIME=end_time,

            DURATION=duration,
            CALL_FEE=self._generate_call_fee(
                duration,
                called_country,
            ),

            CALLING_COUNTRY="ET",
            CALLED_COUNTRY=called_country,

            CALLING_CARRIER=self._rng.choice(
                self.CALLING_CARRIERS
            ),
            CALLED_CARRIER=called_carrier,

            CELL_A=f"CELL-ET-{self._rng.randint(1, 500):04d}",
            CELL_B=f"CELL-ET-{self._rng.randint(1, 500):04d}",

            CALL_TYPE="VOICE",

            CALL_FORWARD_INDICATOR=call_forward_indicator,
            REDIRECT_NUMBER=redirect_number,

            CALLING_SUB_ID=subscriber["CALLING_SUB_ID"],
            BILLING_CYCLE_ID="BILL-2026-01",

            CALLING_TRUNK_ID=(
                f"TRK-ET-{self._rng.randint(1, 20):04d}"
            ),
            CALLED_TRUNK_ID=(
                f"TRK-{called_country}-"
                f"{self._rng.randint(1, 20):04d}"
            ),

            IS_FRAUD=is_fraud,
        )

    def generate_batch(
        self,
        n_records: int,
        fraud_rate: float | None = None,
    ) -> list[CDRRecord]:
        """Generate a batch with a controlled fraud proportion."""

        if (
            not isinstance(n_records, int)
            or isinstance(n_records, bool)
            or n_records < 0
        ):
            raise ValueError(
                "n_records must be a non-negative integer."
            )

        batch_fraud_rate = (
            self.fraud_rate
            if fraud_rate is None
            else fraud_rate
        )

        self._validate_fraud_rate(batch_fraud_rate)

        fraud_count = int(
            n_records * batch_fraud_rate + 0.5
        )

        labels = (
            [True] * fraud_count
            + [False] * (n_records - fraud_count)
        )

        self._rng.shuffle(labels)

        return [
            self.generate_record(is_fraud=label)
            for label in labels
        ]
