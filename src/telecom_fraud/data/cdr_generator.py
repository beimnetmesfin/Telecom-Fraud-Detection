
import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from telecom_fraud.config import settings
from telecom_fraud.schema import CDRRecord


@dataclass(frozen=True)
class _SubscriberProfile:
    """Stable behavioral characteristics of a synthetic subscriber."""

    calling_nbr: str
    calling_imei: str
    calling_imsi: str
    subscriber_id: str

    calling_carrier: str
    home_cell: str
    neighboring_cell: str

    activity_weight: float
    international_probability: float
    preferred_international_country: str

    duration_log_mean: float
    duration_log_sigma: float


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
        fraud_actor_rate: float = 0.05,
    ) -> None:
        """Initialize generator, subscriber profiles, and fraud actors."""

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
        self._validate_fraud_actor_rate(fraud_actor_rate)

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
        self.fraud_actor_rate = float(fraud_actor_rate)

        self._rng = random.Random(random_seed)
        self._record_count = 0

        self._next_start_time = datetime(
            2026, 1, 1, tzinfo=timezone.utc
        )

        self._subscriber_profiles = (
            self._create_subscriber_profiles(subscriber_pool_size)
        )

        self._subscriber_activity_weights = [
            profile.activity_weight
            for profile in self._subscriber_profiles
        ]

        self._initialize_fraud_actors()

    @staticmethod
    def _validate_fraud_rate(fraud_rate: float) -> None:
        """Validate the configured CDR fraud rate."""

        if (
            not isinstance(fraud_rate, (int, float))
            or isinstance(fraud_rate, bool)
            or not math.isfinite(fraud_rate)
            or not 0.0 <= fraud_rate <= 1.0
        ):
            raise ValueError(
                "fraud_rate must be a finite number between 0 and 1."
            )

    @staticmethod
    def _validate_fraud_actor_rate(
        fraud_actor_rate: float,
    ) -> None:
        """Validate the proportion of subscribers designated as actors."""

        if (
            not isinstance(fraud_actor_rate, (int, float))
            or isinstance(fraud_actor_rate, bool)
            or not math.isfinite(fraud_actor_rate)
            or not 0.0 < fraud_actor_rate < 1.0
        ):
            raise ValueError(
                "fraud_actor_rate must be a finite number "
                "greater than 0 and less than 1."
            )

    def _create_subscriber_profiles(
        self,
        pool_size: int,
    ) -> list[_SubscriberProfile]:
        """Create stable identities and behavioral profiles."""

        profiles = []

        for index in range(1, pool_size + 1):
            home_cell_number = self._rng.randint(1, 500)

            neighboring_cell_number = self._rng.randint(1, 500)

            while neighboring_cell_number == home_cell_number:
                neighboring_cell_number = self._rng.randint(1, 500)

            profiles.append(
                _SubscriberProfile(
                    calling_nbr=f"+2519{index:08d}",
                    calling_imei=str(
                        self._rng.randrange(10**14, 10**15)
                    ),
                    calling_imsi=str(
                        self._rng.randrange(10**14, 10**15)
                    ),
                    subscriber_id=f"SUB-{index:06d}",

                    calling_carrier=self._rng.choice(
                        self.CALLING_CARRIERS
                    ),
                    home_cell=f"CELL-ET-{home_cell_number:04d}",
                    neighboring_cell=(
                        f"CELL-ET-{neighboring_cell_number:04d}"
                    ),

                    activity_weight=self._rng.uniform(0.7, 1.3),

                    international_probability=self._rng.uniform(
                        0.02, 0.14
                    ),

                    preferred_international_country=self._rng.choice(
                        self.INTERNATIONAL_COUNTRIES
                    ),

                    duration_log_mean=self._rng.uniform(4.7, 5.5),
                    duration_log_sigma=self._rng.uniform(0.55, 0.95),
                )
            )

        return profiles

    def _initialize_fraud_actors(self) -> None:
        """Assign a persistent set of subscribers as fraud actors."""

        pool_size = len(self._subscriber_profiles)

        if pool_size == 1:
            actor_count = 1
        else:
            actor_count = max(
                1,
                min(
                    pool_size - 1,
                    int(pool_size * self.fraud_actor_rate + 0.5),
                ),
            )

        actors = self._rng.sample(
            self._subscriber_profiles,
            k=actor_count,
        )

        self._fraud_actor_ids = frozenset(
            profile.subscriber_id
            for profile in actors
        )

        self._fraud_actor_profiles = [
            profile
            for profile in self._subscriber_profiles
            if profile.subscriber_id in self._fraud_actor_ids
        ]

        self._normal_subscriber_profiles = [
            profile
            for profile in self._subscriber_profiles
            if profile.subscriber_id not in self._fraud_actor_ids
        ]

        if not self._normal_subscriber_profiles:
            self._normal_subscriber_profiles = (
                self._subscriber_profiles
            )

        self._fraud_actor_weights = [
            profile.activity_weight
            for profile in self._fraud_actor_profiles
        ]

        self._normal_subscriber_weights = [
            profile.activity_weight
            for profile in self._normal_subscriber_profiles
        ]

    def _select_subscriber(
        self,
        is_fraud: bool,
    ) -> _SubscriberProfile:
        """Select a subscriber from the appropriate persistent group."""

        if is_fraud:
            profiles = self._fraud_actor_profiles
            weights = self._fraud_actor_weights
        else:
            profiles = self._normal_subscriber_profiles
            weights = self._normal_subscriber_weights

        return self._rng.choices(
            profiles,
            weights=weights,
            k=1,
        )[0]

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

    def _generate_called_country(
        self,
        subscriber: _SubscriberProfile,
        is_fraud: bool,
    ) -> str:
        """Generate a destination using subscriber and fraud behavior."""

        fraud_probability_increase = 0.14 if is_fraud else 0.0

        international_probability = min(
            1.0,
            subscriber.international_probability
            + fraud_probability_increase,
        )

        if self._rng.random() < international_probability:
            return subscriber.preferred_international_country

        return "ET"

    def _generate_duration(
        self,
        subscriber: _SubscriberProfile,
        is_fraud: bool,
    ) -> int:
        """Generate duration using subscriber-specific characteristics."""

        if is_fraud and self._rng.random() < 0.25:
            duration = self._rng.lognormvariate(4.0, 0.8)
        else:
            duration = self._rng.lognormvariate(
                subscriber.duration_log_mean,
                subscriber.duration_log_sigma,
            )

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

    def _generate_cell_b(
        self,
        subscriber: _SubscriberProfile,
    ) -> str:
        """Generate a serving cell with subscriber-specific locality."""

        if self._rng.random() < 0.85:
            return subscriber.home_cell

        return subscriber.neighboring_cell

    def generate_record(
        self,
        is_fraud: bool | None = None,
    ) -> CDRRecord:
        """Generate one validated CDR from a persistent subscriber group."""

        if is_fraud is None:
            is_fraud = self._rng.random() < self.fraud_rate
        elif not isinstance(is_fraud, bool):
            raise TypeError("is_fraud must be a boolean or None.")

        subscriber = self._select_subscriber(is_fraud)

        called_country = self._generate_called_country(
            subscriber,
            is_fraud,
        )

        duration = self._generate_duration(
            subscriber,
            is_fraud,
        )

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

            CALLING_NBR=subscriber.calling_nbr,
            CALLED_NBR=self._generate_phone_number(
                called_country
            ),

            CALLING_IMEI=subscriber.calling_imei,
            CALLING_IMSI=subscriber.calling_imsi,

            START_TIME=start_time,
            END_TIME=end_time,

            DURATION=duration,
            CALL_FEE=self._generate_call_fee(
                duration,
                called_country,
            ),

            CALLING_COUNTRY="ET",
            CALLED_COUNTRY=called_country,

            CALLING_CARRIER=subscriber.calling_carrier,
            CALLED_CARRIER=called_carrier,

            CELL_A=subscriber.home_cell,
            CELL_B=self._generate_cell_b(subscriber),

            CALL_TYPE="VOICE",

            CALL_FORWARD_INDICATOR=call_forward_indicator,
            REDIRECT_NUMBER=redirect_number,

            CALLING_SUB_ID=subscriber.subscriber_id,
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
        """Generate a batch with an exact fraud count and persistent actors."""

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
