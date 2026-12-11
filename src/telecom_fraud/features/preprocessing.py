
import hashlib
import math
from collections.abc import Mapping
from numbers import Integral, Real


# Numeric features from feature_engineering.py and aggregations.py.
NUMERIC_FEATURES = (
    "duration_seconds",
    "call_fee",
    "fee_per_minute",
    "start_hour",
    "day_of_week",
    "calls_last_5m",
    "calls_last_1h",
    "calls_last_24h",
    "avg_duration_24h",
    "international_calls_last_24h",
    "distinct_destinations_last_24h",
    "forwarded_calls_last_24h",
)

# Boolean features are converted into numeric 0.0 or 1.0.
BOOLEAN_FEATURES = (
    "is_international",
    "is_forwarded",
    "is_weekend",
)

# Categorical values are converted into fixed-size hash buckets.
CATEGORICAL_FEATURES = (
    "called_country",
    "calling_carrier",
    "called_carrier",
)

HASH_BUCKETS = 32

# These fields must contain non-negative integer values.
INTEGER_FEATURES = (
    "duration_seconds",
    "start_hour",
    "day_of_week",
    "calls_last_5m",
    "calls_last_1h",
    "calls_last_24h",
    "international_calls_last_24h",
    "distinct_destinations_last_24h",
    "forwarded_calls_last_24h",
)

# These fields must contain non-negative numeric values.
NON_NEGATIVE_FEATURES = NUMERIC_FEATURES

# Generate the complete, stable output schema.
HASH_FEATURE_NAMES = tuple(
    f"{feature}_hash_{bucket:02d}"
    for feature in CATEGORICAL_FEATURES
    for bucket in range(HASH_BUCKETS)
)

FEATURE_NAMES = (
    NUMERIC_FEATURES
    + BOOLEAN_FEATURES
    + HASH_FEATURE_NAMES
)

EXPECTED_INPUT_FEATURES = frozenset(
    NUMERIC_FEATURES
    + BOOLEAN_FEATURES
    + CATEGORICAL_FEATURES
)


class FeaturePreprocessor:
    """
    Validate and transform extracted CDR features into numeric features.

    The output schema is fixed and deterministic.

    Categorical features use feature hashing, so previously unseen
    category values can be processed without fitting a new encoder.

    The preprocessor never accepts fraud labels or personal identifiers.
    """

    feature_names = FEATURE_NAMES
    feature_count = len(FEATURE_NAMES)

    @staticmethod
    def _validate_input(
        features: Mapping[str, object],
    ) -> None:
        """Validate the input mapping and its exact feature schema."""

        if not isinstance(features, Mapping):
            raise TypeError("features must be a mapping.")

        actual_features = set(features.keys())

        missing_features = (
            EXPECTED_INPUT_FEATURES - actual_features
        )

        unexpected_features = (
            actual_features - EXPECTED_INPUT_FEATURES
        )

        if missing_features or unexpected_features:
            errors = []

            if missing_features:
                errors.append(
                    f"Missing features: {sorted(missing_features)}"
                )

            if unexpected_features:
                errors.append(
                    f"Unexpected features: {sorted(unexpected_features)}"
                )

            raise ValueError("; ".join(errors))

    @staticmethod
    def _validate_numeric_feature(
        name: str,
        value: object,
    ) -> float:
        """Validate a numeric feature and convert it to float."""

        if not isinstance(value, Real) or isinstance(value, bool):
            raise TypeError(
                f"{name} must be a numeric value."
            )

        numeric_value = float(value)

        if not math.isfinite(numeric_value):
            raise ValueError(
                f"{name} must be finite."
            )

        if name in NON_NEGATIVE_FEATURES and numeric_value < 0:
            raise ValueError(
                f"{name} cannot be negative."
            )

        if name in INTEGER_FEATURES:
            if not isinstance(value, Integral):
                raise TypeError(
                    f"{name} must be an integer."
                )

        if name == "start_hour" and not 0 <= numeric_value <= 23:
            raise ValueError(
                "start_hour must be between 0 and 23."
            )

        if name == "day_of_week" and not 0 <= numeric_value <= 6:
            raise ValueError(
                "day_of_week must be between 0 and 6."
            )

        return numeric_value

    @staticmethod
    def _validate_boolean_feature(
        name: str,
        value: object,
    ) -> float:
        """Convert a strictly validated boolean into 0.0 or 1.0."""

        if not isinstance(value, bool):
            raise TypeError(
                f"{name} must be a boolean."
            )

        return 1.0 if value else 0.0

    @staticmethod
    def _normalize_category(
        name: str,
        value: object,
    ) -> str:
        """Validate and normalize a categorical value."""

        if not isinstance(value, str):
            raise TypeError(
                f"{name} must be a string."
            )

        normalized = value.strip().casefold()

        if not normalized:
            raise ValueError(
                f"{name} cannot be empty."
            )

        return normalized

    @staticmethod
    def _hash_category(
        feature_name: str,
        category: str,
    ) -> int:
        """
        Map a category to a deterministic bucket.

        The feature name is included to keep different categorical
        fields in separate hashing namespaces.
        """

        hash_input = (
            f"{feature_name}\0{category}"
        ).encode("utf-8")

        digest = hashlib.blake2b(
            hash_input,
            digest_size=8,
            person=b"cdr-preprocess",
        ).digest()

        return int.from_bytes(
            digest,
            byteorder="big",
        ) % HASH_BUCKETS

    def transform(
        self,
        features: Mapping[str, object],
    ) -> dict[str, float]:
        """
        Validate and transform one combined feature dictionary.

        Expected input:
            11 per-call features from extract_call_features()
            7 historical features from CallerHistoryAggregator

        Returns:
            A dictionary containing exactly 111 numeric features.
        """

        self._validate_input(features)

        transformed: dict[str, float] = {}

        # 1. Validate and convert numeric features.
        for name in NUMERIC_FEATURES:
            transformed[name] = self._validate_numeric_feature(
                name,
                features[name],
            )

        # 2. Convert boolean features to numeric values.
        for name in BOOLEAN_FEATURES:
            transformed[name] = self._validate_boolean_feature(
                name,
                features[name],
            )

        # 3. Convert categorical features into fixed-size hash vectors.
        for name in CATEGORICAL_FEATURES:
            category = self._normalize_category(
                name,
                features[name],
            )

            selected_bucket = self._hash_category(
                name,
                category,
            )

            for bucket in range(HASH_BUCKETS):
                feature_name = (
                    f"{name}_hash_{bucket:02d}"
                )

                transformed[feature_name] = (
                    1.0 if bucket == selected_bucket else 0.0
                )

        return transformed
