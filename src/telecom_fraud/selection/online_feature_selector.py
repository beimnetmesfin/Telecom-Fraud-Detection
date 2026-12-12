
import math
from collections.abc import Mapping
from numbers import Real

from telecom_fraud.features.preprocessing import FEATURE_NAMES


class OnlineFeatureSelector:
    """
    Incremental correlation-based feature selector.

    Learns feature relevance and redundancy from previously observed,
    labeled records without retaining individual observations.

    Correct usage:

        selected = selector.select(features)

        # Predict and evaluate using selected features.

        selector.learn(features, label)

    The current record's label must never be used before prediction.
    """

    def __init__(
        self,
        warmup_observations: int = 100,
        max_features: int = 30,
        min_relevance: float = 0.01,
        max_redundancy: float = 0.95,
    ) -> None:

        if (
            isinstance(warmup_observations, bool)
            or not isinstance(warmup_observations, int)
            or warmup_observations < 2
        ):
            raise ValueError(
                "warmup_observations must be an integer >= 2."
            )

        if (
            isinstance(max_features, bool)
            or not isinstance(max_features, int)
            or max_features < 1
        ):
            raise ValueError(
                "max_features must be an integer >= 1."
            )

        if max_features > len(FEATURE_NAMES):
            raise ValueError(
                "max_features cannot exceed the feature count."
            )

        if (
            isinstance(min_relevance, bool)
            or not isinstance(min_relevance, Real)
            or not math.isfinite(float(min_relevance))
            or not 0 <= min_relevance <= 1
        ):
            raise ValueError(
                "min_relevance must be between 0 and 1."
            )

        if (
            isinstance(max_redundancy, bool)
            or not isinstance(max_redundancy, Real)
            or not math.isfinite(float(max_redundancy))
            or not 0 <= max_redundancy <= 1
        ):
            raise ValueError(
                "max_redundancy must be between 0 and 1."
            )

        self.warmup_observations = warmup_observations
        self.max_features = max_features
        self.min_relevance = float(min_relevance)
        self.max_redundancy = float(max_redundancy)

        self.feature_names = FEATURE_NAMES
        self.feature_count = len(FEATURE_NAMES)

        # Running statistics.
        self._count = 0
        self._means = [0.0] * self.feature_count
        self._target_mean = 0.0

        # Sum of squared deviations.
        self._feature_m2 = [0.0] * self.feature_count
        self._target_m2 = 0.0

        # Feature-to-target co-moments.
        self._target_covariances = [
            0.0
        ] * self.feature_count

        # Feature-to-feature co-moments.
        self._feature_covariances = [
            [0.0] * self.feature_count
            for _ in range(self.feature_count)
        ]

        self._selected_feature_names: tuple[str, ...] = (
            self.feature_names
        )

    def _validate_features(
        self,
        features: Mapping[str, object],
    ) -> list[float]:
        """Validate the complete feature schema and values."""

        if not isinstance(features, Mapping):
            raise TypeError("features must be a mapping.")

        actual_names = set(features.keys())
        expected_names = set(self.feature_names)

        missing = expected_names - actual_names
        unexpected = actual_names - expected_names

        if missing or unexpected:
            errors = []

            if missing:
                errors.append(
                    f"Missing features: {sorted(missing)}"
                )

            if unexpected:
                errors.append(
                    f"Unexpected features: {sorted(unexpected)}"
                )

            raise ValueError("; ".join(errors))

        values = []

        for name in self.feature_names:
            value = features[name]

            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
            ):
                raise TypeError(
                    f"{name} must be a numeric value."
                )

            numeric_value = float(value)

            if not math.isfinite(numeric_value):
                raise ValueError(
                    f"{name} must be finite."
                )

            values.append(numeric_value)

        return values

    @staticmethod
    def _validate_label(label: object) -> bool:
        """Require a strictly boolean fraud label."""

        if not isinstance(label, bool):
            raise TypeError("label must be a boolean.")

        return label

    def select(
        self,
        features: Mapping[str, object],
    ) -> dict[str, float]:
        """
        Select features using previously learned statistics.

        During warm-up, all features are returned.

        If no feature meets the relevance threshold, all features
        are retained as a safe fallback.
        """

        values = self._validate_features(features)

        if self._count < self.warmup_observations:
            return dict(zip(self.feature_names, values))

        selected_names = self._select_feature_names()

        return {
            name: values[index]
            for index, name in enumerate(self.feature_names)
            if name in selected_names
        }

    def _select_feature_names(self) -> tuple[str, ...]:
        """Rank relevant features and remove redundant features."""

        if self._count < 2 or self._target_m2 <= 0:
            return self.feature_names

        relevance = []

        for index, name in enumerate(self.feature_names):
            feature_variance = self._feature_m2[index]

            if feature_variance <= 0:
                correlation = 0.0
            else:
                correlation = (
                    self._target_covariances[index]
                    / math.sqrt(
                        feature_variance * self._target_m2
                    )
                )

            correlation = max(-1.0, min(1.0, correlation))

            relevance.append((name, index, abs(correlation)))

        # Strongest target associations first.
        relevance.sort(
            key=lambda item: (-item[2], item[0])
        )

        candidates = [
            item
            for item in relevance
            if item[2] >= self.min_relevance
        ]

        # Avoid returning an empty feature dictionary.
        # If nothing meets the threshold, preserve all features.
        if not candidates:
            return self.feature_names

        selected = []

        for name, index, score in candidates:

            if len(selected) >= self.max_features:
                break

            redundant = False

            for _, selected_index, _ in selected:
                covariance = (
                    self._feature_covariances[index][selected_index]
                )

                variance_product = (
                    self._feature_m2[index]
                    * self._feature_m2[selected_index]
                )

                if variance_product <= 0:
                    continue

                correlation = covariance / math.sqrt(
                    variance_product
                )

                correlation = max(
                    -1.0,
                    min(1.0, correlation),
                )

                if abs(correlation) > self.max_redundancy:
                    redundant = True
                    break

            if not redundant:
                selected.append((name, index, score))

        # Keep the original feature schema order in the output.
        selected_names = {
            name for name, _, _ in selected
        }

        return tuple(
            name
            for name in self.feature_names
            if name in selected_names
        )

    def learn(
        self,
        features: Mapping[str, object],
        label: bool,
    ) -> None:
        """
        Update running statistics with one evaluated observation.

        Call this only after predicting and evaluating the current CDR.
        """

        values = self._validate_features(features)
        target = self._validate_label(label)

        target_value = 1.0 if target else 0.0

        old_count = self._count
        new_count = old_count + 1

        delta = [
            value - mean
            for value, mean in zip(values, self._means)
        ]

        target_delta = target_value - self._target_mean

        new_means = [
            mean + difference / new_count
            for mean, difference in zip(self._means, delta)
        ]

        new_target_mean = (
            self._target_mean
            + target_delta / new_count
        )

        # Update feature variances and target covariances.
        for index in range(self.feature_count):
            self._feature_m2[index] += (
                delta[index]
                * (values[index] - new_means[index])
            )

            self._target_covariances[index] += (
                delta[index]
                * (target_value - new_target_mean)
            )

        # Update pairwise feature co-moments.
        for i in range(self.feature_count):
            for j in range(i, self.feature_count):
                self._feature_covariances[i][j] += (
                    delta[i]
                    * (values[j] - new_means[j])
                )

                if i != j:
                    self._feature_covariances[j][i] = (
                        self._feature_covariances[i][j]
                    )

        # Update target variance.
        self._target_m2 += (
            target_delta
            * (target_value - new_target_mean)
        )

        self._means = new_means
        self._target_mean = new_target_mean
        self._count = new_count

        if self.is_warmed_up:
            self._selected_feature_names = (
                self._select_feature_names()
            )

    @property
    def observation_count(self) -> int:
        """Number of labeled observations processed."""

        return self._count

    @property
    def is_warmed_up(self) -> bool:
        """Whether the configured warm-up period has completed."""

        return self._count >= self.warmup_observations

    @property
    def selected_feature_names(self) -> tuple[str, ...]:
        """Names of the most recently calculated selected features."""

        if not self.is_warmed_up:
            return self.feature_names

        return self._selected_feature_names

    @property
    def selected_feature_count(self) -> int:
        """Number of currently selected features."""

        return len(self.selected_feature_names)
