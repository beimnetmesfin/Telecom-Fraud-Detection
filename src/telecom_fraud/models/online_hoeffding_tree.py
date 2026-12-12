
import math
from collections.abc import Mapping
from numbers import Real

from river import tree


class OnlineHoeffdingTree:
    """
    Incremental fraud classifier using a Hoeffding Adaptive Tree.

    Unlike logistic regression, this model does not require feature
    standardization.

    Correct workflow:

        probability = model.predict_proba_one(features)
        prediction = model.predict_one(features)

        # Evaluate before learning from the current label.

        model.learn_one(features, label)
    """

    def __init__(
        self,
        threshold: float = 0.5,
        grace_period: int = 200,
        max_depth: int | None = None,
        seed: int = 42,
    ) -> None:

        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, Real)
            or not math.isfinite(float(threshold))
            or not 0 <= threshold <= 1
        ):
            raise ValueError(
                "threshold must be a finite number between 0 and 1."
            )

        if (
            isinstance(grace_period, bool)
            or not isinstance(grace_period, int)
            or grace_period < 1
        ):
            raise ValueError(
                "grace_period must be a positive integer."
            )

        if max_depth is not None and (
            isinstance(max_depth, bool)
            or not isinstance(max_depth, int)
            or max_depth < 1
        ):
            raise ValueError(
                "max_depth must be None or a positive integer."
            )

        if (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or seed < 0
        ):
            raise ValueError(
                "seed must be a non-negative integer."
            )

        self.threshold = float(threshold)
        self.grace_period = grace_period
        self.max_depth = max_depth
        self.seed = seed

        self.model = tree.HoeffdingAdaptiveTreeClassifier(
            grace_period=self.grace_period,
            max_depth=self.max_depth,
            seed=self.seed,
        )

        self._observation_count = 0

    @staticmethod
    def _validate_features(
        features: Mapping[str, object],
    ) -> dict[str, float]:
        """Validate a non-empty numeric feature mapping."""

        if not isinstance(features, Mapping):
            raise TypeError("features must be a mapping.")

        if not features:
            raise ValueError("features cannot be empty.")

        validated: dict[str, float] = {}

        for name, value in features.items():

            if not isinstance(name, str) or not name.strip():
                raise TypeError(
                    "Feature names must be non-empty strings."
                )

            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(
                    f"{name} must be a numeric value."
                )

            numeric_value = float(value)

            if not math.isfinite(numeric_value):
                raise ValueError(
                    f"{name} must be finite."
                )

            validated[name] = numeric_value

        return validated

    @staticmethod
    def _validate_label(label: object) -> bool:
        """Require a strictly boolean fraud label."""

        if not isinstance(label, bool):
            raise TypeError("label must be a boolean.")

        return label

    def predict_proba_one(
        self,
        features: Mapping[str, object],
    ) -> float:
        """Return the predicted probability of fraud."""

        validated = self._validate_features(features)

        probabilities = self.model.predict_proba_one(validated)

        if not probabilities:
            return 0.5

        probability = probabilities.get(True, 0.0)

        if (
            isinstance(probability, bool)
            or not isinstance(probability, Real)
        ):
            raise RuntimeError(
                "The tree returned an invalid fraud probability."
            )

        probability = float(probability)

        if (
            not math.isfinite(probability)
            or not 0.0 <= probability <= 1.0
        ):
            raise RuntimeError(
                "The tree returned a probability outside [0, 1]."
            )

        return probability

    def predict_one(
        self,
        features: Mapping[str, object],
    ) -> bool:
        """Return a boolean prediction using the configured threshold."""

        probability = self.predict_proba_one(features)

        return probability >= self.threshold

    def learn_one(
        self,
        features: Mapping[str, object],
        label: bool,
    ) -> None:
        """Update the tree with one labeled observation."""

        validated = self._validate_features(features)
        validated_label = self._validate_label(label)

        self.model.learn_one(validated, validated_label)

        self._observation_count += 1

    @property
    def observation_count(self) -> int:
        """Number of observations used to train the tree."""

        return self._observation_count
