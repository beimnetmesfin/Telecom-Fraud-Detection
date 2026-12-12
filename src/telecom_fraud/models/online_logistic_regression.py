
import math
from collections.abc import Mapping
from numbers import Real

from river import linear_model, optim, preprocessing


class OnlineLogisticRegression:
    """
    Incremental binary fraud classifier using online logistic regression.

    Features are standardized incrementally before classification.

    The model accepts changing feature subsets, allowing it to work
    with the OnlineFeatureSelector.

    Expected workflow:

        probability = model.predict_proba_one(features)
        prediction = model.predict_one(features)

        # Evaluate prediction before learning from the current label.

        model.learn_one(features, label)
    """

    def __init__(
        self,
        threshold: float = 0.5,
        learning_rate: float = 0.01,
        l2: float = 0.0,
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
            isinstance(learning_rate, bool)
            or not isinstance(learning_rate, Real)
            or not math.isfinite(float(learning_rate))
            or learning_rate <= 0
        ):
            raise ValueError(
                "learning_rate must be a finite positive number."
            )

        if (
            isinstance(l2, bool)
            or not isinstance(l2, Real)
            or not math.isfinite(float(l2))
            or l2 < 0
        ):
            raise ValueError(
                "l2 must be a finite non-negative number."
            )

        self.threshold = float(threshold)
        self.learning_rate = float(learning_rate)
        self.l2 = float(l2)

        self.model = (
            preprocessing.StandardScaler()
            | linear_model.LogisticRegression(
                optimizer=optim.SGD(lr=self.learning_rate),
                l2=self.l2,
            )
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
        """
        Return the predicted probability of fraud.

        Before the classifier has enough information to return class
        probabilities, use 0.5 as the neutral initial probability.
        """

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
                "The classifier returned an invalid fraud probability."
            )

        probability = float(probability)

        if (
            not math.isfinite(probability)
            or not 0.0 <= probability <= 1.0
        ):
            raise RuntimeError(
                "The classifier returned a probability outside [0, 1]."
            )

        return probability

    def predict_one(
        self,
        features: Mapping[str, object],
    ) -> bool:
        """Return a boolean fraud prediction using the configured threshold."""

        probability = self.predict_proba_one(features)

        return probability >= self.threshold

    def learn_one(
        self,
        features: Mapping[str, object],
        label: bool,
    ) -> None:
        """Update the model with one labeled observation."""

        validated = self._validate_features(features)
        validated_label = self._validate_label(label)

        self.model.learn_one(validated, validated_label)

        self._observation_count += 1

    @property
    def observation_count(self) -> int:
        """Number of observations used to train the classifier."""

        return self._observation_count
