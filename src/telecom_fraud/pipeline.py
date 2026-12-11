
from dataclasses import dataclass

from telecom_fraud.features.aggregations import CallerHistoryAggregator
from telecom_fraud.features.feature_engineering import extract_call_features
from telecom_fraud.features.preprocessing import FeaturePreprocessor
from telecom_fraud.schema import CDRRecord


@dataclass(frozen=True)
class PreparedCDR:
    """
    Prepared model input and its separate ground-truth label.

    The feature dictionary contains no fraud label or personal identifiers.
    """

    features: dict[str, float]
    label: bool


class FraudDetectionPipeline:
    """
    Coordinate CDR feature extraction, historical aggregation,
    and numeric preprocessing.

    Correct streaming sequence:

        1. prepared = pipeline.prepare_record(record)
        2. prediction = model.predict_one(prepared.features)
        3. model.learn_one(prepared.features, prepared.label)
        4. pipeline.update_history(record)

    In production, evaluate the prediction before learning from the label.
    """

    def __init__(
        self,
        timezone: str | None = None,
    ) -> None:
        self.timezone = timezone

        self.history_aggregator = CallerHistoryAggregator()
        self.preprocessor = FeaturePreprocessor()

    def prepare_record(
        self,
        record: CDRRecord,
    ) -> PreparedCDR:
        """
        Extract and preprocess one CDR without updating caller history.

        The current CDR is excluded from its own historical features.
        """

        if not isinstance(record, CDRRecord):
            raise TypeError(
                "record must be a CDRRecord instance."
            )

        # Extract features from the current CDR.
        call_features = extract_call_features(
            record,
            timezone=self.timezone,
        )

        # Extract features from previously observed CDRs only.
        historical_features = (
            self.history_aggregator.get_features(record)
        )

        # Combine both feature groups.
        combined_features = {
            **call_features,
            **historical_features,
        }

        # Convert all features into a fixed numeric representation.
        processed_features = self.preprocessor.transform(
            combined_features
        )

        # Keep the target separate from the model input.
        return PreparedCDR(
            features=processed_features,
            label=record.get_label(),
        )

    def update_history(
        self,
        record: CDRRecord,
    ) -> None:
        """
        Add a record to caller history after its prediction.

        Call this only after preparing and evaluating the current record.
        """

        self.history_aggregator.update(record)

    @property
    def active_caller_count(self) -> int:
        """Return the number of callers currently tracked."""

        return self.history_aggregator.active_caller_count
