
from dataclasses import dataclass

from telecom_fraud.features.aggregations import CallerHistoryAggregator
from telecom_fraud.features.feature_engineering import extract_call_features
from telecom_fraud.features.preprocessing import FeaturePreprocessor
from telecom_fraud.schema import CDRRecord
from telecom_fraud.selection.online_feature_selector import (
    OnlineFeatureSelector,
)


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
    Coordinate CDR feature extraction, feature selection,
    historical aggregation, and numeric preprocessing.

    Correct streaming sequence:

        1. prepared = pipeline.prepare_record(record)
        2. selected = pipeline.select_features(prepared)
        3. prediction = model.predict_one(selected)
        4. Evaluate the prediction before learning from the label.
        5. pipeline.update_feature_selector(prepared)
        6. model.learn_one(selected, prepared.label)
        7. pipeline.update_history(record)

    Feature selection uses previous observations when selecting features.
    The current label is only used when update_feature_selector() is called.
    """

    def __init__(
        self,
        timezone: str | None = None,
        feature_selector: OnlineFeatureSelector | None = None,
    ) -> None:
        self.timezone = timezone

        self.history_aggregator = CallerHistoryAggregator()
        self.preprocessor = FeaturePreprocessor()
        self.feature_selector = (
            feature_selector
            if feature_selector is not None
            else OnlineFeatureSelector()
        )

        if not isinstance(
            self.feature_selector,
            OnlineFeatureSelector,
        ):
            raise TypeError(
                "feature_selector must be an OnlineFeatureSelector instance."
            )

    def prepare_record(
        self,
        record: CDRRecord,
    ) -> PreparedCDR:
        """
        Extract and preprocess one CDR without updating history
        or feature-selection statistics.

        The current CDR is excluded from its own historical features.
        """

        if not isinstance(record, CDRRecord):
            raise TypeError(
                "record must be a CDRRecord instance."
            )

        call_features = extract_call_features(
            record,
            timezone=self.timezone,
        )

        historical_features = (
            self.history_aggregator.get_features(record)
        )

        combined_features = {
            **call_features,
            **historical_features,
        }

        processed_features = self.preprocessor.transform(
            combined_features
        )

        return PreparedCDR(
            features=processed_features,
            label=record.get_label(),
        )

    def select_features(
        self,
        prepared: PreparedCDR,
    ) -> dict[str, float]:
        """
        Select model features using previously learned statistics.

        This method does not update the selector and does not use
        the current record's label.
        """

        if not isinstance(prepared, PreparedCDR):
            raise TypeError(
                "prepared must be a PreparedCDR instance."
            )

        return self.feature_selector.select(
            prepared.features
        )

    def update_feature_selector(
        self,
        prepared: PreparedCDR,
    ) -> None:
        """
        Update feature-selection statistics after evaluating
        the current record's prediction.
        """

        if not isinstance(prepared, PreparedCDR):
            raise TypeError(
                "prepared must be a PreparedCDR instance."
            )

        self.feature_selector.learn(
            prepared.features,
            prepared.label,
        )

    def update_history(
        self,
        record: CDRRecord,
    ) -> None:
        """
        Add a record to caller history after preparing and evaluating it.

        Call this after extracting the current record's features.
        """

        if not isinstance(record, CDRRecord):
            raise TypeError(
                "record must be a CDRRecord instance."
            )

        self.history_aggregator.update(record)

    @property
    def active_caller_count(self) -> int:
        """Return the number of callers currently tracked."""

        return self.history_aggregator.active_caller_count
