
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from telecom_fraud.schema import CDRRecord


RETENTION_WINDOW = timedelta(hours=24)
ONE_HOUR = timedelta(hours=1)
FIVE_MINUTES = timedelta(minutes=5)


@dataclass(frozen=True)
class _HistoricalCall:
    """Minimal information retained for one historical call."""

    timestamp: datetime
    duration: int
    destination: str
    is_international: bool
    is_forwarded: bool


@dataclass
class _CallerHistory:
    """Rolling historical state for one calling subscriber."""

    calls: deque[_HistoricalCall] = field(default_factory=deque)
    latest_timestamp: datetime | None = None


class CallerHistoryAggregator:
    """
    Maintain rolling caller-level features from previously observed CDRs.

    Correct streaming order:
        1. get_features(current_record)
        2. Make the prediction.
        3. update(current_record)

    The current record is never included in its own historical features.
    """

    def __init__(self) -> None:
        self._callers: dict[str, _CallerHistory] = {}

    @staticmethod
    def _validate_record(record: CDRRecord) -> None:
        if not isinstance(record, CDRRecord):
            raise TypeError("record must be a CDRRecord instance.")

    @staticmethod
    def _validate_timestamp_order(
        record: CDRRecord,
        history: _CallerHistory,
    ) -> None:
        if (
            history.latest_timestamp is not None
            and record.START_TIME < history.latest_timestamp
        ):
            raise ValueError(
                "CDR records must arrive in non-decreasing "
                "timestamp order for each caller."
            )

    @staticmethod
    def _prune_expired_calls(
        history: _CallerHistory,
        current_time: datetime,
    ) -> None:
        """Remove calls outside the rolling 24-hour retention window."""

        cutoff = current_time - RETENTION_WINDOW

        while (
            history.calls
            and history.calls[0].timestamp <= cutoff
        ):
            history.calls.popleft()

    def get_features(
        self,
        record: CDRRecord,
    ) -> dict[str, int | float]:
        """
        Calculate historical features before the current call is added.

        Calls exactly on a window boundary are excluded.

        Feature extraction does not modify or delete historical state.
        """

        self._validate_record(record)

        caller_id = record.CALLING_NBR
        current_time = record.START_TIME

        history = self._callers.get(caller_id)

        if history is None:
            return {
                "calls_last_5m": 0,
                "calls_last_1h": 0,
                "calls_last_24h": 0,
                "avg_duration_24h": 0.0,
                "international_calls_last_24h": 0,
                "distinct_destinations_last_24h": 0,
                "forwarded_calls_last_24h": 0,
            }

        self._validate_timestamp_order(record, history)

        cutoff_5m = current_time - FIVE_MINUTES
        cutoff_1h = current_time - ONE_HOUR
        cutoff_24h = current_time - RETENTION_WINDOW

        # Select valid historical calls without modifying stored history.
        active_calls = [
            call
            for call in history.calls
            if call.timestamp > cutoff_24h
        ]

        calls_last_5m = 0
        calls_last_1h = 0

        total_duration = 0
        international_calls = 0
        forwarded_calls = 0
        destinations: set[str] = set()

        for call in active_calls:
            if call.timestamp > cutoff_5m:
                calls_last_5m += 1

            if call.timestamp > cutoff_1h:
                calls_last_1h += 1

            total_duration += call.duration
            destinations.add(call.destination)

            if call.is_international:
                international_calls += 1

            if call.is_forwarded:
                forwarded_calls += 1

        calls_last_24h = len(active_calls)

        average_duration = (
            total_duration / calls_last_24h
            if calls_last_24h
            else 0.0
        )

        return {
            "calls_last_5m": calls_last_5m,
            "calls_last_1h": calls_last_1h,
            "calls_last_24h": calls_last_24h,
            "avg_duration_24h": round(average_duration, 4),
            "international_calls_last_24h": international_calls,
            "distinct_destinations_last_24h": len(destinations),
            "forwarded_calls_last_24h": forwarded_calls,
        }

    def update(self, record: CDRRecord) -> None:
        """
        Add a CDR to caller history after its prediction has been made.

        The fraud label is deliberately not read or retained.
        """

        self._validate_record(record)

        caller_id = record.CALLING_NBR

        history = self._callers.setdefault(
            caller_id,
            _CallerHistory(),
        )

        self._validate_timestamp_order(record, history)

        # Clean up expired history only when adding a new record.
        self._prune_expired_calls(history, record.START_TIME)

        history.calls.append(
            _HistoricalCall(
                timestamp=record.START_TIME,
                duration=record.DURATION,
                destination=record.CALLED_NBR,
                is_international=(
                    record.CALLING_COUNTRY != record.CALLED_COUNTRY
                ),
                is_forwarded=record.CALL_FORWARD_INDICATOR,
            )
        )

        history.latest_timestamp = record.START_TIME

    @property
    def active_caller_count(self) -> int:
        """Return the number of callers currently tracked."""

        return len(self._callers)
