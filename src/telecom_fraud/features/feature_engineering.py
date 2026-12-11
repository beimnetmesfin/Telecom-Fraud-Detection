
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from telecom_fraud.config import settings
from telecom_fraud.schema import CDRRecord


def extract_call_features(
    record: CDRRecord,
    timezone: str | None = None,
) -> dict[str, int | float | bool | str]:
    """
    Extract model input features from one CDR.

    The fraud label is never included in the returned features.
    """

    if not isinstance(record, CDRRecord):
        raise TypeError("record must be a CDRRecord instance.")

    selected_timezone = timezone or settings.timezone

    try:
        local_timezone = ZoneInfo(selected_timezone)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(
            f"Invalid timezone: {selected_timezone}"
        ) from exc

    local_start_time = record.START_TIME.astimezone(
        local_timezone
    )

    duration_seconds = record.DURATION

    fee_per_minute = (
        (record.CALL_FEE / duration_seconds) * 60
        if duration_seconds > 0
        else 0.0
    )

    return {
        "duration_seconds": duration_seconds,
        "call_fee": float(record.CALL_FEE),
        "fee_per_minute": round(fee_per_minute, 4),
        "is_international": (
            record.CALLING_COUNTRY != record.CALLED_COUNTRY
        ),
        "is_forwarded": record.CALL_FORWARD_INDICATOR,
        "start_hour": local_start_time.hour,
        "day_of_week": local_start_time.weekday(),
        "is_weekend": local_start_time.weekday() >= 5,
        "called_country": record.CALLED_COUNTRY,
        "calling_carrier": record.CALLING_CARRIER,
        "called_carrier": record.CALLED_CARRIER,
    }
