
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
import math
import re
from typing import Any


@dataclass(frozen=True)
class CDRRecord:
    """Validated voice Call Detail Record."""

    CDR_ID: str
    RE_ID: str

    CALLING_NBR: str
    CALLED_NBR: str

    CALLING_IMEI: str
    CALLING_IMSI: str

    START_TIME: datetime
    END_TIME: datetime

    DURATION: int
    CALL_FEE: float

    CALLING_COUNTRY: str
    CALLED_COUNTRY: str

    CALLING_CARRIER: str
    CALLED_CARRIER: str

    CELL_A: str
    CELL_B: str

    CALL_TYPE: str

    CALL_FORWARD_INDICATOR: bool
    REDIRECT_NUMBER: str | None

    CALLING_SUB_ID: str
    BILLING_CYCLE_ID: str

    CALLING_TRUNK_ID: str
    CALLED_TRUNK_ID: str

    IS_FRAUD: bool

    def __post_init__(self) -> None:
        """Validate the record immediately after creation."""

        string_fields = (
            "CDR_ID",
            "RE_ID",
            "CALLING_NBR",
            "CALLED_NBR",
            "CALLING_IMEI",
            "CALLING_IMSI",
            "CALLING_CARRIER",
            "CALLED_CARRIER",
            "CELL_A",
            "CELL_B",
            "CALL_TYPE",
            "CALLING_SUB_ID",
            "BILLING_CYCLE_ID",
            "CALLING_TRUNK_ID",
            "CALLED_TRUNK_ID",
        )

        for field_name in string_fields:
            value = getattr(self, field_name)

            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{field_name} must be a non-empty string."
                )

        if not isinstance(self.DURATION, int) or isinstance(
            self.DURATION, bool
        ):
            raise TypeError("DURATION must be an integer.")

        if self.DURATION < 0:
            raise ValueError("DURATION cannot be negative.")

        if (
            not isinstance(self.CALL_FEE, (int, float))
            or isinstance(self.CALL_FEE, bool)
            or not math.isfinite(self.CALL_FEE)
            or self.CALL_FEE < 0
        ):
            raise ValueError(
                "CALL_FEE must be a finite, non-negative number."
            )

        if not isinstance(self.CALL_FORWARD_INDICATOR, bool):
            raise TypeError(
                "CALL_FORWARD_INDICATOR must be a boolean."
            )

        if not isinstance(self.IS_FRAUD, bool):
            raise TypeError("IS_FRAUD must be a boolean.")

        if not isinstance(self.START_TIME, datetime):
            raise TypeError("START_TIME must be a datetime.")

        if not isinstance(self.END_TIME, datetime):
            raise TypeError("END_TIME must be a datetime.")

        for field_name in ("START_TIME", "END_TIME"):
            timestamp = getattr(self, field_name)

            if (
                timestamp.tzinfo is None
                or timestamp.utcoffset() != timedelta(0)
            ):
                raise ValueError(
                    f"{field_name} must be timezone-aware UTC."
                )

        expected_end = self.START_TIME + timedelta(
            seconds=self.DURATION
        )

        if self.END_TIME != expected_end:
            raise ValueError(
                "END_TIME must equal START_TIME plus DURATION."
            )

        country_pattern = re.compile(r"^[A-Z]{2}$")

        for field_name in ("CALLING_COUNTRY", "CALLED_COUNTRY"):
            country = getattr(self, field_name)

            if not country_pattern.fullmatch(country):
                raise ValueError(
                    f"{field_name} must be a two-letter "
                    "uppercase country code."
                )

        if self.CALL_TYPE != "VOICE":
            raise ValueError(
                "This initial CDR schema supports VOICE records only."
            )

        if self.CALL_FORWARD_INDICATOR:
            if not self.REDIRECT_NUMBER:
                raise ValueError(
                    "A forwarded call requires REDIRECT_NUMBER."
                )
        elif self.REDIRECT_NUMBER is not None:
            raise ValueError(
                "REDIRECT_NUMBER must be None when forwarding "
                "is not indicated."
            )

    def to_dict(self) -> dict[str, Any]:
        """Return all record fields, including the simulation label."""

        return asdict(self)

    def to_features(self) -> dict[str, Any]:
        """Return model input fields without the fraud target."""

        features = self.to_dict()
        features.pop("IS_FRAUD")

        return features

    def get_label(self) -> bool:
        """Return the simulation ground-truth label."""

        return self.IS_FRAUD
