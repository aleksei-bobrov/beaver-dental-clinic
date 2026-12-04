"""Small helpers shared by the tests."""

from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

# A frozen copy of clinic.yaml, so the tests don't change when you edit yours
EXAMPLE_CLINIC = Path(__file__).with_name("example_clinic.yaml")
HELSINKI = ZoneInfo("Europe/Helsinki")  # the example clinic's time zone


def at(text: str) -> datetime:
    """A time at the clinic, e.g. at("2026-12-07 10:00")."""
    return datetime.strptime(text, "%Y-%m-%d %H:%M").replace(tzinfo=HELSINKI)


MONDAY = date(2026, 12, 7)  # open 09:00-19:00, with a lunch break 13:00-14:00
NOW = at("2026-12-07 07:00")  # Monday morning, before opening
