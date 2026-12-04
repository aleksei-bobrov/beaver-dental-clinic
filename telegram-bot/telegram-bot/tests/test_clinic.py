"""clinic.py: loading clinic.yaml, opening hours, prices, and catching mistakes in the file."""

from datetime import datetime, time, timezone

import pytest

from clinic import BookingRules, load_clinic
from helpers import EXAMPLE_CLINIC, at

EXAMPLE = EXAMPLE_CLINIC.read_text(encoding="utf-8")


def write(tmp_path, text):
    path = tmp_path / "clinic.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_loads_the_example(clinic):
    assert clinic.name == "Beaver Dental Clinic"
    assert [s.name for s in clinic.services] == ["Consultation", "Professional cleaning", "Filling", "Teeth whitening"]
    assert clinic.hours["sun"] is None
    assert str(clinic.timezone) == "Europe/Helsinki"
    assert clinic.demo is True
    assert clinic.booking == BookingRules(
        slot_step_min=30, min_notice_hours=2, days_ahead=14, breaks=((time(13), time(14)),),
        change_notice_hours=2, reminder_hours=24,
    )


@pytest.mark.parametrize("moment, is_open", [
    ("2026-11-30 10:00", True),   # Monday
    ("2026-11-30 08:59", False),  # before opening
    ("2026-11-30 19:00", False),  # closing time itself is closed
    ("2026-12-05 14:59", True),   # Saturday
    ("2026-12-05 15:00", False),
    ("2026-12-06 12:00", False),  # Sunday: closed all day
])
def test_is_open(clinic, moment, is_open):
    assert clinic.is_open(at(moment)) is is_open


def test_is_open_works_with_any_time_zone(clinic):
    # Helsinki is UTC+2 in winter: 06:30 UTC is 08:30 there (closed), 07:30 UTC is 09:30 (open)
    assert clinic.is_open(datetime(2026, 11, 30, 6, 30, tzinfo=timezone.utc)) is False
    assert clinic.is_open(datetime(2026, 11, 30, 7, 30, tzinfo=timezone.utc)) is True


def test_prices(clinic):
    assert "• Consultation: $30 (30 min)" in clinic.prices_text()
    assert "• Teeth whitening: $250 (90 min)" in clinic.prices_text()
    assert clinic.format_price(1500) == "$1,500"
    assert clinic.format_price(30.5) == "$30.50"


def test_hours_text_marks_today_and_whether_open(clinic):
    monday = clinic.hours_text(at("2026-11-30 10:00"))
    assert "Monday: 09:00–19:00  ← today" in monday and "Sunday: closed" in monday
    assert monday.endswith("🟢 Open now")
    sunday = clinic.hours_text(at("2026-12-06 12:00"))
    assert "Sunday: closed  ← today" in sunday and sunday.endswith("🔴 Closed now")


def test_find_service(clinic):
    assert clinic.find_service("Consultation").name == "Consultation"
    assert clinic.find_service("CONSULTATION").name == "Consultation"  # any letter case
    assert clinic.find_service("cleaning").name == "Professional cleaning"  # part of the name
    assert clinic.find_service("ing") is None  # matches three services: too vague
    assert clinic.find_service("crown") is None
    assert clinic.find_service("") is None


def test_booking_rules_have_defaults(tmp_path):
    without_rules = EXAMPLE.split("# Rules for online booking")[0] + (
        "services:\n  - name: Checkup\n    price: 10\n    duration_min: 30\n"
    )
    clinic = load_clinic(write(tmp_path, without_rules))
    assert clinic.booking == BookingRules() and clinic.booking.reminder_hours == 24


def test_demo_is_off_unless_switched_on(tmp_path):
    assert load_clinic(write(tmp_path, EXAMPLE.replace("demo: true", ""))).demo is False


@pytest.mark.parametrize("change, error", [
    (('mon: "09:00-19:00"', 'mon: "9-18"'), "hours.mon should look like"),
    (('mon: "09:00-19:00"', 'mon: "19:00-09:00"'), "closes before it opens"),
    (('sat: "10:00-15:00"', "sat: 10:00"), "hours.sat should look like"),  # unquoted: YAML reads a number
    (("timezone: Europe/Helsinki", "timezone: Mars/Base"), "unknown timezone"),
    (('phone: "+1 555 0100"', ""), "'phone' is missing"),
    (("slot_step_min: 30", "slot_step_min: 0"), "slot_step_min must be positive"),
    (('breaks: ["13:00-14:00"]', 'breaks: ["lunch"]'), "booking.breaks should look like"),
    (("reminder_hours: 24", "reminder_hours: -1"), "can't be negative"),
])
def test_mistakes_in_the_file_are_explained(tmp_path, change, error):
    old, new = change
    assert old in EXAMPLE
    with pytest.raises(ValueError, match=error):
        load_clinic(write(tmp_path, EXAMPLE.replace(old, new)))
