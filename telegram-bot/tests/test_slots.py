"""slots.py: the rules for which start times are free."""

from datetime import date, timedelta

from helpers import MONDAY, NOW, at
from slots import bookable_days, day_slots


def times(slots):
    return [f"{s:%H:%M}" for s in slots]


def test_slots_follow_opening_hours_and_the_grid(clinic):
    hour_long = times(day_slots(clinic, MONDAY, 60, [], NOW))
    assert hour_long[0] == "09:00"
    assert hour_long[-1] == "18:00"  # the last one ends exactly at closing time
    assert all(t.endswith((":00", ":30")) for t in hour_long)  # 30-minute grid


def test_nothing_overlaps_the_lunch_break(clinic):
    hour_long = times(day_slots(clinic, MONDAY, 60, [], NOW))
    assert "12:00" in hour_long  # 12:00-13:00 ends just as the break starts
    assert not {"12:30", "13:00", "13:30"} & set(hour_long)
    assert "14:00" in hour_long


def test_saturday_long_service_fits_around_the_break(clinic):
    saturday = date(2026, 12, 12)  # open 10:00-15:00
    assert times(day_slots(clinic, saturday, 90, [], NOW)) == ["10:00", "10:30", "11:00", "11:30"]


def test_bookings_need_notice(clinic):
    assert times(day_slots(clinic, MONDAY, 30, [], at("2026-12-07 10:10")))[0] == "12:30"  # 2 hours ahead


def test_busy_times_are_skipped(clinic):
    busy = [(at("2026-12-07 09:30"), at("2026-12-07 10:30"))]
    hour_long = times(day_slots(clinic, MONDAY, 60, busy, NOW))
    assert not {"09:00", "09:30", "10:00"} & set(hour_long)
    assert "10:30" in hour_long


def test_closed_days_and_the_booking_horizon(clinic):
    assert day_slots(clinic, date(2026, 12, 13), 30, [], NOW) == []  # Sunday
    assert day_slots(clinic, MONDAY + timedelta(days=14), 30, [], NOW) != []  # 14 days ahead is fine
    assert day_slots(clinic, MONDAY + timedelta(days=15), 30, [], NOW) == []  # 15 is too far


def test_bookable_days(clinic):
    days = bookable_days(clinic, NOW)
    assert days[0] == MONDAY and len(days) == 15  # today plus 14 days
