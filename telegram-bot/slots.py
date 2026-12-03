"""
Finding free appointment times.

Plain code: no AI, no database, no Telegram. The model never decides which
times are free, it only asks this code and presents the answer. That makes
the rules easy to test, and impossible for the model to bend.
"""

from datetime import date, datetime, timedelta

from clinic import DAYS, Clinic

Span = tuple[datetime, datetime]


def day_slots(clinic: Clinic, day: date, duration_min: int, busy: list[Span], now: datetime) -> list[datetime]:
    """Start times on `day` where an appointment of `duration_min` minutes fits:
    inside opening hours, outside breaks and busy times, with enough notice,
    and not too far ahead."""
    rules = clinic.booking
    hours = clinic.hours[DAYS[day.weekday()]]
    last_bookable_day = now.astimezone(clinic.timezone).date() + timedelta(days=rules.days_ahead)
    if hours is None or day > last_bookable_day:
        return []

    def at(t):  # a time on this day, in the clinic's time zone
        return datetime.combine(day, t, tzinfo=clinic.timezone)

    blocked = list(busy) + [(at(start), at(end)) for start, end in rules.breaks]
    earliest = now + timedelta(hours=rules.min_notice_hours)
    length = timedelta(minutes=duration_min)
    step = timedelta(minutes=rules.slot_step_min)

    free = []
    start, closes = at(hours[0]), at(hours[1])
    while start + length <= closes:
        end = start + length
        overlaps = any(start < busy_end and end > busy_start for busy_start, busy_end in blocked)
        if start >= earliest and not overlaps:
            free.append(start)
        start += step
    return free


def bookable_days(clinic: Clinic, now: datetime) -> list[date]:
    """Today and every day up to the booking limit."""
    today = now.astimezone(clinic.timezone).date()
    return [today + timedelta(days=n) for n in range(clinic.booking.days_ahead + 1)]
