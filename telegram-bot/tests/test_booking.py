"""booking.py: the BookingDesk. The agent's tools prepare an offer, and only the
patient's button tap (confirm) changes the database."""

import dataclasses
import logging
from datetime import timedelta

import pytest

from booking import BOOK, CANCEL, MOVE, BookingDesk, BookingError
from helpers import NOW, at
from storage import SlotTaken


def book(desk, patient, start, service="Consultation", minutes=30):
    """An appointment that already exists, booked straight into the database."""
    return desk.appointments.book(patient, f"P{patient}", service, at(start), at(start) + timedelta(minutes=minutes))


def confirm(desk, patient):
    return desk.confirm(patient, desk.pending(patient).id)


# --- Finding times -------------------------------------------------------------------

def test_free_times(desk):
    result = desk.free_times("cleaning")
    assert result["service"] == "Professional cleaning" and result["duration_minutes"] == 60
    assert [day["date"] for day in result["free"]] == ["2026-12-07", "2026-12-08", "2026-12-09"]
    assert result["free"][0]["times"][0] == "09:00" and len(result["free"][0]["times"]) == 8  # kept short
    assert result["free"][0]["more_times_that_day"] > 0
    assert desk.free_times("cleaning", "2026-12-13")["note"] == "No free times that day."  # Sunday
    assert desk.free_times("crown")["services"][0] == "Consultation"  # unknown: here's what exists
    assert "date must look like" in desk.free_times("cleaning", "next tuesday")["error"]


# --- Booking ---------------------------------------------------------------------------

def test_booking_waits_for_the_button(desk):
    result = desk.propose_booking("42", "Anna", "Consultation", "2026-12-07", "10:00")
    assert result["status"] == "waiting_for_patient_to_confirm"
    assert desk.appointments.for_patient("42", NOW) == []  # nothing booked yet
    offer = desk.pending("42")
    assert offer.kind == BOOK and offer.labels == ("✅ Confirm", "❌ Cancel")
    assert offer.summary == "📅 Consultation, Monday 07 December at 10:00 (30 min)"  # shown above the buttons

    outcome = confirm(desk, "42")
    assert outcome.patient_message.startswith("✅ Booked: Consultation, Monday 07 December at 10:00 (30 min).")
    assert outcome.staff_message == "📅 New appointment\nConsultation, Monday 07 December at 10:00 (30 min)\nPatient: Anna"
    [appointment] = desk.appointments.for_patient("42", NOW)
    assert appointment.ends_at == at("2026-12-07 10:30")
    assert desk.pending("42") is None
    assert "10:00" not in desk.free_times("Consultation", "2026-12-07")["free"][0]["times"]


@pytest.mark.parametrize("day, time", [
    ("2026-12-07", "13:00"),  # lunch break
    ("2026-12-07", "10:10"),  # not on the 30-minute grid
    ("2026-12-13", "10:00"),  # Sunday
])
def test_unavailable_times_are_refused(desk, day, time):
    assert desk.propose_booking("42", "A", "Consultation", day, time)["status"] == "not_available"
    assert desk.pending("42") is None


def test_unreadable_dates_are_refused(desk):
    assert "date must look like" in desk.propose_booking("42", "A", "Consultation", "tomorrow", "10am")["error"]


def test_a_newer_offer_replaces_the_old_one(desk):
    desk.propose_booking("1", "A", "Consultation", "2026-12-07", "10:00")
    old_button = desk.pending("1").id
    desk.propose_booking("1", "A", "Consultation", "2026-12-07", "11:00")
    with pytest.raises(BookingError, match="no longer valid"):
        desk.confirm("1", old_button)


def test_offers_expire(desk, clock):
    desk.propose_booking("1", "A", "Consultation", "2026-12-07", "10:00")
    clock.now = NOW + timedelta(minutes=16)
    with pytest.raises(BookingError, match="expired"):
        confirm(desk, "1")


def test_when_two_patients_want_the_same_time_the_first_tap_wins(desk):
    desk.propose_booking("1", "A", "Consultation", "2026-12-07", "10:00")
    desk.propose_booking("2", "B", "Consultation", "2026-12-07", "10:00")
    confirm(desk, "2")
    with pytest.raises(BookingError, match="no longer available"):
        confirm(desk, "1")


def test_a_clash_inside_the_database_is_reported(desk, monkeypatch):
    desk.propose_booking("1", "A", "Consultation", "2026-12-07", "10:00")

    def taken(*args, **kwargs):
        raise SlotTaken()

    monkeypatch.setattr(desk.appointments, "book", taken)
    with pytest.raises(BookingError, match="someone just booked"):
        confirm(desk, "1")


def test_old_buttons_dont_work_after_a_restart(desk, appointments):
    desk.propose_booking("1", "A", "Consultation", "2026-12-08", "10:00")
    after_restart = BookingDesk(desk.clinic, appointments)
    after_restart.propose_booking("1", "A", "Consultation", "2026-12-08", "11:00")
    with pytest.raises(BookingError, match="no longer valid"):
        after_restart.confirm("1", desk.pending("1").id)  # a button from before the restart


def test_declining(desk):
    desk.propose_booking("1", "A", "Consultation", "2026-12-07", "10:00")
    assert desk.decline("1", "some old button").patient_message == "OK, nothing has changed."
    assert desk.pending("1") is not None
    outcome = desk.decline("1", desk.pending("1").id)
    assert outcome.patient_message == "OK, nothing is booked. Would you like other times?"
    assert outcome.staff_message is None and desk.pending("1") is None


# --- The patient's own appointments ------------------------------------------------------

def test_my_appointments(desk):
    assert desk.my_appointments("1") == {"appointments": [], "note": "The patient has no upcoming appointments."}
    later = book(desk, "1", "2026-12-08 10:00")
    soon = book(desk, "1", "2026-12-07 08:30")  # 1.5 hours away: too close to change online
    past = book(desk, "1", "2026-12-04 10:00")
    book(desk, "2", "2026-12-08 11:00")  # someone else's
    result = desk.my_appointments("1")
    assert [a["appointment_id"] for a in result["appointments"]] == [soon.id, later.id]
    assert result["appointments"][1] == {
        "appointment_id": later.id, "service": "Consultation",
        "when": "Tuesday 08 December at 10:00", "can_change_online": True,
    }
    assert result["appointments"][0]["can_change_online"] is False and "+1 555 0100" in result["note"]
    with_past = desk.my_appointments("1", include_past=True)["appointments"]
    assert with_past[0] == {"appointment_id": past.id, "service": "Consultation",
                            "when": "Friday 04 December at 10:00", "past": True}


def test_cancelling(desk):
    a = book(desk, "1", "2026-12-08 10:00")
    result = desk.propose_cancel("1", "P1", a.id)
    assert result["status"] == "waiting_for_patient_to_confirm"
    assert desk.appointments.get(a.id).status == "booked"  # not yet
    offer = desk.pending("1")
    assert offer.kind == CANCEL and offer.labels == ("✅ Yes, cancel it", "↩️ Keep it")
    assert offer.summary == "❌ Cancel: Consultation, Tuesday 08 December at 10:00 (30 min)"

    outcome = confirm(desk, "1")
    assert outcome.patient_message == "✅ Cancelled: Consultation, Tuesday 08 December at 10:00 (30 min)."
    assert outcome.staff_message.startswith("❌ Appointment cancelled")
    assert desk.appointments.get(a.id).status == "cancelled"
    assert "10:00" in desk.free_times("Consultation", "2026-12-08")["free"][0]["times"]  # free again


def test_patients_cant_touch_other_patients_appointments(desk):
    theirs = book(desk, "2", "2026-12-08 10:00")
    assert "no such booked appointment" in desk.propose_cancel("1", "P1", theirs.id)["error"]
    assert "no such booked appointment" in desk.propose_move("1", "P1", theirs.id, "2026-12-08", "11:00")["error"]
    assert "no such booked appointment" in desk.propose_cancel("1", "P1", "not a number")["error"]
    assert desk.pending("1") is None


def test_changes_need_notice(desk, clock):
    soon = book(desk, "1", "2026-12-07 08:30")  # 1.5 hours away; the rule is 2
    assert desk.propose_cancel("1", "P1", soon.id)["status"] == "too_late_to_change_online"
    later = book(desk, "1", "2026-12-07 10:00")
    clock.now = at("2026-12-07 07:50")  # 2 h 10 min before: fine...
    desk.propose_cancel("1", "P1", later.id)
    clock.now = at("2026-12-07 08:01")  # ...but by the time they tap, it's too close
    with pytest.raises(BookingError, match="too close to the appointment"):
        confirm(desk, "1")
    assert desk.appointments.get(later.id).status == "booked"


def test_cancelling_twice(desk):
    a = book(desk, "1", "2026-12-08 10:00")
    desk.propose_cancel("1", "P1", a.id)
    desk.appointments.cancel(a.id)  # e.g. staff cancelled it in the meantime
    with pytest.raises(BookingError, match="already cancelled"):
        confirm(desk, "1")


def test_moving(desk):
    a = book(desk, "1", "2026-12-08 10:00", "Professional cleaning", 60)
    result = desk.propose_move("1", "P1", a.id, "2026-12-08", "10:30")  # overlaps only its own old time
    assert result["move"] == {"from": "Professional cleaning, Tuesday 08 December at 10:00 (60 min)",
                              "to": "Professional cleaning, Tuesday 08 December at 10:30 (60 min)"}
    offer = desk.pending("1")
    assert offer.kind == MOVE and offer.labels == ("✅ Confirm new time", "↩️ Keep old time")

    outcome = confirm(desk, "1")
    assert outcome.patient_message == "✅ Moved: Professional cleaning, Tuesday 08 December at 10:30 (60 min)."
    assert outcome.staff_message.startswith("🔁 Appointment moved")
    moved = desk.appointments.get(a.id)
    assert moved.starts_at == at("2026-12-08 10:30") and moved.ends_at == at("2026-12-08 11:30")


def test_moves_to_unavailable_times_are_refused(desk):
    a = book(desk, "1", "2026-12-08 10:00")
    book(desk, "2", "2026-12-08 11:00")
    assert desk.propose_move("1", "P1", a.id, "2026-12-08", "11:00")["status"] == "not_available"
    lunch = desk.propose_move("1", "P1", a.id, "2026-12-08", "13:00")
    assert lunch["status"] == "not_available" and "10:00" in lunch["free_that_day"][0]["times"]
    assert "already the appointment's time" in desk.propose_move("1", "P1", a.id, "2026-12-08", "10:00")["error"]


def test_move_target_taken_before_the_tap(desk):
    a = book(desk, "1", "2026-12-08 10:00")
    desk.propose_move("1", "P1", a.id, "2026-12-08", "15:00")
    book(desk, "2", "2026-12-08 15:00")  # someone else is quicker
    with pytest.raises(BookingError, match="new time is no longer available"):
        confirm(desk, "1")
    assert desk.appointments.get(a.id).starts_at == at("2026-12-08 10:00")


def test_keeping_things_as_they_were(desk):
    a = book(desk, "1", "2026-12-08 10:00")
    desk.propose_cancel("1", "P1", a.id)
    assert desk.decline("1", desk.pending("1").id).patient_message == "OK, your appointment stays as it is."
    desk.propose_move("1", "P1", a.id, "2026-12-08", "15:00")
    assert desk.decline("1", desk.pending("1").id).patient_message == "OK, your appointment keeps its original time."


# --- Reminders ---------------------------------------------------------------------------

def test_reminder_time(desk):
    assert desk.reminder_time(at("2026-12-08 10:00"), NOW) == at("2026-12-07 10:00")  # 24 hours before
    assert desk.reminder_time(at("2026-12-07 15:00"), NOW) is None  # booked at short notice
    no_reminders = dataclasses.replace(desk.clinic, booking=dataclasses.replace(desk.clinic.booking, reminder_hours=0))
    assert BookingDesk(no_reminders, desk.appointments).reminder_time(at("2026-12-10 10:00"), NOW) is None


def test_booking_and_moving_plan_the_reminder(desk):
    desk.propose_booking("1", "P1", "Consultation", "2026-12-08", "10:00")
    confirm(desk, "1")
    [a] = desk.appointments.for_patient("1", NOW)
    assert a.remind_at == at("2026-12-07 10:00")
    desk.propose_move("1", "P1", a.id, "2026-12-09", "11:00")
    confirm(desk, "1")
    assert desk.appointments.get(a.id).remind_at == at("2026-12-08 11:00")  # a new time, a new reminder
    desk.propose_move("1", "P1", a.id, "2026-12-07", "16:00")
    confirm(desk, "1")
    assert desk.appointments.get(a.id).remind_at is None  # too soon for one


def test_reminder_message(desk, clock):
    a = book(desk, "1", "2026-12-08 10:00", "Professional cleaning", 60)
    reminder = desk.reminder(a)
    assert reminder.patient_message == (
        "⏰ Reminder from Beaver Dental Clinic\n"
        "Professional cleaning, Tuesday 08 December at 10:00 (60 min)\n"
        "Address: 12 Example Street, Example City\n\n"
        "Need to cancel or move it? Just tell me here."
    )
    assert reminder.agent_note == "Sent the patient a reminder about: Professional cleaning, Tuesday 08 December at 10:00 (60 min)."
    clock.now = at("2026-12-08 08:30")  # too close to change online
    assert desk.reminder(a).patient_message.endswith("Need to change it? Please call us: +1 555 0100")


# --- Privacy -------------------------------------------------------------------------

def test_the_log_has_ids_but_no_health_details(desk, caplog):
    a = book(desk, "1", "2026-12-08 10:00", "Filling", 60)
    desk.propose_cancel("1", "P1", a.id)
    with caplog.at_level(logging.INFO, logger="booking"):
        confirm(desk, "1")
    assert caplog.messages == [f"Cancelled appointment {a.id} for chat 1"]
