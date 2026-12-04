"""storage.py: the SQLite database of appointments."""

import os
import sqlite3
import stat
import sys
import threading
from datetime import datetime, timedelta, timezone

import pytest

from helpers import NOW, at
from storage import Appointments, SlotTaken


def book(appointments, patient, start, minutes=30, remind_at=None):
    return appointments.book(patient, f"Patient {patient}", "Consultation", at(start),
                             at(start) + timedelta(minutes=minutes), remind_at=remind_at)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no Unix file permissions")
def test_only_the_bot_can_read_the_file(tmp_path):
    Appointments(tmp_path / "clinic.db")
    assert stat.S_IMODE(os.stat(tmp_path / "clinic.db").st_mode) == 0o600


def test_overlapping_bookings_are_refused(appointments):
    first = book(appointments, "1", "2026-12-07 10:00")
    assert first.id == 1 and first.starts_at == at("2026-12-07 10:00") and first.status == "booked"
    with pytest.raises(SlotTaken):
        book(appointments, "2", "2026-12-07 10:15", minutes=60)
    book(appointments, "2", "2026-12-07 10:30", minutes=60)  # starting right after is fine
    book(appointments, "3", "2026-12-07 09:00")
    day = appointments.between(at("2026-12-07 00:00"), at("2026-12-08 00:00"))
    assert [a.patient_id for a in day] == ["3", "1", "2"]  # in time order


def test_only_one_of_many_simultaneous_bookings_wins(appointments):
    results, start_together = [], threading.Barrier(8)

    def try_to_book(n):
        start_together.wait()
        try:
            book(appointments, str(n), "2026-12-07 10:00")
            results.append("booked")
        except SlotTaken:
            results.append("taken")

    threads = [threading.Thread(target=try_to_book, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results.count("booked") == 1 and results.count("taken") == 7


def test_a_patients_upcoming_appointments(appointments):
    later = book(appointments, "1", "2026-12-08 10:00")
    sooner = book(appointments, "1", "2026-12-07 15:00")
    book(appointments, "2", "2026-12-08 11:00")
    book(appointments, "1", "2026-12-04 10:00")  # in the past
    assert [a.id for a in appointments.for_patient("1", NOW)] == [sooner.id, later.id]
    assert appointments.get(later.id).patient_id == "1" and appointments.get(999) is None


def test_cancel(appointments):
    a = book(appointments, "1", "2026-12-08 10:00", remind_at=at("2026-12-07 10:00"))
    assert appointments.cancel(a.id) is True
    assert appointments.cancel(a.id) is False  # already cancelled
    cancelled = appointments.get(a.id)
    assert cancelled.status == "cancelled" and cancelled.remind_at is None
    assert appointments.for_patient("1", NOW) == []
    book(appointments, "2", "2026-12-08 10:00")  # the time is free again


def test_move(appointments):
    a = book(appointments, "1", "2026-12-07 15:00", minutes=60)
    book(appointments, "2", "2026-12-08 11:00")
    with pytest.raises(SlotTaken):
        appointments.move(a.id, at("2026-12-08 10:30"), at("2026-12-08 11:30"))  # clashes with patient 2
    moved = appointments.move(a.id, at("2026-12-07 15:30"), at("2026-12-07 16:30"))  # overlaps only itself
    assert moved.starts_at == at("2026-12-07 15:30") and moved.ends_at == at("2026-12-07 16:30")


def test_old_databases_are_upgraded(tmp_path):
    path = tmp_path / "old.db"
    db = sqlite3.connect(path)  # the table as it was before reminders existed
    db.executescript("""
        CREATE TABLE appointments (
            id INTEGER PRIMARY KEY, patient_id TEXT NOT NULL, patient_name TEXT NOT NULL,
            service TEXT NOT NULL, starts_at TEXT NOT NULL, ends_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'booked', created_at TEXT NOT NULL);
        INSERT INTO appointments VALUES (1, '5', 'Old', 'Consultation', '2026-12-08T08:00:00+00:00',
            '2026-12-08T08:30:00+00:00', 'booked', '2026-12-01T00:00:00+00:00');
    """)
    db.close()
    upgraded = Appointments(path)
    assert upgraded.get(1).service == "Consultation" and upgraded.get(1).remind_at is None
    new = book(upgraded, "6", "2026-12-09 10:00", remind_at=at("2026-12-08 10:00"))
    assert new.remind_at == at("2026-12-08 10:00")
    Appointments(path)  # opening it again changes nothing


def test_due_reminders(appointments):
    due = book(appointments, "1", "2026-12-08 10:00", remind_at=at("2026-12-07 10:00"))
    later = book(appointments, "2", "2026-12-09 10:00", remind_at=at("2026-12-08 10:00"))
    book(appointments, "3", "2026-12-07 15:00")  # no reminder planned
    cancelled = book(appointments, "4", "2026-12-08 11:00", remind_at=at("2026-12-07 09:00"))
    appointments.cancel(cancelled.id)
    assert [a.id for a in appointments.due_reminders(at("2026-12-07 10:00"))] == [due.id]
    assert [a.id for a in appointments.due_reminders(at("2026-12-08 09:59"))] == [due.id]  # late, but still useful
    assert [a.id for a in appointments.due_reminders(at("2026-12-08 10:00"))] == [later.id]  # 'due' has started
    appointments.clear_reminder(appointments.get(due.id))
    assert appointments.due_reminders(at("2026-12-07 10:00")) == []


def test_clearing_a_sent_reminder_keeps_a_newer_one(appointments):
    a = book(appointments, "1", "2026-12-08 10:00", remind_at=at("2026-12-07 10:00"))
    [being_sent] = appointments.due_reminders(at("2026-12-07 10:00"))
    # The patient moves it while the reminder is on its way:
    appointments.move(a.id, at("2026-12-10 10:00"), at("2026-12-10 10:30"), remind_at=at("2026-12-09 10:00"))
    appointments.clear_reminder(being_sent)
    assert appointments.get(a.id).remind_at == at("2026-12-09 10:00")


def test_created_since(appointments):
    before = datetime.now(timezone.utc) - timedelta(minutes=1)
    a = book(appointments, "1", "2026-12-08 10:00")
    book(appointments, "2", "2026-12-08 11:00")
    appointments.cancel(a.id)  # still counts: it was booked
    assert appointments.created_since(before) == 2
    assert appointments.created_since(before + timedelta(hours=1)) == 0
