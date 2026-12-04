"""
Appointments, stored in SQLite: a database that's a single file. sqlite3 is
part of Python, so there's nothing to install.

Times are stored in UTC as text like 2026-12-07T07:00:00+00:00. Text in that
format sorts in time order, so the database can compare times directly.
"""

import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS appointments (
    id           INTEGER PRIMARY KEY,
    patient_id   TEXT NOT NULL,                  -- the patient's Telegram chat ID
    patient_name TEXT NOT NULL,
    service      TEXT NOT NULL,
    starts_at    TEXT NOT NULL,                  -- UTC
    ends_at      TEXT NOT NULL,                  -- UTC
    status       TEXT NOT NULL DEFAULT 'booked', -- booked or cancelled
    created_at   TEXT NOT NULL,
    remind_at    TEXT                            -- UTC: when to send the reminder. Empty once sent, or if none
);
CREATE INDEX IF NOT EXISTS appointments_by_time ON appointments (starts_at);
"""


class SlotTaken(Exception):
    """Someone else booked an overlapping time first."""


@dataclass(frozen=True)
class Appointment:
    id: int
    patient_id: str
    patient_name: str
    service: str
    starts_at: datetime
    ends_at: datetime
    status: str
    remind_at: datetime | None = None


class Appointments:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        is_new = not self.path.exists()
        with closing(self._connect()) as db:
            db.executescript(SCHEMA)
            self._upgrade(db)
        if is_new:
            os.chmod(self.path, 0o600)  # patient data: only the bot's own user may read it

    @staticmethod
    def _upgrade(db: sqlite3.Connection) -> None:
        """Bring a database made by an older version of the bot up to date.
        CREATE TABLE IF NOT EXISTS doesn't touch a table that already exists,
        so new columns have to be added here."""
        columns = {row["name"] for row in db.execute("PRAGMA table_info(appointments)")}
        if "remind_at" not in columns:  # added with reminders (step 6)
            db.execute("ALTER TABLE appointments ADD COLUMN remind_at TEXT")

    def _connect(self) -> sqlite3.Connection:
        # A new connection for each operation: simple, and safe from any thread.
        # isolation_level=None means we start and end transactions ourselves.
        db = sqlite3.connect(self.path, isolation_level=None)
        db.row_factory = sqlite3.Row
        return db

    def book(
        self, patient_id: str, patient_name: str, service: str,
        starts_at: datetime, ends_at: datetime, remind_at: datetime | None = None,
    ) -> Appointment:
        """Save an appointment, or raise SlotTaken if it overlaps a booked one.
        The check and the save happen in one transaction, so two patients can
        never get the same time, even if they tap Confirm at the same moment."""
        start, end, remind = _utc(starts_at), _utc(ends_at), _utc_or_none(remind_at)
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")  # lock the database for writing until COMMIT
            try:
                clash = db.execute(
                    "SELECT 1 FROM appointments WHERE status = 'booked' AND starts_at < ? AND ends_at > ?",
                    (end, start),
                ).fetchone()
                if clash:
                    raise SlotTaken()
                cursor = db.execute(
                    "INSERT INTO appointments (patient_id, patient_name, service, starts_at, ends_at, created_at, remind_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (patient_id, patient_name, service, start, end, _utc(datetime.now(timezone.utc)), remind),
                )
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        return self.get(cursor.lastrowid)

    def between(self, start: datetime, end: datetime) -> list[Appointment]:
        """Booked appointments that overlap the period from start to end, earliest first."""
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT * FROM appointments WHERE status = 'booked' AND starts_at < ? AND ends_at > ?"
                " ORDER BY starts_at",
                (_utc(end), _utc(start)),
            ).fetchall()
        return [_appointment(row) for row in rows]

    def get(self, appointment_id: int) -> Appointment | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM appointments WHERE id = ?", (appointment_id,)).fetchone()
        return _appointment(row) if row else None

    def for_patient(self, patient_id: str, after: datetime) -> list[Appointment]:
        """A patient's booked appointments that start after `after`, earliest first."""
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT * FROM appointments WHERE patient_id = ? AND status = 'booked' AND starts_at > ?"
                " ORDER BY starts_at",
                (patient_id, _utc(after)),
            ).fetchall()
        return [_appointment(row) for row in rows]

    def created_since(self, since: datetime) -> int:
        """How many appointments were booked since a moment (including ones cancelled later)."""
        with closing(self._connect()) as db:
            (count,) = db.execute("SELECT COUNT(*) FROM appointments WHERE created_at >= ?", (_utc(since),)).fetchone()
        return count

    def cancel(self, appointment_id: int) -> bool:
        """Mark an appointment as cancelled. The row stays, so there's a history.
        Returns False if it wasn't booked (already cancelled, or no such id)."""
        with closing(self._connect()) as db:
            cursor = db.execute(
                "UPDATE appointments SET status = 'cancelled', remind_at = NULL WHERE id = ? AND status = 'booked'",
                (appointment_id,),
            )
        return cursor.rowcount == 1

    def move(
        self, appointment_id: int, starts_at: datetime, ends_at: datetime, remind_at: datetime | None = None,
    ) -> Appointment:
        """Give a booked appointment a new time (and a new reminder), or raise
        SlotTaken if the new time overlaps another booking. Like book(), it's
        one transaction."""
        start, end, remind = _utc(starts_at), _utc(ends_at), _utc_or_none(remind_at)
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                clash = db.execute(
                    "SELECT 1 FROM appointments WHERE status = 'booked' AND id != ? AND starts_at < ? AND ends_at > ?",
                    (appointment_id, end, start),
                ).fetchone()
                if clash:
                    raise SlotTaken()
                db.execute(
                    "UPDATE appointments SET starts_at = ?, ends_at = ?, remind_at = ? WHERE id = ? AND status = 'booked'",
                    (start, end, remind, appointment_id),
                )
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        return self.get(appointment_id)

    def due_reminders(self, now: datetime) -> list[Appointment]:
        """Booked appointments whose reminder time has come, and that haven't started yet."""
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT * FROM appointments WHERE status = 'booked'"
                " AND remind_at IS NOT NULL AND remind_at <= ? AND starts_at > ? ORDER BY starts_at",
                (_utc(now), _utc(now)),
            ).fetchall()
        return [_appointment(row) for row in rows]

    def clear_reminder(self, appointment: Appointment) -> None:
        """The reminder was sent (or can't be): don't send it again. Only clears
        the reminder this appointment had when it was read, so if the patient
        moved it in the meantime, the reminder for the new time stays."""
        with closing(self._connect()) as db:
            db.execute(
                "UPDATE appointments SET remind_at = NULL WHERE id = ? AND remind_at = ?",
                (appointment.id, _utc_or_none(appointment.remind_at)),
            )


def _utc(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def _utc_or_none(moment: datetime | None) -> str | None:
    return None if moment is None else _utc(moment)


def _parse(text: str) -> datetime:
    return datetime.fromisoformat(text)


def _appointment(row: sqlite3.Row) -> Appointment:
    return Appointment(
        row["id"], row["patient_id"], row["patient_name"], row["service"],
        _parse(row["starts_at"]), _parse(row["ends_at"]), row["status"],
        _parse(row["remind_at"]) if row["remind_at"] else None,
    )
