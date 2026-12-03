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
    created_at   TEXT NOT NULL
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


class Appointments:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        is_new = not self.path.exists()
        with closing(self._connect()) as db:
            db.executescript(SCHEMA)
        if is_new:
            os.chmod(self.path, 0o600)  # patient data: only the bot's own user may read it

    def _connect(self) -> sqlite3.Connection:
        # A new connection for each operation: simple, and safe from any thread.
        # isolation_level=None means we start and end transactions ourselves.
        db = sqlite3.connect(self.path, isolation_level=None)
        db.row_factory = sqlite3.Row
        return db

    def book(self, patient_id: str, patient_name: str, service: str, starts_at: datetime, ends_at: datetime) -> Appointment:
        """Save an appointment, or raise SlotTaken if it overlaps a booked one.
        The check and the save happen in one transaction, so two patients can
        never get the same time, even if they tap Confirm at the same moment."""
        start, end = _utc(starts_at), _utc(ends_at)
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
                    "INSERT INTO appointments (patient_id, patient_name, service, starts_at, ends_at, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (patient_id, patient_name, service, start, end, _utc(datetime.now(timezone.utc))),
                )
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        return Appointment(cursor.lastrowid, patient_id, patient_name, service, _parse(start), _parse(end), "booked")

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

    def cancel(self, appointment_id: int) -> bool:
        """Mark an appointment as cancelled. The row stays, so there's a history.
        Returns False if it wasn't booked (already cancelled, or no such id)."""
        with closing(self._connect()) as db:
            cursor = db.execute(
                "UPDATE appointments SET status = 'cancelled' WHERE id = ? AND status = 'booked'",
                (appointment_id,),
            )
        return cursor.rowcount == 1

    def move(self, appointment_id: int, starts_at: datetime, ends_at: datetime) -> Appointment:
        """Give a booked appointment a new time, or raise SlotTaken if the new
        time overlaps another booking. Like book(), it's one transaction."""
        start, end = _utc(starts_at), _utc(ends_at)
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
                    "UPDATE appointments SET starts_at = ?, ends_at = ? WHERE id = ? AND status = 'booked'",
                    (start, end, appointment_id),
                )
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        return self.get(appointment_id)


def _utc(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def _parse(text: str) -> datetime:
    return datetime.fromisoformat(text)


def _appointment(row: sqlite3.Row) -> Appointment:
    return Appointment(
        row["id"], row["patient_id"], row["patient_name"], row["service"],
        _parse(row["starts_at"]), _parse(row["ends_at"]), row["status"],
    )
