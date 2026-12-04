"""usage.py: the usage log behind /stats and the daily message limit."""

import sqlite3
from collections import Counter
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from storage import Appointments
from usage import Usage, UsageLog

T0 = datetime(2026, 12, 4, 8, 0, tzinfo=timezone.utc)
SLOTS = {"name": "find_free_slots", "args": {"service": "Filling"}}
BOOK = {"name": "request_booking", "args": {"service": "Filling", "date": "2026-12-08", "time": "10:00"}}


def run(tool_calls=(), failed=False, model_calls=0, input_tokens=0, output_tokens=0):
    """Stands in for agent.RunInfo, so these tests don't need LangChain."""
    return SimpleNamespace(tool_calls=list(tool_calls), failed=failed, model_calls=model_calls,
                           input_tokens=input_tokens, output_tokens=output_tokens)


def test_totals(tmp_path):
    log = UsageLog(tmp_path / "usage.db")
    log.record("1", run([SLOTS, BOOK], model_calls=3, input_tokens=3000, output_tokens=90), at=T0)
    log.record("1", run(failed=True), at=T0 + timedelta(hours=1))
    log.record("2", run([SLOTS], model_calls=2, input_tokens=2000, output_tokens=50), at=T0 + timedelta(hours=2))
    totals = log.since(T0)
    assert (totals.patients, totals.messages, totals.failed) == (2, 3, 1)
    assert (totals.model_calls, totals.input_tokens, totals.output_tokens) == (5, 5000, 140)
    assert totals.tools == Counter({"find_free_slots": 2, "request_booking": 1})
    assert log.since(T0 + timedelta(hours=3)) == Usage()


def test_messages_per_patient(tmp_path):
    log = UsageLog(tmp_path / "usage.db")
    log.record("1", run(), at=T0)
    log.record("1", run(), at=T0 + timedelta(hours=1))
    assert log.messages_since("1", T0) == 2
    assert log.messages_since("1", T0 + timedelta(minutes=1)) == 1
    assert log.messages_since("2", T0) == 0


def test_only_tool_names_are_stored(tmp_path):
    UsageLog(tmp_path / "usage.db").record("1", run([SLOTS, BOOK]), at=T0)
    db = sqlite3.connect(tmp_path / "usage.db")
    assert db.execute("SELECT tools FROM agent_runs").fetchall() == [("find_free_slots,request_booking",)]
    db.close()


def test_cost_estimate():
    # Prices are dollars per million tokens: 2M in at $0.10 plus 0.5M out at $0.40
    assert Usage(input_tokens=2_000_000, output_tokens=500_000).cost(0.10, 0.40) == pytest.approx(0.40)
    assert Usage(input_tokens=5000, output_tokens=100).cost(0, 0) == 0  # free model


def test_shares_the_database_file_with_appointments(tmp_path):
    path = tmp_path / "clinic.db"
    log, appointments = UsageLog(path), Appointments(path)
    log.record("1", run(model_calls=1), at=T0)
    start = datetime(2026, 12, 8, 8, 0, tzinfo=timezone.utc)
    appointments.book("1", "A", "Consultation", start, start + timedelta(minutes=30))
    assert log.since(T0).messages == 1 and appointments.get(1).patient_id == "1"
