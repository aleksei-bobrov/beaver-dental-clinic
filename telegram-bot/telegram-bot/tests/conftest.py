"""Fixtures for all tests: the example clinic, a stopped clock, and a fresh
database for every test. pytest passes them to any test that names them."""

import pytest

from booking import BookingDesk
from clinic import Clinic, load_clinic
from helpers import EXAMPLE_CLINIC, NOW
from storage import Appointments


@pytest.fixture
def clinic() -> Clinic:
    return load_clinic(EXAMPLE_CLINIC)


@pytest.fixture
def clock(monkeypatch):
    """Stops the clinic's clock at NOW. Move it with clock.now = at(...)."""

    class Clock:
        now = NOW

    clock = Clock()
    monkeypatch.setattr(Clinic, "now", lambda self: clock.now)
    return clock


@pytest.fixture
def appointments(tmp_path) -> Appointments:
    return Appointments(tmp_path / "clinic.db")


@pytest.fixture
def desk(clinic, clock, appointments) -> BookingDesk:
    return BookingDesk(clinic, appointments)
