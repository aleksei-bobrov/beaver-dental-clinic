"""
The booking desk: finds free times, holds a proposed booking until the patient
taps Confirm, and then books it.

The agent's tools use the first two steps. The third only happens from the
Confirm button in bot.py, so nothing gets booked unless the patient says so.
"""

import itertools
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

from clinic import Clinic, Service
from slots import Span, bookable_days, day_slots
from storage import Appointment, Appointments, SlotTaken

OFFER_VALID_FOR = timedelta(minutes=15)  # how long the Confirm button works
MAX_TIMES_PER_DAY = 8  # keeps the tool result short for the model
MAX_DAYS_LISTED = 3


class BookingError(Exception):
    """Booking didn't happen. The message is written for the patient."""


@dataclass
class Proposal:
    """A booking waiting for the patient to tap Confirm."""

    id: str
    conversation_id: str
    patient_name: str
    service: Service
    starts_at: datetime
    created_at: datetime
    shown: bool = field(default=False)  # whether the buttons have been sent yet


class BookingDesk:
    def __init__(self, clinic: Clinic, appointments: Appointments):
        self.clinic = clinic
        self.appointments = appointments
        self._proposals: dict[str, Proposal] = {}  # one open proposal per conversation
        self._ids = itertools.count(1)

    # --- Used by the agent's tools --------------------------------------------
    def free_times(self, service_name: str, day: str | None = None, now: datetime | None = None) -> dict:
        """Free start times for a service: on one day, or on the next days with any."""
        service = self.clinic.find_service(service_name)
        if service is None:
            return self._unknown_service(service_name)
        now = now or self.clinic.now()
        if day:
            try:
                days = [date.fromisoformat(day)]
            except ValueError:
                return {"error": f"date must look like 2026-12-07, got {day!r}"}
        else:
            days = bookable_days(self.clinic, now)

        listed = []
        for d in days:
            times = day_slots(self.clinic, d, service.duration_min, self._busy(d), now)
            if times:
                entry = {"date": d.isoformat(), "day": f"{d:%A %d %B}", "times": [f"{t:%H:%M}" for t in times[:MAX_TIMES_PER_DAY]]}
                if len(times) > MAX_TIMES_PER_DAY:
                    entry["more_times_that_day"] = len(times) - MAX_TIMES_PER_DAY
                listed.append(entry)
            if len(listed) == MAX_DAYS_LISTED:
                break

        result = {"service": service.name, "duration_minutes": service.duration_min, "free": listed}
        if not listed:
            limit = self.clinic.booking.days_ahead
            result["note"] = "No free times that day." if day else f"No free times in the next {limit} days."
        return result

    def propose(self, conversation_id: str, patient_name: str, service_name: str, day: str, at: str) -> dict:
        """Check that the chosen time is free and hold it for the patient to confirm."""
        service = self.clinic.find_service(service_name)
        if service is None:
            return self._unknown_service(service_name)
        try:
            starts_at = datetime.combine(date.fromisoformat(day), time.fromisoformat(at), tzinfo=self.clinic.timezone)
        except ValueError:
            return {"error": f"date must look like 2026-12-07 and time like 09:30, got {day!r} and {at!r}"}
        if not self._is_free(service, starts_at, self.clinic.now()):
            return {"status": "not_available", "free_that_day": self.free_times(service.name, day)["free"]}
        proposal = Proposal(
            id=str(next(self._ids)),
            conversation_id=conversation_id,
            patient_name=patient_name,
            service=service,
            starts_at=starts_at,
            created_at=self.clinic.now(),
        )
        self._proposals[conversation_id] = proposal  # replaces any older offer in this chat
        return {
            "status": "waiting_for_patient_to_confirm",
            "booking": self.describe(service.name, starts_at, service.duration_min),
            "note": "Not booked yet. The patient now sees Confirm and Cancel buttons.",
        }

    # --- Used by the Telegram buttons -----------------------------------------
    def pending(self, conversation_id: str) -> Proposal | None:
        return self._proposals.get(conversation_id)

    def confirm(self, conversation_id: str, proposal_id: str) -> Appointment:
        """Book the proposal. Raises BookingError with a message for the patient."""
        proposal = self._proposals.get(conversation_id)
        if proposal is None or proposal.id != proposal_id:
            raise BookingError("This offer is no longer valid. Ask me for free times again.")
        del self._proposals[conversation_id]
        now = self.clinic.now()
        if now - proposal.created_at > OFFER_VALID_FOR:
            raise BookingError("This offer has expired. Ask me for free times again.")
        if not self._is_free(proposal.service, proposal.starts_at, now):
            raise BookingError("Sorry, that time is no longer available. Ask me for other times.")
        try:
            return self.appointments.book(
                conversation_id,
                proposal.patient_name,
                proposal.service.name,
                proposal.starts_at,
                proposal.starts_at + timedelta(minutes=proposal.service.duration_min),
            )
        except SlotTaken:
            raise BookingError("Sorry, someone just booked that time. Ask me for other times.") from None

    def decline(self, conversation_id: str, proposal_id: str) -> None:
        proposal = self._proposals.get(conversation_id)
        if proposal is not None and proposal.id == proposal_id:
            del self._proposals[conversation_id]

    # --- Helpers ---------------------------------------------------------------
    def describe(self, service_name: str, starts_at: datetime, duration_min: int) -> str:
        local = starts_at.astimezone(self.clinic.timezone)
        return f"{service_name}, {local:%A %d %B} at {local:%H:%M} ({duration_min} min)"

    def _busy(self, day: date) -> list[Span]:
        start = datetime.combine(day, time.min, tzinfo=self.clinic.timezone)
        booked = self.appointments.between(start, start + timedelta(days=1))
        return [(a.starts_at, a.ends_at) for a in booked]

    def _is_free(self, service: Service, starts_at: datetime, now: datetime) -> bool:
        day = starts_at.astimezone(self.clinic.timezone).date()
        return starts_at in day_slots(self.clinic, day, service.duration_min, self._busy(day), now)

    def _unknown_service(self, name: str) -> dict:
        return {"error": f"unknown service {name!r}", "services": [s.name for s in self.clinic.services]}
