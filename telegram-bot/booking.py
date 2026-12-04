"""
The booking desk: finds free times, prepares bookings, cancellations and moves,
carries them out when the patient taps the confirm button, and says which
reminders are due.

The agent's tools can only prepare. Carrying out only happens from the button
in bot.py, so nothing changes unless the patient says so.
"""

import logging
import secrets
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

from clinic import Clinic, Service
from slots import Span, bookable_days, day_slots
from storage import Appointment, Appointments, SlotTaken

log = logging.getLogger(__name__)

OFFER_VALID_FOR = timedelta(minutes=15)  # how long the confirm button works
MAX_TIMES_PER_DAY = 8  # keeps the tool result short for the model
MAX_DAYS_LISTED = 3

BOOK, CANCEL, MOVE = "book", "cancel", "move"

# The two button labels for each kind of change: (do it, don't)
BUTTON_LABELS = {
    BOOK: ("✅ Confirm", "❌ Cancel"),
    CANCEL: ("✅ Yes, cancel it", "↩️ Keep it"),
    MOVE: ("✅ Confirm new time", "↩️ Keep old time"),
}


class BookingError(Exception):
    """The change didn't happen. The message is written for the patient."""


@dataclass
class Proposal:
    """A change waiting for the patient to tap the confirm button."""

    id: str
    kind: str  # BOOK, CANCEL or MOVE
    conversation_id: str
    patient_name: str
    service: Service
    starts_at: datetime  # BOOK and MOVE: the new time. CANCEL: the appointment's time
    created_at: datetime
    summary: str = ""  # what the confirm button does, written by code and shown above the buttons
    appointment_id: int | None = None  # CANCEL and MOVE: which appointment
    shown: bool = False  # whether the buttons have been sent yet

    @property
    def labels(self) -> tuple[str, str]:
        return BUTTON_LABELS[self.kind]


@dataclass
class Outcome:
    """What happened after a button tap, worded for each audience."""

    patient_message: str
    agent_note: str
    staff_message: str | None = None


class BookingDesk:
    def __init__(self, clinic: Clinic, appointments: Appointments):
        self.clinic = clinic
        self.appointments = appointments
        self._proposals: dict[str, Proposal] = {}  # one open proposal per conversation

    # --- Finding times (agent tool) ---------------------------------------------
    def free_times(self, service_name: str, day: str | None = None, now: datetime | None = None) -> dict:
        """Free start times for a service: on one day, or on the next days with any."""
        service = self.clinic.find_service(service_name)
        if service is None:
            return self._unknown_service(service_name)
        return self._free_times(service, day, now or self.clinic.now())

    def _free_times(self, service: Service, day: str | None, now: datetime, ignore_id: int | None = None) -> dict:
        if day:
            try:
                days = [date.fromisoformat(day)]
            except ValueError:
                return {"error": f"date must look like 2026-12-07, got {day!r}"}
        else:
            days = bookable_days(self.clinic, now)
        listed = []
        for d in days:
            times = day_slots(self.clinic, d, service.duration_min, self._busy(d, ignore_id), now)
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

    # --- The patient's own appointments (agent tool) -------------------------------
    def my_appointments(self, conversation_id: str, include_past: bool = False) -> dict:
        now = self.clinic.now()
        after = datetime(2000, 1, 1, tzinfo=timezone.utc) if include_past else now  # 2000: before any booking
        listed, too_close = [], False
        for a in self.appointments.for_patient(conversation_id, after):
            entry = {"appointment_id": a.id, "service": a.service, "when": self._when(a.starts_at)}
            if a.starts_at <= now:
                entry["past"] = True
            else:
                entry["can_change_online"] = self._changeable(a, now)
                too_close = too_close or not entry["can_change_online"]
            listed.append(entry)
        result = {"appointments": listed}
        if not listed:
            result["note"] = "The patient has no upcoming appointments."
        elif too_close:
            hours = self.clinic.booking.change_notice_hours
            result["note"] = f"Appointments less than {hours:g} hours away can only be changed by phone: {self.clinic.phone}."
        return result

    # --- Preparing changes (agent tools) -----------------------------------------
    def propose_booking(self, conversation_id: str, patient_name: str, service_name: str, day: str, at: str) -> dict:
        """Check that the chosen time is free and hold it for the patient to confirm."""
        service = self.clinic.find_service(service_name)
        if service is None:
            return self._unknown_service(service_name)
        starts_at = self._parse_time(day, at)
        if starts_at is None:
            return self._bad_time(day, at)
        now = self.clinic.now()
        if not self._is_free(service, starts_at, now):
            return {"status": "not_available", "free_that_day": self._free_times(service, day, now)["free"]}
        booking = self.describe(service.name, starts_at, service.duration_min)
        self._hold(BOOK, conversation_id, patient_name, service, starts_at, f"📅 {booking}")
        return {
            "status": "waiting_for_patient_to_confirm",
            "booking": booking,
            "note": "Not booked yet. The patient now sees buttons to confirm or cancel.",
        }

    def propose_cancel(self, conversation_id: str, patient_name: str, appointment_id: int) -> dict:
        appointment = self._own(conversation_id, appointment_id)
        if appointment is None:
            return self._not_theirs()
        if not self._changeable(appointment, self.clinic.now()):
            return self._too_late()
        service = _service_of(appointment)
        cancellation = self.describe(service.name, appointment.starts_at, service.duration_min)
        self._hold(CANCEL, conversation_id, patient_name, service, appointment.starts_at, f"❌ Cancel: {cancellation}", appointment.id)
        return {
            "status": "waiting_for_patient_to_confirm",
            "cancellation": cancellation,
            "note": "Not cancelled yet. The patient now sees buttons to confirm or keep the appointment.",
        }

    def propose_move(self, conversation_id: str, patient_name: str, appointment_id: int, day: str, at: str) -> dict:
        appointment = self._own(conversation_id, appointment_id)
        if appointment is None:
            return self._not_theirs()
        now = self.clinic.now()
        if not self._changeable(appointment, now):
            return self._too_late()
        starts_at = self._parse_time(day, at)
        if starts_at is None:
            return self._bad_time(day, at)
        if starts_at == appointment.starts_at:
            return {"error": "That's already the appointment's time."}
        service = _service_of(appointment)
        # The appointment's own current time doesn't count as busy, so it can move by just 30 minutes.
        if not self._is_free(service, starts_at, now, ignore_id=appointment.id):
            return {"status": "not_available", "free_that_day": self._free_times(service, day, now, appointment.id)["free"]}
        summary = (f"🔁 Move: {service.name} ({service.duration_min} min)\n"
                   f"From: {self._when(appointment.starts_at)}\nTo: {self._when(starts_at)}")
        self._hold(MOVE, conversation_id, patient_name, service, starts_at, summary, appointment.id)
        old = self.describe(service.name, appointment.starts_at, service.duration_min)
        new = self.describe(service.name, starts_at, service.duration_min)
        return {
            "status": "waiting_for_patient_to_confirm",
            "move": {"from": old, "to": new},
            "note": "Not moved yet. The patient now sees buttons to confirm or keep the old time.",
        }

    # --- Carrying out (Telegram buttons) -----------------------------------------
    def pending(self, conversation_id: str) -> Proposal | None:
        return self._proposals.get(conversation_id)

    def confirm(self, conversation_id: str, proposal_id: str) -> Outcome:
        """Carry out the proposal. Raises BookingError with a message for the patient."""
        proposal = self._proposals.get(conversation_id)
        if proposal is None or proposal.id != proposal_id:
            raise BookingError("This offer is no longer valid. Just ask me again.")
        del self._proposals[conversation_id]
        now = self.clinic.now()
        if now - proposal.created_at > OFFER_VALID_FOR:
            raise BookingError("This offer has expired. Just ask me again.")
        if proposal.kind == BOOK:
            return self._book(proposal, now)
        if proposal.kind == CANCEL:
            return self._cancel(proposal, now)
        return self._move(proposal, now)

    def decline(self, conversation_id: str, proposal_id: str) -> Outcome:
        proposal = self._proposals.get(conversation_id)
        if proposal is None or proposal.id != proposal_id:
            return Outcome("OK, nothing has changed.", "The patient tapped an old button. Nothing changed.")
        del self._proposals[conversation_id]
        if proposal.kind == BOOK:
            return Outcome("OK, nothing is booked. Would you like other times?", "The patient chose not to book. Nothing was booked.")
        if proposal.kind == CANCEL:
            return Outcome("OK, your appointment stays as it is.", "The patient decided to keep the appointment.")
        return Outcome("OK, your appointment keeps its original time.", "The patient decided to keep the original time.")

    def _book(self, proposal: Proposal, now: datetime) -> Outcome:
        service = proposal.service
        if not self._is_free(service, proposal.starts_at, now):
            raise BookingError("Sorry, that time is no longer available. Ask me for other times.")
        try:
            appointment = self.appointments.book(
                proposal.conversation_id, proposal.patient_name, service.name,
                proposal.starts_at, proposal.starts_at + timedelta(minutes=service.duration_min),
                remind_at=self.reminder_time(proposal.starts_at, now),
            )
        except SlotTaken:
            raise BookingError("Sorry, someone just booked that time. Ask me for other times.") from None
        log.info("Booked appointment %s for chat %s", appointment.id, proposal.conversation_id)
        summary = self.describe(service.name, proposal.starts_at, service.duration_min)
        return Outcome(
            patient_message=f"✅ Booked: {summary}.\nSee you then! The address is {self.clinic.address}.",
            agent_note=f"Booked: {summary}.",
            staff_message=f"📅 New appointment\n{summary}\nPatient: {proposal.patient_name}",
        )

    def _cancel(self, proposal: Proposal, now: datetime) -> Outcome:
        appointment = self._still_changeable(proposal, now)
        if not self.appointments.cancel(appointment.id):
            raise BookingError("This appointment was already cancelled.")
        log.info("Cancelled appointment %s for chat %s", appointment.id, proposal.conversation_id)
        summary = self.describe(appointment.service, appointment.starts_at, proposal.service.duration_min)
        return Outcome(
            patient_message=f"✅ Cancelled: {summary}.",
            agent_note=f"Cancelled: {summary}.",
            staff_message=f"❌ Appointment cancelled\n{summary}\nPatient: {appointment.patient_name}",
        )

    def _move(self, proposal: Proposal, now: datetime) -> Outcome:
        appointment = self._still_changeable(proposal, now)
        service = proposal.service
        if not self._is_free(service, proposal.starts_at, now, ignore_id=appointment.id):
            raise BookingError("Sorry, that new time is no longer available. Ask me for other times.")
        try:
            self.appointments.move(
                appointment.id, proposal.starts_at, proposal.starts_at + timedelta(minutes=service.duration_min),
                remind_at=self.reminder_time(proposal.starts_at, now),  # a new time gets a new reminder
            )
        except SlotTaken:
            raise BookingError("Sorry, someone just booked that time. Ask me for other times.") from None
        log.info("Moved appointment %s for chat %s", appointment.id, proposal.conversation_id)
        old = self._when(appointment.starts_at)
        new = self.describe(service.name, proposal.starts_at, service.duration_min)
        return Outcome(
            patient_message=f"✅ Moved: {new}.",
            agent_note=f"Moved from {old} to: {new}.",
            staff_message=f"🔁 Appointment moved\n{service.name}\nFrom: {old}\nTo: {self._when(proposal.starts_at)}\nPatient: {appointment.patient_name}",
        )

    # --- Reminders (sent by bot.py every minute) ---------------------------------
    def reminder_time(self, starts_at: datetime, now: datetime) -> datetime | None:
        """When to remind the patient, or None if that moment has already
        passed (booked at short notice) or reminders are off."""
        hours = self.clinic.booking.reminder_hours
        if hours <= 0:
            return None
        remind_at = starts_at - timedelta(hours=hours)
        return remind_at if remind_at > now else None

    def due_reminders(self) -> list[Appointment]:
        return self.appointments.due_reminders(self.clinic.now())

    def reminder(self, appointment: Appointment) -> Outcome:
        service = _service_of(appointment)
        summary = self.describe(service.name, appointment.starts_at, service.duration_min)
        if self._changeable(appointment, self.clinic.now()):
            change = "Need to cancel or move it? Just tell me here."
        else:
            change = f"Need to change it? Please call us: {self.clinic.phone}"
        return Outcome(
            patient_message=f"⏰ Reminder from {self.clinic.name}\n{summary}\nAddress: {self.clinic.address}\n\n{change}",
            agent_note=f"Sent the patient a reminder about: {summary}.",
        )

    # --- Helpers ---------------------------------------------------------------
    def describe(self, service_name: str, starts_at: datetime, duration_min: int) -> str:
        return f"{service_name}, {self._when(starts_at)} ({duration_min} min)"

    def _when(self, moment: datetime) -> str:
        local = moment.astimezone(self.clinic.timezone)
        return f"{local:%A %d %B} at {local:%H:%M}"

    def _hold(
        self, kind: str, conversation_id: str, patient_name: str, service: Service,
        starts_at: datetime, summary: str, appointment_id: int | None = None,
    ) -> None:
        self._proposals[conversation_id] = Proposal(  # replaces any older offer in this chat
            id=secrets.token_hex(4),  # random, so a button from before a restart can't match a new offer
            kind=kind,
            conversation_id=conversation_id,
            patient_name=patient_name,
            service=service,
            starts_at=starts_at,
            created_at=self.clinic.now(),
            summary=summary,
            appointment_id=appointment_id,
        )

    def _own(self, conversation_id: str, appointment_id) -> Appointment | None:
        """The appointment, but only if it's booked and belongs to this patient."""
        try:
            appointment = self.appointments.get(int(appointment_id))
        except (TypeError, ValueError):
            return None
        if appointment is None or appointment.patient_id != conversation_id or appointment.status != "booked":
            return None
        return appointment

    def _still_changeable(self, proposal: Proposal, now: datetime) -> Appointment:
        appointment = self._own(proposal.conversation_id, proposal.appointment_id)
        if appointment is None:
            raise BookingError("This appointment was already cancelled.")
        if not self._changeable(appointment, now):
            raise BookingError(f"It's too close to the appointment to change it online. Please call us: {self.clinic.phone}")
        return appointment

    def _changeable(self, appointment: Appointment, now: datetime) -> bool:
        return appointment.starts_at - now >= timedelta(hours=self.clinic.booking.change_notice_hours)

    def _busy(self, day: date, ignore_id: int | None = None) -> list[Span]:
        start = datetime.combine(day, time.min, tzinfo=self.clinic.timezone)
        booked = self.appointments.between(start, start + timedelta(days=1))
        return [(a.starts_at, a.ends_at) for a in booked if a.id != ignore_id]

    def _is_free(self, service: Service, starts_at: datetime, now: datetime, ignore_id: int | None = None) -> bool:
        day = starts_at.astimezone(self.clinic.timezone).date()
        return starts_at in day_slots(self.clinic, day, service.duration_min, self._busy(day, ignore_id), now)

    def _parse_time(self, day: str, at: str) -> datetime | None:
        try:
            return datetime.combine(date.fromisoformat(day), time.fromisoformat(at), tzinfo=self.clinic.timezone)
        except (TypeError, ValueError):
            return None

    def _bad_time(self, day: str, at: str) -> dict:
        return {"error": f"date must look like 2026-12-07 and time like 09:30, got {day!r} and {at!r}"}

    def _unknown_service(self, name: str) -> dict:
        return {"error": f"unknown service {name!r}", "services": [s.name for s in self.clinic.services]}

    def _not_theirs(self) -> dict:
        return {"error": "This patient has no such booked appointment. Use list_my_appointments to get the right appointment_id."}

    def _too_late(self) -> dict:
        hours = self.clinic.booking.change_notice_hours
        return {
            "status": "too_late_to_change_online",
            "instruction": f"Changes less than {hours:g} hours before the appointment can't be made online. Ask the patient to call {self.clinic.phone}.",
        }


def _service_of(appointment: Appointment) -> Service:
    """The service as it was booked, with the appointment's actual length."""
    minutes = int((appointment.ends_at - appointment.starts_at).total_seconds() // 60)
    return Service(appointment.service, 0.0, minutes)
