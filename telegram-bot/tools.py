"""
The tools the agent can use.

A tool is an ordinary Python function. LangChain's @tool decorator turns its
name, docstring and type hints into the description (a JSON schema) that the
model sees. So the docstring is written for the model: it's how the model
decides when to use the tool and what to pass in.
"""

import json
import logging
from dataclasses import dataclass
from typing import Awaitable, Callable, Literal, Optional

from langchain.tools import ToolRuntime, tool

from booking import BookingDesk
from clinic import DAY_NAMES, DAYS, Clinic

log = logging.getLogger("clinic-bot.tools")

Topic = Literal["services_and_prices", "opening_hours", "contacts"]
Reason = Literal["medical", "complaint", "wants_a_person"]

# Sends a hand-off to the staff: (conversation_id, patient_name, reason, summary) -> delivered?
# The Telegram code provides it, so the tools don't need to know about Telegram.
NotifyStaff = Callable[[str, str, str, str], Awaitable[bool]]


@dataclass
class PatientContext:
    """Facts about the current patient that tools need but the model doesn't see.
    The agent passes this in with every run (LangChain calls it "runtime context")."""

    conversation_id: str
    patient_name: str


def make_tools(
    clinic: Clinic,
    notify_staff: Optional[NotifyStaff] = None,
    desk: Optional[BookingDesk] = None,
) -> list:
    """Build the tools for one clinic. Returns a list for create_agent.
    The booking tools are only included when there's a booking desk."""

    @tool
    def get_clinic_info(topic: Topic) -> str:
        """Look up facts about the clinic. Use it whenever the patient asks about
        services, prices, opening hours, the address or the phone number.
        Never answer those from memory.

        topic: services_and_prices gives every service with its price and duration.
        opening_hours gives the hours of each weekday, the current date and time
        at the clinic, and whether it's open now. contacts gives the address and
        phone number.
        """
        return json.dumps(clinic_info(clinic, topic), ensure_ascii=False)

    @tool
    async def hand_off_to_staff(reason: Reason, summary: str, runtime: ToolRuntime[PatientContext]) -> str:
        """Pass the conversation to the clinic's staff, who will reply in this chat.
        Use it when the patient asks a medical question (symptoms, pain, treatment,
        medication), complains or is unhappy, or asks to talk to a person.

        reason: medical, complaint or wants_a_person.
        summary: one or two sentences in English telling the staff what the
        patient needs. Include the key details the patient gave.
        """
        patient = runtime.context
        delivered = False
        if notify_staff is not None:
            try:
                delivered = await notify_staff(patient.conversation_id, patient.patient_name, reason, summary)
            except Exception:
                log.exception("Hand-off to staff failed")
        return json.dumps(handoff_result(clinic, delivered), ensure_ascii=False)

    tools = [get_clinic_info, hand_off_to_staff]
    if desk is None:
        return tools

    @tool
    def find_free_slots(service: str, date: str = "") -> str:
        """Find free appointment times for a service. Use it before offering any
        times, and never offer a time it didn't return.

        service: the service's name, e.g. "Professional cleaning".
        date: a specific day as YYYY-MM-DD. Leave it empty to get the next days
        that have free times.
        """
        return json.dumps(desk.free_times(service, date or None), ensure_ascii=False)

    @tool
    def request_booking(service: str, date: str, time: str, runtime: ToolRuntime[PatientContext]) -> str:
        """Prepare a booking once the patient has chosen a service and one of the
        free times. The patient then gets Confirm and Cancel buttons, and the
        appointment is only booked when they tap Confirm.

        date: the day as YYYY-MM-DD. time: the start time as HH:MM (24-hour clock).
        """
        patient = runtime.context
        result = desk.propose_booking(patient.conversation_id, patient.patient_name, service, date, time)
        return json.dumps(result, ensure_ascii=False)

    # The patient's own appointments. Which patient comes from the runtime
    # context, never from the model, so nobody can see or change someone else's.
    @tool
    def list_my_appointments(runtime: ToolRuntime[PatientContext], include_past: bool = False) -> str:
        """List this patient's appointments, with the appointment_id needed to
        cancel or move one. Use it whenever the patient asks about their bookings.

        include_past: also list past appointments.
        """
        return json.dumps(desk.my_appointments(runtime.context.conversation_id, include_past), ensure_ascii=False)

    @tool
    def request_cancellation(appointment_id: int, runtime: ToolRuntime[PatientContext]) -> str:
        """Prepare cancelling one of this patient's appointments (appointment_id
        from list_my_appointments). The patient then gets buttons, and the
        appointment is only cancelled when they confirm.
        """
        patient = runtime.context
        result = desk.propose_cancel(patient.conversation_id, patient.patient_name, appointment_id)
        return json.dumps(result, ensure_ascii=False)

    @tool
    def request_reschedule(appointment_id: int, date: str, time: str, runtime: ToolRuntime[PatientContext]) -> str:
        """Prepare moving one of this patient's appointments (appointment_id from
        list_my_appointments) to a new free time from find_free_slots. The
        patient then gets buttons, and it only moves when they confirm.

        date: the new day as YYYY-MM-DD. time: the new start time as HH:MM (24-hour clock).
        """
        patient = runtime.context
        result = desk.propose_move(patient.conversation_id, patient.patient_name, appointment_id, date, time)
        return json.dumps(result, ensure_ascii=False)

    return tools + [find_free_slots, request_booking, list_my_appointments, request_cancellation, request_reschedule]


def handoff_result(clinic: Clinic, delivered: bool) -> dict:
    """What the model learns after a hand-off, so it can tell the patient what happens next."""
    if not delivered:
        return {
            "status": "not_delivered",
            "instruction": f"Staff couldn't be notified. Ask the patient to call {clinic.phone}.",
        }
    if clinic.is_open():
        return {"status": "delivered", "staff_available_now": True}
    next_open = clinic.next_opening()
    return {
        "status": "delivered",
        "staff_available_now": False,
        "staff_reply_expected_from": f"{next_open:%A %d %B, %H:%M}" if next_open else "the next working day",
    }


def clinic_info(clinic: Clinic, topic: str) -> dict:
    """The facts themselves. A plain function, so it's easy to test without LangChain."""
    if topic == "services_and_prices":
        return {
            "services": [
                {"name": s.name, "price": clinic.format_price(s.price), "duration_minutes": s.duration_min}
                for s in clinic.services
            ]
        }
    if topic == "opening_hours":
        hours = {}
        for day in DAYS:
            slot = clinic.hours[day]
            hours[DAY_NAMES[day]] = "closed" if slot is None else f"{slot[0]:%H:%M}-{slot[1]:%H:%M}"
        return {
            "now_at_clinic": f"{clinic.now():%A %d %B %Y, %H:%M}",
            "open_now": clinic.is_open(),
            "hours": hours,
        }
    if topic == "contacts":
        return {"name": clinic.name, "address": clinic.address, "phone": clinic.phone}
    return {"error": f"unknown topic {topic!r}. Use services_and_prices, opening_hours or contacts."}
