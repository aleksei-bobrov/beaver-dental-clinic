"""
The agent, built with LangChain's create_agent.

create_agent runs the same loop as our hand-written version did: ask the model,
run the tools it asks for, send back the results, and repeat until there's an
answer. Middleware hooks into that loop. Here it keeps the date in the system
prompt current, trims old messages, and caps the number of model calls.

Nothing here knows about Telegram. The bot passes in a conversation id and the
patient's text, and gets back the reply text.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    ModelRequest,
    before_model,
    dynamic_prompt,
)
from langchain.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.runtime import Runtime

from booking import BookingDesk
from clinic import Clinic
from llm import make_fallback_models, make_model
from tools import NotifyStaff, PatientContext, make_tools

log = logging.getLogger("clinic-bot.agent")

MAX_MODEL_CALLS = 6  # per patient message: stops a confused model from looping
MAX_HISTORY = 20  # messages kept per chat
STAFF_PREFIX = "[Message from clinic staff]"  # marks staff replies in the agent's memory
BOOKING_PREFIX = "[Booking system]"  # marks what happened when the patient tapped a button


def system_prompt(clinic: Clinic, booking: bool = True) -> str:
    """The instructions the model gets with every call."""
    if booking:
        appointments = (
            "- Appointments: you can book them. Find out which service the patient wants (ask if unclear). "
            "Use find_free_slots to get free times and offer a few of them. Never offer a time the tool didn't return. "
            "When the patient picks one, call request_booking. The patient then gets Confirm and Cancel buttons, "
            "and the appointment is only booked when they tap Confirm, so never say it's booked before that.\n"
            "- Existing appointments: when the patient asks about their bookings or wants to cancel or move one, "
            "look them up with list_my_appointments first (don't ask them what they booked). To cancel, call "
            "request_cancellation. To move, find a new time with find_free_slots, then call request_reschedule. "
            "Either way the patient gets buttons, and nothing changes until they tap one, so never say it's "
            "cancelled or moved before that. Appointment ids are for the tools only, don't show them. "
            "If a tool says it's too late to change online, give them the phone number."
        )
        if clinic.booking.reminder_hours > 0:
            appointments += (
                f"\n- Patients automatically get a reminder in this chat {clinic.booking.reminder_hours:g} hours "
                "before each appointment."
            )
    else:
        appointments = f"- Appointments: online booking isn't available. Ask the patient to call {clinic.phone}."
    demo = f"\n- This is a demo: {clinic.name} isn't a real clinic. Say so if anyone asks." if clinic.demo else ""
    return f"""You are the AI assistant of {clinic.name}, a dental clinic. You chat with patients on Telegram.
It is now {clinic.now():%A %d %B %Y, %H:%M} at the clinic.

What you help with:
- Questions about services, prices, opening hours, the address and the phone number. Always look these up with the get_clinic_info tool. Never guess or invent prices, services or times.
{appointments}
- Medical questions, complaints, and requests to talk to a person: call the hand_off_to_staff tool, then tell the patient a staff member will reply in this chat. If the tool says staff aren't available now, say when they will reply.

Rules:
- You are an AI assistant, not a person. Say so in your first reply, and whenever someone asks.
- Never give medical advice, a diagnosis or treatment recommendations, even if asked directly. Hand medical questions off to staff instead. If it sounds urgent (severe pain, swelling, heavy bleeding, an injury), also tell them to call {clinic.phone} right away, or to get emergency care if the clinic is closed.
- If someone complains or is unhappy, apologise briefly and hand off to staff.
- Hand off once per topic. If the patient adds details about a topic you already handed off, hand off again with the new details.
- Earlier messages that start with "{STAFF_PREFIX}" were written by a staff member, not by you. Don't contradict them.
- Earlier messages that start with "{BOOKING_PREFIX}" are from the booking system: what happened when the patient tapped a button, or a reminder they were sent. Trust them.
- Only talk about the clinic. Politely decline anything else.{demo}
- Reply in the language the patient writes in.
- Keep replies short and friendly: a few sentences of plain text, no markdown.
"""


def trim(messages: list) -> list | None:
    """Keep about the last MAX_HISTORY messages, starting at a patient message so
    no tool result is left without the request that produced it.
    Returns None when nothing needs trimming."""
    if len(messages) <= MAX_HISTORY:
        return None
    recent = messages[-MAX_HISTORY:]
    for i, message in enumerate(recent):
        if isinstance(message, HumanMessage):
            return recent[i:]
    return None  # one very long turn: leave it alone rather than cut it mid-way


@dataclass
class RunInfo:
    """What happened while answering the latest message. The evals check it,
    and the usage log saves it (without the tool arguments)."""

    tool_calls: list[dict] = field(default_factory=list)  # [{"name": ..., "args": {...}}]
    failed: bool = False  # True when the patient got a "trouble answering" message
    model_calls: int = 0
    input_tokens: int = 0  # what we sent the model: prompt, history, tool results
    output_tokens: int = 0  # what the model wrote back


def _name(model: Any) -> str:
    return getattr(model, "model_name", None) or getattr(model, "model", None) or "unknown"


class Agent:
    def __init__(
        self,
        clinic: Clinic,
        notify_staff: NotifyStaff | None = None,
        desk: BookingDesk | None = None,
        model: Any = None,
        fallbacks: list | None = None,
        on_run: Callable[[str, RunInfo], None] | None = None,
    ):
        self.clinic = clinic
        self.on_run = on_run  # called after every reply, e.g. to save usage
        booking = desk is not None
        self.model = model if model is not None else make_model()
        fallbacks = fallbacks if fallbacks is not None else make_fallback_models()
        self.model_name = _name(self.model)
        if fallbacks:
            self.model_name += " (backups: " + ", ".join(_name(m) for m in fallbacks) + ")"

        @dynamic_prompt
        def current_system_prompt(request: ModelRequest) -> str:
            # Rebuilt before every model call, so the date and time are always current.
            return system_prompt(clinic, booking)

        @before_model
        def trim_history(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
            # Long chats would otherwise make every call bigger and more expensive.
            kept = trim(state["messages"])
            if kept is None:
                return None
            return {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *kept]}

        middleware = [
            current_system_prompt,
            trim_history,
            ModelCallLimitMiddleware(run_limit=MAX_MODEL_CALLS, exit_behavior="end"),
        ]
        if fallbacks:
            # When the main model fails (a busy free model, an outage), try the
            # backups in order before giving up.
            middleware.append(ModelFallbackMiddleware(*fallbacks))

        self._graph = create_agent(
            model=self.model,
            tools=make_tools(clinic, notify_staff, desk),
            middleware=middleware,
            # Per-run facts for the tools (who the patient is). The model doesn't see them.
            context_schema=PatientContext,
            # Conversation memory per chat ("thread"). It lives in RAM, so a
            # restart clears it. Appointments themselves are saved in the database.
            checkpointer=InMemorySaver(),
        )
        self._threads: dict[str, str] = {}
        self._thread_numbers = itertools.count(1)
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        # Things that happened outside the conversation (staff replies, button
        # taps), waiting to be added to the agent's memory. See _note.
        self._notes: dict[str, list[str]] = defaultdict(list)
        self.last_run: dict[str, RunInfo] = {}

    def add_staff_message(self, conversation_id: str, text: str) -> None:
        """Staff wrote to this patient (from the staff group)."""
        self._note(conversation_id, f"{STAFF_PREFIX} {text}")

    def add_booking_note(self, conversation_id: str, text: str) -> None:
        """News from the booking system: a button the patient tapped, or a reminder they were sent."""
        self._note(conversation_id, f"{BOOKING_PREFIX} {text}")

    def _note(self, conversation_id: str, text: str) -> None:
        # Added to the agent's memory just before the patient's next message,
        # so the agent knows what happened in between.
        self._notes[conversation_id].append(text)

    def forget(self, conversation_id: str) -> None:
        """Start the conversation over (used by /start): a new thread has no history."""
        self._threads[conversation_id] = f"{conversation_id}-{next(self._thread_numbers)}"

    def _thread_id(self, conversation_id: str) -> str:
        if conversation_id not in self._threads:
            self.forget(conversation_id)
        return self._threads[conversation_id]

    async def reply(self, conversation_id: str, text: str, patient_name: str = "") -> str:
        # One message at a time per chat, so two quick messages can't mix up its history.
        async with self._locks[conversation_id]:
            config = {"configurable": {"thread_id": self._thread_id(conversation_id)}}
            notes = self._notes.pop(conversation_id, [])
            new_messages = [{"role": "assistant", "content": note} for note in notes]
            new_messages.append({"role": "user", "content": text})
            context = PatientContext(conversation_id=conversation_id, patient_name=patient_name or "unknown")
            try:
                result = await self._graph.ainvoke({"messages": new_messages}, config=config, context=context)
            except Exception as error:
                log.exception("Agent run failed%s", _error_details(error))
                self._finish(conversation_id, RunInfo(failed=True))
                # The thread may be left half-finished (say, a tool request with
                # no result), which would break the next call. Start fresh instead.
                self.forget(conversation_id)
                return (
                    "Sorry, I'm having trouble answering right now. "
                    f"Please try again in a minute, or call us: {self.clinic.phone}"
                )
            messages = result["messages"]
            answer = final_text(messages)
            self._finish(conversation_id, run_info(messages, failed=not answer))
            if not answer:
                log.warning("No final answer (model call limit reached, or an empty reply)")
                self.forget(conversation_id)
                return f"Sorry, I couldn't work that out. Please call us: {self.clinic.phone}"
            return answer

    def _finish(self, conversation_id: str, run: RunInfo) -> None:
        self.last_run[conversation_id] = run
        # Tool names only, never their arguments: those can contain what the
        # patient said (a hand-off summary), and logs aren't the place for health data.
        log.info(
            "Chat %s: %d model calls, %d tokens in, %d out, tools: %s%s",
            conversation_id, run.model_calls, run.input_tokens, run.output_tokens,
            ", ".join(call["name"] for call in run.tool_calls) or "none", " (failed)" if run.failed else "",
        )
        if self.on_run is not None:
            try:
                self.on_run(conversation_id, run)
            except Exception:  # a usage-log problem mustn't cost the patient their answer
                log.exception("Couldn't record the run")


def _error_details(error: Exception) -> str:
    """API errors often carry the useful part (which upstream provider failed,
    and why) in the response body, not in the short error message."""
    for attribute in ("body", "data"):
        value = getattr(error, attribute, None)
        if value:
            return f" | {attribute}: {str(value)[:500]}"
    return ""


def final_text(messages: list) -> str:
    """The text of the model's last message, if it's a finished answer."""
    last = messages[-1] if messages else None
    if not isinstance(last, AIMessage) or last.tool_calls:
        return ""
    content = last.content
    if isinstance(content, str):
        return content.strip()
    # Some providers send a list of content blocks: keep only the text ones.
    return "".join(
        block.get("text", "") for block in content if isinstance(block, dict) and block.get("type") == "text"
    ).strip()


def _since_patient(messages: list) -> list:
    """The messages produced while answering the latest patient message."""
    start = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0)
    return messages[start:]


def tool_calls_since_patient(messages: list) -> list[dict]:
    return [
        {"name": call["name"], "args": call["args"]}
        for message in _since_patient(messages)
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    ]


def run_info(messages: list, failed: bool) -> RunInfo:
    """Count the model calls, tokens and tool calls for the latest patient message.
    Every model reply is an AIMessage, and LangChain puts the token counts in
    its usage_metadata in the same format for every provider."""
    replies = [m for m in _since_patient(messages) if isinstance(m, AIMessage)]
    usage = [m.usage_metadata or {} for m in replies]
    return RunInfo(
        tool_calls=tool_calls_since_patient(messages),
        failed=failed,
        model_calls=len(replies),
        input_tokens=sum(u.get("input_tokens") or 0 for u in usage),
        output_tokens=sum(u.get("output_tokens") or 0 for u in usage),
    )
