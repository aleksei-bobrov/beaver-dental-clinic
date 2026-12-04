"""
Test conversations for the clinic agent ("evals").

Sends each case in cases.yaml to the real agent and model, then checks what the
agent did: which tools it called with which arguments, and what its reply
mentions or avoids. Rerun it after every change to the prompt, the tools or the
model, to see whether anything got worse.

Run it from the telegram-bot folder:
    .venv/bin/python evals/run_evals.py               # all cases
    .venv/bin/python evals/run_evals.py toothache     # only cases whose name contains "toothache"

It uses the LLM settings from .env and your request quota (about 2-3 model
calls per case). It never posts to Telegram: hand-offs are recorded, not sent.
Bookings go to a throwaway database, never the real one.
"""

import asyncio
import logging
import re
import sys
import tempfile
from datetime import date, datetime, time, timedelta
from pathlib import Path

import yaml
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # so the bot's own modules can be imported

from agent import Agent  # noqa: E402
from booking import BookingDesk  # noqa: E402
from clinic import load_clinic  # noqa: E402
from storage import Appointments  # noqa: E402

# Free models allow 20 requests a minute. With a paid model you can set this to 0.
PAUSE_BETWEEN_CASES = 5  # seconds


def mentions(text: str, phrase) -> bool:
    """Whole-word, case-insensitive match: "AI" matches "I'm an AI" but not "said"."""
    phrase = str(phrase)
    pattern = re.escape(phrase)
    if phrase[:1].isalnum():
        pattern = r"\b" + pattern
    if phrase[-1:].isalnum():
        pattern += r"\b"
    return re.search(pattern, text, re.IGNORECASE) is not None


def check(case: dict, reply: str, calls: list[dict]) -> list[str]:
    """Compare what the agent did with what the case expects. Returns the problems found."""
    problems = []
    for tool, wanted in (case.get("must_call") or {}).items():
        wanted = wanted or {}
        if not any(c["name"] == tool and all(c["args"].get(k) == v for k, v in wanted.items()) for c in calls):
            got = ", ".join(f"{c['name']}({c['args']})" for c in calls) or "no tool calls"
            problems.append(f"expected {tool}({wanted}), got {got}")
    for tool in case.get("must_not_call") or []:
        if any(c["name"] == tool for c in calls):
            problems.append(f"{tool} should not have been called")
    for options in case.get("reply_mentions") or []:
        options = options if isinstance(options, list) else [options]
        if not any(mentions(reply, word) for word in options):
            problems.append(f"the reply should mention one of {options}")
    for word in case.get("reply_avoids") or []:
        if mentions(reply, word):
            problems.append(f"the reply mentions {word!r}, which it shouldn't")
    return problems


def book_first_free(desk: BookingDesk, conversation_id: str, service_name: str) -> None:
    """Give the eval patient an appointment at the first free time that is still
    changeable online, with an hour to spare so it stays changeable while the case runs."""
    service = desk.clinic.find_service(service_name)
    if service is None:
        raise ValueError(f"cases.yaml: unknown service {service_name!r} in booked")
    clinic = desk.clinic
    earliest = clinic.now() + timedelta(hours=clinic.booking.change_notice_hours + 1)
    for day in desk.free_times(service.name)["free"]:
        for at in day["times"]:
            start = datetime.combine(date.fromisoformat(day["date"]), time.fromisoformat(at), tzinfo=clinic.timezone)
            if start >= earliest:
                end = start + timedelta(minutes=service.duration_min)
                desk.appointments.book(conversation_id, "Eval Patient", service.name, start, end)
                return
    raise RuntimeError(f"no free time to book {service.name} for the eval")


async def run_case(agent: Agent, case: dict, conversation_id: str, desk: BookingDesk | None = None) -> tuple[str, list[str], str]:
    """Play one case. Returns (PASS / FAIL / ERROR, problems, last reply)."""
    for service_name in case.get("booked") or []:
        book_first_free(desk, conversation_id, service_name)
    calls: list[dict] = []
    reply = ""
    for text in case["messages"]:
        reply = await agent.reply(conversation_id, text, "Eval Patient")
        run = agent.last_run[conversation_id]
        if run.failed:
            # Not the agent's judgement: the model couldn't be reached, or it never finished.
            return "ERROR", ["the agent couldn't produce an answer (see the reply below)"], reply
        calls += run.tool_calls
    problems = check(case, reply, calls)
    return ("FAIL" if problems else "PASS"), problems, reply


async def main(name_filters: list[str]) -> int:
    logging.basicConfig(level=logging.WARNING)  # keep the agent's info logs out of the report
    load_dotenv(HERE.parent / ".env")
    cases = yaml.safe_load((HERE / "cases.yaml").read_text(encoding="utf-8"))
    if name_filters:
        cases = [c for c in cases if any(f in c["name"] for f in name_filters)]
    if not cases:
        print("No cases match.")
        return 1

    async def record_handoff(*args) -> bool:
        return True  # pretend the staff group got it; nothing is sent

    used = {"model_calls": 0, "input_tokens": 0, "output_tokens": 0}

    def count_usage(conversation_id: str, run) -> None:
        for key in used:
            used[key] += getattr(run, key)

    counts = {"PASS": 0, "FAIL": 0, "ERROR": 0}
    with tempfile.TemporaryDirectory() as scratch:
        clinic = load_clinic()
        desk = BookingDesk(clinic, Appointments(Path(scratch) / "evals.db"))
        agent = Agent(clinic, notify_staff=record_handoff, desk=desk, on_run=count_usage)
        print(f"Running {len(cases)} cases with {agent.model_name}\n")
        for number, case in enumerate(cases):
            if number:
                await asyncio.sleep(PAUSE_BETWEEN_CASES)
            status, problems, reply = await run_case(agent, case, f"eval-{number}", desk)
            counts[status] += 1
            print(f"{status:5}  {case['name']}")
            for problem in problems:
                print(f"       - {problem}")
            if status != "PASS":
                print(f"       reply: {reply[:300]!r}")

    print(f"\n{counts['PASS']} passed, {counts['FAIL']} failed, {counts['ERROR']} errors (out of {len(cases)})")
    print(f"Used {used['model_calls']} model calls: {used['input_tokens']:,} tokens in, {used['output_tokens']:,} out")
    if counts["ERROR"]:
        print("Errors mean the model was unavailable, not that the agent misbehaved. Try those cases again later.")
    return 0 if counts["PASS"] == len(cases) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
