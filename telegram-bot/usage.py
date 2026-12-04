"""
The usage log: one row for each patient message the agent answered, with how
many model calls and tokens it took and which tools it used. No message text
is stored, only counts.

It powers /stats in the staff group, and the daily message limit that stops a
single person from using up the whole LLM budget. It lives in the same SQLite
file as the appointments, in its own table.
"""

from __future__ import annotations

import os
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # only for the type hints, so this file doesn't need LangChain
    from agent import RunInfo

SCHEMA = """
CREATE TABLE IF NOT EXISTS agent_runs (
    id            INTEGER PRIMARY KEY,
    chat_id       TEXT NOT NULL,
    at            TEXT NOT NULL,     -- UTC
    model_calls   INTEGER NOT NULL,
    input_tokens  INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    tools         TEXT NOT NULL,     -- names of the tools used, comma-separated
    failed        INTEGER NOT NULL   -- 1 if the patient got a "trouble answering" message
);
CREATE INDEX IF NOT EXISTS agent_runs_by_chat ON agent_runs (chat_id, at);
"""


@dataclass
class Usage:
    """Totals for a period of time."""

    patients: int = 0
    messages: int = 0
    failed: int = 0
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    tools: Counter = field(default_factory=Counter)  # tool name -> times used

    def cost(self, input_price: float, output_price: float) -> float:
        """Estimated cost in dollars. Prices are per million tokens, as providers list them."""
        return (self.input_tokens * input_price + self.output_tokens * output_price) / 1_000_000


class UsageLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        is_new = not self.path.exists()
        with closing(self._connect()) as db:
            db.executescript(SCHEMA)
        if is_new:
            os.chmod(self.path, 0o600)  # same file as the appointments: only the bot's user may read it

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, isolation_level=None)
        db.row_factory = sqlite3.Row
        return db

    def record(self, chat_id: str, run: RunInfo, at: datetime | None = None) -> None:
        """Save one answered message. The agent calls this after every reply."""
        tools = ",".join(call["name"] for call in run.tool_calls)
        with closing(self._connect()) as db:
            db.execute(
                "INSERT INTO agent_runs (chat_id, at, model_calls, input_tokens, output_tokens, tools, failed)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (chat_id, _utc(at or datetime.now(timezone.utc)), run.model_calls,
                 run.input_tokens, run.output_tokens, tools, int(run.failed)),
            )

    def messages_since(self, chat_id: str, since: datetime) -> int:
        """How many messages this chat sent the agent since a moment."""
        with closing(self._connect()) as db:
            (count,) = db.execute(
                "SELECT COUNT(*) FROM agent_runs WHERE chat_id = ? AND at >= ?", (chat_id, _utc(since))
            ).fetchone()
        return count

    def since(self, since: datetime) -> Usage:
        """Totals for everything since a moment."""
        with closing(self._connect()) as db:
            rows = db.execute("SELECT * FROM agent_runs WHERE at >= ?", (_utc(since),)).fetchall()
        usage = Usage(patients=len({row["chat_id"] for row in rows}), messages=len(rows))
        for row in rows:
            usage.failed += row["failed"]
            usage.model_calls += row["model_calls"]
            usage.input_tokens += row["input_tokens"]
            usage.output_tokens += row["output_tokens"]
            usage.tools.update(name for name in row["tools"].split(",") if name)
        return usage


def _utc(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")
