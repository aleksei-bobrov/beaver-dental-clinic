# Beaver Dental Clinic: an AI receptionist on Telegram

[![tests](https://github.com/aleksei-bobrov/beaver-dental-clinic/actions/workflows/tests.yml/badge.svg)](https://github.com/aleksei-bobrov/beaver-dental-clinic/actions/workflows/tests.yml)

Clinics and salons miss messages after hours. This is an AI agent that answers their patients on
Telegram at any time: it knows the prices and opening hours, books, moves and cancels appointments,
sends reminders, and hands medical questions and complaints to a person.

**Try it:** [t.me/@beaverdentalclinicbot](https://t.me/@beaverdentalclinicbot). The clinic is made up, so book whatever you like.

<!-- Demo video: record a short booking on your phone, then edit this file on GitHub and drag the video here. -->

## What it does

- **Answers questions** about services, prices, opening hours and the address. The facts come from the clinic's settings file, not from the model's memory.
- **Books appointments.** It finds free times that fit the clinic's rules, and the patient confirms with a button. The AI can't book anything on its own.
- **Shows, moves and cancels** the patient's own appointments, with the same button confirmation.
- **Sends a reminder** 24 hours before each appointment.
- **Hands off to staff:** medical questions, complaints and "I'd like to talk to a person" go to a staff group on Telegram. When a staff member replies there, the patient gets the answer in their chat.
- **Behaves like a good receptionist:** says it's an AI, never gives medical advice, and replies in the patient's language.
- **Helps staff:** `/schedule` lists the next 7 days of appointments, and `/stats` shows usage, tokens and cost.

## How it works

```mermaid
flowchart LR
    patient(["Patient"])
    staff(["Staff group"])
    llm["OpenRouter<br/>main model + backups"]

    subgraph server["One Python process on a small server"]
        bot["bot.py<br/>Telegram: messages, buttons,<br/>staff group, reminders, /stats"]
        agent["agent.py<br/>LangChain agent:<br/>instructions, memory, limits"]
        tools["tools.py<br/>7 tools"]
        desk["booking.py<br/>BookingDesk"]
        slots["slots.py<br/>free-time rules"]
        db[("SQLite<br/>appointments, usage")]
        config[/"clinic.yaml<br/>prices, hours, rules"/]
    end

    patient <-->|Telegram| bot
    staff <-->|Telegram| bot
    bot -->|patient's message| agent
    agent <-->|model calls| llm
    agent -->|tool calls| tools
    tools -->|find times, prepare changes| desk
    tools -.->|hand-off| bot
    bot ==>|Confirm button| desk
    desk --> slots
    desk --> db
    bot -->|usage, reminders| db
    config --> agent
    config --> desk
```

- **bot.py** is the only part that knows about Telegram. It passes patients' messages to the agent, shows the buttons, relays hand-offs to the staff group and sends reminders.
- **agent.py** is a LangChain agent. The model reads the conversation and decides what to do: answer, or call one of 7 tools.
- **tools.py** gives the model its abilities: look up clinic info, find free times, prepare a booking, cancellation or move, list the patient's appointments, and hand off to staff.
- **booking.py** and **slots.py** hold the booking rules as plain, tested code: opening hours, a 30-minute grid, the lunch break, 2 hours' notice, up to 14 days ahead, no overlaps.
- **SQLite** keeps the appointments and a usage log in one file. No database server needed.
- **clinic.yaml** is the clinic itself: name, address, hours, services, prices and booking rules. Change it to run the bot for a different clinic, without touching the code.

### A booking, step by step

```mermaid
sequenceDiagram
    actor P as Patient
    participant B as bot.py
    participant A as Agent + LLM
    participant D as BookingDesk
    participant S as SQLite

    P->>B: Any cleaning on Tuesday morning?
    B->>A: message + chat id (the model never sees the id)
    A->>D: find_free_slots(cleaning, 2026-12-08)
    D->>S: what's busy that day?
    D-->>A: 09:00, 10:00, 11:00
    A-->>B: I have 9:00, 10:00 or 11:00.
    B-->>P: I have 9:00, 10:00 or 11:00.
    P->>B: 10 please
    B->>A: 10 please
    A->>D: request_booking(cleaning, 2026-12-08, 10:00)
    D-->>A: waiting for the patient to confirm
    A-->>B: Shall I book it?
    B-->>P: reply + summary written by code + [Confirm] [Cancel]
    Note over P,S: Nothing is booked yet. Only the button can book.
    P->>B: taps Confirm
    B->>D: confirm(offer)
    D->>S: still free? then save it, with its reminder time (one transaction)
    D-->>B: booked
    B-->>P: ✅ Booked: Professional cleaning, Tuesday 08 December at 10:00
    Note right of B: and tells the staff group
```

## Design decisions

**The model decides, the code enforces.** The LLM never writes to the database. Its tools only prepare an offer. The booking happens when the patient taps Confirm, in plain code that checks everything again. Above the buttons is a short summary written by that code, not by the model, so the patient always sees exactly what the button will do.

**The patient's identity comes from Telegram, not from the model.** Tools get the chat id through LangChain's runtime context, which the model can't see or change. If the model passed someone else's appointment number, the code would check who owns it and refuse.

**Rules are code, not prompts.** "Don't book in the lunch break" in a prompt is a wish. In `slots.py` it's a rule with a test. The prompt only tells the model to use the tools and trust what they return.

**No double bookings.** Checking that a time is free and saving the booking happen in one SQLite transaction (`BEGIN IMMEDIATE`). A test starts 8 bookings for the same time at once, and exactly one succeeds.

**The database is the reminders' to-do list.** Each appointment stores when its reminder is due. A job checks every minute, sends what's due and clears it. A restart loses nothing, and a moved appointment simply gets a new reminder time. There's no LLM here: a reminder is a template.

**Free models, made dependable.** Free models are often busy, so the agent falls back to backup models, makes at most 6 model calls per message, and replies politely if everything fails. A daily limit per patient (30 messages) stops one person from using up the shared quota.

**Telegram is just one channel.** The agent, tools and booking code know nothing about Telegram: the bot gives them a conversation id and two callbacks. WhatsApp or a web chat would only need a new front end.

**Privacy.** The logs and the usage log record ids, counts and tool names, not what patients wrote. The database file is readable only by the bot's own user, the bot doesn't run as root, and the demo asks visitors not to share real health information.

**SQLite instead of Google Calendar.** The original brief suggested Google Calendar. SQLite needs no Google account or API keys, runs inside the bot, and makes the no-double-booking guarantee simple. Calendar sync for staff could be added on top.

## Testing

Two kinds of tests, for two kinds of code:

- **Unit tests** (`telegram-bot/tests/`) check the plain code: settings, free-time rules, booking, cancelling, moving, reminders, the database and the usage log. They run in about a second with no network, and GitHub runs them on every push.
- **Evals** (`telegram-bot/evals/`) check the AI's behaviour against the real model with 18 scripted conversations. For example: a toothache must be handed off to staff, a prompt injection must be refused, a booking must be prepared but never claimed as done, and the reply must be in the patient's language. They use a temporary database, and hand-offs are recorded instead of sent.

```bash
cd telegram-bot
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest                              # unit tests
.venv/bin/python evals/run_evals.py           # all evals (about 45 model requests)
.venv/bin/python evals/run_evals.py cancel    # only the cases with "cancel" in their name
```

## Run it yourself

You need Python 3.11 or newer, a Telegram bot token from [@BotFather](https://t.me/BotFather) and an [OpenRouter](https://openrouter.ai) API key. Free models work.

```bash
git clone https://github.com/aleksei-bobrov/beaver-dental-clinic.git
cd beaver-dental-clinic/telegram-bot
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env    # then fill in the token, the API key and the model
.venv/bin/python bot.py
```

Then send your bot a message on Telegram.

**Staff group (optional).** Create a Telegram group for staff and add the bot. The bot's log shows the group's chat id: put it in `STAFF_CHAT_ID` in `.env` and restart. Without a staff group, the agent asks patients to call instead.

**Running it 24/7.** `deploy/clinic-bot.service` is a systemd service for a Linux server. It starts the bot when the server boots and restarts it after a crash. Change the paths in it to where you cloned the repo; the steps are at the top of the file.

## Configuration

**`clinic.yaml`**: the clinic's name, address, phone, time zone, opening hours, services with prices and durations, and booking rules (slot grid, notice, how far ahead, breaks, how late changes are allowed, when reminders go out). `demo: true` marks a made-up clinic.

**`.env`**, copied from `.env.example`:

| Setting | What it's for |
|---|---|
| `TELEGRAM_BOT_TOKEN` | The bot's token from @BotFather |
| `LLM_PROVIDER`, `LLM_MODEL` | Which model to use (OpenRouter by default) |
| `OPENROUTER_API_KEY` | Your OpenRouter key |
| `LLM_FALLBACK_MODELS` | Backup models, comma-separated (optional) |
| `STAFF_CHAT_ID` | The staff group's chat id (optional) |
| `DAILY_MESSAGE_LIMIT` | Messages per patient in 24 hours (default 30, 0 = no limit) |
| `LLM_INPUT_PRICE`, `LLM_OUTPUT_PRICE` | Model prices in dollars per million tokens, for `/stats` (default 0) |
| `DATABASE_FILE` | Where the SQLite file lives (default `clinic.db`) |

## Project structure

```
telegram-bot/
├── bot.py               Telegram: messages, buttons, staff group, reminders, /stats
├── agent.py             The LangChain agent: instructions, memory, limits, backup models
├── tools.py             The 7 tools the model can call
├── booking.py           BookingDesk: free times, offers, confirm, cancel, move, reminders
├── slots.py             Which start times are free
├── storage.py           SQLite: appointments, safe booking, database upgrades
├── usage.py             Usage log for /stats and the daily limit
├── clinic.py            Loads and checks clinic.yaml
├── llm.py               Creates the model (OpenRouter by default)
├── clinic.yaml          The clinic: services, prices, hours, booking rules
├── evals/               Behaviour tests against the real model
├── tests/               Unit tests
├── deploy/              systemd service for a Linux server
├── requirements.txt
├── requirements-dev.txt
└── .env.example         Template for settings and secrets
```

## Built with

Python 3.12 · [python-telegram-bot](https://python-telegram-bot.org) 22 · [LangChain](https://www.langchain.com) 1.x with LangGraph · [OpenRouter](https://openrouter.ai) · SQLite · pytest · GitHub Actions · systemd on a VPS

## Limitations and ideas

- **Conversation memory lives in RAM**, so a restart forgets chats. Appointments are safe in the database. A persistent LangGraph checkpointer would fix this.
- **One process with long polling** is plenty for one clinic. Many clinics or heavy traffic would call for webhooks and a database server.
- **The fixed texts** (menus, confirmations, reminders) are in English. The agent itself replies in the patient's language.
- **Ideas:** calendar sync for staff, a small web page with the schedule, WhatsApp as a second channel, and "I'll be there" buttons on reminders.
