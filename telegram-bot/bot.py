"""
Clinic AI agent on Telegram. Typed messages go to the LLM agent, which answers
questions, books, moves and cancels appointments (the patient confirms each
change with a button), and hands medical questions and complaints off to staff
in a Telegram group. Reminders go out automatically before each appointment.
The menu buttons stay as instant shortcuts that don't use the LLM.

Run it:
    1. Copy .env.example to .env and fill in the Telegram token and the LLM settings.
    2. pip install -r requirements.txt
    3. python bot.py
"""

import asyncio
import contextlib
import logging
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv
from telegram import BotCommand, BotCommandScopeChat, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction
from telegram.error import BadRequest, Forbidden, TelegramError
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    ChatMemberHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from agent import Agent
from booking import BookingDesk, BookingError
from clinic import load_clinic
from storage import Appointments
from usage import Usage, UsageLog

# --- Logging ----------------------------------------------------------------
logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
# httpx logs every request URL, and Telegram URLs contain your token. Keep it quiet.
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("clinic-bot")

# --- Configuration ----------------------------------------------------------
load_dotenv()
TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
if not TOKEN:
    raise SystemExit(
        "TELEGRAM_BOT_TOKEN is not set. Copy .env.example to .env and paste your token there."
    )

def _staff_chat_id() -> int | None:
    value = os.getenv("STAFF_CHAT_ID", "").strip()
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        raise SystemExit(f"STAFF_CHAT_ID must be a number like -1001234567890, got {value!r}") from None


# The Telegram group where staff get hand-offs. Optional: without it the agent
# asks patients to call instead.
STAFF_CHAT_ID = _staff_chat_id()


def _env_number(name: str, default: float) -> float:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        number = float(value)
    except ValueError:
        raise SystemExit(f"{name} must be a number, got {value!r}") from None
    if number < 0:
        raise SystemExit(f"{name} can't be negative, got {value!r}")
    return number


# The most messages one patient can send the agent in 24 hours, so a single
# person can't use up the whole LLM budget. 0 means no limit.
DAILY_MESSAGE_LIMIT = int(_env_number("DAILY_MESSAGE_LIMIT", 30))
# The model's prices in dollars per million tokens, for the cost estimate in
# /stats. Free models cost nothing, so these default to 0.
INPUT_PRICE = _env_number("LLM_INPUT_PRICE", 0)
OUTPUT_PRICE = _env_number("LLM_OUTPUT_PRICE", 0)

# Set in main(). notify_staff needs it to post in the staff group.
APP: Application | None = None


# --- Hand-off to staff ------------------------------------------------------
# Every hand-off message ends with this line. When staff reply to the message,
# the bot reads the patient's ID from it, so it knows where to send the reply.
PATIENT_ID_LINE = "Patient ID: {}"
PATIENT_ID_PATTERN = re.compile(r"Patient ID: (\d+)")
REASON_LABELS = {
    "medical": "🩺 Medical question",
    "complaint": "😟 Complaint",
    "wants_a_person": "🙋 Wants to talk to a person",
}


async def post_to_staff(text: str) -> bool:
    """Post a message in the staff group. Returns whether it was delivered."""
    if STAFF_CHAT_ID is None or APP is None:
        log.warning("Can't post to staff: STAFF_CHAT_ID isn't set in .env")
        return False
    try:
        await APP.bot.send_message(STAFF_CHAT_ID, text)
    except TelegramError:
        log.exception("Couldn't post in the staff group")
        return False
    return True


async def notify_staff(conversation_id: str, patient_name: str, reason: str, summary: str) -> bool:
    """Post a hand-off in the staff group. The agent's hand_off_to_staff tool calls this."""
    text = (
        f"{REASON_LABELS.get(reason, '🔔 Hand-off')}\n"
        f"From: {patient_name}\n\n"
        f"{summary}\n\n"
        "↩️ Reply to this message to answer the patient.\n"
        f"{PATIENT_ID_LINE.format(conversation_id)}"
    )
    delivered = await post_to_staff(text)
    if delivered:
        log.info("Handed off chat %s to staff (%s)", conversation_id, reason)
    return delivered


# Read once at startup, so restart the bot after editing clinic.yaml or .env.
CLINIC = load_clinic()
# The appointments database: one file, created on first start
DATABASE_FILE = Path(os.getenv("DATABASE_FILE") or Path(__file__).with_name("clinic.db"))
DESK = BookingDesk(CLINIC, Appointments(DATABASE_FILE))
# Every answered message is counted (tokens, tools), for /stats and the daily limit
USAGE = UsageLog(DATABASE_FILE)
AGENT = Agent(CLINIC, notify_staff=notify_staff, desk=DESK, on_run=USAGE.record)

# --- Screens (the button shortcuts) -----------------------------------------
# Every button carries a hidden "callback data" string. When someone taps it,
# Telegram sends that string back to the bot as a callback query.
MENU, PRICES, HOURS, CONTACTS, BOOK = "menu", "prices", "hours", "contacts", "book"


def main_menu() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("💰 Prices", callback_data=PRICES),
                InlineKeyboardButton("🕒 Opening hours", callback_data=HOURS),
            ],
            [InlineKeyboardButton("📍 Address & phone", callback_data=CONTACTS)],
            [InlineKeyboardButton("📅 Book an appointment", callback_data=BOOK)],
        ]
    )


def back_to_menu() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([[InlineKeyboardButton("⬅️ Back to menu", callback_data=MENU)]])


def menu_text() -> str:
    # Saying up front that this is an AI is required by Anthropic's usage policy
    # for external-facing products, and it's good practice with any provider.
    text = (
        f"Hi! I'm the AI assistant of {CLINIC.name}.\n"
        "Ask me anything about our services, prices or opening hours, or tap a button."
    )
    if CLINIC.demo:
        # Free models may keep what people type, so real health details don't belong here
        text += (
            f"\n\n🧪 This is a demo: {CLINIC.name} isn't a real clinic, so bookings here are just "
            "for trying it out. Please don't share real health information."
        )
    return text


def booking_text() -> str:
    return (
        "Just tell me which service you'd like and roughly when, for example:\n"
        "\"A cleaning next Tuesday morning\" or \"The first free consultation\".\n\n"
        "You can also ask me to show, move or cancel your appointments."
    )


# One place that says what each screen shows: (text, buttons).
SCREENS = {
    MENU: (menu_text, main_menu),
    PRICES: (CLINIC.prices_text, back_to_menu),
    HOURS: (CLINIC.hours_text, back_to_menu),
    CONTACTS: (CLINIC.contacts_text, back_to_menu),
    BOOK: (booking_text, back_to_menu),
}


# --- Handlers ---------------------------------------------------------------
async def send_screen(update: Update, screen: str) -> None:
    text, buttons = SCREENS[screen]
    await update.effective_message.reply_text(text(), reply_markup=buttons())


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    AGENT.forget(str(update.effective_chat.id))  # /start begins a fresh conversation
    await send_screen(update, MENU)


async def prices(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await send_screen(update, PRICES)


async def hours(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await send_screen(update, HOURS)


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_text(
        "Just type what you need, for example:\n"
        "\"How much is a cleaning, and are you open on Saturday?\"\n"
        "\"Book a consultation next Tuesday morning\"\n"
        "\"Move my appointment to Friday\"\n\n"
        "/start - start over\n"
        "/prices - prices\n"
        "/hours - opening hours"
    )


async def on_button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Runs when someone taps any button. query.data says which one."""
    query = update.callback_query
    # Tell Telegram the tap arrived; otherwise the button shows a loading spinner.
    await query.answer()
    text, buttons = SCREENS.get(query.data, SCREENS[MENU])
    try:
        # Change the message the button belongs to, so the menu updates in place.
        await query.edit_message_text(text(), reply_markup=buttons())
    except BadRequest as error:
        # A fast double tap asks for the screen that's already showing. That's fine.
        if "not modified" not in str(error).lower():
            raise


@contextlib.asynccontextmanager
async def typing_indicator(context: ContextTypes.DEFAULT_TYPE, chat_id: int):
    """Show "typing..." while the agent thinks. Telegram hides it after about
    5 seconds, so keep sending it until the answer is ready."""

    async def keep_typing() -> None:
        while True:
            with contextlib.suppress(TelegramError):  # a missed indicator isn't worth failing over
                await context.bot.send_chat_action(chat_id, ChatAction.TYPING)
            await asyncio.sleep(4)

    task = asyncio.create_task(keep_typing())
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


def patient_name(update: Update) -> str:
    """How the patient appears to staff, e.g. "Anna Smith (@anna)"."""
    user = update.effective_user
    if user is None:
        return "unknown"
    return f"{user.full_name} (@{user.username})" if user.username else user.full_name


async def chat(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Typed messages: the agent answers. If it just prepared a booking,
    cancellation or move, the reply gets buttons to confirm it or not."""
    chat_id = update.effective_chat.id
    if over_daily_limit(str(chat_id)):
        log.info("Chat %s reached the daily message limit", chat_id)
        await update.effective_message.reply_text(
            "You've reached today's message limit, so I can't answer more right now. Please try again later. "
            f"The /start menu still shows prices, hours and contacts, or you can call us: {CLINIC.phone}"
        )
        return
    async with typing_indicator(context, chat_id):
        answer = await AGENT.reply(str(chat_id), update.effective_message.text, patient_name(update))
    answer = answer[:3500]  # Telegram allows 4096 characters, leave room for the summary
    buttons = None
    proposal = DESK.pending(str(chat_id))
    if proposal is not None and not proposal.shown:
        # The summary above the buttons is written by code, not the model, so the
        # patient always sees exactly what the button will do.
        proposal.shown = True
        answer += f"\n\n{proposal.summary}"
        yes, no = proposal.labels
        buttons = InlineKeyboardMarkup(
            [[
                InlineKeyboardButton(yes, callback_data=f"confirm:{proposal.id}"),
                InlineKeyboardButton(no, callback_data=f"decline:{proposal.id}"),
            ]]
        )
    await update.effective_message.reply_text(answer, reply_markup=buttons)


def over_daily_limit(chat_id: str) -> bool:
    """Whether this chat has already sent DAILY_MESSAGE_LIMIT messages in the last 24 hours."""
    if DAILY_MESSAGE_LIMIT <= 0:
        return False
    since = datetime.now(timezone.utc) - timedelta(hours=24)
    return USAGE.messages_since(chat_id, since) >= DAILY_MESSAGE_LIMIT


async def on_booking_button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """The patient tapped a confirm or don't button. This code changes the
    appointments, not the model."""
    query = update.callback_query
    await query.answer()
    action, proposal_id = query.data.split(":", 1)
    conversation_id = str(update.effective_chat.id)
    await query.edit_message_reply_markup(reply_markup=None)  # the buttons work only once

    if action == "decline":
        outcome = DESK.decline(conversation_id, proposal_id)
    else:
        try:
            outcome = DESK.confirm(conversation_id, proposal_id)
        except BookingError as error:
            AGENT.add_booking_note(conversation_id, f"That didn't work: {error}")
            await query.message.reply_text(str(error))
            return
    AGENT.add_booking_note(conversation_id, outcome.agent_note)
    await query.message.reply_text(outcome.patient_message)
    if outcome.staff_message:
        await post_to_staff(outcome.staff_message)


async def send_reminders(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Runs every minute and sends the reminders that are due. The database
    says what's due, so no reminder is lost when the bot restarts, and moved
    or cancelled appointments need no extra work."""
    for appointment in DESK.due_reminders():
        reminder = DESK.reminder(appointment)
        try:
            await context.bot.send_message(chat_id=int(appointment.patient_id), text=reminder.patient_message)
        except (Forbidden, BadRequest, ValueError) as error:
            # The patient blocked the bot or the chat is gone: trying again won't help
            log.warning("Couldn't send the reminder for appointment %s: %s", appointment.id, error)
        except TelegramError as error:
            # Probably the network: leave it due, so the next run tries again
            log.warning("Reminder for appointment %s failed, will retry: %s", appointment.id, error)
            continue
        else:
            AGENT.add_booking_note(appointment.patient_id, reminder.agent_note)
            log.info("Sent the reminder for appointment %s", appointment.id)
        DESK.appointments.clear_reminder(appointment)


async def schedule(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/schedule in the staff group: appointments for the next 7 days."""
    now = CLINIC.now()
    appointments = DESK.appointments.between(now, now + timedelta(days=7))
    if not appointments:
        await update.effective_message.reply_text("No appointments in the next 7 days.")
        return
    lines, current_day = [], None
    for a in appointments:
        start, end = a.starts_at.astimezone(CLINIC.timezone), a.ends_at.astimezone(CLINIC.timezone)
        if start.date() != current_day:
            current_day = start.date()
            lines.append(f"\n{start:%A %d %B}")
        lines.append(f"{start:%H:%M}-{end:%H:%M}  {a.service}, {a.patient_name}")
    await update.effective_message.reply_text("📅 Next 7 days" + "\n".join(lines))


async def stats(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/stats in the staff group: what the agent did today and in the last 7 days."""
    today = CLINIC.now().replace(hour=0, minute=0, second=0, microsecond=0)
    week = today - timedelta(days=6)
    day, days = USAGE.since(today), USAGE.since(week)
    booked = DESK.appointments.created_since(today), DESK.appointments.created_since(week)

    def row(label: str, a: object, b: object) -> str:
        return f"{label}: {a} | {b}"

    lines = [
        "📊 Today | last 7 days",
        row("Patients", day.patients, days.patients),
        row("Messages answered", day.messages, days.messages),
        row("Failed answers", day.failed, days.failed),
        row("Model calls", day.model_calls, days.model_calls),
        row("Tokens in", f"{day.input_tokens:,}", f"{days.input_tokens:,}"),
        row("Tokens out", f"{day.output_tokens:,}", f"{days.output_tokens:,}"),
        row("Estimated cost", _money(day), _money(days)),
        row("New appointments", *booked),
    ]
    if INPUT_PRICE == OUTPUT_PRICE == 0:
        lines.append("(Cost is $0 with a free model. For a paid one, set LLM_INPUT_PRICE and LLM_OUTPUT_PRICE in .env.)")
    tools = ", ".join(f"{name} {count}" for name, count in days.tools.most_common()) or "none yet"
    lines.append(f"\nTools used in 7 days: {tools}")
    await update.effective_message.reply_text("\n".join(lines))


def _money(usage: Usage) -> str:
    cost = usage.cost(INPUT_PRICE, OUTPUT_PRICE)
    return f"${cost:.4f}" if 0 < cost < 0.01 else f"${cost:.2f}"


async def staff_reply(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """A staff member replied to a hand-off in the staff group: send the reply to the patient."""
    message = update.effective_message
    original = message.reply_to_message
    # Only replies to the bot's own hand-off messages count. Staff can chat
    # normally in the group otherwise.
    if original is None or original.from_user is None or original.from_user.id != context.bot.id:
        return
    match = PATIENT_ID_PATTERN.search(original.text or "")
    if match is None:
        return
    patient_chat_id = int(match.group(1))
    try:
        await context.bot.send_message(patient_chat_id, f"👩‍⚕️ Message from the clinic staff:\n{message.text}")
    except TelegramError as error:
        await message.reply_text(f"⚠️ Couldn't deliver this to the patient: {error}")
        return
    # So the agent knows what staff said when the patient writes back
    AGENT.add_staff_message(str(patient_chat_id), message.text)
    await message.reply_text("✅ Sent to the patient.")


async def on_my_chat_member(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Runs when the bot is added to or removed from a chat. Logs a group's
    chat ID, which you need for STAFF_CHAT_ID."""
    change = update.my_chat_member
    if change.chat.type in ("group", "supergroup") and change.new_chat_member.status in ("member", "administrator"):
        log.info(
            "Added to the group %r. To make it the staff group, put STAFF_CHAT_ID=%s in .env and restart.",
            change.chat.title,
            change.chat.id,
        )


async def unknown_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await help_command(update, context)


async def non_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_text("For now I can only read text. Please type your question.")


async def post_init(app: Application) -> None:
    """Runs once after startup. Sets the command lists behind Telegram's Menu button."""
    await app.bot.set_my_commands(
        [
            BotCommand("start", "Start over"),
            BotCommand("prices", "Prices"),
            BotCommand("hours", "Opening hours"),
            BotCommand("help", "What I can do"),
        ]
    )
    if STAFF_CHAT_ID is not None:
        # A separate menu in the staff group only
        with contextlib.suppress(TelegramError):  # e.g. the bot was removed from the group
            await app.bot.set_my_commands(
                [
                    BotCommand("schedule", "Appointments for the next 7 days"),
                    BotCommand("stats", "Usage: messages, tokens and cost"),
                ],
                scope=BotCommandScopeChat(STAFF_CHAT_ID),
            )


# --- Wiring -----------------------------------------------------------------
def main() -> None:
    global APP
    app = APP = (
        Application.builder()
        .token(TOKEN)
        # Handle several chats at once. Otherwise one slow LLM answer would make
        # every other patient wait. (The agent still takes one message at a time per chat.)
        .concurrent_updates(True)
        .post_init(post_init)
        .build()
    )

    # Each update goes to the first handler that matches, in the order added.
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("prices", prices))
    app.add_handler(CommandHandler("hours", hours))
    app.add_handler(CommandHandler("help", help_command))
    # Confirm/Cancel buttons first; every other button is a menu screen
    app.add_handler(CallbackQueryHandler(on_booking_button, pattern=r"^(confirm|decline):"))
    app.add_handler(CallbackQueryHandler(on_button))
    # Only new messages in private chats: the agent shouldn't answer edited
    # messages, or talk in groups.
    private = filters.ChatType.PRIVATE & filters.UpdateType.MESSAGE
    app.add_handler(MessageHandler(private & filters.TEXT & ~filters.COMMAND, chat))
    app.add_handler(MessageHandler(private & filters.COMMAND, unknown_command))
    app.add_handler(MessageHandler(private & ~filters.TEXT, non_text))
    # The staff group: replies to hand-off messages go to the patient,
    # /schedule lists the coming appointments, and /stats shows usage
    if STAFF_CHAT_ID is not None:
        staff_group = filters.Chat(chat_id=STAFF_CHAT_ID)
        app.add_handler(CommandHandler("schedule", schedule, filters=staff_group))
        app.add_handler(CommandHandler("stats", stats, filters=staff_group))
        app.add_handler(MessageHandler(staff_group & filters.REPLY & filters.TEXT & ~filters.COMMAND, staff_reply))
    # Tells you a group's chat ID when the bot is added to it
    app.add_handler(ChatMemberHandler(on_my_chat_member, ChatMemberHandler.MY_CHAT_MEMBER))

    # Reminders: check every minute, starting 10 seconds after startup
    if CLINIC.booking.reminder_hours > 0:
        if app.job_queue is None:
            log.warning("Reminders are off: install python-telegram-bot[job-queue] (it's in requirements.txt)")
        else:
            app.job_queue.run_repeating(send_reminders, interval=60, first=10)
            log.info("Reminders go out %g hours before each appointment.", CLINIC.booking.reminder_hours)

    log.info("Bot started for %s, using model %s. Press Ctrl+C to stop.", CLINIC.name, AGENT.model_name)
    if STAFF_CHAT_ID is None:
        log.warning("STAFF_CHAT_ID isn't set, so hand-offs can't reach staff. Patients will be asked to call.")
    if DAILY_MESSAGE_LIMIT:
        log.info("Each patient can send the agent %d messages in 24 hours.", DAILY_MESSAGE_LIMIT)
    # Long polling: the bot keeps asking Telegram "anything new for me?".
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
