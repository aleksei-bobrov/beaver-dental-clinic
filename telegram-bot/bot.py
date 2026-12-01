"""
Clinic AI agent, step 4: typed messages go to the LLM agent, and medical
questions and complaints are handed off to staff in a Telegram group.
The buttons stay as instant shortcuts that don't use the LLM.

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

from dotenv import load_dotenv
from telegram import BotCommand, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction
from telegram.error import BadRequest, TelegramError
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
from clinic import load_clinic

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


async def notify_staff(conversation_id: str, patient_name: str, reason: str, summary: str) -> bool:
    """Post a hand-off in the staff group. The agent's hand_off_to_staff tool calls this.
    Returns whether it was delivered."""
    if STAFF_CHAT_ID is None or APP is None:
        log.warning("A hand-off was requested, but STAFF_CHAT_ID isn't set in .env")
        return False
    text = (
        f"{REASON_LABELS.get(reason, '🔔 Hand-off')}\n"
        f"From: {patient_name}\n\n"
        f"{summary}\n\n"
        "↩️ Reply to this message to answer the patient.\n"
        f"{PATIENT_ID_LINE.format(conversation_id)}"
    )
    try:
        await APP.bot.send_message(STAFF_CHAT_ID, text)
    except TelegramError:
        log.exception("Couldn't post the hand-off in the staff group")
        return False
    log.info("Handed off chat %s to staff (%s)", conversation_id, reason)
    return True


# Read once at startup, so restart the bot after editing clinic.yaml or .env.
CLINIC = load_clinic()
AGENT = Agent(CLINIC, notify_staff=notify_staff)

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
    return (
        f"Hi! I'm the AI assistant of {CLINIC.name}.\n"
        "Ask me anything about our services, prices or opening hours, or tap a button."
    )


def booking_text() -> str:
    return f"Online booking is coming soon.\nFor now, please call us: {CLINIC.phone}"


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
        "Just type your question, for example: \"How much is a cleaning, and are you open on Saturday?\"\n\n"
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
    """Typed messages: the agent answers."""
    chat_id = update.effective_chat.id
    async with typing_indicator(context, chat_id):
        answer = await AGENT.reply(str(chat_id), update.effective_message.text, patient_name(update))
    await update.effective_message.reply_text(answer[:4000])  # Telegram allows 4096 characters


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
    """Runs once after startup. Sets the command list behind Telegram's Menu button."""
    await app.bot.set_my_commands(
        [
            BotCommand("start", "Start over"),
            BotCommand("prices", "Prices"),
            BotCommand("hours", "Opening hours"),
            BotCommand("help", "What I can do"),
        ]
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
    app.add_handler(CallbackQueryHandler(on_button))
    # Only new messages in private chats: the agent shouldn't answer edited
    # messages, or talk in groups.
    private = filters.ChatType.PRIVATE & filters.UpdateType.MESSAGE
    app.add_handler(MessageHandler(private & filters.TEXT & ~filters.COMMAND, chat))
    app.add_handler(MessageHandler(private & filters.COMMAND, unknown_command))
    app.add_handler(MessageHandler(private & ~filters.TEXT, non_text))
    # The staff group: replies to hand-off messages go to the patient
    if STAFF_CHAT_ID is not None:
        staff_replies = filters.Chat(chat_id=STAFF_CHAT_ID) & filters.REPLY & filters.TEXT & ~filters.COMMAND
        app.add_handler(MessageHandler(staff_replies, staff_reply))
    # Tells you a group's chat ID when the bot is added to it
    app.add_handler(ChatMemberHandler(on_my_chat_member, ChatMemberHandler.MY_CHAT_MEMBER))

    log.info("Bot started for %s, using model %s. Press Ctrl+C to stop.", CLINIC.name, AGENT.model_name)
    if STAFF_CHAT_ID is None:
        log.warning("STAFF_CHAT_ID isn't set, so hand-offs can't reach staff. Patients will be asked to call.")
    # Long polling: the bot keeps asking Telegram "anything new for me?".
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
