"""CLI: interactive REPL chat loop.

Instantiates `src.chatbot.PersonalChatbot` and reads user input from stdin
in a loop, printing responses until the user exits. Supports `/exit` to
quit, `/reset` to clear short-term memory, `/sources` to show the
long-term memory chunks used in the last response, and `/clear` as an
alias for `/reset`.

Imports: `sys`, `src.chatbot.PersonalChatbot`, `src.utils.logger.get_logger`,
`config.settings.Settings`.
Run as: `python scripts/chat.py`.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import get_settings
from src.chatbot import PersonalChatbot
from src.utils.logger import get_logger

logger = get_logger(__name__)

BANNER = (
    "personal-rag-bot - type your message, or /exit, /reset, /clear, /sources"
)


def main() -> None:
    """Run the interactive chat REPL."""
    settings = get_settings()
    bot = PersonalChatbot(settings)
    last_sources: list[str] = []

    print(BANNER)
    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            break

        if not user_input:
            continue
        if user_input in ("/exit", "/quit"):
            print("Goodbye.")
            break
        if user_input in ("/reset", "/clear"):
            bot.reset()
            last_sources = []
            print("Conversation memory cleared.")
            continue
        if user_input == "/sources":
            if last_sources:
                print("Sources: " + ", ".join(last_sources))
            else:
                print("No sources yet - ask a question first.")
            continue

        answer, last_sources = bot.ask_with_sources(user_input)
        print(f"Assistant: {answer}")


if __name__ == "__main__":
    main()
