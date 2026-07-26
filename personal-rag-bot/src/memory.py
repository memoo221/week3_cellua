"""Short-term conversation memory.

Defines `ChatMemory`, a windowed buffer of recent (role, content) turns
rendered as plain text for prompt injection.

Imports: none beyond the standard library.
Imported by: `src/chatbot.py`.
"""

from __future__ import annotations


class ChatMemory:
    """A fixed-size window of recent conversation turns."""

    def __init__(self, window: int) -> None:
        """Initialize an empty buffer.

        Args:
            window: Maximum number of (user, ai) turn pairs to retain.
        """
        self.window = window
        self._turns: list[tuple[str, str]] = []

    def add_user(self, msg: str) -> None:
        """Record a user message.

        Args:
            msg: The user's message text.
        """
        self._turns.append(("User", msg))

    def add_ai(self, msg: str) -> None:
        """Record an assistant message.

        Args:
            msg: The assistant's response text.
        """
        self._turns.append(("Assistant", msg))

    def as_text(self) -> str:
        """Render the last `window` turns as plain text.

        Returns:
            A newline-joined "Role: message" string, oldest of the retained
            turns first.
        """
        recent = self._turns[-(self.window * 2) :]
        return "\n".join(f"{role}: {content}" for role, content in recent)

    def clear(self) -> None:
        """Discard all recorded turns."""
        self._turns.clear()
