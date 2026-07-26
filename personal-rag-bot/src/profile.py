"""Always-on identity memory.

Defines `load_profile(path)`, which reads `data/profile.yaml` into a dict,
and `render_profile(profile)`, which formats it into a short identity block
string for injection into every prompt. This is the ALWAYS-ON identity
block: it is injected into every prompt regardless of what retrieval
returns, because RAG is top-k similarity search and cannot guarantee core
identity facts surface for an arbitrary query.

Imports: `yaml`, `pathlib.Path`.
Imported by: `src/chatbot.py`.
"""

from __future__ import annotations

from pathlib import Path

import yaml


def load_profile(path: Path) -> dict:
    """Load the identity profile YAML file.

    Args:
        path: Path to `profile.yaml`.

    Returns:
        The parsed profile as a dict.

    Raises:
        RuntimeError: if the file does not exist.
    """
    if not path.exists():
        raise RuntimeError(
            f"Profile file not found at {path}. Create it with your identity facts."
        )
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def render_profile(profile: dict) -> str:
    """Flatten a profile dict into readable "key: value" lines.

    List-valued fields (e.g. `core_facts`) are joined with "; ".

    Args:
        profile: The parsed profile dict.

    Returns:
        A multi-line string suitable for prompt injection.
    """
    lines = []
    for key, value in profile.items():
        if isinstance(value, list):
            value = "; ".join(str(item) for item in value)
        lines.append(f"{key}: {value}")
    return "\n".join(lines)
