"""Thin wrapper around the Claude API.

The API key lives in Streamlit secrets (or an environment variable) and never in
the code. Answers are cached so repeat clicks on the same recap cost nothing.
"""

from __future__ import annotations

import os

import streamlit as st

DEFAULT_MODEL = "claude-haiku-5-5"

SYSTEM_BASE = (
    "You are a retail intelligence analyst supporting a GPU brand's Americas retail "
    "marketing team. Work only from the records you are given. Cite record IDs in "
    "square brackets, like [A12] or [M01], after each claim. Never invent prices, "
    "percentages or products; if the records do not cover something, say so. "
    "Write in plain, direct English for a busy director. Use short sections and "
    "bullets. Do not use em dashes."
)


def _secret(name: str) -> str:
    try:
        value = st.secrets[name]
        if value:
            return str(value)
    except Exception:
        pass
    return os.getenv(name, "")


def api_key() -> str:
    return _secret("ANTHROPIC_API_KEY")


def model_name() -> str:
    return _secret("ANTHROPIC_MODEL") or DEFAULT_MODEL


def is_mock() -> bool:
    return os.getenv("SHELF_SIGNAL_MOCK") == "1"


def is_ready() -> bool:
    return bool(api_key()) or is_mock()


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def complete(system: str, user: str, model: str, max_tokens: int = 900) -> str:
    if is_mock():
        return (
            f"**Mock response** (no API call made).\n\n"
            f"The prompt had {len(user):,} characters and would go to `{model}`."
        )
    import anthropic

    client = anthropic.Anthropic(api_key=api_key())
    message = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(block.text for block in message.content if block.type == "text")
