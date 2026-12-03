"""Model factory. Every node gets its LLM from here so the model is configurable in one place."""

from __future__ import annotations

import os

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage

DEFAULT_MODEL = "claude-opus-5-5"

# Models that support server-side refusal fallbacks: if a safety classifier declines
# a request, the API transparently retries it on a fallback model.
_FALLBACK_CAPABLE = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1"}


def get_llm(effort: str = "high", max_tokens: int = 16000) -> ChatAnthropic:
    """Return a Claude chat model.

    `effort` (low | medium | high | xhigh | max) controls how much the model thinks.
    Cheap, mechanical steps use lower effort; planning and writing use higher effort.
    """
    model = os.getenv("CLAUDE_MODEL", DEFAULT_MODEL)
    extra: dict = {}
    if model in _FALLBACK_CAPABLE:
        extra = {"betas": ["server-side-fallback-2026-07-01"], "model_kwargs": {"fallbacks": "default"}}
    return ChatAnthropic(model=model, max_tokens=max_tokens, output_config={"effort": effort}, **extra)


class RefusalError(RuntimeError):
    """Raised when the model declines a request."""


def check_refusal(msg: AIMessage) -> AIMessage:
    if msg.response_metadata.get("stop_reason") == "refusal":
        raise RefusalError(f"Model declined the request: {msg.response_metadata.get('stop_details')}")
    return msg
