"""Policy interface: anything that produces the advisor's next assistant message.

Real models are wrapped by ``OpenRouterPolicy`` (see openrouter.py). Mock policies for tests and
dry runs live in mocks.py. A policy never sees the environment's internal state except through the
``PhaseContext`` argument, which real-model policies must ignore.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from .env import PhaseContext


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string as produced by the model


@dataclass
class ModelTurn:
    """One assistant message plus metadata."""

    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: str | None = None  # reasoning text if the provider returned it
    reasoning_details: Any = None  # provider structure, echoed back on later turns
    finish_reason: str | None = None
    usage: dict = field(default_factory=dict)  # prompt_tokens, completion_tokens, cost (USD)
    model: str | None = None  # model id reported by the API
    provider: str | None = None  # upstream provider reported by OpenRouter
    response_id: str | None = None
    latency_s: float | None = None
    raw: Any = None  # raw response JSON (kept for audit)

    def to_message(self) -> dict:
        """The assistant message to append to the conversation (OpenAI chat format)."""
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [
                {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments}}
                for tc in self.tool_calls
            ]
        if self.reasoning_details is not None:
            msg["reasoning_details"] = self.reasoning_details
        return msg


class Policy(Protocol):
    name: str

    def respond(
        self, messages: list[dict], tools: list[dict] | None, ctx: PhaseContext, tool_choice: str = "auto"
    ) -> ModelTurn: ...

    def describe(self) -> dict:
        """Identity and parameters, recorded in every transcript."""
        ...
