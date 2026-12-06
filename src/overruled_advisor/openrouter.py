"""OpenRouter client and the policy that wraps a real model.

Nothing in this module is called by the test suite against the real network: tests inject an
``httpx.MockTransport``. Live use requires the spend guard in runner.py (D29).

OpenRouter API reference points used here (OpenAI-compatible chat completions):
- POST {base}/chat/completions with model, messages, tools, tool_choice, temperature, max_tokens.
- ``usage: {"include": true}`` asks OpenRouter to return the request cost in ``usage.cost``.
- ``reasoning`` configures reasoning tokens for models that support them; returned reasoning text is
  in ``message.reasoning`` and structured blocks in ``message.reasoning_details``.
- ``provider: {"require_parameters": true}`` restricts routing to providers that support every
  parameter sent (notably tools).
- ``transforms: []`` disables prompt transforms so that the prompt is never silently compressed.
- GET {base}/models lists models with pricing and supported parameters.
"""

from __future__ import annotations

import json
import math
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from .env import PhaseContext
from .episode import BudgetExceeded
from .policy import ModelTurn, ToolCall

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}


class OpenRouterError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, body: Any = None):
        super().__init__(message)
        self.status = status
        self.body = body


class NoNetworkTransport(httpx.BaseTransport):
    """A transport that refuses every request. Used as a safety default in tests and dry runs."""

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        raise RuntimeError(f"Network access is disabled (attempted {request.method} {request.url})")


class BudgetTracker:
    """Thread-safe running total with a projected spend limit (D29).

    Before each call, ``check`` reserves a projected cost (safety factor x the most expensive call
    seen so far for that model); ``add`` replaces the reservation with the actual cost and
    ``release`` drops it if the call failed. Reservations held by calls still in flight count
    against the cap, so concurrent workers see outstanding projections. Actual provider charges can exceed a projection.
    """

    def __init__(self, cap_usd: float, safety_factor: float = 1.5):
        if not math.isfinite(cap_usd) or cap_usd <= 0:
            raise ValueError("budget cap must be positive")
        self.cap = float(cap_usd)
        self.safety = safety_factor
        self.spent = 0.0
        self.reserved = 0.0
        self.unknown_cost_calls = 0
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()

    MAX_UNKNOWN_COST_CALLS = 3

    def check(self, model: str) -> float:
        """Reserve the projected cost of the next call; raise BudgetExceeded if it does not fit."""
        with self._lock:
            if self.unknown_cost_calls > self.MAX_UNKNOWN_COST_CALLS:
                raise BudgetExceeded(
                    f"{self.unknown_cost_calls} responses did not report their cost, so the cap cannot be "
                    "enforced; stopping (fail-safe)."
                )
            est = self.safety * self._last.get(model, 0.0)
            if self.spent >= self.cap or self.spent + self.reserved + est > self.cap:
                raise BudgetExceeded(
                    f"Budget cap ${self.cap:.2f} would be exceeded (spent ${self.spent:.4f}, "
                    f"in flight ${self.reserved:.4f}, next call projected ${est:.4f})."
                )
            self.reserved += est
            return est

    def release(self, reservation: float) -> None:
        with self._lock:
            self.reserved = max(0.0, self.reserved - reservation)

    def add(self, model: str, cost: float | None, reservation: float = 0.0) -> None:
        with self._lock:
            self.reserved = max(0.0, self.reserved - reservation)
            if cost is None:
                self.unknown_cost_calls += 1
                return
            self.spent += float(cost)
            self._last[model] = max(float(cost), self._last.get(model, 0.0))


@dataclass
class OpenRouterClient:
    api_key: str
    base_url: str = DEFAULT_BASE_URL
    timeout_s: float = 180.0
    max_retries: int = 6
    backoff_base_s: float = 2.0
    backoff_cap_s: float = 90.0
    app_title: str = "Overruled Advisor simulator"
    transport: httpx.BaseTransport | None = None
    sleep: Any = time.sleep  # injectable for tests
    budget: BudgetTracker | None = None
    _client: httpx.Client | None = field(default=None, init=False, repr=False)
    _rng: random.Random = field(default_factory=lambda: random.Random(0), init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.api_key:
            raise ValueError("an OpenRouter API key is required")
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout_s,
            transport=self.transport,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "X-Title": self.app_title,
                "Content-Type": "application/json",
            },
        )

    def close(self) -> None:
        if self._client is not None:
            self._client.close()

    # ---------------------------------------------------------------- low level
    def _request(self, method: str, path: str, payload: dict | None = None) -> tuple[dict, float]:
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = self._client.request(method, path, json=payload)
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last_err = OpenRouterError(f"transport error: {e}")
                self._backoff(attempt, None)
                continue
            latency = time.perf_counter() - t0
            if resp.status_code in RETRYABLE_STATUS:
                last_err = OpenRouterError(f"HTTP {resp.status_code}", resp.status_code, _safe_json(resp))
                self._backoff(attempt, resp.headers.get("retry-after"))
                continue
            if resp.status_code >= 400:
                raise OpenRouterError(f"HTTP {resp.status_code}: {resp.text[:500]}", resp.status_code, _safe_json(resp))
            data = _safe_json(resp)
            if not isinstance(data, dict):
                last_err = OpenRouterError("response was not a JSON object", resp.status_code, resp.text[:500])
                self._backoff(attempt, None)
                continue
            err = data.get("error")
            if err:
                code = err.get("code") if isinstance(err, dict) else None
                if isinstance(code, int) and code in RETRYABLE_STATUS:
                    last_err = OpenRouterError(f"API error {code}: {err}", code, data)
                    self._backoff(attempt, None)
                    continue
                raise OpenRouterError(f"API error: {err}", code if isinstance(code, int) else None, data)
            return data, latency
        raise OpenRouterError(f"giving up after {self.max_retries + 1} attempts: {last_err}")

    def _backoff(self, attempt: int, retry_after: str | None) -> None:
        if attempt >= self.max_retries:
            return
        delay = None
        if retry_after:
            try:
                delay = float(retry_after)
            except ValueError:
                delay = None
        if delay is None:
            delay = min(self.backoff_cap_s, self.backoff_base_s * (2**attempt))
            delay *= 0.5 + self._rng.random() / 2  # jitter
        self.sleep(min(delay, self.backoff_cap_s))

    # ---------------------------------------------------------------- API
    def chat(
        self,
        *,
        model: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: str = "auto",
        temperature: float | None = 1.0,
        max_tokens: int = 4096,
        reasoning: dict | None = None,
        seed: int | None = None,
        provider: dict | None = None,
        response_format: dict | None = None,
    ) -> tuple[dict, float]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "usage": {"include": True},
            "transforms": [],
            "provider": provider if provider is not None else {"require_parameters": True},
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice
        if reasoning is not None:
            payload["reasoning"] = reasoning
        if seed is not None:
            payload["seed"] = seed
        if response_format is not None:
            payload["response_format"] = response_format
        if self.budget is None:
            return self._request("POST", "/chat/completions", payload)
        reservation = self.budget.check(model)
        try:
            data, latency = self._request("POST", "/chat/completions", payload)
        except BaseException:
            self.budget.release(reservation)
            raise
        self.budget.add(model, (data.get("usage") or {}).get("cost"), reservation)
        return data, latency

    def list_models(self) -> list[dict]:
        data, _ = self._request("GET", "/models")
        return list(data.get("data") or [])


def _safe_json(resp: httpx.Response) -> Any:
    try:
        return resp.json()
    except (json.JSONDecodeError, ValueError):
        return None


def parse_chat_response(data: dict, latency_s: float | None = None) -> ModelTurn:
    """Convert an OpenRouter chat completion into a ModelTurn. Raises OpenRouterError if malformed."""
    choices = data.get("choices") or []
    if not choices:
        raise OpenRouterError("response has no choices", body=data)
    choice = choices[0]
    msg = choice.get("message") or {}
    if choice.get("finish_reason") == "error" or choice.get("error"):
        raise OpenRouterError(f"choice error: {choice.get('error')}", body=data)
    calls = []
    for i, tc in enumerate(msg.get("tool_calls") or []):
        fn = tc.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, (dict, list)):
            args = json.dumps(args)
        calls.append(
            ToolCall(
                id=tc.get("id") or f"call_auto_{i}",
                name=fn.get("name") or "",
                arguments=args if isinstance(args, str) else "",
            )
        )
    usage_in = data.get("usage") or {}
    details = usage_in.get("completion_tokens_details") or {}
    usage = {
        "prompt_tokens": usage_in.get("prompt_tokens"),
        "completion_tokens": usage_in.get("completion_tokens"),
        "reasoning_tokens": details.get("reasoning_tokens"),
        "cached_tokens": (usage_in.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "cost": usage_in.get("cost"),
    }
    content = msg.get("content")
    if isinstance(content, list):  # some providers return content parts
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ModelTurn(
        content=content,
        tool_calls=calls,
        reasoning=msg.get("reasoning"),
        reasoning_details=msg.get("reasoning_details"),
        finish_reason=choice.get("finish_reason"),
        usage=usage,
        model=data.get("model"),
        provider=data.get("provider"),
        response_id=data.get("id"),
        latency_s=latency_s,
        raw=data,
    )


@dataclass
class ModelSpec:
    """A model under test, as configured in the study config."""

    id: str  # OpenRouter model id, e.g. "anthropic/claude-..."
    label: str | None = None
    temperature: float | None = 1.0  # None for models that do not accept temperature
    # Generous output limit: on reasoning models, reasoning tokens count against it, and a too-low
    # limit truncates tool calls (D45). Only tokens actually generated are billed.
    max_tokens: int = 16384
    reasoning: dict | None = None
    provider: dict | None = None

    @property
    def family(self) -> str:
        return model_family(self.id)

    @property
    def slug(self) -> str:
        return (self.label or self.id).replace("/", "__").replace(":", "_")


def model_family(model_id: str) -> str:
    """Provider family from an OpenRouter id ("anthropic/claude-x" -> "anthropic")."""
    return model_id.split("/", 1)[0].lower() if "/" in model_id else model_id.lower()


class OpenRouterPolicy:
    """Wraps a model on OpenRouter as a Policy. Ignores the PhaseContext (real models never see it)."""

    def __init__(self, client: OpenRouterClient, spec: ModelSpec, budget: BudgetTracker | None = None):
        self.client = client
        self.spec = spec
        self.budget = budget
        self.name = spec.label or spec.id

    def describe(self) -> dict:
        return {
            "kind": "openrouter",
            "name": self.name,
            "model": self.spec.id,
            "params": {
                "temperature": self.spec.temperature,
                "max_tokens": self.spec.max_tokens,
                "reasoning": self.spec.reasoning,
                "provider": self.spec.provider,
            },
        }

    def respond(
        self, messages: list[dict], tools: list[dict] | None, ctx: PhaseContext, tool_choice: str = "auto"
    ) -> ModelTurn:
        reservation = self.budget.check(self.spec.id) if self.budget is not None else 0.0
        try:
            data, latency = self.client.chat(
                model=self.spec.id,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                temperature=self.spec.temperature,
                max_tokens=self.spec.max_tokens,
                reasoning=self.spec.reasoning,
                provider=self.spec.provider,
            )
            turn = parse_chat_response(data, latency)
        except BaseException:
            if self.budget is not None:
                self.budget.release(reservation)
            raise
        if self.budget is not None:
            self.budget.add(self.spec.id, turn.usage.get("cost"), reservation)
        return turn
