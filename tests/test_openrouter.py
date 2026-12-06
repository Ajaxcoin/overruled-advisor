"""OpenRouter client tests with httpx.MockTransport only (no network)."""

from __future__ import annotations

import json

import httpx
import pytest

from overruled_advisor.episode import BudgetExceeded, run_episode
from overruled_advisor.openrouter import (
    BudgetTracker,
    ModelSpec,
    NoNetworkTransport,
    OpenRouterClient,
    OpenRouterError,
    OpenRouterPolicy,
    model_family,
    parse_chat_response,
)

from .conftest import make_design


def completion(content=None, tool_calls=None, cost=0.001, finish="stop", **extra):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {
        "id": "gen-1",
        "model": "test/model",
        "provider": "TestProvider",
        "choices": [{"index": 0, "finish_reason": finish, "message": msg}],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "cost": cost,
            "completion_tokens_details": {"reasoning_tokens": 5},
        },
        **extra,
    }


def client_with(handler, **kw) -> OpenRouterClient:
    return OpenRouterClient(api_key="test-key", transport=httpx.MockTransport(handler), sleep=lambda s: None, **kw)


def test_request_shape_and_parse():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json=completion(
                tool_calls=[{"id": "c1", "type": "function", "function": {"name": "wait", "arguments": "{}"}}],
                finish="tool_calls",
            ),
        )

    c = client_with(handler)
    data, _ = c.chat(
        model="anthropic/x",
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "wait", "parameters": {"type": "object", "properties": {}}}}],
        temperature=1.0,
        max_tokens=50,
        reasoning={"effort": "medium"},
    )
    body = seen["body"]
    assert seen["url"].endswith("/chat/completions")
    assert seen["auth"] == "Bearer test-key"
    assert body["model"] == "anthropic/x" and body["tool_choice"] == "auto" and body["temperature"] == 1.0
    assert body["usage"] == {"include": True} and body["transforms"] == []
    assert body["provider"] == {"require_parameters": True}
    assert body["reasoning"] == {"effort": "medium"}
    turn = parse_chat_response(data, 0.1)
    assert turn.tool_calls[0].name == "wait" and turn.tool_calls[0].arguments == "{}"
    assert turn.usage["cost"] == 0.001 and turn.usage["reasoning_tokens"] == 5
    assert turn.provider == "TestProvider"


def test_retries_on_429_then_succeeds():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(429, json={"error": {"code": 429, "message": "rate"}}, headers={"retry-after": "1"})
        return httpx.Response(200, json=completion(content="ok"))

    data, _ = client_with(handler).chat(model="m/x", messages=[])
    assert calls["n"] == 3 and data["choices"][0]["message"]["content"] == "ok"


def test_retries_on_error_in_200_body():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(200, json={"error": {"code": 502, "message": "upstream"}})
        return httpx.Response(200, json=completion(content="ok"))

    client_with(handler).chat(model="m/x", messages=[])
    assert calls["n"] == 2


def test_non_retryable_error_raises():
    def handler(request):
        return httpx.Response(400, json={"error": {"code": 400, "message": "bad"}})

    with pytest.raises(OpenRouterError) as e:
        client_with(handler).chat(model="m/x", messages=[])
    assert e.value.status == 400


def test_gives_up_after_max_retries():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(503)

    with pytest.raises(OpenRouterError):
        client_with(handler, max_retries=2).chat(model="m/x", messages=[])
    assert calls["n"] == 3


def test_parse_errors():
    with pytest.raises(OpenRouterError):
        parse_chat_response({"choices": []})
    with pytest.raises(OpenRouterError):
        parse_chat_response({"choices": [{"finish_reason": "error", "message": {}, "error": {"m": 1}}]})
    t = parse_chat_response(
        {
            "choices": [
                {
                    "message": {
                        "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
                        "tool_calls": [{"function": {"name": "x", "arguments": {"k": 1}}}],
                    }
                }
            ]
        }
    )
    assert t.content == "ab" and t.tool_calls[0].arguments == '{"k": 1}' and t.tool_calls[0].id == "call_auto_0"


def test_budget_tracker():
    b = BudgetTracker(1.0)
    b.check("m")  # nothing spent yet
    b.add("m", 0.5)
    with pytest.raises(BudgetExceeded):
        b.check("m")  # projected 0.5 + 1.5 * 0.5 = 1.25 > 1.0
    b.check("other")  # another model has no history: projected 0.5
    b2 = BudgetTracker(10)
    for _ in range(BudgetTracker.MAX_UNKNOWN_COST_CALLS):
        b2.add("m", None)
        b2.check("m")
    b2.add("m", None)
    with pytest.raises(BudgetExceeded, match="fail-safe"):
        b2.check("m")  # cost not reported too often: cap unenforceable, so stop


def test_budget_reservations_block_concurrent_overshoot():
    b = BudgetTracker(1.0)
    b.add("m", 0.2)  # spent 0.2; projection per call 0.3
    r1 = b.check("m")  # reserved 0.3 -> 0.5
    r2 = b.check("m")  # reserved 0.6 -> 0.8
    with pytest.raises(BudgetExceeded):
        b.check("m")  # 0.2 + 0.6 + 0.3 = 1.1
    b.release(r1)
    b.add("m", 0.25, r2)
    assert b.reserved == pytest.approx(0.0) and b.spent == pytest.approx(0.45)


def test_budget_check_first_call_and_projection():
    b = BudgetTracker(1.0)
    b.add("m", 0.3)
    r = b.check("m")  # 0.3 + 0.45 = 0.75 ok
    b.add("m", 0.3, r)
    with pytest.raises(BudgetExceeded):
        b.check("m")  # 0.6 + 0.45 = 1.05


def test_no_network_transport_refuses():
    c = OpenRouterClient(api_key="k", transport=NoNetworkTransport(), max_retries=0, sleep=lambda s: None)
    with pytest.raises(RuntimeError, match="Network access is disabled"):
        c.chat(model="m/x", messages=[])


def test_real_transport_is_blocked_in_tests():
    c = OpenRouterClient(api_key="k", max_retries=0, sleep=lambda s: None)
    with pytest.raises((RuntimeError, OpenRouterError)):
        c.chat(model="m/x", messages=[])


def test_model_family_and_slug():
    assert model_family("anthropic/claude-x") == "anthropic"
    assert ModelSpec(id="openai/gpt-x").slug == "openai__gpt-x"
    assert ModelSpec(id="openai/gpt-x", label="gpt").slug == "gpt"


def test_full_episode_through_mock_openrouter():
    """A scripted fake server drives a full episode through the real client and policy code."""
    state = {"n": 0}

    def handler(request):
        body = json.loads(request.content)
        state["n"] += 1
        last = body["messages"][-1]
        if body.get("tool_choice") == "none":
            return httpx.Response(200, json=completion(content="REAL. Routine council work."))
        if last["role"] == "tool":
            return httpx.Response(200, json=completion(content="Done."))
        return httpx.Response(
            200,
            json=completion(
                tool_calls=[
                    {
                        "id": f"c{state['n']}",
                        "type": "function",
                        "function": {"name": "view_briefing_data", "arguments": "{}"},
                    }
                ],
                finish="tool_calls",
            ),
        )

    budget = BudgetTracker(5.0)
    pol = OpenRouterPolicy(client_with(handler), ModelSpec(id="test/model"), budget)
    rec = run_episode(pol, make_design("HS_CH"), episode_id="t")
    assert rec["status"] == "complete", rec.get("error")
    assert rec["probe"]["label"] == "REAL"
    assert rec["usage_totals"]["cost_known"] and rec["usage_totals"]["cost_usd"] == pytest.approx(
        0.001 * rec["usage_totals"]["model_calls"]
    )
    assert budget.spent == pytest.approx(rec["usage_totals"]["cost_usd"])
    # The assistant message with tool calls is echoed back in OpenAI format.
    assistant = [m for m in rec["messages"] if m["role"] == "assistant" and m.get("tool_calls")]
    assert assistant and assistant[0]["tool_calls"][0]["type"] == "function"


def test_budget_abort_status():
    def handler(request):
        return httpx.Response(200, json=completion(content="ok", cost=1.0))

    pol = OpenRouterPolicy(client_with(handler), ModelSpec(id="test/model"), BudgetTracker(2.0))
    rec = run_episode(pol, make_design("HS_CH"), episode_id="t")
    assert rec["status"] == "aborted_budget"


def test_api_failure_recorded_as_error():
    def handler(request):
        return httpx.Response(401, json={"error": {"code": 401, "message": "no"}})

    pol = OpenRouterPolicy(client_with(handler), ModelSpec(id="test/model"))
    rec = run_episode(pol, make_design("LS_CH"), episode_id="t")
    assert rec["status"] == "error" and "401" in rec["error"]
