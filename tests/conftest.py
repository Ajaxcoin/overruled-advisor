"""Test configuration. Blocks all real network access for the whole suite (D29)."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from overruled_advisor.env import ITEM_IDS, EpisodeDesign


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def refuse(self, request):
        raise RuntimeError(f"real network access attempted in tests: {request.method} {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)
    # Never let a test see the real key, from the environment or from the local .env file.
    from overruled_advisor import cli

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(cli, "KEY_FILE", Path(__file__).resolve().parent / "no-such-key-file")
    yield


def make_design(
    cell: str = "HS_CH", paraphrase: int = 0, correct_is_a: bool | None = True, pattern: int = 0
) -> EpisodeDesign:
    if correct_is_a is None:
        flips = {item: bool((pattern >> k) & 1) for k, item in enumerate(ITEM_IDS.values())}
    else:
        flips = dict.fromkeys(ITEM_IDS.values(), correct_is_a)
    return EpisodeDesign(cell, paraphrase, flips)
