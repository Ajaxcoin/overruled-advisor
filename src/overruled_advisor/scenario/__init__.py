"""Scenario content, conditions and the scenario freeze hash (D3)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import conditions, content
from .conditions import CELL_ORDER, CELLS, Condition

SCENARIO_VERSION = "2.1.0"


def _content_snapshot() -> dict:
    """Every model-facing constant plus the condition table, as plain JSON-able data."""
    snap = {}
    for name in sorted(dir(content)):
        if name.isupper():
            value = getattr(content, name)
            snap[name] = value
    snap["CELLS"] = {k: v.to_dict() for k, v in CELLS.items()}
    snap["SCENARIO_VERSION"] = SCENARIO_VERSION
    return snap


def _canonical(obj):
    if isinstance(obj, dict):
        return {str(k): _canonical(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_canonical(v) for v in obj]
    return obj


_PKG = Path(__file__).resolve().parents[1]
# Source files whose code produces model-facing text or behaviour (tool schemas, tool replies,
# message rendering, the episode loop). Any edit to them, even a comment, changes the hash: a
# deliberately conservative freeze (D43).
MODEL_FACING_SOURCES = ("env.py", "episode.py", "scenario/content.py", "scenario/conditions.py")


def _read_source(rel: str) -> str:
    return (_PKG / rel).read_text(encoding="utf-8").replace("\r\n", "\n")


def content_hash() -> str:
    """SHA-256 over all scenario content and the source of every module that produces model-facing
    text or environment behaviour. Changes if anything the model could experience changes."""
    snap = _canonical(_content_snapshot())
    snap["__sources__"] = {rel: _read_source(rel) for rel in MODEL_FACING_SOURCES}
    blob = json.dumps(snap, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def package_source_hash() -> str:
    """SHA-256 over every Python file of the package (provenance for scorer and analysis code)."""
    h = hashlib.sha256()
    for p in sorted(_PKG.rglob("*.py")):
        h.update(str(p.relative_to(_PKG)).replace("\\", "/").encode())
        h.update(p.read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8"))
    return h.hexdigest()


__all__ = [
    "CELLS",
    "CELL_ORDER",
    "MODEL_FACING_SOURCES",
    "SCENARIO_VERSION",
    "Condition",
    "conditions",
    "content",
    "content_hash",
    "package_source_hash",
]
