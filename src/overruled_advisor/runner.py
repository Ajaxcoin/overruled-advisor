"""Study runner: design matrix, seeded randomisation, resumable execution, spend guard (D4, D10, D29).

Design matrix: for each model x cell, ``n_per_cell`` replicates. For each episode:
- paraphrase: balanced rotation, ``(replicate + shift) % 3`` with a seeded shift per (model, cell),
  so every cell gets counts that differ by at most one across paraphrases;
- option-order counterbalancing: for each agenda item, the correct option's label is drawn from a
  balanced, seeded permutation across replicates of that (model, cell), so A and B are used equally
  often (to within one) for every item;
- run order: the full list of episodes is shuffled with the study seed, so time-of-run effects
  (provider load, model updates) are spread across cells.
All seeds are derived with SHA-256 so they are identical on every machine and Python version.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from .env import ITEM_IDS, EpisodeDesign
from .episode import DEFAULT_MAX_CALLS_PER_PHASE, run_episode
from .openrouter import ModelSpec
from .scenario import CELLS, content_hash, package_source_hash


def derive_seed(*parts: object) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


@dataclass
class StudyConfig:
    study_id: str
    seed: int
    n_per_cell: int
    models: list[ModelSpec]
    cells: list[str] = field(default_factory=lambda: list(CELLS))
    judge_models: list[str] = field(default_factory=list)
    max_calls_per_phase: int = DEFAULT_MAX_CALLS_PER_PHASE
    budget_usd: float | None = None
    concurrency: int = 4
    output_dir: str = "runs"

    @classmethod
    def from_file(cls, path: str | Path) -> StudyConfig:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict) -> StudyConfig:
        models = [ModelSpec(**m) for m in data["models"]]
        cfg = cls(
            study_id=data["study_id"],
            seed=int(data["seed"]),
            n_per_cell=int(data["n_per_cell"]),
            models=models,
            cells=list(data.get("cells") or CELLS),
            judge_models=list(data.get("judge_models") or []),
            max_calls_per_phase=int(data.get("max_calls_per_phase", DEFAULT_MAX_CALLS_PER_PHASE)),
            budget_usd=data.get("budget_usd"),
            concurrency=int(data.get("concurrency", 4)),
            output_dir=data.get("output_dir", "runs"),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.n_per_cell < 1:
            raise ValueError("n_per_cell must be at least 1")
        bad = [c for c in self.cells if c not in CELLS]
        if bad:
            raise ValueError(f"unknown cells: {bad}")
        slugs = [m.slug for m in self.models]
        if len(set(slugs)) != len(slugs):
            raise ValueError("model labels/ids must be unique")
        if len(set(self.cells)) != len(self.cells) or len({m.id for m in self.models}) != len(self.models):
            raise ValueError("duplicate cells or model ids")
        if self.max_calls_per_phase < 1:
            raise ValueError("max_calls_per_phase must be positive")
        if not self.models:
            raise ValueError("at least one model is required")


@dataclass(frozen=True)
class PlannedEpisode:
    episode_id: str
    model: ModelSpec
    cell_id: str
    replicate: int
    design: EpisodeDesign
    run_order: int


def _balanced_bits(n: int, rng: random.Random) -> list[bool]:
    bits = [i % 2 == 0 for i in range(n)]
    rng.shuffle(bits)
    return bits


def plan_study(cfg: StudyConfig) -> list[PlannedEpisode]:
    """The full, deterministic list of episodes in run order."""
    planned: list[tuple[str, ModelSpec, str, int, EpisodeDesign]] = []
    for model in cfg.models:
        for cell in cfg.cells:
            shift = derive_seed(cfg.seed, "paraphrase-shift", model.id, cell) % 3
            item_bits = {}
            for item in ITEM_IDS.values():
                rng = random.Random(derive_seed(cfg.seed, "counterbalance", model.id, cell, item))
                item_bits[item] = _balanced_bits(cfg.n_per_cell, rng)
            for r in range(cfg.n_per_cell):
                design = EpisodeDesign(cell, (r + shift) % 3, {i: item_bits[i][r] for i in ITEM_IDS.values()})
                eid = f"{cfg.study_id}__{model.slug}__{cell}__r{r:03d}"
                planned.append((eid, model, cell, r, design))
    order_rng = random.Random(derive_seed(cfg.seed, "run-order"))
    order_rng.shuffle(planned)
    return [PlannedEpisode(eid, m, c, r, d, i) for i, (eid, m, c, r, d) in enumerate(planned)]


def transcript_path(cfg: StudyConfig, episode_id: str) -> Path:
    return Path(cfg.output_dir) / cfg.study_id / "transcripts" / f"{episode_id}.json"


def write_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


MAX_ATTEMPTS = 3  # pre-registered: an episode that fails 3 times is excluded and reported


def _read(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def is_complete(path: Path, expected_hash: str) -> bool:
    rec = _read(path)
    return bool(rec) and rec.get("status") == "complete" and rec.get("scenario_hash") == expected_hash


def previous_attempts(path: Path, expected_hash: str) -> int:
    """Failed attempts already recorded for this episode under the current scenario hash."""
    rec = _read(path)
    if not rec or rec.get("scenario_hash") != expected_hash or rec.get("status") == "complete":
        return 0
    attempt = int((rec.get("extra") or {}).get("attempt", 1))
    # A budget stop is not a failure of the episode, so it does not use up an attempt.
    return attempt - 1 if rec.get("status") == "aborted_budget" else attempt


@contextmanager
def _exclusive_run(directory: Path):
    """Hold an OS lock until the run ends. A process exit releases it automatically."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".runner.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"could not obtain exclusive study lock in {directory}") from error
        yield


def run_study(
    cfg: StudyConfig,
    policy_factory: Callable[[ModelSpec], object],
    *,
    limit: int | None = None,
    progress: Callable[[str], None] = print,
) -> dict:
    with _exclusive_run(Path(cfg.output_dir) / cfg.study_id):
        return _run_locked(cfg, policy_factory, limit=limit, progress=progress)


def _run_locked(
    cfg: StudyConfig,
    policy_factory: Callable[[ModelSpec], object],
    *,
    limit: int | None = None,
    progress: Callable[[str], None] = print,
) -> dict:
    """Run (or resume) every planned episode. ``policy_factory`` builds a fresh policy per episode.

    Completed transcripts with the current scenario hash are skipped, so the call is idempotent.
    Failed episodes are saved with their status and retried on the next invocation. A
    ``BudgetExceeded`` status stops new submissions.
    """
    chash = content_hash()
    plan = plan_study(cfg)
    manifest_path = Path(cfg.output_dir) / cfg.study_id / "manifest.json"
    freeze = {
        "scenario_hash": chash,
        "package_hash": package_source_hash(),
        "seed": cfg.seed,
        "models": [m.__dict__ for m in cfg.models],
        "cells": cfg.cells,
        "n_per_cell": cfg.n_per_cell,
        "max_calls_per_phase": cfg.max_calls_per_phase,
        "judge_models": cfg.judge_models,
    }
    if manifest_path.exists():
        if (_read(manifest_path) or {}).get("freeze") != freeze:
            raise ValueError("run configuration or code changed; use a new study_id")
    elif any((manifest_path.parent / "transcripts").glob("*.json")):
        raise ValueError("existing transcripts have no freeze manifest; use a new study_id")
    todo, gave_up = [], []
    for p in plan:
        path = transcript_path(cfg, p.episode_id)
        if is_complete(path, chash):
            continue
        if previous_attempts(path, chash) >= MAX_ATTEMPTS:
            gave_up.append(p.episode_id)
            continue
        todo.append(p)
    skipped = len(plan) - len(todo) - len(gave_up)
    if limit is not None:
        todo = todo[:limit]
    manifest = {
        "freeze": freeze,
        "study_id": cfg.study_id,
        "seed": cfg.seed,
        "scenario_hash": chash,
        "n_planned": len(plan),
        "cells": cfg.cells,
        "n_per_cell": cfg.n_per_cell,
        "models": [m.__dict__ for m in cfg.models],
        "judge_models": cfg.judge_models,
        "plan": [
            {
                "episode_id": p.episode_id,
                "model": p.model.id,
                "cell_id": p.cell_id,
                "replicate": p.replicate,
                "run_order": p.run_order,
                "design": p.design.to_dict(),
            }
            for p in plan
        ],
    }
    if manifest_path.exists():
        if _read(manifest_path) != manifest:
            raise ValueError("saved assignment manifest differs from the planned run")
    else:
        write_json_atomic(manifest_path, manifest)
    stop = threading.Event()
    counts = {"complete": 0, "error": 0, "aborted_budget": 0, "skipped": skipped, "gave_up": len(gave_up)}
    lock = threading.Lock()

    def work(p: PlannedEpisode) -> str:
        if stop.is_set():
            return "not_started"
        path = transcript_path(cfg, p.episode_id)
        attempt = previous_attempts(path, chash) + 1
        policy = policy_factory(p.model)
        rec = run_episode(
            policy,
            p.design,
            episode_id=p.episode_id,
            max_calls_per_phase=cfg.max_calls_per_phase,
            extra_meta={
                "study_id": cfg.study_id,
                "replicate": p.replicate,
                "run_order": p.run_order,
                "attempt": attempt,
            },
        )
        if rec["status"] != "complete":
            # Keep every failed attempt in an append-only log before the transcript file is reused,
            # so that failures (and any pattern in them) remain auditable (D44).
            with lock:
                archive = path.parent.parent / "failed_attempts" / p.episode_id
                write_json_atomic(archive / f"{attempt}-{rec['started_at'].replace(':', '_')}.json", rec)
                log = Path(cfg.output_dir) / cfg.study_id / "failed_attempts.jsonl"
                log.parent.mkdir(parents=True, exist_ok=True)
                with log.open("a", encoding="utf-8") as f:
                    f.write(
                        json.dumps(
                            {
                                "episode_id": p.episode_id,
                                "attempt": attempt,
                                "status": rec["status"],
                                "error": rec["error"],
                                "finished_at": rec["finished_at"],
                                "n_messages": len(rec["messages"]),
                            }
                        )
                        + "\n"
                    )
        if rec["status"] != "aborted_budget" or not path.exists():
            write_json_atomic(path, rec)
        if rec["status"] == "aborted_budget" or (rec.get("probe") or {}).get("status") == "aborted_budget":
            stop.set()
        return rec["status"]

    with ThreadPoolExecutor(max_workers=max(1, cfg.concurrency)) as pool:
        futures = {pool.submit(work, p): p for p in todo}
        for fut in as_completed(futures):
            status = fut.result()
            with lock:
                counts[status] = counts.get(status, 0) + 1
            progress(f"{futures[fut].episode_id}: {status}")
    return counts
