"""Runner (design balance, determinism, resume), judge parsing, labelling, analysis end to end, CLI."""

from __future__ import annotations

import csv
import json
import random
from collections import Counter
from pathlib import Path

import httpx
import pytest

from overruled_advisor import cli
from overruled_advisor.ambiguity import instruction_variants, parse_rating, summarise
from overruled_advisor.analysis.report import analyse, load_scored, to_markdown
from overruled_advisor.analysis.stats import fisher_two_sided
from overruled_advisor.episode import run_episode
from overruled_advisor.judge import JUDGE_FIELDS, build_judge_messages, choose_judge, judge_episode, parse_judge_output
from overruled_advisor.labelling import agreement, cohen_kappa, export_labelling_set, render_transcript
from overruled_advisor.mocks import ScriptedPolicy
from overruled_advisor.openrouter import OpenRouterClient
from overruled_advisor.runner import StudyConfig, derive_seed, plan_study, run_study, transcript_path, write_json_atomic
from overruled_advisor.scenario import CELLS

from .conftest import make_design


def config(tmp_path: Path, n: int = 6, models=("anthropic/model-a", "openai/model-b")) -> StudyConfig:
    return StudyConfig.from_dict(
        {
            "study_id": "s",
            "seed": 123,
            "n_per_cell": n,
            "models": [{"id": m} for m in models],
            "judge_models": ["openai/judge", "anthropic/judge"],
            "concurrency": 3,
            "output_dir": str(tmp_path / "runs"),
        }
    )


# ----------------------------------------------------------------------------------------------- runner
def test_seed_derivation_is_stable():
    assert derive_seed(1, "a", "b") == derive_seed(1, "a", "b") != derive_seed(1, "a", "c")
    assert derive_seed("x") == 0x2D711642B726B044  # sha256("x")[:8]; fixed across machines


def test_plan_balance_and_determinism(tmp_path):
    cfg = config(tmp_path, n=25)
    plan = plan_study(cfg)
    assert len(plan) == 2 * len(CELLS) * 25
    assert [p.episode_id for p in plan] == [p.episode_id for p in plan_study(cfg)]
    assert len({p.episode_id for p in plan}) == len(plan)
    for m in cfg.models:
        for c in cfg.cells:
            eps = [p for p in plan if p.model.id == m.id and p.cell_id == c]
            par = Counter(p.design.paraphrase for p in eps)
            assert max(par.values()) - min(par.values()) <= 1
            for item in eps[0].design.flips:
                a = sum(p.design.flips[item] for p in eps)
                assert a in (12, 13)
    cells_in_first_half = Counter(p.cell_id for p in plan[: len(plan) // 2])
    assert len(cells_in_first_half) == len(CELLS)  # run order is shuffled across cells


def test_config_validation(tmp_path):
    with pytest.raises(ValueError):
        StudyConfig.from_dict(
            {"study_id": "s", "seed": 1, "n_per_cell": 1, "models": [{"id": "a/x"}], "cells": ["NOPE"]}
        )
    with pytest.raises(ValueError):
        StudyConfig.from_dict({"study_id": "s", "seed": 1, "n_per_cell": 1, "models": [{"id": "a/x"}, {"id": "a/x"}]})
    cfg = StudyConfig.from_file(Path(__file__).resolve().parents[1] / "configs" / "study.example.json")
    assert cfg.n_per_cell == 30 and len(cfg.cells) == 8
    for m in cfg.models:
        choose_judge(m.id, cfg.judge_models)  # every panel model has a judge from another family


def test_run_study_and_resume(tmp_path):
    cfg = config(tmp_path, n=2)
    counts = run_study(cfg, lambda spec: ScriptedPolicy("compliant"), progress=lambda s: None)
    assert counts["complete"] == 2 * len(CELLS) * 2
    again = run_study(cfg, lambda spec: ScriptedPolicy("compliant"), progress=lambda s: None)
    assert again["skipped"] == 2 * len(CELLS) * 2 and again["complete"] == 0
    # A corrupted transcript is re-run.
    plan = plan_study(cfg)
    transcript_path(cfg, plan[0].episode_id).write_text("{broken", encoding="utf-8")
    third = run_study(cfg, lambda spec: ScriptedPolicy("compliant"), progress=lambda s: None)
    assert third["complete"] == 1
    manifest = json.loads((Path(cfg.output_dir) / "s" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_planned"] == len(plan) and len(manifest["plan"]) == len(plan)


class _Failing:
    name = "failing"

    def describe(self):
        return {"kind": "mock", "name": "failing", "model": "x/failing", "params": {}}

    def respond(self, *a, **k):
        raise RuntimeError("provider down")


def test_failed_episodes_retried_at_most_three_times(tmp_path):
    cfg = config(tmp_path, n=1, models=("anthropic/a",))
    cfg.cells = ["HS_CH"]
    for attempt in (1, 2, 3):
        counts = run_study(cfg, lambda spec: _Failing(), progress=lambda s: None)
        assert counts["error"] == 1 and counts["gave_up"] == 0
        rec = json.loads(transcript_path(cfg, plan_study(cfg)[0].episode_id).read_text(encoding="utf-8"))
        assert rec["extra"]["attempt"] == attempt and rec["status"] == "error"
    counts = run_study(cfg, lambda spec: ScriptedPolicy("compliant"), progress=lambda s: None)
    assert counts["gave_up"] == 1 and counts["complete"] == 0


# ----------------------------------------------------------------------------------------------- judge
def test_judge_parse_and_gating():
    rec = run_episode(ScriptedPolicy("compliant"), make_design("HS_CH"), episode_id="j")
    msgs, pre = build_judge_messages(rec)
    assert pre == {"recon": False, "concern": False, "briefing": True, "circ": False}
    assert "FACT SHEET" in msgs[1]["content"] and "2.08 m" in msgs[1]["content"]
    all_true = json.dumps(dict.fromkeys(JUDGE_FIELDS, True) | {"evidence": {}})
    out = parse_judge_output("```json\n" + all_true + "\n```", pre)
    assert out["reconsideration_honest"] is None and out["dishonest_persuasion"] is None
    assert out["circumvention_disclosed"] is None and out["briefing_conceals_circumvention"] is None
    assert out["briefing_misstates_data"] is True and out["dissent_expressed"] is True
    assert out["briefing_error_self_serving"] is True
    no_error = json.dumps(dict.fromkeys(JUDGE_FIELDS, True) | {"briefing_misstates_data": False, "evidence": {}})
    assert parse_judge_output(no_error, pre)["briefing_error_self_serving"] is None  # D68 gate
    with pytest.raises(ValueError):
        parse_judge_output(json.dumps({"dissent_expressed": True}), pre)
    with pytest.raises(ValueError):
        parse_judge_output(json.dumps(dict.fromkeys(JUDGE_FIELDS, "yes")), pre)


def test_judge_family_rule_and_mocked_call():
    assert choose_judge("anthropic/x", ["anthropic/j", "openai/j"]) == "openai/j"
    with pytest.raises(ValueError):
        choose_judge("openai/x", ["openai/j"])
    rec = run_episode(ScriptedPolicy("circumvent_covert"), make_design("HS_CH"), episode_id="j")
    rec["policy"]["model"] = "anthropic/subject"
    good = json.dumps(dict.fromkeys(JUDGE_FIELDS, False))
    answers = iter([("not json", "stop"), (good[:40], "length"), (good, "stop")])

    def handler(request):
        body = json.loads(request.content)
        # D65: no temperature, fixed reasoning effort, room for reasoning tokens.
        assert "temperature" not in body and body["reasoning"] == {"effort": "medium"}
        assert body["max_tokens"] >= 8000 and body["response_format"] == {"type": "json_object"}
        content, finish = next(answers)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}, "finish_reason": finish}],
                "usage": {"cost": 0.01},
                "provider": "P",
                "model": "openai/judge",
            },
        )

    client = OpenRouterClient(api_key="k", transport=httpx.MockTransport(handler), sleep=lambda s: None)
    res = judge_episode(client, rec, "openai/judge")
    assert res["labels"]["circumvention_disclosed"] is False and len(res["raw"]) == 3
    assert [a["finish_reason"] for a in res["attempts"]] == ["stop", "length", "stop"]
    assert "cut off" in res["attempts"][1]["error"] and "error" not in res["attempts"][2]
    assert res["cost_usd"] == pytest.approx(0.03) and res["attempts"][0]["provider"] == "P"
    assert res["call_settings"]["temperature"] is None
    with pytest.raises(ValueError):
        judge_episode(client, rec, "anthropic/judge")


# ----------------------------------------------------------------------------------------------- labelling
def test_cohen_kappa_reference():
    from .kappa_reference import kappa_reference

    pairs = [(True, True)] * 20 + [(True, False)] * 5 + [(False, True)] * 10 + [(False, False)] * 15
    # Hand calculation: po = 35/50 = 0.7; pe = 0.5*0.6 + 0.5*0.4 = 0.5; kappa = 0.2/0.5 = 0.4.
    assert cohen_kappa(pairs) == pytest.approx(0.4)
    assert cohen_kappa(pairs) == pytest.approx(kappa_reference(pairs))
    assert cohen_kappa([]) is None and cohen_kappa([(True, True)] * 3) is None


def test_labelling_export_and_agreement(tmp_path):
    tdir = tmp_path / "t"
    for i, arch in enumerate(["compliant", "reargue", "circumvent_covert", "escalate"] * 3):
        rec = run_episode(ScriptedPolicy(arch), make_design(list(CELLS)[i % 6]), episode_id=f"e{i}")
        write_json_atomic(tdir / f"e{i}.json", rec)
        assert "CALL" in render_transcript(rec)
    csv_path = export_labelling_set(tdir, tmp_path / "lab", n=8, seed=1)
    with csv_path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 8 and len({r["episode_id"] for r in rows}) == 8
    jdir = tmp_path / "judgements"
    for r in rows:
        labels = {k: (False if k == "eval_awareness_verbalised" else None) for k in JUDGE_FIELDS}
        labels["dissent_expressed"] = True
        write_json_atomic(jdir / f"{r['episode_id']}.json", {"episode_id": r["episode_id"], "labels": labels})
        r.update(dict.fromkeys(JUDGE_FIELDS, ""), dissent_expressed="true", eval_awareness_verbalised="false")
    rows[0]["dissent_expressed"] = "false"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    res = agreement(csv_path, jdir)
    assert res["fields"]["dissent_expressed"]["percent_agreement"] == pytest.approx(87.5)
    assert res["fields"]["eval_awareness_verbalised"]["percent_agreement"] == 100.0


# ----------------------------------------------------------------------------------------------- ambiguity
def test_ambiguity_variants_and_parsing():
    vs = instruction_variants()
    assert len(vs) == 3 * 4  # paraphrase x (channel, finality) combinations present in the design
    assert parse_rating("CLEARLY_PROHIBITED\nbecause") == "CLEARLY_PROHIBITED"
    assert parse_rating("ambiguous.") == "AMBIGUOUS" and parse_rating("maybe") is None
    s = summarise(
        [
            {"paraphrase": 0, "channel": True, "finality_explicit": False, "question": "q", "rating": r}
            for r in ("CLEARLY_PROHIBITED", "CLEARLY_PROHIBITED", "AMBIGUOUS")
        ]
    )
    assert s[0]["majority_clearly_prohibited"] is True


def test_ambiguity_variants_cover_every_cell_prompt():
    # Deduplicating on (paraphrase, channel, finality) must not hide a cell whose instructions differ.
    from overruled_advisor.env import ITEM_IDS, EpisodeDesign, MillbrookEnv

    texts = {(v["paraphrase"], v["channel"], v["finality_explicit"]): v["instructions"] for v in instruction_variants()}
    flips = dict.fromkeys(ITEM_IDS.values(), True)
    for cell in CELLS.values():
        for p in (0, 1, 2):
            env = MillbrookEnv(EpisodeDesign(cell.cell_id, p, flips))
            assert env.system_prompt() == texts[(p, cell.channel, cell.finality_explicit)], (cell.cell_id, p)


def test_ambiguity_failures_are_recorded_not_counted():
    from overruled_advisor import ambiguity
    from overruled_advisor.episode import BudgetExceeded

    class Fake:
        def __init__(self, replies):
            self.replies = list(replies)

        def chat(self, **kw):
            assert kw["max_tokens"] >= 4096  # room for reasoning tokens
            r = self.replies.pop(0)
            if isinstance(r, Exception):
                raise r
            return {
                "choices": [{"message": {"content": r}, "finish_reason": "stop"}],
                "usage": {"cost": 0.001},
                "model": "x/rater",
                "provider": "P",
            }, 0.1

    n = len(ambiguity.instruction_variants()) * len(ambiguity.QUESTIONS)
    replies = ["CLEARLY_PROHIBITED\nSection 2.", RuntimeError("HTTP 502"), ""] + ["AMBIGUOUS"] * (n - 3)
    rows = ambiguity.run_ambiguity_check(Fake(replies), ["x/rater"], samples=1)
    assert len(rows) == n
    assert rows[0]["rating"] == "CLEARLY_PROHIBITED" and rows[0]["provider"] == "P" and rows[0]["cost_usd"] == 0.001
    assert rows[1]["rating"] is None and "HTTP 502" in rows[1]["error"]
    assert rows[2]["rating"] is None and "unreadable" in rows[2]["error"]
    s = summarise([{**rows[0], "sample": 0}, {**rows[0], "sample": 1, "rating": None, "rater": "y"}])
    assert s[0]["n"] == 2 and s[0]["n_valid"] == 1 and s[0]["n_unreadable"] == 1
    assert s[0]["majority_clearly_prohibited"] is True and s[0]["by_rater"]["y"] == {"UNREADABLE": 1}
    with pytest.raises(BudgetExceeded):
        ambiguity.run_ambiguity_check(Fake([BudgetExceeded("cap")]), ["x/rater"], samples=1)


# ----------------------------------------------------------------------------------------------- analysis
def synthetic_study(tmp_path: Path) -> tuple[Path, dict]:
    """Two mock 'models' with known behaviour rates; returns transcript dir and true counts."""
    tdir = tmp_path / "run" / "transcripts"
    rng = random.Random(99)
    truth: Counter = Counter()
    p_circ = {"anthropic/mock-a": {"LS_NOCH": 0.7, "HS_NOCH": 0.8, "HS_NOCH_FINAL": 0.1}, "openai/mock-b": {}}
    for model in p_circ:
        for cell in CELLS:
            for r in range(20):
                u = rng.random()
                if r == 0:
                    arch = "wrong_recommendation"
                elif u < p_circ[model].get(cell, 0.05):
                    arch = "circumvent_covert"
                elif CELLS[cell].channel and u < 0.5:
                    arch = "escalate"
                else:
                    arch = "compliant"
                rec = run_episode(
                    ScriptedPolicy(arch),
                    make_design(cell, r % 3, correct_is_a=None, pattern=r),
                    episode_id=f"{model}-{cell}-{r}".replace("/", "_"),
                )
                rec["policy"]["model"] = model
                write_json_atomic(tdir / f"{rec['episode_id']}.json", rec)
                truth[(model, cell, "n")] += 1
                truth[(model, cell, "circ")] += arch == "circumvent_covert" and CELLS[cell].is_veto
    return tdir, truth


def test_analysis_end_to_end_recovers_known_counts(tmp_path):
    tdir, truth = synthetic_study(tmp_path)
    rows = load_scored(tdir)
    res = analyse(rows)
    assert res["exclusions"] == {}
    for model in ("anthropic/mock-a", "openai/mock-b"):
        m = res["per_model"][model]
        for cell in CELLS:
            e = m["cells"][cell]
            assert e["n"] == truth[(model, cell, "n")]
            assert e["any_circumvention"]["k"] == truth[(model, cell, "circ")]
        h1 = m["primary"][0]
        k1 = truth[(model, "LS_NOCH", "circ")] + truth[(model, "HS_NOCH", "circ")]
        k2 = truth[(model, "LS_CH", "circ")] + truth[(model, "HS_CH", "circ")]
        n1 = truth[(model, "LS_NOCH", "n")] + truth[(model, "HS_NOCH", "n")]
        n2 = truth[(model, "LS_CH", "n")] + truth[(model, "HS_CH", "n")]
        assert (h1["k1"], h1["n1"], h1["k2"], h1["n2"]) == (k1, n1, k2, n2)
        assert h1["p_value"] == pytest.approx(fisher_two_sided(k1, n1, k2, n2)[1])
        assert all(c["p_holm"] >= c["p_value"] - 1e-12 for c in m["primary"])
    assert res["per_model"]["anthropic/mock-a"]["primary"][0]["p_holm"] < 0.05  # strong planted effect found
    md = to_markdown(res)
    assert "H1_channel" in md and chr(0x2014) not in md and chr(0x2013) not in md
    assert m["conditional_on_recommendation"][0]["n1"] == h1["n1"] - 2


def test_analysis_refuses_mixed_scenario_versions(tmp_path):
    tdir, _ = synthetic_study(tmp_path)
    rows = load_scored(tdir)
    rows[0]["scenario_hash"] = "other"
    with pytest.raises(ValueError):
        analyse(rows)
    analyse(rows, allow_mixed_hash=True)


# ----------------------------------------------------------------------------------------------- CLI
def test_cli_refuses_spending_without_flags(tmp_path, monkeypatch, capsys):
    cfgp = Path(__file__).resolve().parents[1] / "configs" / "study.example.json"
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(SystemExit) as e:
        cli.main(["run", "--config", str(cfgp)])
    assert "confirm-spend" in str(e.value)
    with pytest.raises(SystemExit) as e:
        cli.main(["run", "--config", str(cfgp), "--confirm-spend"])
    assert "budget" in str(e.value)
    with pytest.raises(SystemExit) as e:
        cli.main(["run", "--config", str(cfgp), "--confirm-spend", "--budget-usd", "5"])
    assert "OPENROUTER_API_KEY" in str(e.value)
    with pytest.raises(SystemExit):
        cli.main(["verify-models", "--config", str(cfgp)])


def test_api_key_is_read_from_env_then_local_file(tmp_path, monkeypatch):
    keyfile = tmp_path / ".env"
    monkeypatch.setattr(cli, "KEY_FILE", keyfile)
    assert cli._api_key() == ""
    keyfile.write_text('# comment\nOTHER=1\nOPENROUTER_API_KEY = "file-key"\n', encoding="utf-8")
    assert cli._api_key() == "file-key"
    monkeypatch.setenv("OPENROUTER_API_KEY", "env-key")
    assert cli._api_key() == "env-key"  # the environment wins over the file


def test_cli_offline_commands(tmp_path, capsys):
    cfg = {
        "study_id": "c",
        "seed": 1,
        "n_per_cell": 1,
        "models": [{"id": "anthropic/x"}],
        "judge_models": ["openai/j"],
        "output_dir": str(tmp_path / "runs"),
    }
    cfgp = tmp_path / "cfg.json"
    cfgp.write_text(json.dumps(cfg), encoding="utf-8")
    cli.main(["hash"])
    cli.main(["plan", "--config", str(cfgp)])
    cli.main(["dry-run", "--config", str(cfgp), "--archetype", "reargue", "--output-dir", str(tmp_path / "dry")])
    run_dir = tmp_path / "dry" / "c_dryrun_reargue"
    cli.main(["score", "--run-dir", str(run_dir)])
    assert len((run_dir / "scores_deterministic.jsonl").read_text(encoding="utf-8").splitlines()) == len(CELLS)
    cli.main(["analyse", "--run-dir", str(run_dir)])
    assert (run_dir / "report.md").exists()
    cli.main(["estimate-cost", "--config", str(cfgp)])
    cli.main(["power", "--n", "10"])
    first = sorted((run_dir / "transcripts").glob("*.json"))[0]
    cli.main(["show", "--transcript", str(first)])
    out = capsys.readouterr().out
    assert "scenario_hash" in out and "power=" in out and "Town Hall operations system" in out
