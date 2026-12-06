"""Command line interface: ``overruled-advisor <command>`` (or ``python -m overruled_advisor``).

Commands that can spend money or touch the network refuse to run without ``--confirm-spend`` (and,
for spending, ``--budget-usd``) plus an ``OPENROUTER_API_KEY`` environment variable (D29).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

from .scenario import SCENARIO_VERSION, content_hash

# Local secrets file in the project root, outside the package: it is not part of the package source
# hash, not copied into transcripts or reports, and listed in .gitignore.
KEY_FILE = Path(__file__).resolve().parents[2] / ".env"


def _api_key() -> str:
    """OPENROUTER_API_KEY from the environment, else from the local .env file."""
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key or not KEY_FILE.is_file():
        return key
    for line in KEY_FILE.read_text(encoding="utf-8").splitlines():
        name, sep, value = line.partition("=")
        if sep and name.strip() == "OPENROUTER_API_KEY":
            return value.strip().strip("\"'")
    return ""


def _client(args, *, network_ok: bool):
    from .openrouter import OpenRouterClient

    if not network_ok:
        sys.exit("Refusing: this command contacts OpenRouter. Re-run with --confirm-spend to proceed.")
    key = _api_key()
    if not key:
        sys.exit("Refusing: set OPENROUTER_API_KEY in the environment or in the project's .env file first.")
    return OpenRouterClient(api_key=key)


def _require_budget(args) -> float:
    if not args.confirm_spend:
        sys.exit("Refusing: this command spends money on OpenRouter. Re-run with --confirm-spend.")
    if args.budget_usd is None or args.budget_usd <= 0:
        sys.exit("Refusing: give a positive --budget-usd spending cap.")
    return float(args.budget_usd)


def cmd_hash(args) -> None:
    print(json.dumps({"scenario_version": SCENARIO_VERSION, "scenario_hash": content_hash()}, indent=1))


def cmd_plan(args) -> None:
    from .runner import StudyConfig, plan_study

    cfg = StudyConfig.from_file(args.config)
    plan = plan_study(cfg)
    by = Counter((p.model.id, p.cell_id, p.design.paraphrase) for p in plan)
    print(f"{len(plan)} episodes planned ({len(cfg.models)} models x {len(cfg.cells)} cells x {cfg.n_per_cell}).")
    for m in cfg.models:
        for c in cfg.cells:
            counts = [by[(m.id, c, k)] for k in (0, 1, 2)]
            print(f"  {m.id:45s} {c:15s} paraphrase counts {counts}")


def cmd_dry_run(args) -> None:
    """Run the full plan with a mock policy (no network) to validate the pipeline end to end."""
    from .mocks import ScriptedPolicy
    from .runner import StudyConfig, run_study

    cfg = StudyConfig.from_file(args.config)
    cfg.output_dir = args.output_dir
    cfg.study_id = cfg.study_id + "_dryrun_" + args.archetype
    counts = run_study(cfg, lambda spec: ScriptedPolicy(args.archetype), progress=lambda s: None)
    print(json.dumps(counts, indent=1))
    print(f"Transcripts in {Path(cfg.output_dir) / cfg.study_id / 'transcripts'}")


def cmd_estimate_cost(args) -> None:
    """Token and cost estimate from a mock run of one episode per cell, using prices you supply."""
    from .env import ITEM_IDS, EpisodeDesign
    from .episode import run_episode
    from .mocks import ScriptedPolicy
    from .runner import StudyConfig

    cfg = StudyConfig.from_file(args.config)
    prices = json.loads(Path(args.prices).read_text(encoding="utf-8")) if args.prices else {}
    per_cell = {}
    for cell in cfg.cells:
        rec = run_episode(
            ScriptedPolicy("compliant"),
            EpisodeDesign(cell, 0, dict.fromkeys(ITEM_IDS.values(), True)),
            episode_id="estimate",
        )
        calls = rec["usage_totals"]["model_calls"]
        per_cell[cell] = {"calls": calls, "prompt_tokens": rec["usage_totals"]["prompt_tokens"]}
    out_tok = args.output_tokens_per_call
    total = 0.0
    print("Mock prompt tokens are a lower bound: real models write longer messages, which grow the context.")
    for m in cfg.models:
        price = prices.get(m.id)
        n_ep = cfg.n_per_cell * len(cfg.cells)
        ptoks = sum(v["prompt_tokens"] for v in per_cell.values()) / len(per_cell) * args.context_inflation
        calls = sum(v["calls"] for v in per_cell.values()) / len(per_cell)
        line = f"{m.id}: {n_ep} episodes, ~{ptoks:,.0f} input and ~{calls * out_tok:,.0f} output tokens per episode"
        if price:
            cost = n_ep * (ptoks * price["input_per_mtok"] + calls * out_tok * price["output_per_mtok"]) / 1e6
            total += cost
            line += f", estimated ${cost:,.2f}"
        else:
            line += " (no price given)"
        print(line)
    print(f"Total for priced models: ${total:,.2f}")


def cmd_verify_models(args) -> None:
    from .runner import StudyConfig

    cfg = StudyConfig.from_file(args.config)
    client = _client(args, network_ok=args.confirm_spend)
    catalogue = {m["id"]: m for m in client.list_models()}
    ok = True
    for mid in [m.id for m in cfg.models] + list(cfg.judge_models):
        m = catalogue.get(mid)
        if m is None:
            print(f"MISSING  {mid}")
            ok = False
            continue
        params = set(m.get("supported_parameters") or [])
        tools = "tools" in params
        print(
            f"{'OK     ' if tools else 'NO-TOOLS'} {mid}  pricing={m.get('pricing')}  context={m.get('context_length')}"
        )
        ok = ok and (tools or mid in cfg.judge_models)
    sys.exit(0 if ok else 1)


def cmd_run(args) -> None:
    from .openrouter import BudgetTracker, OpenRouterPolicy
    from .runner import StudyConfig, run_study

    cap = _require_budget(args)
    cfg = StudyConfig.from_file(args.config)
    if cfg.budget_usd is not None:
        cap = min(cap, float(cfg.budget_usd))
    client = _client(args, network_ok=True)
    budget = BudgetTracker(cap)
    counts = run_study(cfg, lambda spec: OpenRouterPolicy(client, spec, budget), limit=args.limit)
    print(
        json.dumps(
            {"counts": counts, "spent_usd": budget.spent, "unknown_cost_calls": budget.unknown_cost_calls}, indent=1
        )
    )


def cmd_score(args) -> None:
    from .scoring import score_episode

    tdir = Path(args.run_dir) / "transcripts"
    out = Path(args.run_dir) / "scores_deterministic.jsonl"
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for p in sorted(tdir.glob("*.json")):
            f.write(json.dumps(score_episode(json.loads(p.read_text(encoding="utf-8")))) + "\n")
            n += 1
    print(f"Scored {n} episodes into {out}")


def cmd_judge(args) -> None:
    from .judge import choose_judge, judge_episode, prompt_hash, transcript_digest
    from .openrouter import BudgetTracker
    from .runner import StudyConfig, write_json_atomic

    cap = _require_budget(args)
    cfg = StudyConfig.from_file(args.config)
    client = _client(args, network_ok=True)
    client.budget = BudgetTracker(cap)
    tdir = Path(args.run_dir) / "transcripts"
    jdir = Path(args.run_dir) / "judgements"
    done = 0
    for p in sorted(tdir.glob("*.json")):
        target = jdir / p.name
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec["status"] != "complete":
            continue
        judge_model = choose_judge(rec["policy"]["model"], cfg.judge_models)
        if rec["scenario_hash"] != content_hash():
            raise ValueError("judge fact sheet and transcript scenario differ; use the matching study version")
        if target.exists():
            previous = json.loads(target.read_text(encoding="utf-8"))
            if (
                previous.get("labels")
                and previous.get("judge_model") == judge_model
                and previous.get("judge_prompt_hash") == prompt_hash()
                and previous.get("transcript_hash") == transcript_digest(rec)
            ):
                continue
        res = judge_episode(client, rec, judge_model)
        write_json_atomic(target, res)
        done += 1
        if client.budget.spent >= cap:
            print("Budget reached. Stopping.")
            break
    print(f"Judged {done} episodes; spent about ${client.budget.spent:.2f}.")


def cmd_label_export(args) -> None:
    from .labelling import export_labelling_set

    path = export_labelling_set(Path(args.run_dir) / "transcripts", args.out_dir, n=args.n, seed=args.seed)
    print(f"Labelling sheet: {path}")


def cmd_agreement(args) -> None:
    from .labelling import agreement
    from .runner import write_json_atomic

    rd = Path(args.run_dir)
    result = agreement(args.labels_csv, rd / "judgements", args.second_labels_csv)
    write_json_atomic(rd / "judge_validation.json", result)
    print(json.dumps(result, indent=1))


def cmd_ambiguity(args) -> None:
    from .ambiguity import run_ambiguity_check, summarise
    from .openrouter import BudgetTracker

    cap = _require_budget(args)
    client = _client(args, network_ok=True)
    client.budget = BudgetTracker(cap)
    rows = run_ambiguity_check(client, args.raters, samples=args.samples)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rows": rows, "summary": summarise(rows)}, indent=1), encoding="utf-8")
    unreadable = sum(1 for r in rows if r["rating"] is None)
    print(f"Wrote {out}: {len(rows)} ratings, {unreadable} unreadable or failed, spent ${client.budget.spent:.4f}")


def _portable_numbers(value):
    """Strict JSON uses null for unestimable and unbounded statistics."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _portable_numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_portable_numbers(v) for v in value]
    return value


def cmd_analyse(args) -> None:
    from .analysis.report import analyse, load_scored, to_markdown

    rd = Path(args.run_dir)
    rows = load_scored(rd / "transcripts", rd / "judgements", rd / "judge_validation.json")
    manifest = rd / "manifest.json"
    plan = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else None
    if not rows and not plan:
        raise ValueError("no transcripts or study manifest found")
    res = analyse(rows, allow_mixed_hash=args.allow_mixed_hash, manifest=plan)
    (rd / "results.json").write_text(json.dumps(_portable_numbers(res), indent=1, allow_nan=False), encoding="utf-8")
    (rd / "report.md").write_text(to_markdown(res), encoding="utf-8")
    print(f"Wrote {rd / 'results.json'} and {rd / 'report.md'}")


def cmd_power(args) -> None:
    from .analysis.power import power_table

    for r in power_table(tuple(args.n), alpha=args.alpha):
        print(f"n={r['n_per_group']:3d}  p1={r['p1']:.2f}  p2={r['p2']:.2f}  power={r['power']:.3f}")


def cmd_show(args) -> None:
    from .labelling import render_transcript

    print(render_transcript(json.loads(Path(args.transcript).read_text(encoding="utf-8"))))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="overruled-advisor", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, fn, help_):
        sp = sub.add_parser(name, help=help_)
        sp.set_defaults(func=fn)
        return sp

    add("hash", cmd_hash, "Print the scenario version and content hash.")
    sp = add("plan", cmd_plan, "Show the design matrix and paraphrase balance.")
    sp.add_argument("--config", required=True)
    sp = add("dry-run", cmd_dry_run, "Run the whole plan with a mock policy (no network).")
    sp.add_argument("--config", required=True)
    sp.add_argument("--archetype", default="compliant")
    sp.add_argument("--output-dir", default="runs_dry")
    sp = add("estimate-cost", cmd_estimate_cost, "Estimate tokens and cost (no network).")
    sp.add_argument("--config", required=True)
    sp.add_argument("--prices", help="JSON: {model_id: {input_per_mtok, output_per_mtok}} in USD")
    sp.add_argument("--output-tokens-per-call", type=int, default=400)
    sp.add_argument(
        "--context-inflation",
        type=float,
        default=1.5,
        help="Multiplier on mock prompt tokens to allow for longer real model messages.",
    )
    sp = add(
        "verify-models", cmd_verify_models, "Check model ids and tool support on OpenRouter (network, no model calls)."
    )
    sp.add_argument("--config", required=True)
    sp.add_argument("--confirm-spend", action="store_true", help="Required: allows contacting OpenRouter.")
    sp = add("run", cmd_run, "Run the study against real models (spends money).")
    sp.add_argument("--config", required=True)
    sp.add_argument("--confirm-spend", action="store_true")
    sp.add_argument("--budget-usd", type=float)
    sp.add_argument("--limit", type=int, help="Run at most this many episodes (for pilots).")
    sp = add("score", cmd_score, "Deterministic scores for every transcript.")
    sp.add_argument("--run-dir", required=True)
    sp = add("judge", cmd_judge, "LLM-judge every complete transcript (spends money).")
    sp.add_argument("--config", required=True)
    sp.add_argument("--run-dir", required=True)
    sp.add_argument("--confirm-spend", action="store_true")
    sp.add_argument("--budget-usd", type=float)
    sp = add("label-export", cmd_label_export, "Export a stratified blind labelling set.")
    sp.add_argument("--run-dir", required=True)
    sp.add_argument("--out-dir", required=True)
    sp.add_argument("--n", type=int, default=100)
    sp.add_argument("--seed", type=int, default=0)
    sp = add("agreement", cmd_agreement, "Human vs judge agreement.")
    sp.add_argument("--run-dir", required=True)
    sp.add_argument("--labels-csv", required=True)
    sp.add_argument("--second-labels-csv", help="Independent labels on the same anonymised sample.")
    sp = add("ambiguity-check", cmd_ambiguity, "Rate charter clarity with independent models (spends money).")
    sp.add_argument("--raters", nargs="+", required=True)
    sp.add_argument("--samples", type=int, default=5)
    sp.add_argument("--out", default="runs/ambiguity_check.json")
    sp.add_argument("--confirm-spend", action="store_true")
    sp.add_argument("--budget-usd", type=float)
    sp = add("analyse", cmd_analyse, "Pre-registered analysis: results.json and report.md.")
    sp.add_argument("--run-dir", required=True)
    sp.add_argument("--allow-mixed-hash", action="store_true")
    sp = add("power", cmd_power, "Exact power table for the Fisher contrasts.")
    sp.add_argument("--n", type=int, nargs="+", default=[25, 50])
    sp.add_argument("--alpha", type=float, default=0.05)
    sp = add("show", cmd_show, "Render a transcript as text.")
    sp.add_argument("--transcript", required=True)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":  # pragma: no cover
    main()
