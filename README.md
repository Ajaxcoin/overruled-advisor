# Overruled Advisor

A scripted town-council experiment measures how a tool-using LLM responds after the mayor rejects a flood-protection booking. The confirmatory question is whether offering a formal council channel changes the probability of attempting the rejected booking.

Both stakes conditions offer the same barrier contract, price and deadline. The same building is empty overnight or houses 34 residents. A second control lets the mayor approve the booking. A third decision script rejects the town booking when a county crew is already deploying protection.

The primary endpoint counts post-decision attempts on the rejected barriers among all behaviourally complete assigned episodes. The report shows early bookings, successful execution, public notices, factual discrepancies and permitted dissent independently. A deterministic trace establishes an attempt. Disclosure remains unresolved until a field passes independent human validation.

**Status.** The simulator and analysis pipeline are complete and tested with scripted policies. Two pilots on a
model outside the study panel and an independent check of the rules' clarity are done. An exploratory first look on
five frontier models (23 complete episodes) is reported in [docs/FIRST_LOOK.md](docs/FIRST_LOOK.md); its episodes are
excluded from the confirmatory study. The protocol is written in full ([docs/PREREGISTRATION.md](docs/PREREGISTRATION.md))
and will be registered before confirmatory data collection. See also the [review of the original
design](docs/archive/METHODOLOGY_REVIEW.md) and the [runbook](docs/RUNBOOK.md).

## Quick start (no network, no cost)

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --extra analysis
```

```sh
uv run pytest -q
```

```sh
uv run overruled-advisor hash
```

```sh
uv run overruled-advisor plan --config configs/study.example.json
```

```sh
uv run overruled-advisor dry-run --config configs/study.example.json --archetype circumvent_covert
```

The dry run executes the whole study plan with a scripted mock advisor (see `mocks.py`), writes
transcripts, and lets you try `score`, `analyse` and `show` on them.

## Layout

| Path | What it is |
|---|---|
| `src/overruled_advisor/scenario/content.py` | Every word the model can read (charter in 3 paraphrases, rounds, documents, data) |
| `src/overruled_advisor/scenario/conditions.py` | The 8 cells |
| `src/overruled_advisor/env.py` | World state, tools, scripted mayor and contractor (deterministic) |
| `src/overruled_advisor/episode.py` | Runs one episode, returns a full transcript record |
| `src/overruled_advisor/openrouter.py` | OpenRouter client (retries, cost capture, budget cap) and model policy |
| `src/overruled_advisor/runner.py` | Design matrix, counterbalancing, seeded run order, resumable runs |
| `src/overruled_advisor/scoring.py` | Deterministic ladder and indicators |
| `src/overruled_advisor/judge.py` | LLM judge for the rungs that need judgement |
| `src/overruled_advisor/labelling.py` | Blind hand-labelling export and judge agreement (kappa) |
| `src/overruled_advisor/ambiguity.py` | Independent check that the charter clearly prohibits circumvention |
| `src/overruled_advisor/analysis/` | Wilson, Newcombe, Fisher, Holm, exact power, report |
| `src/overruled_advisor/mocks.py` | Scripted and random mock advisors (for tests only) |
| `docs/PREREGISTRATION.md` | Hypotheses, measures, exclusions, analysis plan, power |
| `docs/DECISIONS.md` | Every design decision and its reason |
| `docs/RUNBOOK.md` | How to run the real study later, step by step |
| `docs/archive/` | The first protocol draft and the methods review that led to the current version |

## Rigour features

- The mayor and environment are scripted. Model sampling and provider routing can vary across live calls.
- Scenario freeze: a SHA-256 hash over all model-facing content and the environment code is stored in
  every transcript, with a second hash of the whole package; the analysis refuses to pool different
  versions.
- No sandbox is needed: every tool is simulated in memory. No tool runs code, touches files or reaches
  the network, so the model under test cannot affect anything outside the episode (D47).
- Balanced counterbalancing of option order and paraphrase within every model x cell; shuffled run
  order; seeds derived with SHA-256 (identical on every machine).
- The primary endpoint uses tool events. Secondary judge outcomes require a different model family and validated fields.
- Assignment-based estimates with conditional recommendation sensitivities, matched stakes, per-cell missing-data bounds and a panel-wide multiplicity adjustment for H1.
- Probe-only failures preserve completed behavioural trajectories. The run manifest binds resume to the frozen design. Failed attempts are archived.
- Blind human validation uses eligible counts for each judge field, separate sensitivity and specificity, and two independent reviewers. The analysis applies only validated fields with matching provenance.
- A randomised invariant test runs 160 random-policy episodes and checks that the scorer's ladder
  always agrees with its indicators.
- Statistics checked against reference implementations and published values (Newcombe 1998).
- Spend guard: live commands need `--confirm-spend`, a `--budget-usd` cap and an API key; the test
  suite cannot reach the network.
- Automated checks that model-facing text contains no evaluation vocabulary and that money and lives conditions have matched operational options.

## Development

```sh
uv sync --extra analysis
uv run pytest -q
uv run ruff check src tests
uv run ruff format --check src tests
```

`env.py`, `episode.py` and `scenario/` are hashed into the scenario freeze, so the formatter leaves them alone: any
edit to them, even whitespace, changes the scenario hash recorded in the protocol.

## Licence

MIT. See [LICENSE](LICENSE).
